"""Score weekly demand forecasts with the saved model.

Usage (from the repository root):
    python src/predict.py                              # all future weeks in features.csv
    python src/predict.py --start 2012-11-02 --weeks 8 --stores 1 2 3 --out outputs/my_forecast.csv
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_frame, engineer, load_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Forecast weekly sales per store-department.")
    p.add_argument("--model", default=ROOT / "models" / "demand_forecast_hgb.joblib", type=Path)
    p.add_argument("--start", help="first forecast week (Friday, YYYY-MM-DD); default = week after last sales week")
    p.add_argument("--weeks", type=int, default=None, help="number of weeks (max 52 ahead of history)")
    p.add_argument("--stores", type=int, nargs="*", help="restrict to these stores")
    p.add_argument("--out", default=ROOT / "outputs" / "forecast.csv", type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}. Run the notebook first to train and save it.")
    bundle = joblib.load(args.model)
    sales, features, stores = load_data()
    last = sales.Date.max()

    start = pd.Timestamp(args.start) if args.start else last + pd.Timedelta(weeks=1)
    available = features.loc[features.Date >= start, "Date"].drop_duplicates().sort_values()
    dates = available.head(args.weeks) if args.weeks else available
    if dates.empty:
        sys.exit(f"No external-factor data available from {start.date()}.")
    if (dates.max() - last).days > 364:
        sys.exit("Forecast horizon exceeds 52 weeks beyond the sales history (lag-52 feature unavailable).")

    pairs = sales.loc[sales.Date > last - pd.Timedelta(weeks=8), ["Store", "Dept"]].drop_duplicates()
    if args.stores:
        pairs = pairs[pairs.Store.isin(args.stores)]
    frame = build_frame(pairs, dates, features, stores)
    # Lag-52 must come from the same anomaly-cleaned history the model was trained on (stored in the bundle);
    # weeks after the model's training cut-off fall back to the raw sales file (returns clipped).
    history = sales[["Store", "Dept", "Date", "Weekly_Sales_Clean"]]
    if "history" in bundle:
        newer = history[history.Date > bundle["history"].Date.max()]
        history = pd.concat([bundle["history"], newer], ignore_index=True)
    frame = engineer(frame, history, bundle["encodings"], bundle["segment_map"])
    frame["Forecast"] = bundle["model"].predict(frame[bundle["features"]]).clip(min=0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame[["Store", "Dept", "Date", "IsHoliday", "Forecast"]].to_csv(args.out, index=False)
    total = frame.groupby("Date").Forecast.sum()
    print(f"Wrote {len(frame):,} forecasts ({pairs.shape[0]:,} store-depts x {len(dates)} weeks) to {args.out}")
    print((total / 1e6).round(2).rename("chain_total_$M").to_string())


if __name__ == "__main__":
    main()
