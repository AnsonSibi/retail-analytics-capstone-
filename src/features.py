"""Feature engineering shared by the forecasting model.

Mirrors the logic in notebooks/Integrated_Retail_Analytics.ipynb (sections 3, 8 and 11) so the
saved model can score new weeks outside the notebook.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MD_COLS = [f"MarkDown{i}" for i in range(1, 6)]
MARKDOWN_START = pd.Timestamp("2011-11-11")
TYPE_MAP = {"A": 3, "B": 2, "C": 1}
HOLIDAYS = {
    "Super_Bowl": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "Labor_Day": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "Thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "Christmas": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}
PRE_CHRISTMAS = pd.to_datetime(["2010-12-24", "2011-12-23", "2012-12-21"])
EASTER = pd.to_datetime(["2010-04-02", "2011-04-22", "2012-04-06", "2013-03-29"])


def load_data(data_dir=DATA_DIR):
    """Load and clean the three raw tables. Returns (sales, features, stores)."""
    sales = pd.read_csv(Path(data_dir) / "sales.csv")
    features = pd.read_csv(Path(data_dir) / "features.csv")
    stores = pd.read_csv(Path(data_dir) / "stores.csv")
    for frame in (sales, features):
        frame["Date"] = pd.to_datetime(frame["Date"], format="%d/%m/%Y")
    features = features.sort_values(["Store", "Date"])
    features[["CPI", "Unemployment"]] = features.groupby("Store")[["CPI", "Unemployment"]].ffill()
    features["MarkDown_Recorded"] = (features.Date >= MARKDOWN_START).astype(int)
    features[MD_COLS] = features[MD_COLS].fillna(0).clip(lower=0)
    features["Total_MarkDown"] = features[MD_COLS].sum(axis=1)
    # Production history: negatives (returns) clipped; no look-ahead winsorisation.
    sales["Weekly_Sales_Clean"] = sales.Weekly_Sales.clip(lower=0)
    return sales, features, stores


def add_calendar(frame):
    """Calendar and holiday features for any frame with a Date column."""
    frame = frame.copy()
    frame["Year"] = frame.Date.dt.year
    frame["Month"] = frame.Date.dt.month
    frame["Quarter"] = frame.Date.dt.quarter
    frame["WeekOfYear"] = frame.Date.dt.isocalendar().week.astype(int)
    for name, dates in HOLIDAYS.items():
        frame[name] = frame.Date.isin(pd.to_datetime(dates)).astype(int)
    frame["Pre_Christmas"] = frame.Date.isin(PRE_CHRISTMAS).astype(int)
    frame["Easter"] = frame.Date.isin(EASTER).astype(int)
    xmas = pd.to_datetime(frame.Year.astype(str) + "-12-25")
    frame["Days_To_Christmas"] = (xmas - frame.Date).dt.days.clip(lower=0)
    return frame


def _add_lag(frame, history, weeks, name):
    lag = history[["Store", "Dept", "Date", "Weekly_Sales_Clean"]].copy()
    lag["Date"] = lag["Date"] + pd.Timedelta(weeks=weeks)
    return frame.merge(lag.rename(columns={"Weekly_Sales_Clean": name}), on=["Store", "Dept", "Date"], how="left")


def engineer(frame, history, enc, segment_map):
    """Model features for `frame` (Store, Dept, Date + external columns) using sales `history`."""
    out = _add_lag(frame, history, 52, "Lag_52")
    out = out.merge(enc["sd"], on=["Store", "Dept"], how="left").merge(enc["dept"], on="Dept", how="left")
    out = out.merge(enc["store"], on="Store", how="left")
    out["SD_Mean"] = out.SD_Mean.fillna(out.Dept_Mean)
    out["SD_Std"] = out.SD_Std.fillna(out.SD_Std.median())
    out["Lag52_Missing"] = out.Lag_52.isna().astype(int)
    out["Lag_52"] = out.Lag_52.fillna(out.SD_Mean)
    out["Temp_Dev"] = out.Temperature - out.Store_Avg_Temp
    out["MarkDown_Active"] = (out.Total_MarkDown > 0).astype(int)
    out["High_CPI_Region"] = (out.CPI > 180).astype(int)
    out["Type_Code"] = out.Type.map(TYPE_MAP)
    out["IsHoliday_Int"] = out.IsHoliday.astype(int)
    out["Store_Segment"] = out.Store.map(segment_map).astype(int)
    return out


def build_frame(store_dept, dates, features, stores):
    """Cross store-dept pairs with forecast dates and attach external factors and store attributes."""
    frame = (store_dept.merge(pd.DataFrame({"Date": pd.to_datetime(dates)}), how="cross")
             .merge(features.drop(columns=[c for c in ["Weekly_Sales"] if c in features]), on=["Store", "Date"], how="left")
             .merge(stores, on="Store", how="left"))
    missing = frame.Temperature.isna()
    if missing.any():
        bad = sorted(frame.loc[missing, "Date"].dt.date.unique())
        raise ValueError(f"No external-factor data in features.csv for dates: {bad[:5]}")
    return add_calendar(frame)
