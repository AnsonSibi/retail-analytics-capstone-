# Integrated Retail Analytics for Store Optimization and Demand Forecasting

This project analyses the weekly sales of a 45-store, 81-department retail chain. It combines **anomaly detection, time-series analysis, store and department segmentation, inferred market-basket analysis, demand forecasting and external-factor analysis** into inventory, marketing and store-optimisation strategies.

**Author:** Anson Sibi · **Type:** Individual capstone (AlmaBetter, Advanced ML)

[Open the notebook in Google Colab](https://colab.research.google.com/github/AnsonSibi/retail-analytics-capstone-/blob/main/notebooks/Integrated_Retail_Analytics.ipynb)

## Headline results

| Component | Method | Result |
|---|---|---|
| Anomaly detection | Robust z-score, Isolation Forest, leave-one-year-out seasonal decomposition | Isolation Forest F1 = 0.83 on injected anomalies. Found **Easter** (+10%) and the mislabelled Christmas peak, neither of which is in `IsHoliday` |
| Store segmentation | K-Means (k = 3) vs Ward and GMM | Growing Flagships / Seasonal Promo-Driven / Compact Steady. Bootstrap ARI 0.82, silhouette 0.22 vs ≤ 0.02 for random partitions |
| Department segmentation | K-Means (k = 4) | Core Everyday / Holiday Specialty / Niche / Return-Heavy. Silhouette 0.57 |
| Market basket | Apriori on store-week "surge" baskets | Gift cluster (Depts 7, 14, 33, 5, 24, 18; lift ≤ 11.8); year-round D24 ↔ D33 (lift 14.3) |
| Demand forecasting | Ridge, Random Forest, **HistGradientBoosting**, Holt-Winters, SARIMAX | 27-week hold-out WMAE **$1,465** (R² 0.98), **15.9% better than seasonal naive**; 1-week-ahead WMAE $1,311 |
| External factors | Ablation, fixed-effects panel regression, partial dependence | All external factors together: −6.1% WMAE. Unemployment −1.8% sales per 1-SD rise; extreme cold up to −8% |
| Inventory | Forecast-error safety stock by ABC class | **10.5% less safety-stock capital** than seasonal-naive at the same service levels |

## Repository structure

```
retail-analytics-capstone/
├── notebooks/
│   └── Integrated_Retail_Analytics.ipynb   # main deliverable (AlmaBetter template, fully executed)
├── data/                                    # raw data: sales.csv, features.csv, stores.csv
├── src/
│   ├── features.py                          # feature engineering used by the saved model
│   └── predict.py                           # CLI: forecast future weeks with the saved model
├── models/
│   ├── demand_forecast_hgb.joblib           # production model (trained on all history)
│   └── demand_forecast_hgb_holdout.joblib   # model trained before the hold-out (for validation)
├── outputs/                                 # analysis outputs (CSV)
│   ├── anomalies_store_dept.csv / anomalies_store_week.csv
│   ├── store_segments.csv / dept_segments.csv
│   ├── association_rules_all_weeks.csv / association_rules_everyday.csv
│   ├── future_forecast_store_dept.csv       # Nov 2012 - Jul 2013, every store-dept
│   └── inventory_plan_store_dept.csv        # safety stock and reorder points
├── reports/figures/                         # all charts (PNG), numbered in notebook order
├── docs/                                    # project documentation and video presentation script
└── requirements.txt
```

## Notebook outline

1. Know your data → 2. Variables → 3. Data wrangling → 4. 15 EDA charts → 5. Hypothesis tests
6. **Anomaly detection** (point, store-dept, store-week) → 7. **Time-based anomalies and detector evaluation**
8. Feature engineering and preprocessing → 9. **Store and department segmentation and quality evaluation**
10. **Market basket analysis** → 11. **Demand forecasting** (3 ML models + time-series models, short vs long term)
12. **Impact of external factors** → 13. **Personalisation and inventory strategies** → 14. Strategy and real-world challenges
15. Model persistence and sanity check → Conclusion

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the full analysis (about 10-15 minutes on a laptop)
jupyter nbconvert --to notebook --execute --inplace notebooks/Integrated_Retail_Analytics.ipynb

# Forecast with the saved model (default: all future weeks in features.csv)
python src/predict.py --weeks 8 --stores 1 2 3 --out outputs/forecast.csv
```

**Google Colab:** open the notebook in Colab and run all cells. If the `data/` folder is not present, the data is read from this repository's raw GitHub URLs.

## Data

Weekly sales for 45 stores (Feb 2010 – Oct 2012) with store type and size, plus regional temperature, fuel price, CPI, unemployment and five anonymised markdown (promotion) amounts. `features.csv` extends to Jul 2013, which allows a genuine forward forecast.

| File | Rows | Key |
|---|---|---|
| `sales.csv` | 421,570 | Store, Dept, Date |
| `features.csv` | 8,190 | Store, Date |
| `stores.csv` | 45 | Store |
