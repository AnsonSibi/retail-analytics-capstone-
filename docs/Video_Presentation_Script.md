# Video Presentation Script

**Integrated Retail Analytics for Store Optimization and Demand Forecasting**

The talking points follow the eight sections of the presentation guidelines. The timings add up to about 15 minutes. To reach a longer recording, use the **[Extend]** notes in each section to walk through the notebook live: scroll the cells, run them and point at the charts. "Show" tells you what to have on screen.

---

## 1. Introduction (1.5 min)

**Show:** notebook title cell, then the README results table.

- "This is an integrated retail analytics project for a chain of 45 stores and 81 departments, using almost three years of weekly sales."
- "It has two business objectives: **store optimisation**, meaning which stores and departments to manage differently and where to spend promotion money, and **demand forecasting**, meaning how much each store-department will sell, so we stock the right amount."
- "It combines four ML techniques that feed each other: **anomaly detection** to clean and understand the data, **segmentation** to group stores and departments, **association analysis** to find departments that sell together, and **forecasting** to predict weekly demand. External factors such as CPI, unemployment, fuel price and temperature are analysed throughout."
- "The output is not only models. It is a strategy: a segment playbook, an inventory plan that needs about 10% less safety stock, and a 39-week forward forecast."

**[Extend]** Show the repository structure and explain what each folder contains.

## 2. Problem understanding (2 min)

**Show:** Chart 1 (weekly sales trend).

- "Retail margins are thin. Overstock ties up cash and ends in clearance markdowns; understock at the holiday peak means lost sales and unhappy customers. This chart shows the problem: a normal week is about $46M, but the week before Christmas is $81M. Getting that one week wrong is expensive."
- "Planning is hard because demand differs by store, department and week, there are 3,331 store-department series, and promotions and holidays interact."
- "External factors matter because a store does not operate in a vacuum. Local unemployment changes spending power, and cold weather keeps people at home. Ignoring them leaves predictable variance unexplained."
- "ML helps by turning history into forward-looking decisions: forecasts drive orders, segments drive marketing, and anomaly detection protects data quality."

## 3. Data understanding & feature engineering (2 min)

**Show:** missing-value heat-map, Chart 6 (holiday lift), the feature list cell.

- Variables: **sales** (weekly, store × department), **markdowns** (five anonymised promotion amounts), **store features** (type A/B/C, size), **economic indicators** (CPI, unemployment, fuel price) and temperature.
- Missing values: "Markdowns were only recorded from November 2011, so the missingness is structural. I filled it with zero plus an indicator flag, not the mean, which would invent promotions that never happened. CPI and unemployment are only missing for future weeks, so I forward-filled them, which is what a planner would actually know."
- Key engineered features: **Lag-52** (same week last year), store-department level and volatility, **Days_To_Christmas**, named holiday flags, and two I discovered myself: **Pre_Christmas** and **Easter**.
- "This chart is the most important data finding. The provided Christmas flag sits on the week *after* Christmas, which is 6.5% *below* normal. The real peak, +71%, is the week before. Easter, +10%, is not flagged at all. Preprocessing matters because a model trained on the raw flag would learn the wrong week."

## 4. Anomaly detection & time-based analysis (2.5 min)

**Show:** anomaly cause table, Isolation Forest chart, seasonal decomposition, detector evaluation chart.

- "I detected anomalies at three levels: each store-department week with a robust z-score against a rolling median, each store-week with Isolation Forest, and over time with a seasonal decomposition."
- "The key is interpretation. The anomaly rate is 44% in the pre-Christmas week and 19% at Thanksgiving, against 2% in normal weeks. Most anomalies are **real demand**, not errors, so I did not delete them."
- Time-based: "STL decomposition failed here. With under three years of data it absorbed every spike, so I built a leave-one-year-out seasonal index. That detector **discovered Easter** as the largest unexplained spike in 2010 and 2012, and it showed that Christmas 2011, which fell on a Sunday, shifted demand into the following week."
- Evaluation: "There are no labels, so I injected 180 synthetic anomalies and measured precision and recall. Isolation Forest was best with F1 0.83. The naive global z-score missed half of them, because seasonal peaks inflate its standard deviation."
- Handling: "Explained anomalies were kept; 6,836 unexplained ones were capped, and returns were clipped to zero. Total sales changed by only half a percent, and models are always evaluated on the original data."

## 5. Forecasting, segmentation & pattern discovery (2 min)

**Show:** model comparison chart, segment PCA plot, association-rule chart.

- Forecasting: "Time-based split: train until April 2012, test on the last 27 weeks. Weighted MAE with holiday weeks counted 5×. Ridge could not capture the non-linear seasonality, Random Forest was good, and **HistGradientBoosting was best: WMAE $1,465, 16% better than last year's sales as a forecast**. A short-term version using last week's sales reaches $1,311. At chain level it also beats Holt-Winters and SARIMAX."
- Segmentation: "K-Means on 13 store features gives three segments: **Growing Flagships** (half the sales, growing 3%), **Seasonal Promo-Driven Stores** (big but declining 4%, the heaviest holiday and markdown dependence) and **Compact Steady Stores** (small, the highest sales per square foot). They cut across the A/B/C labels. I also segmented departments into Core, Holiday Specialty, Niche and Return-Heavy."
- Association analysis: "With no basket data, I treated each store-week as a basket of departments that sold unusually well, and ran Apriori. There is a holiday gift cluster (Depts 7, 14, 33, 5, 24, 18; lift 12) and a year-round pair, D24 and D33, with lift 14, even after removing the holidays. That supports cross-merchandising."
- "These connect: segments are a feature in the forecast, and forecast errors set the inventory buffers per segment."

## 6. External factors & strategy formulation (2 min)

**Show:** ablation chart, panel regression table, markdown elasticity heat-map, playbook table.

- "I used four methods: ablation, a fixed-effects regression, partial dependence and climate zones. Removing all external factors makes the forecast 6% worse. Individually each group adds little, because they overlap."
- "Unemployment is the most reliable driver: a one-standard-deviation rise cuts a store's sales by about 1.8%. Very cold weeks cost about 8%. CPI and fuel price have no significant effect once time is controlled."
- Strategy: "Markdowns have no significant overall effect, so blanket discounts give away margin. The effect is segment-specific: MarkDown3 works in Compact and Seasonal stores, and MarkDown4 actually hurts in Seasonal stores. Recommendation: cut broad markdowns in Flagships and re-mix the budget elsewhere."
- Inventory: "Pre-build +34% for Thanksgiving and +54–59% for the pre-Christmas week in the large segments; keep Compact stores lean. Forecast-error-based safety stock needs $13.0M against $14.5M with naive forecasts, 10.5% less capital at the same service level."

## 7. Evaluation, challenges & optimisation (1.5 min)

- Forecast evaluation: WMAE, MAE, RMSE and R² on a time-based hold-out, time-series cross-validation for tuning, and comparison against two baselines.
- Segmentation evaluation: silhouette, Davies-Bouldin, Calinski-Harabasz, comparison with random partitions, three algorithms, bootstrap stability (ARI 0.82).
- Challenges:
  - **Noisy sales:** holiday spikes and returns. Solved with business-aware anomaly handling.
  - **Mixed objectives:** forecasting, segmentation and strategy. Solved by connecting them (segment as a feature, errors drive safety stock).
  - **Feature complexity:** heavy correlation among markdown and calendar features. Solved with a correlation filter and leakage control.
- Optimisations: the absolute-error loss matched the business metric; the engineered Easter and pre-Christmas features; replacing STL with a decomposition that works on short histories. Be honest that tuning the Random Forest on a sample made it worse, and explain why.

## 8. Learnings & improvements (1.5 min)

- "A multi-objective project works best when each component feeds the next. Anomaly detection found features, segmentation became a model input, and forecast errors became the inventory policy."
- "The most valuable insight: sales are driven by *when* and *where*, not by discounts or the economy. The big wins are precise holiday planning and right-sized buffers."
- Future improvements: transaction data for real basket analysis, labelled promotions and A/B tests for markdown ROI, quantile forecasts for safety stock, hierarchical forecast reconciliation, and drift monitoring with scheduled retraining.

---

## Prepared answers to follow-up questions

**How would you improve demand forecasting accuracy?**
Add the missing calendar effects (Easter, school holidays, local events); use quantile loss to forecast ranges rather than single points; reconcile store-dept and chain forecasts hierarchically; add promotion metadata (type, depth, placement); add weather forecasts; and retrain weekly with the short-term model for replenishment. An ensemble of HGB and Holt-Winters at the aggregate level could also help.

**Why is anomaly detection important before forecasting?**
A model learns whatever it sees. Unexplained spikes and returns bias the training target and inflate error estimates. Just as important, anomaly detection tells you *which* spikes are real demand. In this project it found Easter and the Christmas timing shift, which became features. Deleting all anomalies would have removed exactly the holiday weeks that matter most.

**How do external factors affect retail performance?**
They are second-order modifiers on top of store, department and season. Unemployment reduces discretionary spending (−1.8% per 1-SD rise), extreme cold reduces traffic (up to −8%), and CPI and fuel effects were not significant once time was controlled. Together they improved forecast accuracy by 6%. Their value is in planning ahead: these indicators are known or forecastable before the sales happen.

**How would you validate your segmentation quality?**
Internal metrics (silhouette, Davies-Bouldin, Calinski-Harabasz); comparison with random partitions of the same sizes; agreement across algorithms; bootstrap stability (ARI); and, most importantly, external validity. Do the segments behave differently on things that were *not* used to build them? Here they do: markdown elasticity and forecast holiday uplift differ by segment. In production, run segment-specific campaigns as A/B tests.

**How would this system help a retailer make better decisions?**
Buyers get a 52-week demand forecast per store-department for seasonal orders. Replenishment gets a weekly forecast and safety-stock levels (about 10% less capital). Marketing gets a per-segment promotion mix and cross-sell pairs. Operations gets a list of under-performing stores and an anomaly gate that flags data problems before they reach the models.
