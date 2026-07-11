# Boutique Hotel Intelligence System
### Cancellation Prediction · Demand Forecasting · Guest Segmentation

A three-layer machine learning system built to solve real operational problems at a boutique hotel outside Amsterdam.

---

## The Problem

Three connected challenges with no data-driven solution:

1. **High cancellations** — 1 in 3 bookings is lost at the last minute, with no system to predict or prevent it
2. **Seasonal demand imbalance** — EUR 7.5M revenue gap between summer and winter; winter is chronically underbooked
3. **Zero predictive tooling** — every decision is made on gut feeling with no data trail

---

## Research Questions

| Layer | Question | Method |
|---|---|---|
| 1 | Can we predict whether a booking will cancel before it happens? | Classification (XGBoost) |
| 2 | Can we forecast monthly demand 30–60 days ahead? | Regression (LightGBM) |
| 3 | Which guest segments cancel the most — and which are loyal in winter? | Clustering (KMeans + PCA) |

---

## Dataset

**Hotel Booking Demand** — [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

~86,000 booking records · 32 original features · 3 years of data (2015–2017), covering lead time, deposit type, market segment, arrival date, average daily rate, and cancellation outcome.

**Cleaning steps applied:**
- Filled missing `children`, `agent`, `company` with justified defaults
- Removed zero-guest rows and negative ADR entries
- Capped ADR outliers at the 99th percentile
- Dropped exact duplicates
- Engineered features: `season`, `total_nights`, `total_guests`, `revenue_proxy`, cyclical month encoding

---

## Project Structure

```
├── 01_setup_to_eda.ipynb                    # Data loading, cleaning, EDA + statistical tests
├── 02_modeling.ipynb                        # Feature engineering + all 3 ML layers
├── 03_business_conclusions.ipynb            # Business impact, limitations, recommendations
├── config.py                               # Central config — all constants and hyperparameters
├── utils.py                                # Reusable helper functions with full docstrings
├── hotel_bookings.csv                       # Source data
├── Boutique_Hotel_Intelligence_Presentation.pptx  # 10-slide presentation
├── tableau_exports/                         # Clean CSVs for Tableau dashboard
│   ├── bookings_clean.csv
│   ├── cluster_profile.csv
│   ├── cluster_profile_summary.csv
│   ├── high_risk_bookings.csv
│   └── monthly_forecast.csv
└── Tableau Dashboard.twb                    # Interactive 4-panel Tableau workbook
```

**Read linearly.** Each notebook ends with findings that feed into the next. Jumping straight to models makes the feature choices seem arbitrary.

---

## Results

**Layer 1 — Cancellation Prediction (XGBoost)**

| Model | ROC-AUC |
|---|---|
| Logistic Regression (baseline) | 0.726 |
| Random Forest | 0.784 |
| **XGBoost (GridSearchCV tuned)** | **0.800** |

- Top SHAP drivers: `deposit_type`, `lead_time`, `previous_cancellations`, `market_segment`
- At 0.75 decision threshold: 487 bookings flagged with **95.9% precision**
- Revenue recovery at 10% retention: **EUR 16,633** per period (conservative)
- Revenue recovery at 20% retention: **EUR 33,265** per period (moderate)

**Layer 2 — Demand Forecasting (LightGBM)**
- Seasonal pattern confirmed as structural and consistent across 2015–2017
- Time-aware features: lag-1, lag-12, 3-month rolling average, sin/cos month encoding
- Key rule: time series data must never be randomly shuffled — trained on first 80% of months, tested on last 20%

**Layer 3 — Guest Segmentation (KMeans, K=4)**
- K chosen by elbow method + silhouette score
- 4 actionable segments discovered:
  - **Last-Minute Weekender** — short lead, low cancel, spontaneous committers
  - **Advance Planner** — long lead, low cancel, ideal Winter campaign target
  - **High-Risk Early Booker** — long lead, high cancel history, needs proactive retention
  - **Premium Extended Stay** — highest ADR, 5+ nights, most valuable segment

---

## Key Findings

- **37% overall cancellation rate** — a naive "always predict stayed" model would be 63% accurate but completely useless for operations
- **Lead time is a statistically significant cancellation predictor** (Mann-Whitney U, p < 0.001); skewness of 1.43 ruled out a t-test
- **"Non Refund" deposit type shows ~100% cancellation** — OTA data artefact; platforms auto-cancel unpaid provisional reservations, not real hotel behaviour
- **Seasonality is structural and learnable** — same dip/peak pattern across all three years
- **OTA bookings cancel at 55% vs. 18% for direct** — a small direct-booking discount could meaningfully shift the channel mix
- **ADR has almost no SHAP importance** — price discounting is not the right retention lever

---

## Recommended Actions

| Priority | Action |
|---|---|
| Immediate | Deploy XGBoost output as a daily flag report; personal outreach for bookings > 75% cancel probability |
| Short-term | Winter Experience package targeted at Advance Planner segment — lowest cancel, early-commit guests |
| Medium-term | Retrain demand model on a rolling 24-month window; use forecasts for staffing and purchasing |
| Long-term | Real-time API integration — score each booking at point of reservation |

---

## Libraries

| Library | Purpose |
|---|---|
| `pandas`, `numpy` | Data loading and manipulation |
| `matplotlib`, `seaborn`, `plotly` | Visualisation |
| `scikit-learn` | Preprocessing, Logistic Regression, Random Forest, KMeans, PCA, VIF |
| `statsmodels` | VIF multicollinearity checks |
| `scipy` | D'Agostino-Pearson and Shapiro-Wilk normality tests, Mann-Whitney U |
| `xgboost` | Cancellation classifier (GridSearchCV tuned) |
| `lightgbm` | Demand forecasting regressor |
| `shap` | Model explainability (SHAP feature importance) |

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn statsmodels scipy xgboost lightgbm shap
```

---

## How to Run

1. Clone the repo and place `hotel_bookings.csv` in the root directory
2. Run notebooks **in order**: `01` → `02` → `03`
3. Open `Tableau Dashboard.twb` to explore the interactive 4-panel dashboard (requires Tableau Desktop)
4. Open `Boutique_Hotel_Intelligence_Presentation.pptx` for the 15-minute stakeholder presentation with speaker notes, or view it online: [Google Slides](https://docs.google.com/presentation/d/1svHj45kOCNve3ob1oXhgmO5WKGOHY-At/edit?slide=id.p10#slide=id.p10)

---

## Links

- **Presentation**: [Google Slides](https://docs.google.com/presentation/d/1svHj45kOCNve3ob1oXhgmO5WKGOHY-At/edit?slide=id.p10#slide=id.p10)
- **Dataset**: [Hotel Booking Demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

---

## Author

Alessia Mattera — Ironhack Data Analytics Bootcamp, Final Project
