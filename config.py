"""
config.py
=========
Central configuration for the Boutique Hotel Intelligence System.

All constants and file paths are defined here so they never appear
as magic numbers scattered through the notebooks. Import with:

    from config import RANDOM_STATE, THRESHOLD, K_CLUSTERS, DATA_PATH

"""

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_STATE: int = 42  # fixed seed for all random operations

# ── Data paths ────────────────────────────────────────────────────────────────
DATA_PATH: str = "hotel_bookings.csv"
EXPORT_DIR: str = "tableau_exports"

# ── Cleaning thresholds ───────────────────────────────────────────────────────
ADR_QUANTILE_CAP: float = 0.99   # cap ADR at this percentile to remove outliers

# ── Model selection ───────────────────────────────────────────────────────────
TEST_SIZE: float = 0.20           # 80/20 train-test split

# ── Cancellation prediction (Layer 1) ─────────────────────────────────────────
THRESHOLD: float = 0.75           # cancel probability above which a booking is flagged high-risk

# XGBoost hyperparameters (best found via GridSearchCV in notebook 02)
XGB_PARAMS: dict = {
    "n_estimators":     300,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "eval_metric":      "logloss",
}

# ── Demand forecasting (Layer 2) ──────────────────────────────────────────────
DEMAND_TEST_SPLIT: float = 0.80   # first 80% of months for training

# LightGBM hyperparameters
LGB_PARAMS: dict = {
    "n_estimators":  200,
    "learning_rate": 0.05,
    "max_depth":     4,
}

# ── Guest segmentation (Layer 3) ─────────────────────────────────────────────
K_CLUSTERS: int = 4               # number of KMeans clusters (chosen via elbow + silhouette)

# ── Visualisation ─────────────────────────────────────────────────────────────
SEASON_COLORS: dict = {
    "Winter": "#2C5F8A",
    "Spring": "#4A7C59",
    "Summer": "#D4A017",
    "Autumn": "#C0554B",
}

CLUSTER_COLORS: dict = {
    0: "#3498DB",
    1: "#2ECC71",
    2: "#E74C3C",
    3: "#F39C12",
}
