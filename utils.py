"""
utils.py
========
Reusable helper functions for the Boutique Hotel Intelligence System.

Each function is:
  - Documented with a full docstring (purpose, parameters, returns, example)
  - Importable from any of the three notebooks
  - Free of notebook-specific side effects (no plt.show(), no fig.show())

Usage:
    from utils import load_and_clean, get_season, evaluate_classifier, plot_roc_comparison
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    f1_score, precision_score, recall_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from scipy import stats
from config import RANDOM_STATE, ADR_QUANTILE_CAP, SEASON_COLORS


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load the hotel bookings CSV and apply all cleaning steps in one call.

    Steps performed (in order):
      1. Load CSV
      2. Fill missing values with justified defaults
      3. Remove invalid rows (zero-guest bookings, negative ADR)
      4. Cap ADR outliers at the 99th percentile
      5. Drop duplicate rows
      6. Engineer date and derived features

    Parameters
    ----------
    path : str
        File path to hotel_bookings.csv (relative or absolute).

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with all engineered features added.

    Example
    -------
    >>> from utils import load_and_clean
    >>> df = load_and_clean('hotel_bookings.csv')
    >>> print(df.shape)
    (85794, 36)
    """
    df = pd.read_csv(path)

    # ── Missing values ────────────────────────────────────────────────────────
    df["children"] = df["children"].fillna(0)        # blank = no children
    df["country"]  = df["country"].fillna("Unknown") # can't impute nationality
    df["agent"]    = df["agent"].fillna(0)            # 0 = direct (no agent)
    df["company"]  = df["company"].fillna(0)          # 0 = individual booking

    # ── Invalid rows ──────────────────────────────────────────────────────────
    zero_guests = (df["adults"] == 0) & (df["children"] == 0) & (df["babies"] == 0)
    df = df[~zero_guests]
    df = df[df["adr"] >= 0]

    # ── Outliers ──────────────────────────────────────────────────────────────
    adr_cap = df["adr"].quantile(ADR_QUANTILE_CAP)
    df = df[df["adr"] <= adr_cap]

    # ── Duplicates ────────────────────────────────────────────────────────────
    df.drop_duplicates(inplace=True)

    # ── Feature engineering ───────────────────────────────────────────────────
    df = _engineer_features(df)

    return df.reset_index(drop=True)


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived columns to a cleaned hotel bookings dataframe.

    Adds: arrival_month_num, arrival_date, arrival_dayofweek, is_weekend,
    season, total_nights, total_guests, revenue_proxy.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned hotel bookings dataframe (output of load_and_clean before
        feature engineering step).

    Returns
    -------
    pd.DataFrame
        Input dataframe with new columns appended in-place (also returned
        for chaining).
    """
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    df["arrival_month_num"] = df["arrival_date_month"].map(month_map)
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-"
        + df["arrival_month_num"].astype(str) + "-"
        + df["arrival_date_day_of_month"].astype(str)
    )
    df["arrival_dayofweek"] = df["arrival_date"].dt.dayofweek
    df["is_weekend"] = df["arrival_dayofweek"].isin([4, 5, 6]).astype(int)
    df["season"] = df["arrival_month_num"].apply(get_season)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["revenue_proxy"] = df["adr"] * df["total_nights"]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_season(month: int) -> str:
    """
    Map a month number (1–12) to the meteorological season name.

    Parameters
    ----------
    month : int
        Month number between 1 and 12.

    Returns
    -------
    str
        One of 'Winter', 'Spring', 'Summer', 'Autumn'.

    Example
    -------
    >>> get_season(1)
    'Winter'
    >>> get_season(7)
    'Summer'
    """
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def normality_report(series: pd.Series, name: str = "variable", sample_n: int = 2000) -> dict:
    """
    Run normality tests on a numeric series and print a formatted report.

    Uses D'Agostino-Pearson K² test (works for large n) and, if n ≤ 5000,
    also the Shapiro-Wilk test.  Always prints skewness and kurtosis.

    Parameters
    ----------
    series : pd.Series
        Numeric data to test.
    name : str, optional
        Human-readable label used in printed output. Default 'variable'.
    sample_n : int, optional
        If len(series) > sample_n, a random sample is drawn for Shapiro-Wilk
        (which requires n ≤ 5000). Default 2000.

    Returns
    -------
    dict
        Keys: 'skewness', 'kurtosis', 'dagostino_p', 'is_normal'.

    Example
    -------
    >>> result = normality_report(df['lead_time'], name='lead_time')
    """
    clean = series.dropna()

    skewness = clean.skew()
    kurtosis = clean.kurtosis()

    # D'Agostino-Pearson — valid for large n
    _, dp_p = stats.normaltest(clean)

    # Shapiro-Wilk — limited to n ≤ 5000
    sample = clean.sample(min(sample_n, len(clean)), random_state=RANDOM_STATE)
    _, sw_p = stats.shapiro(sample)

    is_normal = dp_p >= 0.05

    print(f"\n{'='*55}")
    print(f"  Normality Report: {name}")
    print(f"{'='*55}")
    print(f"  n               : {len(clean):,}")
    print(f"  Skewness        : {skewness:.3f}  {'(approx. symmetric)' if abs(skewness) < 0.5 else '(skewed — non-normal)'}")
    print(f"  Excess Kurtosis : {kurtosis:.3f}  {'(approx. normal tails)' if abs(kurtosis) < 1 else '(heavy tails)'}")
    print(f"  D'Agostino p    : {dp_p:.4e}  {'✅ Normal' if dp_p >= 0.05 else '❌ NOT Normal'}")
    print(f"  Shapiro-Wilk p  : {sw_p:.4e}  (on {len(sample):,} sample)  {'✅ Normal' if sw_p >= 0.05 else '❌ NOT Normal'}")
    print(f"  Conclusion      : {'NORMAL — parametric tests are valid' if is_normal else 'NOT NORMAL — use non-parametric tests (e.g. Mann-Whitney U)'}")
    print(f"{'='*55}\n")

    return {
        "skewness": round(skewness, 4),
        "kurtosis": round(kurtosis, 4),
        "dagostino_p": round(dp_p, 6),
        "is_normal": is_normal,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_classifier(name: str, y_true, y_pred, y_proba) -> dict:
    """
    Print a full classification report and return key metrics as a dict.

    Parameters
    ----------
    name : str
        Model name (used in printed header).
    y_true : array-like
        True binary labels.
    y_pred : array-like
        Predicted binary labels.
    y_proba : array-like
        Predicted positive-class probabilities.

    Returns
    -------
    dict
        Keys: 'model', 'roc_auc', 'f1', 'precision', 'recall'.

    Example
    -------
    >>> metrics = evaluate_classifier('XGBoost', y_test, xgb_pred, xgb_proba)
    """
    auc = roc_auc_score(y_true, y_proba)
    f1  = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)

    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred))
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"{'='*55}\n")

    return {"model": name, "roc_auc": auc, "f1": f1, "precision": prec, "recall": rec}


def evaluate_regressor(name: str, y_true, y_pred) -> dict:
    """
    Print regression metrics and return them as a dict.

    Parameters
    ----------
    name : str
        Model name (used in printed header).
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted values.

    Returns
    -------
    dict
        Keys: 'model', 'mae', 'rmse', 'r2'.

    Example
    -------
    >>> metrics = evaluate_regressor('LightGBM', y_d_test, y_d_pred)
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  MAE   : {mae:.1f}  (avg absolute error in bookings/month)")
    print(f"  RMSE  : {rmse:.1f}  (penalises large errors more than MAE)")
    print(f"  R²    : {r2:.3f}   (proportion of variance explained)")
    if r2 < 0:
        print("  ⚠️  Negative R² means the model performs worse than predicting")
        print("     the mean. With only ~5 test months, variance is high.")
        print("     Compare to naive baseline below to assess true usefulness.")
    print(f"{'='*55}\n")

    return {"model": name, "mae": mae, "rmse": rmse, "r2": r2}


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_comparison(models: list, y_true, ax=None) -> plt.Axes:
    """
    Plot ROC curves for multiple models on the same axes.

    Parameters
    ----------
    models : list of tuple
        Each element is (name: str, y_proba: array-like, color: str).
    y_true : array-like
        True binary labels.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure is created (10×8 inches).

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the ROC curves plotted.

    Example
    -------
    >>> fig, ax = plt.subplots(figsize=(8, 7))
    >>> plot_roc_comparison(
    ...     [('XGBoost', xgb_proba, '#E74C3C'),
    ...      ('Random Forest', rf_proba, '#2ECC71')],
    ...     y_test, ax=ax
    ... )
    >>> plt.show()
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))

    for name, proba, color in models:
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, lw=2.5, color=color, label=f"{name}  (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1.5, label="Random Baseline (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves — Cancellation Prediction", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_facecolor("#F9F9F9")
    return ax


def plot_confusion_matrix(y_true, y_pred, model_name: str = "Model", ax=None) -> plt.Axes:
    """
    Plot a styled confusion matrix as a heatmap.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred : array-like
        Predicted binary labels.
    model_name : str, optional
        Used in the plot title. Default 'Model'.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure is created.

    Returns
    -------
    matplotlib.axes.Axes

    Example
    -------
    >>> plot_confusion_matrix(y_test, xgb_pred, model_name='XGBoost')
    >>> plt.show()
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    labels = ["Not Cancelled\n(0)", "Cancelled\n(1)"]

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, linecolor="white",
        ax=ax, annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=10)
    return ax
