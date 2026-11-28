from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def calculate_psi(
    expected: pd.Series,
    actual: pd.Series,
    num_bins: int = 10
) -> float:
    """
    Calculate Population Stability Index (PSI) between expected (train)
    and actual (later) distributions.
    """
    expected_clean = expected.dropna()
    actual_clean = actual.dropna()

    if len(expected_clean) == 0 or len(actual_clean) == 0:
        return 0.0

    # 1. 10 quantile bins on train data
    quantiles = np.linspace(0, 1, num_bins + 1)
    bins = np.percentile(expected_clean, quantiles * 100)
    bins = np.unique(bins)

    if len(bins) < 2:
        return 0.0

    # 2. Open outer bounds to include all out-of-range values
    bins[0] = -np.inf
    bins[-1] = np.inf

    # 3. Bin frequencies
    expected_counts, _ = np.histogram(expected_clean, bins=bins)
    actual_counts, _ = np.histogram(actual_clean, bins=bins)

    # 4. Proportions with epsilon safeguard against log(0)
    expected_pct = expected_counts / max(sum(expected_counts), 1)
    actual_pct = actual_counts / max(sum(actual_counts), 1)

    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)

    # 5. PSI formula: sum((actual - expected) * ln(actual / expected))
    psi_val = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_val)


def run_monitoring_audit(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    v1_model,
    numeric_cols: List[str],
    features: List[str]
) -> Tuple[Dict[str, float], str, Dict[str, float], str]:
    """Runs full drift analysis and subgroup MAE evaluation."""
    # Compute PSI for all numeric features
    psi_scores = {}
    for col in numeric_cols:
        psi_scores[col] = round(calculate_psi(train_df[col], later_df[col]), 5)

    most_drifted_feature = max(psi_scores, key=psi_scores.get)

    # Predict on later.csv with v1
    preds_later = v1_model.predict(later_df[features])
    eval_df = later_df.copy()
    eval_df["pred_v1"] = preds_later

    # MAE per harbour
    mae_by_group = {}
    for harbour in ["North Jetty", "South Jetty", "Lagoon"]:
        subset = eval_df[eval_df["harbour"] == harbour]
        if len(subset) > 0:
            mae = mean_absolute_error(subset["catch_kg"], subset["pred_v1"])
            mae_by_group[harbour] = round(float(mae), 4)

    worst_served_group = max(mae_by_group, key=mae_by_group.get)
    return psi_scores, most_drifted_feature, mae_by_group, worst_served_group