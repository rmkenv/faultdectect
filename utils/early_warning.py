"""
Module 2: Fault probability early warning score.

Instead of waiting for CUSUM to cross threshold k, this computes a
rolling probability that a fault is *developing* using:
  - CUSUM slope (rate of accumulation)
  - z-score of recent residuals vs baseline distribution
  - Exponentially weighted moving average of residuals

Outputs a 0–1 probability score per day. Values above ~0.6 are
early-warning territory; above 0.8 is high-confidence fault onset.
"""

import numpy as np
import pandas as pd
from scipy.special import expit  # sigmoid


def compute_fault_probability(
    norm_residuals: np.ndarray,
    cusum: np.ndarray,
    k: float,
    ewma_span: int = 7,
    slope_window: int = 14,
) -> np.ndarray:
    """
    Compute a rolling fault probability score (0–1) for each day.

    Combines three signals via logistic function:
      1. CUSUM level relative to control limit
      2. Short-term CUSUM slope (leading indicator)
      3. EWMA of standardized residuals

    Parameters
    ----------
    norm_residuals : standardized daily energy residuals
    cusum          : CUSUM score array
    k              : control limit
    ewma_span      : span for exponential moving average (days)
    slope_window   : window for CUSUM slope estimation (days)

    Returns
    -------
    np.ndarray of fault probability scores in [0, 1]
    """
    n = len(norm_residuals)

    cusum_level = np.clip(cusum / k, 0, 3)

    slope = np.zeros(n)
    for i in range(slope_window, n):
        window = cusum[i - slope_window:i]
        x = np.arange(slope_window, dtype=float)
        slope[i] = np.polyfit(x, window, 1)[0]
    slope_norm = np.clip(slope / (k / slope_window), -1, 3)

    residual_series = pd.Series(norm_residuals)
    ewma = residual_series.ewm(span=ewma_span, adjust=False).mean().values
    ewma_norm = np.clip(ewma, -1, 3)

    # Weighted logit combination
    logit = 1.8 * cusum_level + 1.2 * slope_norm + 0.8 * ewma_norm - 2.5
    prob = expit(logit)

    # Smooth with 3-day rolling average to reduce jitter
    prob_smooth = pd.Series(prob).rolling(3, min_periods=1, center=True).mean().values

    return np.clip(prob_smooth, 0, 1)


def get_early_warnings(
    df: pd.DataFrame,
    fault_prob: np.ndarray,
    fault_days: set,
    prob_threshold: float = 0.60,
) -> pd.DataFrame:
    """
    Extract days where probability crossed the warning threshold
    BEFORE a confirmed fault, giving advance notice in days.

    Returns DataFrame of early warning events.
    """
    rows = []
    in_warning = False
    warn_start = None

    for i, p in enumerate(fault_prob):
        is_confirmed = i in fault_days
        if not in_warning and p >= prob_threshold and not is_confirmed:
            in_warning = True
            warn_start = i
        elif in_warning and (p < prob_threshold * 0.7 or is_confirmed):
            if warn_start is not None:
                days_until_fault = None
                for j in range(warn_start, min(warn_start + 30, len(fault_prob))):
                    if j in fault_days:
                        days_until_fault = j - warn_start
                        break
                rows.append({
                    "Warning date": df["date"].iloc[warn_start].strftime("%b %d, %Y"),
                    "Peak prob.": round(float(np.max(fault_prob[warn_start:i])), 2),
                    "Days before fault": days_until_fault if days_until_fault is not None else "—",
                    "Confirmed fault": "Yes" if days_until_fault is not None else "No",
                })
            in_warning = False

    return pd.DataFrame(rows)
