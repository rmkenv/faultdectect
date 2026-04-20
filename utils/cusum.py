import numpy as np
import pandas as pd
from typing import TypedDict


class WeatherNormResult(TypedDict):
    norm_residuals: np.ndarray
    predicted:      np.ndarray
    residuals:      np.ndarray
    slope:          float
    intercept:      float
    r_squared:      float


def weather_normalize(df: pd.DataFrame) -> WeatherNormResult:
    """
    Fit OLS regression of daily energy on degree days (HDD+CDD),
    return standardized residuals and regression parameters.

    Parameters
    ----------
    df : DataFrame with columns 'energy' and 'dd'

    Returns
    -------
    WeatherNormResult dict with residuals, predictions, and fit stats
    """
    x = df["dd"].values
    y = df["energy"].values
    n = len(x)

    x_mean, y_mean = x.mean(), y.mean()
    slope     = np.dot(x - x_mean, y - y_mean) / np.dot(x - x_mean, x - x_mean)
    intercept = y_mean - slope * x_mean

    predicted = intercept + slope * x
    residuals = y - predicted

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    res_mean = residuals.mean()
    res_std  = residuals.std()
    norm_residuals = (residuals - res_mean) / res_std if res_std > 0 else residuals

    return WeatherNormResult(
        norm_residuals=norm_residuals,
        predicted=predicted,
        residuals=residuals,
        slope=round(slope, 4),
        intercept=round(intercept, 4),
        r_squared=round(r_squared, 4),
    )


def compute_cusum(
    norm_residuals: np.ndarray,
    slack: float = 0.5,
) -> np.ndarray:
    """
    One-sided upper CUSUM (detects persistent positive shifts).

    S(t) = max(0, S(t-1) + r(t) - slack)

    Parameters
    ----------
    norm_residuals : standardized residual series
    slack          : reference value (allowance), typically 0.5 * shift_to_detect

    Returns
    -------
    np.ndarray of CUSUM scores
    """
    cusum = np.zeros(len(norm_residuals))
    s = 0.0
    for i, r in enumerate(norm_residuals):
        s = max(0.0, s + r - slack)
        cusum[i] = s
    return cusum


def detect_faults(
    cusum: np.ndarray,
    k: float,
    reset_fraction: float = 0.4,
) -> list[dict]:
    """
    Scan CUSUM array for exceedances above control limit k.

    A fault starts when cusum > k and ends when it drops below k * reset_fraction.

    Parameters
    ----------
    cusum          : CUSUM score array
    k              : control limit (alarm threshold)
    reset_fraction : fraction of k at which fault is considered resolved

    Returns
    -------
    List of dicts with keys: start, end, peak, duration
    """
    faults = []
    in_fault = False
    start = 0

    for i, v in enumerate(cusum):
        if not in_fault and v > k:
            in_fault = True
            start = i
        elif in_fault and v <= k * reset_fraction:
            peak = float(np.max(cusum[start:i]))
            faults.append(dict(start=start, end=i - 1, peak=peak, duration=i - start))
            in_fault = False

    if in_fault:
        peak = float(np.max(cusum[start:]))
        faults.append(dict(start=start, end=len(cusum) - 1, peak=peak, duration=len(cusum) - start))

    return faults
