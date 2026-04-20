"""
Module 1: Next 30/60/90-day energy forecast.

Uses Prophet with heating/cooling degree days as external regressors.
Trained only on non-fault baseline periods for a clean signal.
"""

import numpy as np
import pandas as pd
from prophet import Prophet
import logging

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def build_forecast(
    df: pd.DataFrame,
    fault_days: set,
    horizon_days: int = 90,
    sqf: int = 50_000,
) -> dict:
    """
    Fit Prophet on clean baseline periods and forecast forward.

    Parameters
    ----------
    df          : cleaned DataFrame with date, energy, hdd, cdd, dd columns
    fault_days  : set of row indices flagged as faults (excluded from training)
    horizon_days: how many days to forecast beyond the last observation
    sqf         : square footage for EUI calculation

    Returns
    -------
    dict with keys:
        forecast_df  : full Prophet forecast DataFrame
        train_df     : training data used
        horizon_days : as passed
        last_date    : last observed date
        model        : fitted Prophet model
    """
    train = df[~df.index.isin(fault_days)].copy()
    train = train.dropna(subset=["energy", "dd"])

    prophet_df = pd.DataFrame({
        "ds": train["date"],
        "y":  train["energy"],
        "hdd": train["hdd"],
        "cdd": train["cdd"],
    })

    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        interval_width=0.90,
        changepoint_prior_scale=0.05,
    )
    m.add_regressor("hdd", standardize=True)
    m.add_regressor("cdd", standardize=True)
    m.fit(prophet_df)

    last_date = df["date"].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )
    doy = future_dates.dayofyear / 365
    future_temp = 55 + 25 * np.sin((doy - 0.25) * 2 * np.pi)
    future_hdd = np.maximum(0, 65 - future_temp)
    future_cdd = np.maximum(0, future_temp - 65)

    future = pd.DataFrame({
        "ds":  pd.concat([pd.Series(df["date"].values), pd.Series(future_dates)]),
        "hdd": np.concatenate([df["hdd"].values, future_hdd]),
        "cdd": np.concatenate([df["cdd"].values, future_cdd]),
    })

    forecast = m.predict(future)

    return {
        "forecast_df":  forecast,
        "train_df":     prophet_df,
        "horizon_days": horizon_days,
        "last_date":    last_date,
        "model":        m,
    }
