"""
Module 4: Savings potential forecast.

Projects end-of-year (or end-of-period) energy cost under two scenarios:
  A) Faults continue unresolved at current trajectory
  B) Faults are fixed today — return to baseline

Also computes:
  - Daily run rate of waste
  - Cumulative waste-to-date
  - Break-even on common remediation actions (controls audit, sensor replacement, etc.)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class SavingsForecast:
    # Waste to date
    waste_kwh_to_date: float
    waste_cost_to_date: float

    # If faults continue
    projected_annual_waste_kwh: float
    projected_annual_waste_cost: float

    # If fixed today
    savings_if_fixed_kwh: float
    savings_if_fixed_cost: float

    # Daily run rate (from active faults)
    daily_waste_kwh: float
    daily_waste_cost: float

    # Payback table rows
    payback_scenarios: list[dict]

    # Time-series for chart
    cumulative_ts: pd.DataFrame  # date, actual_cost, baseline_cost, projected_cost


REMEDIATION_COSTS = {
    "BAS controls audit":        1_200,
    "Sensor replacement (1 unit)": 450,
    "Recommissioning (full)":    8_500,
    "HVAC tune-up":              2_200,
    "Scheduling review (BAS)":     600,
}


def build_savings_forecast(
    df: pd.DataFrame,
    fault_days: set,
    faults: list[dict],
    rate: float = 0.12,
    sqf: int = 50_000,
) -> SavingsForecast:
    """
    Compute savings forecast under fix-now vs continue scenarios.

    Parameters
    ----------
    df         : full DataFrame with energy, predicted columns
    fault_days : set of fault row indices
    faults     : list of fault dicts from detect_faults
    rate       : electricity rate $/kWh
    sqf        : building sq ft (for EUI reference)
    """
    n = len(df)

    # ── Waste to date ──────────────────────────────────────────────────────────
    daily_waste = np.array([
        max(0, min((df.iloc[i].energy - df.iloc[i].predicted) / max(df.iloc[i].predicted, 1), 0.6))
        * df.iloc[i].energy if i in fault_days else 0.0
        for i in range(n)
    ])

    waste_kwh_to_date  = float(daily_waste.sum())
    waste_cost_to_date = waste_kwh_to_date * rate

    # ── Daily run rate from most recent active fault ───────────────────────────
    active_faults = [f for f in faults if f["end"] >= n - 7]
    if active_faults:
        recent = active_faults[-1]
        recent_waste = daily_waste[recent["start"]:recent["end"] + 1]
        daily_waste_kwh = float(recent_waste.mean()) if len(recent_waste) > 0 else 0.0
    else:
        # Use average daily waste across all fault days if no active fault
        fault_waste = daily_waste[daily_waste > 0]
        daily_waste_kwh = float(fault_waste.mean()) if len(fault_waste) > 0 else 0.0

    daily_waste_cost = daily_waste_kwh * rate

    # ── Annualize ──────────────────────────────────────────────────────────────
    # Fault frequency: fraction of days in faults
    fault_fraction = len(fault_days) / max(n, 1)
    projected_annual_waste_kwh  = daily_waste_kwh * 365 * fault_fraction * 1.0 + waste_kwh_to_date * (365 / n)
    projected_annual_waste_cost = projected_annual_waste_kwh * rate

    days_remaining = max(365 - n, 0)
    savings_if_fixed_kwh  = daily_waste_kwh * days_remaining * fault_fraction
    savings_if_fixed_cost = savings_if_fixed_kwh * rate

    # ── Payback scenarios ──────────────────────────────────────────────────────
    annual_savings_cost = projected_annual_waste_cost
    payback_scenarios = []
    for action, cost in REMEDIATION_COSTS.items():
        if annual_savings_cost > 0:
            payback_months = (cost / annual_savings_cost) * 12
            roi_1yr = ((annual_savings_cost - cost) / max(cost, 1)) * 100
        else:
            payback_months = float("inf")
            roi_1yr = -100.0
        payback_scenarios.append({
            "Action":             action,
            "Remediation cost":   f"${cost:,}",
            "Simple payback":     f"{payback_months:.1f} mo" if payback_months < 120 else "> 10 yr",
            "1-yr ROI":           f"{roi_1yr:+.0f}%",
            "Net 1-yr savings":   f"${max(annual_savings_cost - cost, 0):,.0f}",
        })

    # ── Cumulative cost time series ────────────────────────────────────────────
    actual_daily_cost    = df["energy"].values * rate
    baseline_daily_cost  = df["predicted"].values * rate

    actual_cumcost   = np.cumsum(actual_daily_cost)
    baseline_cumcost = np.cumsum(baseline_daily_cost)

    # Project forward: baseline continues flat, actual continues at current run rate
    if days_remaining > 0:
        last_actual   = actual_cumcost[-1]
        last_baseline = baseline_cumcost[-1]
        avg_daily_actual   = float(df["energy"].tail(14).mean()) * rate
        avg_daily_baseline = float(df["predicted"].tail(14).mean()) * rate

        future_dates     = pd.date_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=days_remaining)
        future_actual    = last_actual   + np.cumsum(np.full(days_remaining, avg_daily_actual))
        future_baseline  = last_baseline + np.cumsum(np.full(days_remaining, avg_daily_baseline))
        future_fixed     = last_actual   + np.cumsum(np.full(days_remaining, avg_daily_baseline))

        hist_df = pd.DataFrame({
            "date":           df["date"],
            "actual_cum":     actual_cumcost,
            "baseline_cum":   baseline_cumcost,
            "fixed_cum":      actual_cumcost,
            "is_projected":   False,
        })
        proj_df = pd.DataFrame({
            "date":           future_dates,
            "actual_cum":     future_actual,
            "baseline_cum":   future_baseline,
            "fixed_cum":      future_fixed,
            "is_projected":   True,
        })
        cumulative_ts = pd.concat([hist_df, proj_df], ignore_index=True)
    else:
        cumulative_ts = pd.DataFrame({
            "date":           df["date"],
            "actual_cum":     actual_cumcost,
            "baseline_cum":   baseline_cumcost,
            "fixed_cum":      actual_cumcost,
            "is_projected":   False,
        })

    return SavingsForecast(
        waste_kwh_to_date=round(waste_kwh_to_date, 1),
        waste_cost_to_date=round(waste_cost_to_date, 2),
        projected_annual_waste_kwh=round(projected_annual_waste_kwh, 1),
        projected_annual_waste_cost=round(projected_annual_waste_cost, 2),
        savings_if_fixed_kwh=round(savings_if_fixed_kwh, 1),
        savings_if_fixed_cost=round(savings_if_fixed_cost, 2),
        daily_waste_kwh=round(daily_waste_kwh, 1),
        daily_waste_cost=round(daily_waste_cost, 4),
        payback_scenarios=payback_scenarios,
        cumulative_ts=cumulative_ts,
    )
