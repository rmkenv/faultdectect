import numpy as np
import pandas as pd
from datetime import date, timedelta


def generate_building_data(
    seed: int,
    base_eui: float,
    fault_mags: list,
    fault_starts: list,
    fault_lens: list,
    sqf: int = 50_000,
    year: int = 2024,
) -> pd.DataFrame:
    """
    Generate synthetic daily interval meter data for one building.

    Parameters
    ----------
    seed        : random seed for reproducibility
    base_eui    : baseline Energy Use Intensity (kBtu/ft²/yr)
    fault_mags  : list of fractional energy overuse per fault (e.g. 0.22 = 22% excess)
    fault_starts: day-of-year index each fault begins
    fault_lens  : duration in days for each fault
    sqf         : building square footage
    year        : calendar year to simulate

    Returns
    -------
    pd.DataFrame with columns: date, temp_f, hdd, cdd, dd, energy, in_fault
    """
    rng = np.random.default_rng(seed)
    n = 366 if year % 4 == 0 else 365
    start = date(year, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n)]

    day_of_year = np.arange(n) / n
    temp = 55 + 25 * np.sin((day_of_year - 0.25) * 2 * np.pi) + rng.normal(0, 4, n)

    hdd = np.maximum(0, 65 - temp)
    cdd = np.maximum(0, temp - 65)
    dd  = hdd + cdd

    in_fault = np.zeros(n, dtype=bool)
    for start_day, length in zip(fault_starts, fault_lens):
        end_day = min(start_day + length, n)
        in_fault[start_day:end_day] = True

    fault_mult = np.ones(n)
    for start_day, length, mag in zip(fault_starts, fault_lens, fault_mags):
        end_day = min(start_day + length, n)
        fault_mult[start_day:end_day] = 1 + mag

    base_daily_kwh = (base_eui / 365) * sqf / 3.412
    weather_effect = 0.8 * hdd + 0.6 * cdd
    noise = rng.normal(1, 0.06, n)

    energy = (base_daily_kwh + weather_effect * 2.1 + rng.uniform(-40, 40, n)) * fault_mult * noise + 80
    energy = np.maximum(energy, 0)

    return pd.DataFrame({
        "date":     dates,
        "temp_f":   np.round(temp, 1),
        "hdd":      np.round(hdd, 1),
        "cdd":      np.round(cdd, 1),
        "dd":       np.round(dd, 1),
        "energy":   np.round(energy, 2),
        "in_fault": in_fault,
    })
