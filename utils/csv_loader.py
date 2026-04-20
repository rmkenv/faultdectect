import pandas as pd
import numpy as np
from io import StringIO


REQUIRED_COLS = {
    "date":   ["date", "timestamp", "datetime", "day", "Date", "Timestamp"],
    "energy": ["energy", "energy_kwh", "kwh", "consumption", "usage",
               "Energy", "Energy (kWh)", "kWh", "Consumption"],
    "temp_f": ["temp_f", "temp", "temperature", "outdoor_temp", "oat",
               "Temp_F", "Temperature", "Temp", "OAT", "outdoor_temperature"],
}

OPTIONAL_TEMP = True


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    lower = {col.lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def load_and_validate(uploaded_file) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Read a user-uploaded CSV, auto-detect columns, compute degree days,
    and return a clean DataFrame ready for the CUSUM pipeline.

    Returns
    -------
    df      : cleaned DataFrame with columns: date, energy, temp_f, hdd, cdd, dd
    warnings: non-fatal issues (missing temp → synthetic weather used)
    errors  : fatal issues that prevent analysis
    """
    warnings, errors = [], []

    try:
        raw = uploaded_file.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        df_raw = pd.read_csv(StringIO(text))
    except Exception as e:
        errors.append(f"Could not parse CSV: {e}")
        return pd.DataFrame(), warnings, errors

    if df_raw.empty:
        errors.append("Uploaded file is empty.")
        return pd.DataFrame(), warnings, errors

    date_col   = _find_col(df_raw, REQUIRED_COLS["date"])
    energy_col = _find_col(df_raw, REQUIRED_COLS["energy"])
    temp_col   = _find_col(df_raw, REQUIRED_COLS["temp_f"])

    if date_col is None:
        errors.append(
            f"No date column found. Expected one of: {', '.join(REQUIRED_COLS['date'])}. "
            f"Got: {', '.join(df_raw.columns.tolist())}"
        )
    if energy_col is None:
        errors.append(
            f"No energy column found. Expected one of: {', '.join(REQUIRED_COLS['energy'])}. "
            f"Got: {', '.join(df_raw.columns.tolist())}"
        )
    if errors:
        return pd.DataFrame(), warnings, errors

    df = pd.DataFrame()
    df["date"] = pd.to_datetime(df_raw[date_col], errors="coerce")
    bad_dates = df["date"].isna().sum()
    if bad_dates > 0:
        warnings.append(f"{bad_dates} rows had unparseable dates and were dropped.")
    df = df[df["date"].notna()].copy()

    df["energy"] = pd.to_numeric(df_raw.loc[df.index, energy_col], errors="coerce")
    bad_energy = df["energy"].isna().sum()
    if bad_energy > 0:
        warnings.append(f"{bad_energy} rows had non-numeric energy values and were dropped.")
    df = df[df["energy"].notna() & (df["energy"] >= 0)].copy()

    if df.empty:
        errors.append("No valid rows remain after cleaning. Check date and energy columns.")
        return pd.DataFrame(), warnings, errors

    if df["date"].dt.hour.nunique() > 1 or (df["date"].dt.minute != 0).any():
        warnings.append(
            "Sub-daily timestamps detected — aggregating to daily totals."
        )
        df = (
            df.groupby(df["date"].dt.normalize())
            .agg(energy=("energy", "sum"))
            .reset_index()
            .rename(columns={"date": "date"})
        )

    if len(df) < 30:
        errors.append(
            f"Only {len(df)} days of data after cleaning. CUSUM needs at least 30 days."
        )
        return pd.DataFrame(), warnings, errors

    if temp_col is not None:
        df["temp_f"] = pd.to_numeric(df_raw.loc[df_raw.index[:len(df)], temp_col], errors="coerce")
        if df["temp_f"].isna().mean() > 0.3:
            warnings.append(
                "More than 30% of temperature values are missing — using synthetic seasonal weather instead."
            )
            df["temp_f"] = _synthetic_temp(df["date"])
        else:
            df["temp_f"] = df["temp_f"].interpolate(method="linear").bfill().ffill()
    else:
        warnings.append(
            "No temperature column found — using synthetic seasonal weather based on date. "
            "For better results, add a 'temp_f' column with daily outdoor air temperature."
        )
        df["temp_f"] = _synthetic_temp(df["date"])

    df["hdd"] = np.maximum(0, 65 - df["temp_f"])
    df["cdd"] = np.maximum(0, df["temp_f"] - 65)
    df["dd"]  = df["hdd"] + df["cdd"]

    df = df.sort_values("date").reset_index(drop=True)

    return df, warnings, errors


def _synthetic_temp(dates: pd.Series) -> pd.Series:
    """Estimate outdoor temp from day-of-year using a sinusoidal model (US average)."""
    doy = dates.dt.dayofyear
    return 55 + 25 * np.sin((doy / 365 - 0.25) * 2 * np.pi)


def build_sample_csv() -> str:
    """Return a small sample CSV string users can download as a template."""
    from utils.data_gen import generate_building_data
    df = generate_building_data(seed=42, base_eui=68, fault_mags=[0.22], fault_starts=[60], fault_lens=[18])
    out = df[["date", "energy", "temp_f"]].rename(columns={"energy": "energy_kwh"})
    out["date"] = out["date"].astype(str)
    out["energy_kwh"] = out["energy_kwh"].round(1)
    out["temp_f"] = out["temp_f"].round(1)
    return out.to_csv(index=False)
