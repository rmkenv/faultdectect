"""
Live weather via Open-Meteo (https://open-meteo.com) — free, no API key.

Provides two functions:
  geocode(location_str)          → (lat, lon, display_name)
  fetch_weather(lat, lon, start, end) → pd.DataFrame with date, temp_f, hdd, cdd, dd

Open-Meteo covers:
  - Historical data back to 1940 via archive-api.open-meteo.com
  - Current + 16-day forecast via api.open-meteo.com
  - Global coverage, daily resolution

Geocoding uses Nominatim (OpenStreetMap) — no key required.
Results are cached in st.session_state to avoid re-fetching on every rerun.
"""

import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import date, timedelta
from typing import Tuple

GEOCODE_URL  = "https://nominatim.openstreetmap.org/search"
ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HEADERS = {"User-Agent": "cusum-fault-detection/1.0 (building-energy-tool)"}

# ── Geocoding ─────────────────────────────────────────────────────────────────

def geocode(location: str) -> Tuple[float, float, str]:
    """
    Convert a location string to (lat, lon, display_name).
    Accepts city names, addresses, zip codes, airport codes.

    Raises ValueError if location not found.
    """
    cache_key = f"_geocode_{location.lower().strip()}"
    if cache_key in st.session_state:
        return st.session_state[cache_key]

    resp = requests.get(
        GEOCODE_URL,
        params={"q": location, "format": "json", "limit": 1},
        headers=HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    results = resp.json()

    if not results:
        raise ValueError(
            f"Location '{location}' not found. "
            "Try a city name, full address, or US zip code."
        )

    r = results[0]
    lat  = float(r["lat"])
    lon  = float(r["lon"])
    name = r.get("display_name", location)

    st.session_state[cache_key] = (lat, lon, name)
    return lat, lon, name


# ── Weather fetching ───────────────────────────────────────────────────────────

def fetch_weather(
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """
    Fetch daily max/min temperatures for a lat/lon and date range.
    Automatically splits historical vs forecast requests.

    Returns DataFrame with columns: date, temp_max_f, temp_min_f, temp_f, hdd, cdd, dd
    """
    cache_key = f"_wx_{lat:.3f}_{lon:.3f}_{start_date}_{end_date}"
    if cache_key in st.session_state:
        return st.session_state[cache_key]

    today     = date.today()
    yesterday = today - timedelta(days=1)

    frames = []

    # Historical portion
    hist_end = min(end_date, yesterday)
    if start_date <= hist_end:
        frames.append(_fetch_archive(lat, lon, start_date, hist_end))

    # Forecast portion (up to 16 days ahead)
    fc_start = max(start_date, today)
    fc_end   = min(end_date, today + timedelta(days=15))
    if fc_start <= fc_end:
        frames.append(_fetch_forecast(lat, lon, fc_start, fc_end))

    if not frames:
        raise ValueError(f"No weather data available for {start_date} – {end_date}.")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    # Fill any gaps with interpolation
    full_range = pd.date_range(start_date, end_date, freq="D")
    df = df.set_index("date").reindex(full_range).interpolate(method="linear").reset_index()
    df = df.rename(columns={"index": "date"})

    df["hdd"] = np.maximum(0, 65 - df["temp_f"]).round(1)
    df["cdd"] = np.maximum(0, df["temp_f"] - 65).round(1)
    df["dd"]  = (df["hdd"] + df["cdd"]).round(1)

    st.session_state[cache_key] = df
    return df


def _fetch_archive(lat, lon, start, end) -> pd.DataFrame:
    resp = requests.get(
        ARCHIVE_URL,
        params={
            "latitude":         lat,
            "longitude":        lon,
            "daily":            "temperature_2m_max,temperature_2m_min",
            "temperature_unit": "fahrenheit",
            "timezone":         "auto",
            "start_date":       str(start),
            "end_date":         str(end),
        },
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    return _parse_response(resp.json())


def _fetch_forecast(lat, lon, start, end) -> pd.DataFrame:
    resp = requests.get(
        FORECAST_URL,
        params={
            "latitude":         lat,
            "longitude":        lon,
            "daily":            "temperature_2m_max,temperature_2m_min",
            "temperature_unit": "fahrenheit",
            "timezone":         "auto",
            "start_date":       str(start),
            "end_date":         str(end),
        },
        headers=HEADERS,
        timeout=15,
    )
    resp.raise_for_status()
    return _parse_response(resp.json())


def _parse_response(data: dict) -> pd.DataFrame:
    daily   = data["daily"]
    t_max   = np.array(daily["temperature_2m_max"], dtype=float)
    t_min   = np.array(daily["temperature_2m_min"], dtype=float)
    t_avg   = (t_max + t_min) / 2

    return pd.DataFrame({
        "date":       pd.to_datetime(daily["time"]),
        "temp_max_f": np.round(t_max, 1),
        "temp_min_f": np.round(t_min, 1),
        "temp_f":     np.round(t_avg, 1),
    })


# ── CSV enrichment ─────────────────────────────────────────────────────────────

def enrich_with_weather(
    df: pd.DataFrame,
    lat: float,
    lon: float,
) -> pd.DataFrame:
    """
    Fetch weather for the date range in df and merge onto it,
    overwriting any existing temp/hdd/cdd columns.
    """
    _min = df["date"].min()
    _max = df["date"].max()
    start = _min.date() if hasattr(_min, "date") else _min
    end   = _max.date() if hasattr(_max, "date") else _max
    wx    = fetch_weather(lat, lon, start, end)

    wx["date"] = pd.to_datetime(wx["date"])
    df["date"] = pd.to_datetime(df["date"])

    cols_to_drop = [c for c in ["temp_f", "temp_max_f", "temp_min_f", "hdd", "cdd", "dd"] if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    df = df.merge(wx[["date", "temp_f", "hdd", "cdd", "dd"]], on="date", how="left")

    missing = df["temp_f"].isna().sum()
    if missing > 0:
        df["temp_f"] = df["temp_f"].interpolate(method="linear").bfill().ffill()
        df["hdd"]    = np.maximum(0, 65 - df["temp_f"]).round(1)
        df["cdd"]    = np.maximum(0, df["temp_f"] - 65).round(1)
        df["dd"]     = (df["hdd"] + df["cdd"]).round(1)

    return df
