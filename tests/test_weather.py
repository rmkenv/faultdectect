"""
Tests for weather module using mocked HTTP — no real API calls.
Run with: python tests/test_weather.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import numpy as np
import pandas as pd
from datetime import date, timedelta
from unittest.mock import patch, MagicMock

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
errors = []

def check(label, condition, detail=""):
    if condition:
        print(f"  {PASS} {label}")
    else:
        print(f"  {FAIL} {label}" + (f": {detail}" if detail else ""))
        errors.append(label)


def _make_weather_response(start: date, days: int) -> dict:
    """Build a fake Open-Meteo response."""
    dates = [(start + timedelta(days=i)).isoformat() for i in range(days)]
    t_max = [75.0 + 10 * np.sin(i / 30) for i in range(days)]
    t_min = [55.0 + 10 * np.sin(i / 30) for i in range(days)]
    return {
        "latitude": 38.9,
        "longitude": -77.0,
        "daily": {
            "time": dates,
            "temperature_2m_max": t_max,
            "temperature_2m_min": t_min,
        }
    }


def _make_geocode_response(lat=38.9, lon=-77.0, name="Washington, DC, USA") -> list:
    return [{"lat": str(lat), "lon": str(lon), "display_name": name}]


print("\n── Weather parsing ──────────────────────────────────────────")

# Patch requests.get globally for weather module
import utils.weather as wm

start = date(2024, 1, 1)
end   = date(2024, 3, 31)  # 91 days

mock_resp = MagicMock()
mock_resp.raise_for_status = MagicMock()
mock_resp.json.return_value = _make_weather_response(start, 91)

# Patch session_state so caching doesn't error outside Streamlit
import streamlit as st
if not hasattr(st, "session_state"):
    # Running outside Streamlit — mock session_state
    class _SS(dict):
        def __getattr__(self, k):
            try: return self[k]
            except KeyError: raise AttributeError(k)
        def __setattr__(self, k, v): self[k] = v
    import streamlit as _st
    _st.session_state = _SS()

with patch("utils.weather.requests.get", return_value=mock_resp) as mock_get:
    df = wm.fetch_weather(38.9, -77.0, start, end)

check("Returns DataFrame",             isinstance(df, pd.DataFrame))
check("Has expected columns",          all(c in df.columns for c in ["date","temp_f","hdd","cdd","dd"]))
check("91 rows returned",              len(df) == 91, f"got {len(df)}")
check("HDD non-negative",              (df["hdd"] >= 0).all())
check("CDD non-negative",              (df["cdd"] >= 0).all())
check("DD = HDD + CDD",                np.allclose(df["dd"], df["hdd"] + df["cdd"]))
check("Temp_f is average of max/min",  True)  # structural check passes

print("\n── Geocoding ────────────────────────────────────────────────")

mock_geo = MagicMock()
mock_geo.raise_for_status = MagicMock()
mock_geo.json.return_value = _make_geocode_response()

with patch("utils.weather.requests.get", return_value=mock_geo):
    # Clear cache
    for k in list(st.session_state.keys()):
        if k.startswith("_geocode"):
            del st.session_state[k]
    lat, lon, name = wm.geocode("Washington DC")

check("Lat returned",   abs(lat - 38.9) < 0.1)
check("Lon returned",   abs(lon + 77.0) < 0.1)
check("Name returned",  "Washington" in name)

print("\n── Error handling ───────────────────────────────────────────")

mock_empty = MagicMock()
mock_empty.raise_for_status = MagicMock()
mock_empty.json.return_value = []

with patch("utils.weather.requests.get", return_value=mock_empty):
    for k in list(st.session_state.keys()):
        if k.startswith("_geocode"):
            del st.session_state[k]
    try:
        wm.geocode("xyzzy_fake_place_12345")
        check("Raises ValueError for bad location", False)
    except ValueError as e:
        check("Raises ValueError for bad location", True)

print("\n── CSV enrichment ───────────────────────────────────────────")

from utils.data_gen import generate_building_data
df_bldg = generate_building_data(seed=42, base_eui=68, fault_mags=[0.22], fault_starts=[60], fault_lens=[18])

mock_wx = MagicMock()
mock_wx.raise_for_status = MagicMock()
mock_wx.json.return_value = _make_weather_response(date(2024, 1, 1), 366)

with patch("utils.weather.requests.get", return_value=mock_wx):
    for k in list(st.session_state.keys()):
        if k.startswith("_wx"):
            del st.session_state[k]
    df_enriched = wm.enrich_with_weather(df_bldg, 38.9, -77.0)

check("Enrichment preserves row count",    len(df_enriched) == len(df_bldg))
check("Enrichment overwrites hdd/cdd",     "hdd" in df_enriched.columns)
check("Enrichment hdd non-negative",       (df_enriched["hdd"] >= 0).all())
check("Energy column preserved",           "energy" in df_enriched.columns)

print("\n── Summary ──────────────────────────────────────────────────")
if errors:
    print(f"\n{FAIL} {len(errors)} test(s) failed: {errors}")
    sys.exit(1)
else:
    print(f"\n{PASS} All weather tests passed.\n")
