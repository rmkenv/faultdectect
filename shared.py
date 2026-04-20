"""
Shared helpers: sidebar controls, data loading, pipeline execution.
Called by app.py and every page in pages/.
Results are cached in st.session_state so the pipeline runs once.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, timedelta

from utils.data_gen import generate_building_data
from utils.cusum import weather_normalize, compute_cusum, detect_faults
from utils.csv_loader import load_and_validate, build_sample_csv
from utils.weather import geocode, enrich_with_weather
from utils.forecast import build_forecast
from utils.early_warning import compute_fault_probability, get_early_warnings
from utils.classifier import classify_all_faults
from utils.savings import build_savings_forecast
from utils.chat import render_chat_panel

BUILDINGS = {
    "Office B-7":    dict(seed=42,  base_eui=68, fault_mags=[0.22, 0.18, 0.28], fault_starts=[60, 180, 290], fault_lens=[18, 12, 22]),
    "Office B-12":   dict(seed=17,  base_eui=55, fault_mags=[0.15, 0.25],       fault_starts=[90, 240],       fault_lens=[14, 20]),
    "Warehouse W-3": dict(seed=99,  base_eui=42, fault_mags=[0.30, 0.12, 0.20, 0.18], fault_starts=[30, 140, 220, 320], fault_lens=[10, 8, 16, 12]),
}

DEFAULT_RATE = 0.12
DEFAULT_SQF  = 50_000


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("Data source")
        data_mode = st.radio("Choose data", ["Demo buildings", "Upload CSV"], horizontal=False)
        st.divider()

        building_name = None
        uploaded_file = None
        location      = None
        lat = lon     = None

        if data_mode == "Demo buildings":
            building_name = st.selectbox("Building", list(BUILDINGS.keys()))
            st.divider()
            st.markdown("**Weather location** *(optional)*")
            st.caption("Override demo weather with real data for any location.")
            location_input = st.text_input(
                "City, address, or zip code",
                placeholder="e.g. Washington DC",
                key="demo_location",
            )
            if location_input.strip():
                location = location_input.strip()

        else:
            uploaded_file = st.file_uploader("Interval meter CSV", type=["csv"])
            st.download_button(
                "Download sample CSV", data=build_sample_csv(),
                file_name="sample_meter_data.csv", mime="text/csv",
                use_container_width=True,
            )
            st.caption("Needs `date` + `energy_kwh` columns.")
            st.divider()
            st.markdown("**Weather location**")
            st.caption(
                "Enter a location to fetch real weather data. "
                "Leave blank to use your CSV's temp_f column (or synthetic fallback)."
            )
            location_input = st.text_input(
                "City, address, or zip code",
                placeholder="e.g. Atlanta GA  or  30301",
                key="upload_location",
            )
            if location_input.strip():
                location = location_input.strip()

        st.divider()
        sqf     = st.number_input("Building area (sq ft)", 1_000, 5_000_000, DEFAULT_SQF, 1_000, format="%d")
        rate    = st.number_input("Electricity rate ($/kWh)", 0.01, 1.0, DEFAULT_RATE, 0.01, format="%.2f")
        k       = st.slider("Control limit (k)", 2.0, 8.0, 4.0, 0.5,
                            help="Higher = fewer, more certain faults.")
        horizon = st.selectbox("Forecast horizon", [30, 60, 90], index=2,
                               format_func=lambda x: f"{x} days")

        st.divider()
        st.caption(
            "CUSUM accumulates standardized residuals after weather normalization. "
            "Threshold crossing = fault event."
        )

        # Chat assistant — uses pipeline from session_state if already loaded
        _pipeline = st.session_state.get("pipeline")
        render_chat_panel(_pipeline)

    return dict(
        data_mode=data_mode,
        building_name=building_name,
        uploaded_file=uploaded_file,
        location=location,
        lat=lat, lon=lon,
        sqf=sqf, rate=rate, k=k, horizon=horizon,
    )


def load_pipeline(cfg: dict) -> dict | None:
    cache_key = (
        cfg["data_mode"],
        cfg.get("building_name"),
        id(cfg.get("uploaded_file")),
        cfg.get("location"),
        cfg["k"],
        cfg["horizon"],
        cfg["sqf"],
        cfg["rate"],
    )

    if st.session_state.get("_cache_key") == cache_key and "pipeline" in st.session_state:
        return st.session_state["pipeline"]

    # ── Load raw data ──────────────────────────────────────────────────────────
    if cfg["data_mode"] == "Demo buildings":
        df = generate_building_data(**BUILDINGS[cfg["building_name"]])
        building_label = cfg["building_name"]
    else:
        if cfg["uploaded_file"] is None:
            return None
        df, warns, errors = load_and_validate(cfg["uploaded_file"])
        if errors:
            for e in errors:
                st.error(f"Upload error: {e}")
            return None
        for w in warns:
            st.warning(w)
        building_label = cfg["uploaded_file"].name.replace(".csv", "")

    # ── Live weather enrichment ────────────────────────────────────────────────
    weather_source = "synthetic"
    lat = lon = None
    location_display = None

    if cfg.get("location"):
        try:
            with st.spinner(f"Fetching weather for **{cfg['location']}**…"):
                lat, lon, location_display = geocode(cfg["location"])
                df = enrich_with_weather(df, lat, lon)
                weather_source = f"Open-Meteo · {location_display.split(',')[0]}"
        except Exception as e:
            st.warning(f"Weather fetch failed: {e} — using {'CSV temp column' if 'temp_f' in df.columns else 'synthetic weather'}.")

    # ── Core CUSUM pipeline ────────────────────────────────────────────────────
    res             = weather_normalize(df)
    df["cusum"]     = compute_cusum(res["norm_residuals"])
    df["predicted"] = res["predicted"]
    faults          = detect_faults(df["cusum"].values, cfg["k"])

    fault_days = set()
    for f in faults:
        fault_days.update(range(f["start"], f["end"] + 1))
    df["is_fault"] = df.index.isin(fault_days)

    # ── Prediction modules ─────────────────────────────────────────────────────
    with st.spinner("Running Prophet forecast…"):
        forecast_result = build_forecast(df, fault_days, horizon_days=cfg["horizon"], sqf=cfg["sqf"])

    fault_prob  = compute_fault_probability(res["norm_residuals"], df["cusum"].values, cfg["k"])
    early_warns = get_early_warnings(df, fault_prob, fault_days)
    df["fault_prob"] = fault_prob

    classifications = classify_all_faults(faults, df, res)
    savings = build_savings_forecast(df, fault_days, faults, rate=cfg["rate"], sqf=cfg["sqf"])

    result = dict(
        df=df, res=res, faults=faults, fault_days=fault_days,
        forecast=forecast_result, fault_prob=fault_prob,
        early_warns=early_warns, classifications=classifications,
        savings=savings, building_label=building_label,
        k=cfg["k"], rate=cfg["rate"], sqf=cfg["sqf"],
        weather_source=weather_source,
        lat=lat, lon=lon, location_display=location_display,
    )

    st.session_state["pipeline"]   = result
    st.session_state["_cache_key"] = cache_key
    return result
