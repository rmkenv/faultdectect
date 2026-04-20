# Building Energy Fault Detection — CUSUM

A production-grade Streamlit app for facility energy managers. Detects persistent energy anomalies using CUSUM statistical process control on weather-normalized interval meter data — the same method used in industrial SPC, adapted for buildings.

**Live demo:** *(deploy to Streamlit Cloud and paste URL here)*

---

## Features

| Module | What it does |
|--------|-------------|
| **Fault detection** | CUSUM control chart on weather-normalized energy residuals |
| **Energy forecast** | Prophet model trained on clean baseline periods, with HDD/CDD regressors and 90% confidence bands |
| **Early warning** | Rolling fault probability score — fires before the CUSUM threshold, giving advance notice in days |
| **Classification** | Rule-based fault type identification (HVAC drift, scheduling error, equipment degradation, sensor fault) |
| **Savings forecast** | Cumulative cost projection under fix-now vs continue scenarios, with remediation payback table |
| **Live weather** | Automatic daily temperature fetch via Open-Meteo (free, no API key) for any city, address, or zip code |

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/cusum-fault-detection
cd cusum-fault-detection
pip install -r requirements.txt
streamlit run app.py
```

---

## Deploy to Streamlit Cloud (free, ~2 min)

1. Push this repo to GitHub (public or private)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo · branch `main` · entrypoint `app.py`
4. Click **Deploy**

No secrets or environment variables required. All external services (Open-Meteo, Nominatim) are free and keyless.

---

## Using your own meter data

Upload any CSV with a date column and an energy column. Sub-daily (15-min, hourly) data is automatically aggregated to daily totals.

**Accepted column names:**

| Data | Accepted names |
|------|---------------|
| Date | `date`, `timestamp`, `datetime`, `day` |
| Energy | `energy_kwh`, `kwh`, `consumption`, `usage` |
| Temperature | `temp_f`, `temperature`, `oat` *(optional — live weather used if omitted)* |

**Minimal example:**

```csv
date,energy_kwh
2024-01-01,1842.3
2024-01-02,1756.8
2024-01-03,1901.2
```

Download a full sample from the sidebar inside the app.

---

## Live weather

Enter any city, address, or US zip code in the sidebar. The app geocodes it via Nominatim (OpenStreetMap) and fetches daily temperature data from Open-Meteo — no API key needed.

- **Historical data:** back to 1940 via Open-Meteo archive API
- **Forecast data:** up to 16 days ahead
- **Fallback:** if weather fetch fails, falls back to your CSV `temp_f` column or a synthetic seasonal model

---

## Project structure

```
cusum-fault-detection/
├── app.py                        # Main page: CUSUM overview + fault table
├── shared.py                     # Sidebar, data loading, pipeline cache
├── pages/
│   ├── 1_Forecast.py             # Prophet energy forecast
│   ├── 2_Early_Warning.py        # Fault probability early warning
│   ├── 3_Classification.py       # Fault type classification
│   └── 4_Savings_Forecast.py     # Savings scenarios + payback
├── utils/
│   ├── cusum.py                  # weather_normalize, compute_cusum, detect_faults
│   ├── data_gen.py               # Synthetic AMI data generator
│   ├── csv_loader.py             # CSV upload, column detection, validation
│   ├── weather.py                # Open-Meteo fetch + Nominatim geocoding
│   ├── forecast.py               # Prophet model with DD regressors
│   ├── early_warning.py          # Logistic fault probability score
│   ├── classifier.py             # Rule-based fault type classifier
│   └── savings.py                # Cumulative cost projection + payback
├── tests/
│   ├── test_pipeline.py          # 35-check end-to-end smoke test
│   └── test_weather.py           # 11-check weather module test (mocked HTTP)
├── .github/workflows/ci.yml      # GitHub Actions CI
├── .streamlit/config.toml        # Theme config
└── requirements.txt
```

---

## Tuning the control limit `k`

| k value | Behavior |
|---------|----------|
| 2 – 3 | Sensitive — catches subtle drift, more false positives |
| 4 – 5 | Balanced — good default for most commercial buildings |
| 6 – 8 | Conservative — flags only major sustained anomalies |

Set `k` so clean baseline periods produce zero alarms, then lower until you start catching known fault events.

---

## Methods

**CUSUM:** one-sided upper cumulative sum, `S(t) = max(0, S(t-1) + r(t) − 0.5)`, where `r(t)` are standardized energy residuals after OLS regression on HDD+CDD. Fault resets when score drops below `k × 0.4`.

**Weather normalization:** OLS regression of daily energy on total degree days (HDD + CDD). Residuals capture weather-independent consumption anomalies.

**Fault probability:** logistic combination of CUSUM level, 14-day CUSUM slope, and 7-day EWMA of residuals. Smoothed with a 3-day rolling average.

**Classification:** rule-based scoring on four temporal features (onset speed, weather sensitivity change, residual volatility, excess magnitude) matched against ASHRAE RP-1312 fault archetypes.

**Forecast:** Prophet with yearly seasonality (multiplicative) and HDD/CDD external regressors, trained on fault-free baseline periods only.

**References:**
- Montgomery, D.C. (2020). *Introduction to Statistical Quality Control*, 8th ed. Ch. 9
- ASHRAE RP-1312 — Fault Detection and Diagnosis for HVAC Systems
- Open-Meteo: https://open-meteo.com
- NREL End-Use Load Profiles: https://www.nrel.gov/buildings/end-use-load-profiles.html

---

## Running tests

```bash
python tests/test_pipeline.py   # 35 checks — full pipeline
python tests/test_weather.py    # 11 checks — weather module (mocked HTTP)
```

CI runs automatically on push via GitHub Actions.

---

## License

MIT
