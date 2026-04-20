"""
Smoke test for the full CUSUM pipeline.
Run with: python tests/test_pipeline.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from utils.data_gen import generate_building_data
from utils.cusum import weather_normalize, compute_cusum, detect_faults
from utils.csv_loader import load_and_validate, build_sample_csv
from utils.forecast import build_forecast
from utils.early_warning import compute_fault_probability, get_early_warnings
from utils.classifier import classify_all_faults
from utils.savings import build_savings_forecast

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
errors = []

def check(label, condition, detail=""):
    if condition:
        print(f"  {PASS} {label}")
    else:
        print(f"  {FAIL} {label}" + (f": {detail}" if detail else ""))
        errors.append(label)

print("\n── Data generation ──────────────────────────────────────────")
for name, cfg in [
    ("Office B-7",    dict(seed=42, base_eui=68, fault_mags=[0.22,0.18,0.28], fault_starts=[60,180,290], fault_lens=[18,12,22])),
    ("Office B-12",   dict(seed=17, base_eui=55, fault_mags=[0.15,0.25],      fault_starts=[90,240],      fault_lens=[14,20])),
    ("Warehouse W-3", dict(seed=99, base_eui=42, fault_mags=[0.30,0.12,0.20,0.18], fault_starts=[30,140,220,320], fault_lens=[10,8,16,12])),
]:
    df = generate_building_data(**cfg)
    check(f"{name}: {len(df)} days",        len(df) >= 365)
    check(f"{name}: no negative energy",    (df["energy"] >= 0).all())
    check(f"{name}: dd column present",     "dd" in df.columns)

print("\n── CUSUM pipeline ───────────────────────────────────────────")
cfg = dict(seed=42, base_eui=68, fault_mags=[0.22,0.18,0.28], fault_starts=[60,180,290], fault_lens=[18,12,22])
df  = generate_building_data(**cfg)
res = weather_normalize(df)

check("R² > 0",                    res["r_squared"] >= 0)
check("norm_residuals length",     len(res["norm_residuals"]) == len(df))
check("predicted all positive",    (res["predicted"] > 0).all())

cusum  = compute_cusum(res["norm_residuals"])
faults = detect_faults(cusum, k=4.0)

check("CUSUM non-negative",        (cusum >= 0).all())
check("3 faults detected (k=4)",   len(faults) == 3, f"got {len(faults)}")
check("fault start < end",         all(f["start"] < f["end"] for f in faults))
check("fault peaks > 0",           all(f["peak"] > 0 for f in faults))

df["cusum"]     = cusum
df["predicted"] = res["predicted"]
fault_days = set(i for f in faults for i in range(f["start"], f["end"] + 1))
df["is_fault"]  = df.index.isin(fault_days)

print("\n── CSV loader ───────────────────────────────────────────────")
class FakeFile:
    def read(self): return build_sample_csv().encode()
    name = "test.csv"

df_up, warns, errs = load_and_validate(FakeFile())
check("Sample CSV round-trip",     len(errs) == 0, str(errs))
check("Loaded 365+ rows",          len(df_up) >= 365)
check("dd column present",         "dd" in df_up.columns)

no_temp = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=90).astype(str),
    "energy_kwh": np.random.uniform(800, 1200, 90),
})
class FakeFile2:
    def read(self): return no_temp.to_csv(index=False).encode()
    name = "no_temp.csv"
df2, w2, e2 = load_and_validate(FakeFile2())
check("No-temp fallback works",    len(e2) == 0 and len(df2) == 90)
check("Synthetic weather applied", "hdd" in df2.columns)

# Sub-daily aggregation
# numpy already imported as np
dates = pd.date_range("2024-01-01", periods=90*24, freq="h")
subh  = pd.DataFrame({"timestamp": dates, "kwh": np.random.uniform(40, 80, len(dates))})
class FakeFile3:
    def read(self): return subh.to_csv(index=False).encode()
    name = "subhourly.csv"
df3, w3, e3 = load_and_validate(FakeFile3())
check("Sub-daily aggregated to 90 days", len(df3) == 90 and len(e3) == 0)

print("\n── Forecast ─────────────────────────────────────────────────")
fc = build_forecast(df, fault_days, horizon_days=90)
check("Forecast 90d beyond data",  len(fc["forecast_df"]) >= len(df) + 89)
check("yhat all positive",         (fc["forecast_df"]["yhat"] > 0).all())
check("Confidence interval valid", (fc["forecast_df"]["yhat_upper"] >= fc["forecast_df"]["yhat"]).all())

print("\n── Early warning ────────────────────────────────────────────")
prob = compute_fault_probability(res["norm_residuals"], cusum, k=4.0)
check("Prob length matches df",    len(prob) == len(df))
check("Prob in [0, 1]",            ((prob >= 0) & (prob <= 1)).all())
check("Some warning days exist",   (prob >= 0.6).sum() > 0)

df["fault_prob"] = prob
ew = get_early_warnings(df, prob, fault_days)
check("Early warnings DataFrame",  isinstance(ew, pd.DataFrame))

print("\n── Classification ───────────────────────────────────────────")
cls = classify_all_faults(faults, df, res)
check("One classification per fault", len(cls) == len(faults))
for i, c in enumerate(cls):
    check(f"Fault {i+1} type non-empty",   bool(c.fault_type))
    check(f"Fault {i+1} confidence 0–1",   0 <= c.confidence <= 1)
    check(f"Fault {i+1} has action",        bool(c.recommended_action))

print("\n── Savings forecast ─────────────────────────────────────────")
sv = build_savings_forecast(df, fault_days, faults, rate=0.12, sqf=50_000)
check("Waste to date > 0",             sv.waste_cost_to_date > 0)
check("Annual projection > 0",         sv.projected_annual_waste_cost > 0)
check("Payback scenarios populated",   len(sv.payback_scenarios) == 5)
check("Cumulative TS has rows",        len(sv.cumulative_ts) >= len(df))
check("No negative cumulative cost",   (sv.cumulative_ts["actual_cum"] >= 0).all())

print("\n── Summary ──────────────────────────────────────────────────")
if errors:
    print(f"\n{FAIL} {len(errors)} test(s) failed: {errors}")
    sys.exit(1)
else:
    total = 30
    print(f"\n{PASS} All checks passed.\n")
