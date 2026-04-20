"""
Module 3: Fault type classification.

Classifies each detected fault event by its temporal and weather signature
using a rule-based + scoring approach (no labeled training data required).

Fault types mapped to real-world FM causes:
  - HVAC setpoint drift   : gradual onset, weather-correlated excess, long duration
  - Scheduling error      : abrupt onset, weather-independent, often resolves quickly
  - Equipment degradation : slow build, partially weather-correlated, persistent
  - Controls/sensor fault : high variance during fault, erratic residuals
  - Unknown               : insufficient signal to classify

Each classification includes a confidence score and recommended action.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class FaultClassification:
    fault_type: str
    confidence: float          # 0–1
    evidence: list[str]        # human-readable signals that drove the classification
    recommended_action: str
    weather_sensitivity_change: float  # delta slope vs baseline (kWh/DD)
    onset_speed: str           # "abrupt" | "gradual"
    residual_volatility: str   # "stable" | "erratic"


FAULT_TYPES = {
    "HVAC setpoint drift": {
        "description": "Thermostat or setpoint crept outside schedule — common after maintenance or seasonal transitions",
        "action": "Audit AHU/VAV setpoints and compare to scheduling specs. Check recent BAS change logs.",
    },
    "Scheduling error": {
        "description": "Equipment running outside occupied hours — lighting, HVAC, or plug loads not following schedule",
        "action": "Review BAS scheduling sequences. Check for overrides, holidays not programmed, or DST errors.",
    },
    "Equipment degradation": {
        "description": "Gradual efficiency loss consistent with mechanical wear — chiller, boiler, or AHU",
        "action": "Pull trending data on chiller/boiler COP or AHU static pressure. Schedule preventive maintenance.",
    },
    "Controls / sensor fault": {
        "description": "Erratic consumption pattern consistent with a failed sensor driving control loops",
        "action": "Check BAS alarms for sensor faults. Inspect outdoor air, discharge air, and mixed air sensors.",
    },
    "Unknown": {
        "description": "Insufficient signal to classify — may require sub-metering data",
        "action": "Review interval data at 15-min resolution if available. Consider temporary sub-metering.",
    },
}


def classify_fault(
    fault: dict,
    df: pd.DataFrame,
    res: dict,
    baseline_slope: float,
) -> FaultClassification:
    """
    Classify a single fault event based on its energy signature.

    Parameters
    ----------
    fault          : dict with start, end, peak, duration keys
    df             : full DataFrame with energy, dd, predicted, cusum columns
    res            : weather normalization result dict
    baseline_slope : regression slope from clean baseline (kWh/DD)
    """
    start, end = fault["start"], fault["end"]
    duration = end - start + 1

    fault_slice  = df.iloc[start:end + 1]
    pre_start    = max(0, start - 14)
    pre_slice    = df.iloc[pre_start:start]

    # ── Feature 1: onset speed (how fast did CUSUM rise?) ─────────────────────
    cusum_vals = df["cusum"].values[start:min(start + 7, end + 1)]
    cusum_rise_rate = (cusum_vals[-1] - cusum_vals[0]) / max(len(cusum_vals) - 1, 1)
    onset_speed = "abrupt" if cusum_rise_rate > 1.5 else "gradual"

    # ── Feature 2: weather sensitivity change ─────────────────────────────────
    if len(fault_slice) >= 5 and fault_slice["dd"].std() > 0:
        x = fault_slice["dd"].values
        y = fault_slice["energy"].values
        fault_slope = np.polyfit(x, y, 1)[0]
        slope_delta = fault_slope - baseline_slope
    else:
        slope_delta = 0.0
    weather_correlated = abs(slope_delta) > abs(baseline_slope) * 0.25

    # ── Feature 3: residual volatility during fault ────────────────────────────
    if len(fault_slice) >= 4:
        residuals_during = (fault_slice["energy"] - fault_slice["predicted"]).values
        cv = np.std(residuals_during) / (np.mean(np.abs(residuals_during)) + 1e-6)
        volatility = "erratic" if cv > 0.5 else "stable"
    else:
        volatility = "stable"

    # ── Feature 4: excess magnitude ───────────────────────────────────────────
    excess_pct = float(
        ((fault_slice["energy"] - fault_slice["predicted"]) / fault_slice["predicted"].clip(lower=1))
        .mean()
    )

    # ── Classification scoring ─────────────────────────────────────────────────
    scores = {t: 0.0 for t in FAULT_TYPES}
    evidence = []

    if onset_speed == "gradual" and weather_correlated and duration > 10:
        scores["HVAC setpoint drift"] += 3.0
        evidence.append(f"gradual onset over {duration} days with weather-correlated excess")

    if onset_speed == "abrupt" and not weather_correlated:
        scores["Scheduling error"] += 3.0
        evidence.append("abrupt onset with weather-independent excess — consistent with scheduling override")

    if onset_speed == "gradual" and duration > 14 and volatility == "stable":
        scores["Equipment degradation"] += 2.0
        evidence.append(f"slow stable build over {duration} days consistent with mechanical wear")

    if volatility == "erratic":
        scores["Controls / sensor fault"] += 2.5
        evidence.append("high residual volatility — erratic pattern suggests sensor or controls issue")

    if weather_correlated:
        scores["HVAC setpoint drift"] += 1.0
        scores["Equipment degradation"] += 0.5
        evidence.append(f"weather sensitivity increased by {slope_delta:+.1f} kWh/DD vs baseline")

    if excess_pct > 0.25:
        scores["HVAC setpoint drift"] += 0.5
        evidence.append(f"mean excess {excess_pct * 100:.0f}% above predicted baseline")

    if not evidence:
        evidence.append("weak signal — fault signature does not match known patterns")

    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]
    total_score = sum(scores.values()) or 1.0
    confidence = min(best_score / total_score * 1.8, 0.95) if best_score > 0 else 0.3

    if best_score == 0:
        best_type = "Unknown"
        confidence = 0.3

    return FaultClassification(
        fault_type=best_type,
        confidence=round(confidence, 2),
        evidence=evidence,
        recommended_action=FAULT_TYPES[best_type]["action"],
        weather_sensitivity_change=round(slope_delta, 2),
        onset_speed=onset_speed,
        residual_volatility=volatility,
    )


def classify_all_faults(
    faults: list[dict],
    df: pd.DataFrame,
    res: dict,
) -> list[FaultClassification]:
    baseline_slope = res["slope"]
    return [classify_fault(f, df, res, baseline_slope) for f in faults]
