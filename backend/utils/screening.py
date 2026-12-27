"""
Rule-based drinking-water potability screening, Weighted Arithmetic WQI (WAWQI),
and out-of-distribution (training range) reliability checks.

Note: The screening thresholds defined here are project screening references,
not a complete certified drinking-water safety standard.
"""

from __future__ import annotations

from backend.config import FEATURES


# ============================================================
# PROJECT SCREENING THRESHOLDS
# ============================================================

SCREENING_THRESHOLDS = {
    "pH": {
        "min": 6.5,
        "max": 8.5,
        "unit": "",
        "label": "6.5–8.5",
    },
    "Dissolved Oxygen (DO)": {
        "min": 5.0,
        "max": None,
        "unit": "mg/L",
        "label": "Minimum 5 mg/L",
    },
    "Biochemical Oxygen Demand (BOD)": {
        "min": None,
        "max": 3.0,
        "unit": "mg/L",
        "label": "Maximum 3 mg/L",
    },
    "Chemical Oxygen Demand (COD)": {
        "min": None,
        "max": 10.0,
        "unit": "mg/L",
        "label": "Maximum 10 mg/L",
    },
    "Total Dissolved Solids (TDS)": {
        "min": None,
        "max": 500.0,
        "unit": "mg/L",
        "label": "Maximum 500 mg/L",
    },
    "Electrical Conductivity (EC)": {
        "min": None,
        "max": 1500.0,
        "unit": "µS/cm",
        "label": "Maximum 1500 µS/cm",
    },
    "Nitrate Nitrogen (NO3-N)": {
        "min": None,
        "max": 10.0,
        "unit": "mg/L",
        "label": "Maximum 10 mg/L",
    },
    "Turbidity": {
        "min": None,
        "max": 5.0,
        "unit": "NTU",
        "label": "Maximum 5 NTU",
    },
}

NON_POTABLE_MESSAGE = "NON-POTABLE – NOT SUITABLE FOR DRINKING"
SCREENING_PASSED_MESSAGE = (
    "SCREENING PASSED – Laboratory and microbial testing required to confirm drinking-water safety."
)
SCREENING_DISCLAIMER = (
    "These are project screening thresholds, not a complete certified drinking-water safety standard."
)
CONFLICT_WARNING_MESSAGE = (
    "Warning: The model prediction conflicts with the parameter-based screening. "
    "The input values are outside the model's reliable training range."
)


# ============================================================
# WEIGHTED ARITHMETIC WQI (Brown et al., 1972)
# ============================================================
# Standard permissible limits (S_i) aligned with project screening references:
#   W_i = K / S_i,  where K = 1 / sum(1 / S_i)
#   Q_i = 100 * |V_i - V_i0| / |S_i - V_i0|
# Ideal values (V_i0): pH=7.0, DO=14.6 mg/L, all pollutants=0.0
# For pH < 7.0, lower limit 6.5 is used so both 6.5 and 8.5 map to Q_pH = 100.

WAWQI_STANDARDS = {
    "pH": 8.5,
    "Dissolved Oxygen (DO)": 5.0,
    "Biochemical Oxygen Demand (BOD)": 3.0,
    "Chemical Oxygen Demand (COD)": 10.0,
    "Total Dissolved Solids (TDS)": 500.0,
    "Electrical Conductivity (EC)": 1500.0,
    "Nitrate Nitrogen (NO3-N)": 10.0,
    "Turbidity": 5.0,
}

_WAWQI_K = 1.0 / sum(1.0 / s for s in WAWQI_STANDARDS.values())
WAWQI_WEIGHTS = {f: _WAWQI_K / s for f, s in WAWQI_STANDARDS.items()}


def calculate_wawqi(values: dict) -> float | None:
    """
    Compute the Weighted Arithmetic Water Quality Index (WAWQI) from the
    8 water-quality parameters. Returns None if any required value is missing.
    """
    total_weighted = 0.0
    total_weight = 0.0

    for feature in FEATURES:
        raw = values.get(feature)
        if raw is None or raw == "":
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if val != val:  # NaN check
            return None

        std = WAWQI_STANDARDS[feature]
        weight = WAWQI_WEIGHTS[feature]

        if feature == "pH":
            if val >= 7.0:
                q_i = 100.0 * (val - 7.0) / (8.5 - 7.0)
            else:
                q_i = 100.0 * (7.0 - val) / (7.0 - 6.5)
        elif feature == "Dissolved Oxygen (DO)":
            q_i = 100.0 * max(0.0, (14.6 - val) / (14.6 - 5.0))
        else:
            q_i = 100.0 * max(0.0, val / std)

        total_weighted += weight * q_i
        total_weight += weight

    if total_weight == 0:
        return None
    return round(total_weighted / total_weight, 4)


def wawqi_status(wqi: float) -> str:
    """
    Standard Brown et al. (1972) WAWQI classification scale:
      0–25   : Excellent
      26–50  : Good
      51–75  : Poor
      76–100 : Very Poor
      >100   : Unsuitable for Drinking
    """
    if wqi <= 25:
        return "Excellent"
    if wqi <= 50:
        return "Good"
    if wqi <= 75:
        return "Poor"
    if wqi <= 100:
        return "Very Poor"
    return "Unsuitable for Drinking"


# ============================================================
# RULE-BASED POTABILITY SCREENING
# ============================================================

def screen_potability(values: dict) -> dict:
    """
    Evaluate all 8 water-quality parameters against the project screening
    thresholds independently of any machine learning model.
    """
    analysis = []
    failed_parameters = []

    for feature in FEATURES:
        rule = SCREENING_THRESHOLDS[feature]
        raw = values.get(feature)

        val = None
        if raw is not None and raw != "":
            try:
                parsed = float(raw)
                if parsed == parsed:  # not NaN
                    val = parsed
            except (TypeError, ValueError):
                val = None

        if val is None:
            status = "Missing"
            failed_parameters.append(feature)
        elif rule["min"] is not None and val < rule["min"]:
            status = "Low"
            failed_parameters.append(feature)
        elif rule["max"] is not None and val > rule["max"]:
            status = "High"
            failed_parameters.append(feature)
        else:
            status = "Normal"

        analysis.append({
            "parameter": feature,
            "value": round(val, 4) if val is not None else None,
            "unit": rule["unit"],
            "threshold": rule["label"],
            "status": status,
        })

    passed = len(failed_parameters) == 0
    return {
        "screening_passed": passed,
        "screening_label": 1 if passed else 0,
        "screening_result": SCREENING_PASSED_MESSAGE if passed else NON_POTABLE_MESSAGE,
        "parameter_analysis": analysis,
        "failed_parameters": failed_parameters,
        "failed_count": len(failed_parameters),
        "disclaimer": SCREENING_DISCLAIMER,
    }


# ============================================================
# OUT-OF-DISTRIBUTION (TRAINING RANGE) DETECTION
# ============================================================

def check_training_range(values: dict, training_ranges: dict | None) -> dict:
    """
    Detect parameters outside the training dataset's [min, max] range.
    """
    if not training_ranges:
        return {
            "has_ood": False,
            "ood_count": 0,
            "ood_parameters": [],
            "reliability_warning": None,
        }

    ood_params = []
    for feature in FEATURES:
        bounds = training_ranges.get(feature)
        if not bounds:
            continue
        raw = values.get(feature)
        if raw is None or raw == "":
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if val != val:
            continue

        train_min = float(bounds["min"])
        train_max = float(bounds["max"])
        if val < train_min:
            ood_params.append({
                "parameter": feature,
                "value": round(val, 4),
                "train_min": round(train_min, 4),
                "train_max": round(train_max, 4),
                "direction": "below_min",
            })
        elif val > train_max:
            ood_params.append({
                "parameter": feature,
                "value": round(val, 4),
                "train_min": round(train_min, 4),
                "train_max": round(train_max, 4),
                "direction": "above_max",
            })

    has_ood = len(ood_params) > 0
    warning = None
    if has_ood:
        details = ", ".join(
            f"{p['parameter']} (entered: {p['value']}, training range: {p['train_min']}–{p['train_max']})"
            for p in ood_params
        )
        warning = (
            f"Model Reliability Warning: {len(ood_params)} of {len(FEATURES)} input parameters "
            f"are outside the model's training range: {details}. "
            f"Tree-based models such as Random Forest cannot reliably extrapolate beyond observed training bounds."
        )

    return {
        "has_ood": has_ood,
        "ood_count": len(ood_params),
        "ood_parameters": ood_params,
        "reliability_warning": warning,
    }


def check_conflict_warning(
    wqi_status_label: str | None,
    screening_passed: bool,
    has_ood: bool,
) -> str | None:
    """
    Return the conflict warning when the ML model predicts Excellent
    while rule-based screening indicates NON-POTABLE.
    """
    if not screening_passed and (wqi_status_label or "").strip().lower() == "excellent":
        return CONFLICT_WARNING_MESSAGE
    return None

