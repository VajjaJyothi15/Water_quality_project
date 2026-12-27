import numpy as np
import pandas as pd

from backend.utils.preprocessing import prepare_features
from backend.utils.model_loader import (
    get_wqi_model,
    get_potability_model,
    get_all_wqi_models,
    get_all_potability_models,
    get_training_ranges,
)
from backend.utils.screening import (
    calculate_wawqi,
    check_conflict_warning,
    check_training_range,
    screen_potability,
    wawqi_status,
)


# ============================================================
# WQI STATUS
# ============================================================

def wqi_status(wqi: float) -> str:
    return wawqi_status(wqi)


# ============================================================
# SAFE VALUE CONVERSION
# ============================================================

def safe_float(value):
    try:
        value = float(value)

        if np.isnan(value) or np.isinf(value):
            return None

        return value

    except (TypeError, ValueError):
        return None


def _predicted_class_confidence(model_obj, X, pred_values):
    """
    Return confidence (%) for each predicted class using predict_proba.
    """
    if not hasattr(model_obj, "predict_proba"):
        return [None] * len(pred_values)
    try:
        probs = model_obj.predict_proba(X)
        classes = list(getattr(model_obj, "classes_", []))
        confidences = []
        for idx, pred in enumerate(pred_values):
            if classes and pred in classes:
                class_idx = classes.index(pred)
                confidences.append(round(float(probs[idx][class_idx]) * 100, 2))
            else:
                confidences.append(round(float(np.max(probs[idx])) * 100, 2))
        return confidences
    except Exception:
        return [None] * len(pred_values)


def _potability_label(value) -> str:
    if value == 1:
        return "Potable Water"
    if value == 0:
        return "Non-Potable Water"
    return "Unavailable"


# ============================================================
# ALL MODEL PREDICTIONS
# ============================================================

def predict_all_models(df: pd.DataFrame) -> dict:
    """
    Run all trained WQI and potability models.

    Returns:
        Dictionary containing predictions from every model.
    """

    X = prepare_features(df)

    # At least one usable value must exist
    valid = X.notna().any(axis=1)

    if not valid.any():
        raise ValueError(
            "No row contains usable numeric water-quality values."
        )

    # --------------------------------------------------------
    # WQI REGRESSION
    # --------------------------------------------------------

    wqi_models = get_all_wqi_models()

    wqi_predictions = {}
    wqi_model_rows = []

    for model_name, model in wqi_models.items():

        try:
            predictions = model.predict(X)

            predictions = [
                safe_float(value)
                for value in predictions
            ]

            wqi_predictions[model_name] = predictions

            for index, value in enumerate(predictions):
                wqi_model_rows.append({
                    "Model": model_name,
                    "Row": index + 1,
                    "Predicted WQI": value,
                    "WQI Status": (
                        wqi_status(value)
                        if value is not None
                        else "Unavailable"
                    )
                })

        except Exception as exc:

            print(
                f"Warning: WQI model '{model_name}' "
                f"prediction failed: {exc}"
            )

    # --------------------------------------------------------
    # POTABILITY CLASSIFICATION
    # --------------------------------------------------------

    pot_models = get_all_potability_models()

    pot_predictions = {}
    pot_model_rows = []

    for model_name, model in pot_models.items():

        try:
            predictions = model.predict(X)

            clean_predictions = []

            for value in predictions:
                try:
                    clean_predictions.append(int(value))
                except (TypeError, ValueError):
                    clean_predictions.append(None)

            pot_predictions[model_name] = clean_predictions

            # Confidence for the predicted class
            confidences = _predicted_class_confidence(model, X, clean_predictions)

            for index, value in enumerate(clean_predictions):

                pot_model_rows.append({
                    "Model": model_name,
                    "Row": index + 1,
                    "Predicted Potability": value,
                    "Potability Status": _potability_label(value),
                    "Confidence": confidences[index]
                })

        except Exception as exc:

            print(
                f"Warning: Potability model '{model_name}' "
                f"prediction failed: {exc}"
            )

    return {
        "wqi_predictions": wqi_predictions,
        "potability_predictions": pot_predictions,
        "wqi_model_rows": wqi_model_rows,
        "potability_model_rows": pot_model_rows,
    }


def resolve_model(model_name: str = None):
    """
    Determine if model_name corresponds to WQI regression,
    potability classification, or dual prediction.
    """
    if not model_name:
        return "default", None, None

    clean_name = str(model_name).strip()
    all_wqi = get_all_wqi_models()
    all_pot = get_all_potability_models()

    # Exact match in WQI
    if clean_name in all_wqi:
        return "wqi", clean_name, all_wqi[clean_name]

    # Exact match in Potability
    if clean_name in all_pot:
        return "potability", clean_name, all_pot[clean_name]

    # Case-insensitive match in WQI
    for k, v in all_wqi.items():
        if clean_name.lower() == k.lower():
            return "wqi", k, v

    # Case-insensitive match in Potability
    for k, v in all_pot.items():
        if clean_name.lower() == k.lower():
            return "potability", k, v

    # Model family matches
    low = clean_name.lower()
    if "random forest" in low:
        if "regressor" in low and "Random Forest Regressor" in all_wqi:
            return "wqi", "Random Forest Regressor", all_wqi["Random Forest Regressor"]
        if "classifier" in low and "Random Forest Classifier" in all_pot:
            return "potability", "Random Forest Classifier", all_pot["Random Forest Classifier"]
        return "dual", "Random Forest", ("Random Forest Regressor", "Random Forest Classifier")

    if "xgboost" in low:
        if "regressor" in low:
            if "XGBoost Regressor" in all_wqi:
                return "wqi", "XGBoost Regressor", all_wqi["XGBoost Regressor"]
            raise ValueError("XGBoost Regressor is unavailable because the 'xgboost' package is not installed.")
        if "classifier" in low:
            if "XGBoost Classifier" in all_pot:
                return "potability", "XGBoost Classifier", all_pot["XGBoost Classifier"]
            raise ValueError("XGBoost Classifier is unavailable because the 'xgboost' package is not installed.")
        if "XGBoost Regressor" in all_wqi and "XGBoost Classifier" in all_pot:
            return "dual", "XGBoost", ("XGBoost Regressor", "XGBoost Classifier")
        raise ValueError("XGBoost models are unavailable because the 'xgboost' package is not installed.")

    if low in ("svr", "support vector regressor") and "SVR" in all_wqi:
        return "wqi", "SVR", all_wqi["SVR"]

    if low in ("svm", "svc", "support vector classifier") and "SVM" in all_pot:
        return "potability", "SVM", all_pot["SVM"]

    if "linear" in low and "Linear Regression" in all_wqi:
        return "wqi", "Linear Regression", all_wqi["Linear Regression"]

    if "logistic" in low and "Logistic Regression" in all_pot:
        return "potability", "Logistic Regression", all_pot["Logistic Regression"]

    if "decision tree" in low and "Decision Tree" in all_pot:
        return "potability", "Decision Tree", all_pot["Decision Tree"]

    if "gradient boosting" in low and "Gradient Boosting Classifier" in all_pot:
        return "potability", "Gradient Boosting Classifier", all_pot["Gradient Boosting Classifier"]

    return "default", None, None


# ============================================================
# MAIN DATAFRAME PREDICTION
# ============================================================

def predict_dataframe(df: pd.DataFrame, model_name: str = None) -> pd.DataFrame:
    """
    Predict water quality using a single selected model or default models.
    """
    X = prepare_features(df)

    valid = X.notna().any(axis=1)
    if not valid.any():
        raise ValueError("No row contains usable numeric water-quality values.")

    result = df.copy()
    mode, resolved_name, model_obj = resolve_model(model_name)
    all_wqi = get_all_wqi_models()
    all_pot = get_all_potability_models()

    if mode == "wqi":
        wqi = model_obj.predict(X)
        result["Predicted WQI"] = [round(float(value), 4) for value in wqi]
        result["Predicted WQI Status"] = [wqi_status(float(value)) for value in wqi]
        result["Selected Model"] = resolved_name

    elif mode == "potability":
        pot = [int(value) for value in model_obj.predict(X)]
        result["Predicted Potability"] = pot
        result["Potability Status"] = [_potability_label(value) for value in pot]
        confidences = _predicted_class_confidence(model_obj, X, pot)
        result["Potability Confidence"] = [c if c is not None else np.nan for c in confidences]
        result["Selected Model"] = resolved_name

    elif mode == "dual":
        wqi_name, pot_name = model_obj
        wqi_m = all_wqi.get(wqi_name, get_wqi_model())
        pot_m = all_pot.get(pot_name, get_potability_model())

        wqi = wqi_m.predict(X)
        result["Predicted WQI"] = [round(float(value), 4) for value in wqi]
        result["Predicted WQI Status"] = [wqi_status(float(value)) for value in wqi]

        pot = [int(value) for value in pot_m.predict(X)]
        result["Predicted Potability"] = pot
        result["Potability Status"] = [_potability_label(value) for value in pot]
        confidences = _predicted_class_confidence(pot_m, X, pot)
        result["Potability Confidence"] = [c if c is not None else np.nan for c in confidences]
        result["Selected Model"] = resolved_name

    else:
        # Default fallback
        best_wqi_model = get_wqi_model()
        wqi = best_wqi_model.predict(X)
        result["Predicted WQI"] = [round(float(value), 4) for value in wqi]
        result["Predicted WQI Status"] = [wqi_status(float(value)) for value in wqi]

        best_pot_model = get_potability_model()
        pot = [int(value) for value in best_pot_model.predict(X)]
        result["Predicted Potability"] = pot
        result["Potability Status"] = [_potability_label(value) for value in pot]
        confidences = _predicted_class_confidence(best_pot_model, X, pot)
        result["Potability Confidence"] = [c if c is not None else np.nan for c in confidences]
        result["Selected Model"] = "Best Models"

    # Independent rule-based screening, WAWQI reference, and OOD reliability checks
    training_ranges = get_training_ranges()
    calc_wqis = []
    calc_statuses = []
    screening_results = []
    failed_params_list = []
    ood_params_list = []
    reliability_warnings = []
    conflict_warnings = []

    for i in range(len(X)):
        row_values = X.iloc[i].to_dict()
        cw = calculate_wawqi(row_values)
        cw_status = wawqi_status(cw) if cw is not None else "Unavailable"
        scr = screen_potability(row_values)
        ood = check_training_range(row_values, training_ranges)
        pred_wqi_stat = (
            result["Predicted WQI Status"].iloc[i]
            if "Predicted WQI Status" in result.columns
            else None
        )
        conflict = check_conflict_warning(pred_wqi_stat, scr["screening_passed"], ood["has_ood"])

        calc_wqis.append(cw)
        calc_statuses.append(cw_status)
        screening_results.append(scr["screening_result"])
        failed_params_list.append(", ".join(scr["failed_parameters"]))
        ood_params_list.append(", ".join(p["parameter"] for p in ood["ood_parameters"]))
        reliability_warnings.append(ood["reliability_warning"] or "")
        conflict_warnings.append(conflict or "")

    result["Calculated WQI"] = calc_wqis
    result["Calculated WQI Status"] = calc_statuses
    result["Potability Screening Result"] = screening_results
    result["Failed Parameters"] = failed_params_list
    result["Out-of-Range Parameters"] = ood_params_list
    result["Model Reliability Warning"] = reliability_warnings
    result["Conflict Warning"] = conflict_warnings

    return result


# ============================================================
# SINGLE MANUAL PREDICTION
# ============================================================

def predict_one(payload: dict, model_name: str = None) -> dict:
    from backend.config import FEATURES

    if not model_name and "model" in payload:
        model_name = payload.get("model")

    row = {
        feature: payload.get(feature)
        for feature in FEATURES
    }

    df = pd.DataFrame([row])
    X = prepare_features(df)

    valid = X.notna().any(axis=1)
    if not valid.any():
        raise ValueError("No valid numeric water-quality features provided.")

    mode, resolved_name, model_obj = resolve_model(model_name)
    all_wqi = get_all_wqi_models()
    all_pot = get_all_potability_models()

    if mode == "wqi":
        wqi_val = round(float(model_obj.predict(X)[0]), 4)
        status = wqi_status(wqi_val)
        output = {
            "selected_model": resolved_name,
            "task": "wqi",
            "task_label": "Water Quality Index (WQI)",
            "Predicted WQI": wqi_val,
            "Predicted WQI Status": status,
            "wqi": wqi_val,
            "wqi_status": status,
        }

    elif mode == "potability":
        pot_val = int(model_obj.predict(X)[0])
        status = _potability_label(pot_val)
        confidence = _predicted_class_confidence(model_obj, X, [pot_val])[0]

        output = {
            "selected_model": resolved_name,
            "task": "potability",
            "task_label": "Water Potability",
            "Predicted Potability": pot_val,
            "Potability Status": status,
            "Potability Confidence": confidence,
            "potability": pot_val,
            "potability_status": status,
        }

    elif mode == "dual":
        wqi_name, pot_name = model_obj
        wqi_m = all_wqi.get(wqi_name, get_wqi_model())
        pot_m = all_pot.get(pot_name, get_potability_model())

        wqi_val = round(float(wqi_m.predict(X)[0]), 4)
        wqi_stat = wqi_status(wqi_val)

        pot_val = int(pot_m.predict(X)[0])
        pot_stat = _potability_label(pot_val)
        confidence = _predicted_class_confidence(pot_m, X, [pot_val])[0]

        output = {
            "selected_model": resolved_name,
            "task": "dual",
            "task_label": "WQI & Potability",
            "Predicted WQI": wqi_val,
            "Predicted WQI Status": wqi_stat,
            "Predicted Potability": pot_val,
            "Potability Status": pot_stat,
            "Potability Confidence": confidence,
            "wqi": wqi_val,
            "wqi_status": wqi_stat,
            "potability": pot_val,
            "potability_status": pot_stat,
        }

    else:
        best_wqi = get_wqi_model()
        best_pot = get_potability_model()

        wqi_val = round(float(best_wqi.predict(X)[0]), 4)
        wqi_stat = wqi_status(wqi_val)

        pot_val = int(best_pot.predict(X)[0])
        pot_stat = _potability_label(pot_val)
        confidence = _predicted_class_confidence(best_pot, X, [pot_val])[0]

        output = {
            "selected_model": "Best Models",
            "task": "dual",
            "task_label": "WQI & Potability",
            "Predicted WQI": wqi_val,
            "Predicted WQI Status": wqi_stat,
            "Predicted Potability": pot_val,
            "Potability Status": pot_stat,
            "Potability Confidence": confidence,
            "wqi": wqi_val,
            "wqi_status": wqi_stat,
            "potability": pot_val,
            "potability_status": pot_stat,
        }

    # Independent rule-based screening, WAWQI reference, and OOD reliability checks
    row_values = X.iloc[0].to_dict()
    cw = calculate_wawqi(row_values)
    screening = screen_potability(row_values)
    ood = check_training_range(row_values, get_training_ranges())
    conflict = check_conflict_warning(
        output.get("Predicted WQI Status"),
        screening["screening_passed"],
        ood["has_ood"],
    )

    output["Calculated WQI"] = cw
    output["Calculated WQI Status"] = wawqi_status(cw) if cw is not None else "Unavailable"
    output["calculated_wqi"] = cw
    output["calculated_wqi_status"] = output["Calculated WQI Status"]
    output["screening"] = screening
    output["potability_screening_result"] = screening["screening_result"]
    output["parameter_analysis"] = screening["parameter_analysis"]
    output["failed_parameters"] = screening["failed_parameters"]
    output["training_range_check"] = ood
    output["reliability_warning"] = ood["reliability_warning"]
    output["conflict_warning"] = conflict
    output["inputs"] = {f: (float(row_values[f]) if pd.notna(row_values[f]) else None) for f in FEATURES}

    return output