from pathlib import Path
import json
import joblib
print("[INFO] USING THIS MODEL_LOADER.PY")
print("[INFO] MODEL LOADER PATH:", __file__)


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "backend" / "models"


# ============================================================
# CACHE
# ============================================================

_WQI = None
_POT = None
_PRE = None
_METRICS = None
_MODEL_INFO = None
_TRAINING_RANGES = None

_WQI_MODELS = {}
_POT_MODELS = {}


# ============================================================
# DEFAULT / BEST MODELS
# ============================================================

def get_wqi_model():
    """
    Load the best WQI regression model.
    """
    global _WQI

    if _WQI is None:
        _WQI = joblib.load(MODEL_DIR / "wqi_model.joblib")

    return _WQI


def get_potability_model():
    """
    Load the best potability classification model.
    """
    global _POT

    if _POT is None:
        _POT = joblib.load(MODEL_DIR / "potability_model.joblib")

    return _POT


# ============================================================
# PREPROCESSING
# ============================================================

def get_preprocessing():
    """
    Load preprocessing information.
    """
    global _PRE

    if _PRE is None:
        _PRE = joblib.load(MODEL_DIR / "preprocessing.joblib")

    return _PRE


# ============================================================
# METRICS
# ============================================================

def get_metrics():
    """
    Load evaluation metrics for all models.
    """
    global _METRICS

    if _METRICS is None:
        metrics_file = MODEL_DIR / "metrics.json"

        if metrics_file.exists():
            with open(metrics_file, encoding="utf-8") as f:
                _METRICS = json.load(f)
        else:
            _METRICS = {}

    return _METRICS


# ============================================================
# MODEL INFORMATION
# ============================================================

def get_model_info():
    """
    Load model information such as best models
    and available model names.
    """
    global _MODEL_INFO

    if _MODEL_INFO is None:
        info_file = MODEL_DIR / "model_info.json"

        if info_file.exists():
            with open(info_file, encoding="utf-8") as f:
                _MODEL_INFO = json.load(f)
        else:
            _MODEL_INFO = {}

    return _MODEL_INFO


def get_training_ranges():
    """
    Load training dataset min/max ranges per feature for OOD detection.
    """
    global _TRAINING_RANGES

    if _TRAINING_RANGES is None:
        ranges_file = MODEL_DIR / "training_ranges.json"
        if ranges_file.exists():
            with open(ranges_file, encoding="utf-8") as f:
                _TRAINING_RANGES = json.load(f)
        else:
            _TRAINING_RANGES = {}

    return _TRAINING_RANGES


# ============================================================
# WQI REGRESSION MODELS
# ============================================================

WQI_MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "SVR": "svr.joblib",
    "Random Forest Regressor": "random_forest_regressor.joblib",
    "XGBoost Regressor": "xgboost_regressor.joblib",
}



# ============================================================
# WQI REGRESSION MODELS
# ============================================================

WQI_MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "SVR": "svr.joblib",
    "Random Forest Regressor": "random_forest_regressor.joblib",
    "XGBoost Regressor": "xgboost_regressor.joblib",
}


def get_all_wqi_models():
    """
    Load all WQI regression models.

    Returns:
        Dictionary containing successfully loaded models.
    """

    global _WQI_MODELS

    if not _WQI_MODELS:

        model_dir = MODEL_DIR / "wqi"

        print("\n========== WQI MODEL LOADING ==========")

        for model_name, filename in WQI_MODEL_FILES.items():

            model_path = model_dir / filename

            if not model_path.exists():
                print(f"[MISSING] {model_name}: FILE NOT FOUND")
                continue

            try:
                _WQI_MODELS[model_name] = joblib.load(model_path)
                print(f"[OK] {model_name}: LOADED")

            except Exception as exc:
                print(f"[FAILED] {model_name}: FAILED")
                print(f"   File: {model_path}")
                print(f"   Error: {exc}")

        print(
            f"WQI models loaded: "
            f"{len(_WQI_MODELS)}/{len(WQI_MODEL_FILES)}"
        )

    return _WQI_MODELS


# ============================================================
# POTABILITY CLASSIFICATION MODELS
# ============================================================

POT_MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest Classifier": "random_forest_classifier.joblib",
    "SVM": "svm.joblib",
    "Gradient Boosting Classifier": "gradient_boosting_classifier.joblib",
    "XGBoost Classifier": "xgboost_classifier.joblib",
}


def get_all_potability_models():
    """
    Load all potability classification models.

    Returns:
        Dictionary containing successfully loaded potability models.
    """

    global _POT_MODELS

    if not _POT_MODELS:

        model_dir = MODEL_DIR / "potability"

        print("\n======= POTABILITY MODEL LOADING =======")

        for model_name, filename in POT_MODEL_FILES.items():

            model_path = model_dir / filename

            if not model_path.exists():
                print(f"[MISSING] {model_name}: FILE NOT FOUND")
                continue

            try:
                _POT_MODELS[model_name] = joblib.load(model_path)
                print(f"[OK] {model_name}: LOADED")

            except Exception as exc:
                print(f"[FAILED] {model_name}: FAILED")
                print(f"   File: {model_path}")
                print(f"   Error: {exc}")

        print(
            f"Potability models loaded: "
            f"{len(_POT_MODELS)}/{len(POT_MODEL_FILES)}"
        )

    return _POT_MODELS

# ============================================================
# MODEL STATUS
# ============================================================

def get_available_models():
    """
    Return a simple list of all models available in AquaTrace.
    """

    return {
        "wqi_regression": list(get_all_wqi_models().keys()),
        "potability_classification": list(
            get_all_potability_models().keys()
        ),
    }