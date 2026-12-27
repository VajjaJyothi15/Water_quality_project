"""
Generate a documented corrected dataset (data/corrected_dataset.xlsx) using
the Weighted Arithmetic Water Quality Index (WAWQI, Brown et al., 1972)
WITHOUT overwriting the original data/sample_dataset.xlsx, save exact training
feature bounds (backend/models/training_ranges.json) for OOD detection, and
retrain the WQI regression models cleanly.

Note on Potability Label:
  All 200 rows in the original dataset fail at least one of the 8 project
  drinking-water screening thresholds (0/200 pass), and the original
  Potability Label is uncorrelated with both features (|r| <= 0.127) and WQI
  (r = 0.036). Because a single-class target cannot train a binary classifier
  without fabricating synthetic rows, the existing potability classifier
  artifacts are preserved unchanged and independent rule-based screening is
  applied during prediction.
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import FEATURES, POTABILITY_TARGET, WQI_TARGET
from backend.utils.screening import (
    WAWQI_STANDARDS,
    WAWQI_WEIGHTS,
    calculate_wawqi,
    screen_potability,
    wawqi_status,
)

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

RAW_DATA = ROOT / "data" / "sample_dataset.xlsx"
CORRECTED_DATA = ROOT / "data" / "corrected_dataset.xlsx"
MODEL_DIR = ROOT / "backend" / "models"
WQI_DIR = MODEL_DIR / "wqi"
WQI_DIR.mkdir(parents=True, exist_ok=True)


def make_preprocessor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def main():
    print("=" * 70)
    print("AQUATRACE - WAWQI TARGET CORRECTION & WQI MODEL RETRAINING")
    print("=" * 70)
    print(f"Reading original dataset (read-only): {RAW_DATA}")

    df = pd.read_excel(RAW_DATA)
    print(f"Original shape: {df.shape}")

    # Preserve original target columns without mutating sample_dataset.xlsx
    corrected = df.copy()
    corrected["Original Water Quality Index (WQI)"] = df[WQI_TARGET]
    corrected["Original Water Quality Class"] = df["Water Quality Class"]
    corrected["Original Potability Label"] = df[POTABILITY_TARGET]

    # Compute scientifically documented WAWQI target and screening labels
    wawqi_values = []
    wawqi_classes = []
    screening_labels = []
    failed_params_col = []

    for _, row in df.iterrows():
        values = {f: row[f] for f in FEATURES}
        w = calculate_wawqi(values)
        s = screen_potability(values)
        wawqi_values.append(w)
        wawqi_classes.append(wawqi_status(w) if w is not None else "Unavailable")
        screening_labels.append(s["screening_label"])
        failed_params_col.append(", ".join(s["failed_parameters"]))

    corrected[WQI_TARGET] = wawqi_values
    corrected["Water Quality Class"] = wawqi_classes
    corrected["Screening Potability Label"] = screening_labels
    corrected["Failed Screening Parameters"] = failed_params_col

    corrected.to_excel(CORRECTED_DATA, index=False)
    print(f"Saved documented corrected dataset: {CORRECTED_DATA}")
    print(f"WAWQI range: [{min(wawqi_values):.2f}, {max(wawqi_values):.2f}]")
    print("WAWQI class distribution:", pd.Series(wawqi_classes).value_counts().to_dict())
    print(f"Rows passing all 8 screening thresholds: {sum(screening_labels)}/{len(screening_labels)}")

    # Save exact feature training ranges for out-of-distribution detection
    X = corrected[FEATURES].apply(pd.to_numeric, errors="coerce")
    y_wqi = pd.to_numeric(corrected[WQI_TARGET], errors="coerce")
    valid = X.notna().all(axis=1) & y_wqi.notna()
    X = X.loc[valid].reset_index(drop=True)
    y_wqi = y_wqi.loc[valid].reset_index(drop=True)

    training_ranges = {
        f: {
            "min": float(X[f].min()),
            "max": float(X[f].max()),
            "mean": float(X[f].mean()),
            "median": float(X[f].median()),
        }
        for f in FEATURES
    }
    ranges_path = MODEL_DIR / "training_ranges.json"
    ranges_path.write_text(json.dumps(training_ranges, indent=2), encoding="utf-8")
    print(f"Saved training ranges: {ranges_path}")

    # Load existing metrics & model_info to preserve potability classifier metrics
    metrics_path = MODEL_DIR / "metrics.json"
    info_path = MODEL_DIR / "model_info.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    model_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    existing_pot_metrics = metrics.get("potability_classification", {})
    existing_best_pot = (
        metrics.get("best_models", {}).get("potability")
        or model_info.get("best_potability_model", "Decision Tree")
    )

    # Split BEFORE fitting preprocessing/models
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_wqi, test_size=0.20, random_state=42
    )

    wqi_models = {
        "Linear Regression": LinearRegression(),
        "SVR": SVR(kernel="rbf", C=100, gamma="scale"),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }
    if XGBOOST_AVAILABLE:
        wqi_models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )

    new_wqi_metrics = {}
    best_r2 = -np.inf
    best_wqi_name = None

    print("\n--- Held-out 20% Evaluation (WAWQI target) ---")
    for name, model in wqi_models.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        new_wqi_metrics[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        print(f"  {name}: R2={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")
        if r2 > best_r2:
            best_r2 = r2
            best_wqi_name = name

    # Preserve XGBoost metric note if not installed
    if not XGBOOST_AVAILABLE and "XGBoost Regressor" in metrics.get("wqi_regression", {}):
        print("  [NOTE] xgboost not installed; existing XGBoost Regressor file was not retrained.")

    # Refit final WQI pipelines on all 200 validated rows
    print("\n--- Saving Retrained WQI Models ---")
    best_pipe = None
    for name, model in wqi_models.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", model)])
        pipe.fit(X, y_wqi)
        fname = name.lower().replace(" ", "_").replace("-", "_") + ".joblib"
        joblib.dump(pipe, WQI_DIR / fname)
        print(f"  Saved: {WQI_DIR / fname}")
        if name == best_wqi_name:
            best_pipe = pipe

    joblib.dump(best_pipe, MODEL_DIR / "wqi_model.joblib")
    print(f"  Saved default WQI model ({best_wqi_name}): {MODEL_DIR / 'wqi_model.joblib'}")

    # Update metrics.json and model_info.json
    metrics["dataset"] = {
        "source_file": "data/sample_dataset.xlsx",
        "corrected_file": "data/corrected_dataset.xlsx",
        "rows": int(len(corrected)),
        "columns": int(len(corrected.columns)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "features": FEATURES,
        "wqi_target": WQI_TARGET,
        "wqi_method": "Weighted Arithmetic WQI (Brown et al., 1972) using project screening thresholds",
        "wqi_scale": "0–25 Excellent, 26–50 Good, 51–75 Poor, 76–100 Very Poor, >100 Unsuitable for Drinking",
        "potability_target": POTABILITY_TARGET,
        "screening_passed_rows": int(sum(screening_labels)),
        "potability_note": (
            "0/200 original rows pass all 8 drinking-water screening thresholds; "
            "original Potability Label is uncorrelated with features/WQI. "
            "Existing potability classifiers are preserved unchanged and independent "
            "rule-based screening is applied at prediction time."
        ),
    }
    metrics["wqi_regression"] = new_wqi_metrics
    metrics["potability_classification"] = existing_pot_metrics
    metrics["best_models"] = {
        "wqi": best_wqi_name,
        "potability": existing_best_pot,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    model_info["wqi_models"] = list(new_wqi_metrics.keys())
    model_info["best_wqi_model"] = best_wqi_name
    model_info["features"] = FEATURES
    model_info["wqi_method"] = "Weighted Arithmetic WQI (Brown et al., 1972)"
    model_info["wqi_standards"] = WAWQI_STANDARDS
    model_info["wqi_weights"] = {k: round(v, 6) for k, v in WAWQI_WEIGHTS.items()}
    model_info["metrics"] = {
        "wqi_regression": new_wqi_metrics,
        "potability_classification": existing_pot_metrics,
    }
    info_path.write_text(json.dumps(model_info, indent=2), encoding="utf-8")
    print(f"Updated: {metrics_path} and {info_path}")
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()

