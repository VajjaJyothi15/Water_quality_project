
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("WARNING: XGBoost is not installed.")
    print("Install it using: pip install xgboost")


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "sample_dataset.xlsx"

MODEL_DIR = ROOT / "backend" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

WQI_DIR = MODEL_DIR / "wqi"
POT_DIR = MODEL_DIR / "potability"

WQI_DIR.mkdir(parents=True, exist_ok=True)
POT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "pH",
    "Dissolved Oxygen (DO)",
    "Biochemical Oxygen Demand (BOD)",
    "Chemical Oxygen Demand (COD)",
    "Total Dissolved Solids (TDS)",
    "Electrical Conductivity (EC)",
    "Nitrate Nitrogen (NO3-N)",
    "Turbidity"
]

WQI_TARGET = "Water Quality Index (WQI)"
POT_TARGET = "Potability Label"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("AQUATRACE - MODEL TRAINING")
print("=" * 70)

print("\nLoading dataset:")
print(DATA)

df = pd.read_excel(DATA)

print("\nDataset shape:", df.shape)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = FEATURES + [
    WQI_TARGET,
    POT_TARGET
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "The following required columns are missing from the training dataset:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# PREPARE FEATURES AND TARGETS
# ============================================================

X = df[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

y_wqi = pd.to_numeric(
    df[WQI_TARGET],
    errors="coerce"
)

y_pot = pd.to_numeric(
    df[POT_TARGET],
    errors="coerce"
)


# ============================================================
# REMOVE INVALID TRAINING ROWS
# ============================================================

valid = (
    X.notna().all(axis=1)
    & y_wqi.notna()
    & y_pot.notna()
)

X = X.loc[valid].reset_index(drop=True)
y_wqi = y_wqi.loc[valid].reset_index(drop=True)
y_pot = y_pot.loc[valid].astype(int).reset_index(drop=True)

print("\nValid training rows:", len(X))

if len(X) < 10:
    raise ValueError(
        "Not enough valid rows to train the models."
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

idx = np.arange(len(X))

train_idx, test_idx = train_test_split(
    idx,
    test_size=0.20,
    random_state=42,
    stratify=y_pot
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_wqi_train = y_wqi.iloc[train_idx]
y_wqi_test = y_wqi.iloc[test_idx]

y_pot_train = y_pot.iloc[train_idx]
y_pot_test = y_pot.iloc[test_idx]

print("\nTraining rows:", len(X_train))
print("Testing rows :", len(X_test))


# ============================================================
# PREPROCESSING
# ============================================================

def make_preprocessor():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])


# ============================================================
# WQI MODELS
# ============================================================

wqi_models = {

    "Linear Regression": LinearRegression(),

    "SVR": SVR(
        kernel="rbf",
        C=100,
        gamma="scale"
    ),

    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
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
        n_jobs=-1
    )


# ============================================================
# POTABILITY MODELS
# ============================================================

pot_models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "SVM": SVC(
        kernel="rbf",
        C=10,
        probability=True,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting Classifier": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


if XGBOOST_AVAILABLE:

    pot_models["XGBoost Classifier"] = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )


# ============================================================
# METRICS STORAGE
# ============================================================

metrics = {

    "dataset": {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "features": FEATURES,
        "wqi_target": WQI_TARGET,
        "potability_target": POT_TARGET
    },

    "wqi_regression": {},

    "potability_classification": {},

    "best_models": {}
}


# ============================================================
# TRAIN WQI MODELS
# ============================================================

print("\n")
print("=" * 70)
print("WQI REGRESSION MODELS")
print("=" * 70)

best_wqi_r2 = -np.inf
best_wqi_name = None

for name, model in wqi_models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        (
            "preprocess",
            make_preprocessor()
        ),
        (
            "model",
            model
        )
    ])

    pipeline.fit(
        X_train,
        y_wqi_train
    )

    predictions = pipeline.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_wqi_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_wqi_test,
            predictions
        )
    )

    r2 = r2_score(
        y_wqi_test,
        predictions
    )

    metrics["wqi_regression"][name] = {

        "MAE": float(mae),

        "RMSE": float(rmse),

        "R2": float(r2)

    }

    print(
        f"MAE  : {mae:.4f}\n"
        f"RMSE : {rmse:.4f}\n"
        f"R2   : {r2:.4f}"
    )

    if r2 > best_wqi_r2:

        best_wqi_r2 = r2
        best_wqi_name = name


# ============================================================
# TRAIN FINAL WQI MODELS ON ALL DATA
# ============================================================

print("\n")
print("=" * 70)
print("SAVING FINAL WQI MODELS")
print("=" * 70)

for name, model in wqi_models.items():

    pipeline = Pipeline([
        (
            "preprocess",
            make_preprocessor()
        ),
        (
            "model",
            model
        )
    ])

    pipeline.fit(
        X,
        y_wqi
    )

    filename = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + ".joblib"
    )

    joblib.dump(
        pipeline,
        WQI_DIR / filename
    )

    print("Saved:", filename)


# ============================================================
# TRAIN POTABILITY MODELS
# ============================================================

print("\n")
print("=" * 70)
print("POTABILITY CLASSIFICATION MODELS")
print("=" * 70)

best_pot_f1 = -np.inf
best_pot_name = None

for name, model in pot_models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        (
            "preprocess",
            make_preprocessor()
        ),
        (
            "model",
            model
        )
    ])

    pipeline.fit(
        X_train,
        y_pot_train
    )

    predictions = pipeline.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_pot_test,
        predictions
    )

    precision = precision_score(
        y_pot_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_pot_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_pot_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    metrics["potability_classification"][name] = {

        "accuracy": float(accuracy),

        "precision_weighted": float(precision),

        "recall_weighted": float(recall),

        "f1_weighted": float(f1)

    }

    print(
        f"Accuracy : {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall   : {recall:.4f}\n"
        f"F1       : {f1:.4f}"
    )

    if f1 > best_pot_f1:

        best_pot_f1 = f1
        best_pot_name = name


# ============================================================
# TRAIN FINAL POTABILITY MODELS ON ALL DATA
# ============================================================

print("\n")
print("=" * 70)
print("SAVING FINAL POTABILITY MODELS")
print("=" * 70)

for name, model in pot_models.items():

    pipeline = Pipeline([
        (
            "preprocess",
            make_preprocessor()
        ),
        (
            "model",
            model
        )
    ])

    pipeline.fit(
        X,
        y_pot
    )

    filename = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + ".joblib"
    )

    joblib.dump(
        pipeline,
        POT_DIR / filename
    )

    print("Saved:", filename)


# ============================================================
# SAVE BACKWARD-COMPATIBLE BEST MODELS
# ============================================================

print("\n")
print("=" * 70)
print("SAVING AQUATRACE DEFAULT MODELS")
print("=" * 70)


# ------------------------------------------------------------
# BEST WQI
# ------------------------------------------------------------

best_wqi_pipeline = Pipeline([
    (
        "preprocess",
        make_preprocessor()
    ),
    (
        "model",
        wqi_models[best_wqi_name]
    )
])

best_wqi_pipeline.fit(
    X,
    y_wqi
)

joblib.dump(
    best_wqi_pipeline,
    MODEL_DIR / "wqi_model.joblib"
)

print(
    "Default WQI model:",
    best_wqi_name
)


# ------------------------------------------------------------
# BEST POTABILITY
# ------------------------------------------------------------

best_pot_pipeline = Pipeline([
    (
        "preprocess",
        make_preprocessor()
    ),
    (
        "model",
        pot_models[best_pot_name]
    )
])

best_pot_pipeline.fit(
    X,
    y_pot
)

joblib.dump(
    best_pot_pipeline,
    MODEL_DIR / "potability_model.joblib"
)

print(
    "Default Potability model:",
    best_pot_name
)


# ============================================================
# SAVE PREPROCESSING INFORMATION
# ============================================================

preprocessing_info = {

    "features": FEATURES,

    "imputation": "median",

    "scaling": "StandardScaler",

    "random_state": 42,

    "train_test_split": 0.20,

    "xgboost_available": XGBOOST_AVAILABLE

}

joblib.dump(
    preprocessing_info,
    MODEL_DIR / "preprocessing.joblib"
)


# ============================================================
# SAVE MODEL INFORMATION
# ============================================================

model_info = {
    "project": "AquaTrace",

    "wqi_models": list(metrics["wqi_regression"].keys()),
    "potability_models": list(metrics["potability_classification"].keys()),

    "best_wqi_model": best_wqi_name,
    "best_potability_model": best_pot_name,

    "features": FEATURES,

    "preprocessing": {
        "imputation": "median",
        "scaling": "StandardScaler"
    },

    "evaluation": {
        "test_size": 0.20,
        "random_state": 42,
        "wqi_selection_metric": "R2",
        "potability_selection_metric": "F1 weighted"
    },

    # ADD THIS
    "metrics": {
        "wqi_regression": metrics["wqi_regression"],
        "potability_classification": metrics["potability_classification"]
    }
}
# ============================================================
# SAVE BEST MODELS IN METRICS
# ============================================================

metrics["best_models"] = {

    "wqi":
        best_wqi_name,

    "potability":
        best_pot_name

}


# ============================================================
# SAVE METRICS JSON
# ============================================================

metrics_path = MODEL_DIR / "metrics.json"

metrics_path.write_text(
    json.dumps(
        metrics,
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# SAVE MODEL INFO JSON
# ============================================================

model_info_path = MODEL_DIR / "model_info.json"

model_info_path.write_text(
    json.dumps(
        model_info,
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("AQUATRACE TRAINING COMPLETED")
print("=" * 70)

print("\nWQI Models:")

for model in metrics["wqi_regression"]:

    print("  [+]", model)


print("\nPotability Models:")

for model in metrics["potability_classification"]:

    print("  [+]", model)


print("\nBest WQI Model:")

print("  [*]", best_wqi_name)


print("\nBest Potability Model:")

print("  [*]", best_pot_name)


print("\nModels saved in:")

print(MODEL_DIR)


print("\nMetrics saved in:")

print(metrics_path)


print("\nModel information saved in:")

print(model_info_path)


print("\nTraining completed successfully.")

