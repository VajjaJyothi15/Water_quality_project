import io
from pathlib import Path

import pandas as pd
from flask import Blueprint, jsonify, request, send_file

from backend.config import DATA_DIR, FEATURES

from backend.utils.dataset_validator import read_uploaded_dataset

from backend.utils.model_loader import (
    get_metrics,
    get_model_info,
    get_preprocessing,
    get_wqi_model,
    get_potability_model,
    get_all_wqi_models,
    get_all_potability_models,
    get_available_models,
    get_training_ranges,
)

from backend.utils.prediction import (
    predict_dataframe,
    predict_one,
    predict_all_models,
    wqi_status,
)
from backend.utils.screening import (
    SCREENING_THRESHOLDS,
    calculate_wawqi,
    check_conflict_warning,
    check_training_range,
    screen_potability,
    wawqi_status,
)


api = Blueprint(
    "api",
    __name__,
    url_prefix="/api"
)


RESULTS_CSV = DATA_DIR / "latest_results.csv"
RESULTS_XLSX = DATA_DIR / "latest_results.xlsx"


# =====================================================
# JSON SAFE VALUE CONVERSION
# =====================================================

def make_json_safe(value):

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    return value


def dataframe_to_json_records(df):

    safe_df = df.copy()

    safe_df = safe_df.replace(
        [float("inf"), float("-inf")],
        None
    )

    safe_df = safe_df.astype(object)

    safe_df = safe_df.where(
        pd.notna(safe_df),
        None
    )

    records = safe_df.to_dict(
        orient="records"
    )

    safe_records = []

    for row in records:

        safe_row = {}

        for key, value in row.items():

            safe_row[key] = make_json_safe(value)

        safe_records.append(safe_row)

    return safe_records


# =====================================================
# HEALTH CHECK
# =====================================================

@api.get("/health")
def health():

    try:

        get_wqi_model()
        get_potability_model()
        get_preprocessing()

        # Also test all new models
        wqi_models = get_all_wqi_models()
        pot_models = get_all_potability_models()

        return jsonify({

            "status": "ok",

            "models_loaded": True,

            "wqi_models_loaded":
                len(wqi_models),

            "potability_models_loaded":
                len(pot_models),

            "total_models_loaded":
                len(wqi_models) + len(pot_models),

            "message":
                "AquaTrace TEST 123 - NEW API IS RUNNING."

        })

    except Exception as exc:

        return jsonify({

            "status": "error",

            "models_loaded": False,

            "error":
                str(exc)

        }), 500


# =====================================================
# MODEL INFORMATION
# =====================================================

@api.get("/model-info")
def model_info():

    try:

        metrics = get_metrics()

        info = get_model_info()

        available_models = get_available_models()

        return jsonify({

            "wqi_models":
                available_models.get(
                    "wqi_regression",
                    []
                ),

            "potability_models":
                available_models.get(
                    "potability_classification",
                    []
                ),

            "best_wqi_model":
                info.get(
                    "best_wqi_model",
                    "Random Forest Regressor"
                ),

            "best_potability_model":
                info.get(
                    "best_potability_model",
                    "Random Forest Classifier"
                ),

            "preprocessing":
                "Median imputation + StandardScaler",

            "features":
                FEATURES,

            "metrics":
                metrics,

            "note":
                "Models are evaluated on a held-out 20% "
                "stratified test split and final deployment "
                "models are refit on all validated rows."

        })

    except Exception as exc:

        return jsonify({

            "error":
                str(exc)

        }), 500


# =====================================================
# DATASET INFORMATION
# =====================================================

@api.get("/dataset-info")
def dataset_info():

    try:

        path = DATA_DIR / "sample_dataset.xlsx"

        if not path.exists():

            return jsonify({

                "error":
                    "Sample dataset was not found."

            }), 404

        df = pd.read_excel(path)

        numeric = df.select_dtypes(
            include="number"
        )

        ranges = {}

        for column in FEATURES:

            if column in numeric.columns:

                series = numeric[column].dropna()

                if len(series) > 0:

                    ranges[column] = {

                        "min":
                            float(series.min()),

                        "max":
                            float(series.max())

                    }

        preview = dataframe_to_json_records(
            df.head(10)
        )

        return jsonify({

            "filename":
                path.name,

            "rows":
                int(len(df)),

            "columns":
                int(len(df.columns)),

            "column_names":
                df.columns.tolist(),

            "prediction_features":
                FEATURES,

            "feature_ranges":
                ranges,

            "preview":
                preview

        })

    except Exception as exc:

        return jsonify({

            "error":
                str(exc)

        }), 500


# =====================================================
# DOWNLOAD SAMPLE DATASET
# =====================================================

@api.get("/dataset/download")
def dataset_download():

    path = DATA_DIR / "sample_dataset.xlsx"

    if not path.exists():

        return jsonify({

            "error":
                "Sample dataset was not found."

        }), 404

    return send_file(

        path,

        as_attachment=True,

        download_name="sample_dataset.xlsx"

    )


# =====================================================
# MANUAL PREDICTION
# =====================================================

@api.post("/predict")
def predict():

    payload = request.get_json(
        silent=True
    )

    if not isinstance(payload, dict):

        return jsonify({

            "success": False,

            "error":
                "Request body must be a JSON object."

        }), 400

    missing = [

        feature

        for feature in FEATURES

        if feature not in payload

    ]

    if missing:

        return jsonify({

            "success": False,

            "error":
                "Missing prediction fields: "
                + str(missing)

        }), 400

    model_name = payload.get("model") or request.args.get("model")

    try:

        result = predict_one(
            payload,
            model_name=model_name
        )

        result = {

            key:
                make_json_safe(value)

            for key, value in result.items()

        }

        return jsonify({

            "success": True,

            "selected_model": result.get("selected_model", model_name),

            "prediction":
                result

        })

    except Exception as exc:

        return jsonify({

            "success": False,

            "error":
                str(exc)

        }), 400


# =====================================================
# CSV / EXCEL UPLOAD + PREDICTION
# =====================================================

@api.post("/upload-predict")
def upload_predict():

    if "file" not in request.files:

        return jsonify({

            "success": False,

            "error":
                "No file field was provided."

        }), 400

    uploaded = request.files["file"]

    if not uploaded.filename:

        return jsonify({

            "success": False,

            "error":
                "No filename was provided."

        }), 400

    temp_dir = DATA_DIR / "_uploads"

    temp_dir.mkdir(
        exist_ok=True
    )

    safe_name = (

        Path(uploaded.filename)
        .name
        .replace("/", "_")
        .replace("\\", "_")

    )

    path = temp_dir / safe_name

    try:

        # -------------------------------------------------
        # SAVE FILE
        # -------------------------------------------------

        uploaded.save(path)

        # -------------------------------------------------
        # READ DATASET
        # -------------------------------------------------

        df = read_uploaded_dataset(
            path
        )

        # -------------------------------------------------
        # FEATURE INFORMATION
        # -------------------------------------------------

        available_features = df.attrs.get(
            "available_features",
            []
        )

        missing_features = df.attrs.get(
            "missing_features",
            []
        )

        numeric_failures = df.attrs.get(
            "numeric_failures",
            []
        )

        # -------------------------------------------------
        # MAIN PREDICTION (USING SELECTED MODEL)
        # -------------------------------------------------

        model_name = request.form.get("model") or request.args.get("model")

        results = predict_dataframe(
            df,
            model_name=model_name
        )

        # Include predictions from all available models so the Results page
        # can display all model results by default.
        comparison = predict_all_models(df)
        for m_name, preds in comparison.get("wqi_predictions", {}).items():
            results[f"WQI - {m_name}"] = [
                round(float(v), 4) if v is not None else None
                for v in preds
            ]
        for m_name, preds in comparison.get("potability_predictions", {}).items():
            results[f"Potability - {m_name}"] = preds

        # -------------------------------------------------
        # SAVE RESULTS
        # -------------------------------------------------

        results.to_csv(

            RESULTS_CSV,

            index=False

        )

        results.to_excel(

            RESULTS_XLSX,

            index=False

        )

        # -------------------------------------------------
        # PREVIEW
        # -------------------------------------------------

        preview_df = results.head(100).copy()

        preview_records = dataframe_to_json_records(
            preview_df
        )

        # -------------------------------------------------
        # IMPUTATION
        # -------------------------------------------------

        imputation_used = (

            len(missing_features) > 0

        )

        # -------------------------------------------------
        # MESSAGE
        # -------------------------------------------------

        if imputation_used:

            message = (

                "Prediction completed successfully. "
                "Some water-quality parameters were missing. "
                "The missing parameters were handled using "
                "median imputation from the saved preprocessing pipeline."

            )

        elif len(numeric_failures) > 0:

            message = (

                "Prediction completed successfully. "
                "Some recognized parameters did not contain "
                "usable numeric values and were handled by "
                "the preprocessing pipeline."

            )

        else:

            message = (

                "Prediction completed successfully "
                "using all required parameters."

            )

        # -------------------------------------------------
        # SUCCESS RESPONSE
        # -------------------------------------------------

        return jsonify({

            "success": True,

            "prediction_ready": True,

            "prediction_completed": True,

            "file_accepted": True,

            "rows":
                int(len(results)),

            "columns":
                results.columns.tolist(),

            "available_features":
                available_features,

            "missing_features":
                missing_features,

            "numeric_failures":
                numeric_failures,

            "imputation_used":
                imputation_used,

            "selected_model":
                model_name or "Default Model",

            "preview":
                preview_records,

            # NEW
            "model_comparison":
                comparison,

            # NEW
            "model_count":
                len(
                    get_all_wqi_models()
                ) +
                len(
                    get_all_potability_models()
                ),

            "download_csv":
                "/api/results/download/csv",

            "download_xlsx":
                "/api/results/download/xlsx",

            "message":
                message

        })

    except Exception as exc:

        return jsonify({

            "success": False,

            "prediction_ready": False,

            "prediction_completed": False,

            "file_accepted": False,

            "error":
                str(exc)

        }), 400

    finally:

        try:

            path.unlink(
                missing_ok=True
            )

        except Exception:

            pass


# =====================================================
# RESULTS
# =====================================================

@api.get("/results")
def results_json():

    try:

        if not RESULTS_CSV.exists():

            return jsonify({

                "rows": [],

                "count": 0,

                "message":
                    "No prediction results are available yet."

            })

        model_name = request.args.get("model")
        loaded_wqi = list(get_all_wqi_models().keys())
        loaded_pot = list(get_all_potability_models().keys())

        if model_name:
            df = get_filtered_results_dataframe(model_name)
            if df is None:
                df = pd.read_csv(RESULTS_CSV)
        else:
            df = pd.read_csv(RESULTS_CSV)
            # Ensure every currently loaded model has actual prediction columns,
            # even if latest_results.csv was created by an earlier single-model run.
            missing_wqi = [m for m in loaded_wqi if f"WQI - {m}" not in df.columns]
            missing_pot = [m for m in loaded_pot if f"Potability - {m}" not in df.columns]
            if (missing_wqi or missing_pot) and len(df) > 0:
                try:
                    comparison = predict_all_models(df)
                    for m_name, preds in comparison.get("wqi_predictions", {}).items():
                        col = f"WQI - {m_name}"
                        if col not in df.columns:
                            df[col] = [
                                round(float(v), 4) if v is not None else None
                                for v in preds
                            ]
                    for m_name, preds in comparison.get("potability_predictions", {}).items():
                        col = f"Potability - {m_name}"
                        if col not in df.columns:
                            df[col] = preds
                except Exception as pred_exc:
                    print(f"Warning: could not compute all-model predictions in /api/results: {pred_exc}")

        records = dataframe_to_json_records(
            df
        )

        # Attach structured screening & OOD analysis from the single backend source of truth
        training_ranges = get_training_ranges()
        screening_analyses = []
        for row in records:
            values = {f: row.get(f) for f in FEATURES}
            scr = screen_potability(values)
            ood = check_training_range(values, training_ranges)
            cw = calculate_wawqi(values)
            cw_status = wawqi_status(cw) if cw is not None else "Unavailable"
            pred_wqi_stat = row.get("Predicted WQI Status")
            conflict = check_conflict_warning(pred_wqi_stat, scr["screening_passed"], ood["has_ood"])
            screening_analyses.append({
                "selected_model": row.get("Selected Model"),
                "predicted_wqi": row.get("Predicted WQI"),
                "predicted_wqi_status": pred_wqi_stat,
                "calculated_wqi": cw,
                "calculated_wqi_status": cw_status,
                "screening": scr,
                "training_range_check": ood,
                "reliability_warning": ood["reliability_warning"],
                "conflict_warning": conflict,
            })

        return jsonify({

            "rows":
                records,

            "count":
                int(len(df)),

            "screening_analyses":
                screening_analyses,

            "training_ranges":
                training_ranges,

            "screening_thresholds":
                SCREENING_THRESHOLDS,

            "available_wqi_models":
                loaded_wqi,

            "available_potability_models":
                loaded_pot,

            "message":
                "Prediction results loaded successfully."

        })

    except Exception as exc:

        return jsonify({

            "rows": [],

            "count": 0,

            "error":
                str(exc)

        }), 500


def get_filtered_results_dataframe(model_name: str = None) -> pd.DataFrame:
    if not RESULTS_CSV.exists():
        return None

    df = pd.read_csv(RESULTS_CSV)
    if not model_name:
        return df

    clean = model_name.strip()
    model_prefixes = ("WQI - ", "Potability - ")
    base_cols = [
        c for c in df.columns
        if not c.startswith(model_prefixes) and c not in (
            "Predicted WQI", "Predicted WQI Status",
            "Predicted Potability", "Potability Status", "Potability Confidence",
            "Selected Model"
        )
    ]
    result_df = df[base_cols].copy()

    all_wqi = get_all_wqi_models()
    all_pot = get_all_potability_models()

    is_wqi = clean in all_wqi or "regressor" in clean.lower() or clean.lower() in ("svr", "linear regression")
    is_pot = clean in all_pot or "classifier" in clean.lower() or clean.lower() in ("svm", "logistic regression", "decision tree")

    if "random forest" in clean.lower() and not ("regressor" in clean.lower() or "classifier" in clean.lower()):
        is_wqi = True
        is_pot = True
    if "xgboost" in clean.lower() and not ("regressor" in clean.lower() or "classifier" in clean.lower()):
        is_wqi = True
        is_pot = True

    if is_wqi:
        col_name = f"WQI - {clean}"
        if col_name in df.columns:
            result_df[f"Predicted WQI ({clean})"] = df[col_name]
            result_df[f"WQI Status ({clean})"] = [wqi_status(float(v)) if pd.notna(v) else None for v in df[col_name]]
        elif "Predicted WQI" in df.columns:
            result_df[f"Predicted WQI ({clean})"] = df["Predicted WQI"]
            result_df[f"WQI Status ({clean})"] = df["Predicted WQI Status"]

    if is_pot:
        col_name = f"Potability - {clean}"
        if col_name in df.columns:
            result_df[f"Predicted Potability ({clean})"] = df[col_name]
            result_df[f"Potability Status ({clean})"] = [
                "Potable Water" if v == 1 else "Non-Potable Water" if v == 0 else None
                for v in df[col_name]
            ]
        elif "Predicted Potability" in df.columns:
            result_df[f"Predicted Potability ({clean})"] = df["Predicted Potability"]
            result_df[f"Potability Status ({clean})"] = df["Potability Status"]

    result_df["Selected Model"] = clean
    return result_df


# =====================================================
# DOWNLOAD RESULTS CSV
# =====================================================

@api.get("/results/download/csv")
def download_results_csv():
    if not RESULTS_CSV.exists():
        return jsonify({
            "error": "No prediction results are available yet."
        }), 404

    model_name = request.args.get("model")
    if model_name:
        filtered_df = get_filtered_results_dataframe(model_name)
        if filtered_df is not None:
            buffer = io.BytesIO()
            buffer.write(filtered_df.to_csv(index=False).encode("utf-8"))
            buffer.seek(0)
            safe_name = model_name.replace(" ", "_").lower()
            return send_file(
                buffer,
                as_attachment=True,
                download_name=f"water_quality_{safe_name}.csv",
                mimetype="text/csv"
            )

    return send_file(
        RESULTS_CSV,
        as_attachment=True,
        download_name="water_quality_predictions.csv"
    )


# =====================================================
# DOWNLOAD RESULTS EXCEL
# =====================================================

@api.get("/results/download/xlsx")
def download_results_xlsx():
    if not RESULTS_XLSX.exists():
        return jsonify({
            "error": "No prediction results are available yet."
        }), 404

    model_name = request.args.get("model")
    if model_name:
        filtered_df = get_filtered_results_dataframe(model_name)
        if filtered_df is not None:
            buffer = io.BytesIO()
            filtered_df.to_excel(buffer, index=False)
            buffer.seek(0)
            safe_name = model_name.replace(" ", "_").lower()
            return send_file(
                buffer,
                as_attachment=True,
                download_name=f"water_quality_{safe_name}.xlsx",
                mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    return send_file(
        RESULTS_XLSX,
        as_attachment=True,
        download_name="water_quality_predictions.xlsx"
    )