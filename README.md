# Water Quality Monitoring & Prediction

A complete Flask + HTML5/CSS3/JavaScript application built from the supplied
multi-station, multi-region water-quality dataset and research material.

## 1. What is included

- Flask REST API
- Manual WQI and potability prediction
- CSV/XLS/XLSX upload prediction
- Automatic file/schema validation
- Secure temporary upload handling
- Saved Random Forest regression/classification models
- Saved preprocessing configuration
- Dataset preview and download
- Result table/search and CSV/XLSX download
- Reproducible training script
- Supplied research paper and original notebook
- No hardcoded prediction outputs

## 2. Project features used for prediction

pH, Dissolved Oxygen (DO), Biochemical Oxygen Demand (BOD), Chemical Oxygen Demand (COD), Total Dissolved Solids (TDS), Electrical Conductivity (EC), Nitrate Nitrogen (NO3-N), Turbidity

WQI target: `Water Quality Index (WQI)`  
Potability target: `Potability Label`

## 3. Important data-quality / leakage corrections

The supplied notebook contained preprocessing steps that could leak information
from the complete dataset into evaluation. In particular, SMOTE was applied
before train/test splitting, and scaling/feature selection was performed before
the split. The deployment version does not reuse those leakage-prone steps.

This project instead:
1. validates numeric prediction features;
2. creates the train/test split first;
3. fits imputation and scaling inside each ML Pipeline on training data only;
4. evaluates on a held-out test set;
5. only after evaluation, refits final deployment models on all validated rows.

SMOTE is intentionally not used in the deployment training pipeline because
the original notebook applied it before splitting. If resampling is later
needed, it should be placed inside a training-only imbalanced-learn pipeline.

## 4. Current real-data evaluation

The models were trained from the uploaded dataset (`200` rows, `35` columns).
See `backend/models/metrics.json` for the exact metrics produced by the
reproducible training run.

## 5. Run locally

### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python backend/app.py
```

Open:
`http://127.0.0.1:5000`

### Re-train
```bash
python training/train_models.py
```

## 6. API endpoints

- `GET /api/health`
- `GET /api/model-info`
- `GET /api/dataset-info`
- `GET /api/dataset/download`
- `POST /api/predict`
- `POST /api/upload-predict`
- `GET /api/results/download/csv`
- `GET /api/results/download/xlsx`

### Manual prediction example

Send JSON to `/api/predict` with the eight feature names exactly as listed
above.

## 7. Upload validation

Accepted extensions:
- `.csv`
- `.xlsx`
- `.xls`

A file is rejected when:
- its extension is unsupported;
- it cannot be parsed;
- it is empty;
- one or more required prediction columns are absent;
- a required feature has no usable numeric values.

The upload is saved temporarily and removed after processing.

## 8. Research-paper consistency

The application preserves the project's explicit eight-feature WQI workflow:
pH, DO, BOD, COD, TDS, EC, nitrate nitrogen, and turbidity.

The supplied paper reports that DO and turbidity had major impact in its ablation
study and identifies nitrate nitrogen, turbidity, DO and pH among important
parameters. The paper also discusses ML, CNN-LSTM, feature selection and
multi-station/multi-region monitoring.

The current web application deliberately does not claim that the CNN-LSTM is a
true time-series forecaster, because the supplied notebook reshaped feature
columns as a sequence rather than establishing temporal windows.

## 9. Folder structure

```text
water-quality-project/
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   ├── models/
│   │   ├── wqi_model.joblib
│   │   ├── potability_model.joblib
│   │   ├── preprocessing.joblib
│   │   └── metrics.json
│   ├── routes/api.py
│   └── utils/
│       ├── dataset_validator.py
│       ├── preprocessing.py
│       ├── prediction.py
│       └── model_loader.py
├── frontend/
│   ├── index.html
│   ├── dataset.html
│   ├── prediction.html
│   ├── results.html
│   ├── about.html
│   ├── css/style.css
│   └── js/
│       ├── main.js
│       ├── dataset.js
│       └── prediction.js
├── data/sample_dataset.xlsx
├── training/train_models.py
├── training/original_notebook.py
├── research-paper/paper.pdf
├── requirements.txt
└── README.md
```

## 10. Testing checklist

1. Start the Flask server.
2. Open `/`.
3. Open Dataset and confirm 200 rows are shown.
4. Try a manual prediction.
5. Upload `data/sample_dataset.xlsx`.
6. Confirm predictions are returned.
7. Open Results.
8. Download CSV and XLSX.
9. Upload an unrelated Excel file and verify that it is rejected.
10. Upload a file with one required column removed and verify rejection.
11. Test `/api/health` and `/api/model-info`.

## 11. Viva questions

1. Why was Flask used?
2. What is the difference between WQI regression and potability classification?
3. Why must preprocessing be fitted only on training data?
4. What is data leakage?
5. Why is SMOTE before train/test splitting leakage?
6. Why are the eight water-quality features used?
7. What does Random Forest do?
8. What are MAE, RMSE and R²?
9. What are accuracy, precision, recall and F1-score?
10. How does the upload validator reject unrelated files?
11. How are uploaded files secured?
12. Why are trained models saved with joblib?
13. Why is the exact same feature order important at prediction time?
14. Why should a CNN-LSTM not be described as temporal forecasting without time windows?
15. How does the system support reproducibility?

## 12. Source files

`data/sample_dataset.xlsx` is the real uploaded dataset used for this build.
`research-paper/paper.pdf` and `training/original_notebook.py` are included as
the supplied project references.
