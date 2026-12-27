# Model Training Report

Real dataset: `Multi_Station_Multi_Region_Water_Quality_Dataset.xlsx`
Rows: 200
Columns: 35
Evaluation split: 80% train / 20% held-out test
Random state: 42

## WQI regression
RandomForestRegressor
- MAE: 25.662110
- RMSE: 28.979747
- R²: -0.157487

## Potability classification
RandomForestClassifier
- Accuracy: 0.450000
- Weighted precision: 0.455000
- Weighted recall: 0.450000
- Weighted F1: 0.451378

These values are computed from the supplied dataset, not copied from the research paper.
The weak held-out performance is retained honestly rather than hidden or replaced
with fabricated metrics.
