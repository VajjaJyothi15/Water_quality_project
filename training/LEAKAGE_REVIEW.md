# Leakage Review

## Issues identified in the supplied notebook

1. **Scaling before split**
   - A scaler was fit on the complete feature matrix before train/test splitting.
   - Corrected by putting the scaler inside a scikit-learn Pipeline.

2. **Feature selection before split**
   - A temporary Random Forest was trained on the full dataset to select top features.
   - This can let information from the eventual test set influence feature selection.
   - Corrected by using the project's explicitly defined eight prediction features.

3. **SMOTE before split**
   - SMOTE was run on the entire dataset and only then split.
   - Synthetic samples can therefore reflect information from rows that should have
     remained isolated for testing.
   - The deployment training script does not perform this step.

4. **Separate scaling workflow**
   - The WQI classification section fit StandardScaler before splitting.
   - Corrected by fitting preprocessing within the pipeline.

## What is not changed silently

The application's feature list follows the explicit eight-feature WQI workflow in
the supplied project. The deployment app does not fabricate or reinterpret the
source dataset's values.
