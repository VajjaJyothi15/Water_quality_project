import pandas as pd
from backend.config import FEATURES


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare water-quality features for prediction.

    Missing feature columns are created as NaN so that
    the saved ML preprocessing pipeline can impute them.

    Extra columns are ignored.
    """

    out = pd.DataFrame(index=df.index)

    for feature in FEATURES:

        if feature in df.columns:
            out[feature] = pd.to_numeric(
                df[feature],
                errors="coerce"
            )

        else:
            # Missing parameter.
            # The saved preprocessing pipeline will
            # fill this value using median imputation.
            out[feature] = float("nan")

    return out