from pathlib import Path
import pandas as pd
from werkzeug.utils import secure_filename

from backend.config import (
    ALLOWED_EXTENSIONS,
    FEATURES,
)


def normalize_column_name(name: str) -> str:
    """
    Normalize column names so small differences such as
    'pH', 'ph', ' PH ' can be recognized.
    """
    return " ".join(str(name).strip().lower().split())


def get_column_mapping(columns):
    """
    Map uploaded column names to the project's standard feature names.
    """

    aliases = {
        "pH": [
            "ph",
        ],
        "Dissolved Oxygen (DO)": [
            "dissolved oxygen (do)",
            "dissolved oxygen",
            "do",
        ],
        "Biochemical Oxygen Demand (BOD)": [
            "biochemical oxygen demand (bod)",
            "biochemical oxygen demand",
            "bod",
        ],
        "Chemical Oxygen Demand (COD)": [
            "chemical oxygen demand (cod)",
            "chemical oxygen demand",
            "cod",
        ],
        "Total Dissolved Solids (TDS)": [
            "total dissolved solids (tds)",
            "total dissolved solids",
            "tds",
        ],
        "Electrical Conductivity (EC)": [
            "electrical conductivity (ec)",
            "electrical conductivity",
            "ec",
            "conductivity",
        ],
        "Nitrate Nitrogen (NO3-N)": [
            "nitrate nitrogen (no3-n)",
            "nitrate nitrogen",
            "no3-n",
            "no3",
            "nitrate",
        ],
        "Turbidity": [
            "turbidity",
        ],
    }

    normalized_columns = {
        normalize_column_name(col): col
        for col in columns
    }

    mapping = {}

    for feature, possible_names in aliases.items():
        for name in possible_names:
            normalized = normalize_column_name(name)

            if normalized in normalized_columns:
                mapping[feature] = normalized_columns[normalized]
                break

    return mapping


def read_uploaded_dataset(path: Path) -> pd.DataFrame:
    """
    Read and validate an uploaded water-quality dataset.

    IMPORTANT:
    A partial water-quality dataset is NOT rejected.

    It is returned with metadata describing:
      - whether it looks like a water-quality dataset
      - which prediction features are available
      - which prediction features are missing
      - whether prediction is currently possible
    """

    suffix = path.suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported file type. Upload CSV, XLSX, or XLS."
        )

    try:
        if suffix == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
        else:
            df = pd.read_excel(path)

    except Exception as exc:
        raise ValueError(
            f"Could not read the uploaded dataset: {exc}"
        ) from exc

    if df.empty:
        raise ValueError(
            "The uploaded file contains no rows."
        )

    mapping = get_column_mapping(df.columns)

    available_features = list(mapping.keys())
    missing_features = [
        feature
        for feature in FEATURES
        if feature not in mapping
    ]

    # Completely unrelated files should still be rejected.
    if not available_features:
        raise ValueError(
            "This does not appear to be a water-quality dataset. "
            "Please upload a file containing at least one recognized "
            "water-quality parameter."
        )

    # Rename recognized columns to the standard model feature names.
    rename_map = {
        original: standard
        for standard, original in mapping.items()
    }

    df = df.rename(columns=rename_map)

    # Check numeric usability only for columns that were actually supplied.
    numeric_failures = []

    for feature in available_features:
        converted = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

        if converted.notna().sum() == 0:
            numeric_failures.append(feature)

        df[feature] = converted

    # Store information for the API.
    df.attrs["available_features"] = available_features
    df.attrs["missing_features"] = missing_features
    df.attrs["numeric_failures"] = numeric_failures
    df.attrs["prediction_ready"] = (
        len(missing_features) == 0
        and len(numeric_failures) == 0
    )

    return df


def safe_filename(filename: str) -> str:
    return secure_filename(filename)