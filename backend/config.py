from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "backend" / "models"
DATA_DIR = BASE_DIR / "data"
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

FEATURES = [
    "pH",
    "Dissolved Oxygen (DO)",
    "Biochemical Oxygen Demand (BOD)",
    "Chemical Oxygen Demand (COD)",
    "Total Dissolved Solids (TDS)",
    "Electrical Conductivity (EC)",
    "Nitrate Nitrogen (NO3-N)",
    "Turbidity",
]

WQI_TARGET = "Water Quality Index (WQI)"
POTABILITY_TARGET = "Potability Label"

WQI_CLASSES = {
    0: "Excellent",
    1: "Good",
    2: "Poor",
    3: "Very Poor",
    4: "Unsuitable for Drinking",
}
