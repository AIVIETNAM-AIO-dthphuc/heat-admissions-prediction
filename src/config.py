from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
METRIC_DIR = OUTPUT_DIR / "metrics"

DATA_FILE = RAW_DATA_DIR / "global_climate_health_impact_tracker_2015_2025.csv"
TARGET_COLUMN = "heat_related_admissions"
DROP_COLUMNS = ["record_id", "date"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
