"""Project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "individuals_microdata.dta"   # KCHS 2022 individuals file from KeNADA
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
METRICS_FILE = ROOT / "reports" / "metrics.json"
RAW_SHA256 = "056c9f49ab9dfeb2295c15ee70b8c130e8c4fedb92011379dee5f9c84821be9a"

SURVEY_YEAR = 2022
# KCHS interviews run through each calendar quarter; tenure is measured to the middle month.
QUARTER_MID_MONTH = {1: 2, 2: 5, 3: 8, 4: 11}
UNKNOWN_START_MONTH = 7          # "Don't know" start month -> mid-year
WORKING_AGES = (15, 64)
SHORT_TENURE_MONTHS = 12         # "short tenure" = with this employer less than a year
LABOUR_FORCE_GROWTH = 0.03       # yearly growth used in the steady-state sensitivity check

TARGET = "short_tenure"
WEIGHT = "weight"
CLUSTER = "cluster"
CV_FOLDS = 5
RANDOM_STATE = 42
