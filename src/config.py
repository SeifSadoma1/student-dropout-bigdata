"""Settings shared by every step. Change values here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"            # the 7 OULAD CSV files
BRONZE = ROOT / "data" / "bronze"      # raw tables as typed Parquet
SILVER = ROOT / "data" / "silver"      # cleaned tables
GOLD = ROOT / "data" / "gold"          # one row per student-course with features + label
RESULTS = ROOT / "results"             # metrics, figures, logs
MODELS = ROOT / "models"
for p in (BRONZE, SILVER, GOLD, RESULTS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
CUTOFF_DAY = 60                         # predict using only data up to this course day
CUTOFF_SWEEP = [30, 60, 90, 120]        # early-warning curve
SPARK_WORKERS = 2                        # local[N] for the main run
SPARK_DRIVER_MEMORY = "4g"

# temporal split: learn from earlier presentations, test on the newest one
TRAIN_PRESENTATIONS = ["2013B", "2013J"]
VALID_PRESENTATIONS = ["2014B"]
TEST_PRESENTATIONS = ["2014J"]

SENSITIVE = ["gender", "age_band", "disability", "imd_band"]
TOP_ACTIVITIES = ["homepage", "oucontent", "forumng", "subpage", "resource", "quiz", "url", "ouwiki"]
