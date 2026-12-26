"""Central configuration for the EduPro project.

Every script imports paths and constants from here, so the project can be
started from any working directory (the earlier version only worked when the
terminal was opened in the project root).
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "EduPro_Online_Platform.xlsx"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
EVAL_DIR = REPORT_DIR / "model_evaluation"
DQ_DIR = REPORT_DIR / "data_quality"
HTML_DIR = REPORT_DIR / "charts_html"
EDA_DIR = REPORT_DIR / "eda"

SHEETS = ["Users", "Teachers", "Courses", "Transactions"]

# ---- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42

# ---- Segmentation ----------------------------------------------------------
# Silhouette alone prefers K=2 on this data (students are either one-off
# learners or heavy learners).  Two groups are too coarse for marketing
# decisions, so the final model is chosen as the best silhouette among
# K >= MIN_CLUSTERS.  The full K-selection table is always saved.
K_RANGE = range(2, 9)
MIN_CLUSTERS = 3
SEGMENT_FEATURES = ["Recency_Days", "Total_Enrollments", "Total_Spending"]

# ---- Recommender -----------------------------------------------------------
DEFAULT_WEIGHTS = {
    "content": 0.30,      # fit with the learner's own category / level history
    "collaborative": 0.35,  # "learners like you also took ..."
    "popularity": 0.20,   # enrollments across the platform
    "quality": 0.15,      # course rating
}
TOP_N = 5

# ---- Presentation ----------------------------------------------------------
CURRENCY = "₹"   # the workbook carries no currency column; ₹ is assumed
AGE_BINS = [14, 18, 22, 26, 30, 35]
AGE_LABELS = ["15-18", "19-22", "23-26", "27-30", "31-35"]
