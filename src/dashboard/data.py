"""Load every table the dashboard needs (no Streamlit import here)."""
import pandas as pd

from config import DQ_DIR, EVAL_DIR, PROCESSED_DIR
from dashboard import theme


def load_all() -> dict:
    master = pd.read_csv(PROCESSED_DIR / "master_transactions.csv", parse_dates=["TransactionDate"])
    students = pd.read_csv(PROCESSED_DIR / "student_segments.csv")
    courses = pd.read_csv(PROCESSED_DIR / "courses.csv")
    teachers = pd.read_csv(PROCESSED_DIR / "teachers.csv")
    transactions = pd.read_csv(PROCESSED_DIR / "transactions.csv")

    seg_map = students.set_index("UserID")["Segment"]
    master["Segment"] = master["UserID"].map(seg_map)
    theme.register_categories(courses["CourseCategory"].unique())

    def optional(path):
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    return {
        "master": master, "students": students, "courses": courses, "teachers": teachers,
        "transactions": transactions,
        "dq": optional(DQ_DIR / "data_quality_checks.csv"),
        "k_table": optional(EVAL_DIR / "k_selection.csv"),
        "seg_summary": optional(EVAL_DIR / "cluster_summary.csv"),
        "seg_metrics": optional(EVAL_DIR / "evaluation_metrics.csv"),
        "seg_compare": optional(EVAL_DIR / "segmentation_comparison.csv"),
        "rec_metrics": optional(EVAL_DIR / "recommender_metrics.csv"),
        "rec_by_tier": optional(EVAL_DIR / "recommender_metrics_by_tier.csv"),
    }
