"""Integration checks on the files the pipeline produces."""
import pandas as pd
import pytest

from clustering import name_segments
from config import EVAL_DIR, PROCESSED_DIR, RAW_FILE

pytestmark = pytest.mark.skipif(not (PROCESSED_DIR / "student_segments.csv").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def tables():
    return {n: pd.read_csv(PROCESSED_DIR / f"{n}.csv") for n in
            ["users", "teachers", "courses", "transactions", "master_transactions", "student_features", "student_segments"]}


def test_no_rows_lost_in_cleaning(tables):
    raw = pd.read_excel(RAW_FILE, sheet_name=None)
    assert len(tables["transactions"]) == len(raw["Transactions"])
    assert len(tables["users"]) == len(raw["Users"])
    assert len(tables["master_transactions"]) == len(raw["Transactions"])


def test_revenue_is_preserved(tables):
    raw = pd.read_excel(RAW_FILE, sheet_name="Transactions")
    assert abs(tables["master_transactions"]["Amount"].sum() - raw["Amount"].sum()) < 0.01


def test_email_is_not_carried_into_processed_users(tables):
    assert "Email" not in tables["users"].columns


def test_master_has_no_missing_values_in_core_columns(tables):
    core = ["UserID", "CourseID", "TeacherID", "Amount", "CourseCategory", "CourseLevel", "TeacherExpertise", "Month"]
    assert tables["master_transactions"][core].notna().all().all()


def test_every_student_is_kept_and_unique(tables):
    f = tables["student_segments"]
    assert len(f) == 3000 and f["UserID"].is_unique


def test_feature_totals_match_transactions(tables):
    f = tables["student_features"].set_index("UserID")
    m = tables["master_transactions"]
    assert f["Total_Enrollments"].sum() == len(m)
    assert abs(f["Total_Spending"].sum() - m["Amount"].sum()) < 0.01


def test_paid_plus_free_equals_total(tables):
    f = tables["student_features"]
    assert (f["Paid_Enrollments"] + f["Free_Enrollments"] == f["Total_Enrollments"]).all()


def test_segments_have_expected_names_and_sizes(tables):
    seg = tables["student_segments"]["Segment"].value_counts()
    assert set(seg.index) == {"Power Learners", "Active Casual Learners", "Lapsed Casual Learners"}
    assert seg["Power Learners"] < seg["Active Casual Learners"]


def test_duplicate_course_names_get_distinct_labels(tables):
    c = tables["courses"]
    assert c["CourseLabel"].is_unique


def test_name_segments_orders_by_recency():
    profile = pd.DataFrame({"Total_Enrollments": [1.2, 13.0, 1.8], "Recency_Days": [250, 20, 80]})
    names = name_segments(profile)
    assert names == {1: "Power Learners", 2: "Active Casual Learners", 0: "Lapsed Casual Learners"}


def test_recommender_metrics_are_probabilities():
    rm = pd.read_csv(EVAL_DIR / "recommender_metrics.csv")
    assert rm["HitRate"].between(0, 1).all() and rm["Coverage"].between(0, 1).all()
    assert (rm["HitRate_CI_Low"] <= rm["HitRate"]).all() and (rm["HitRate"] <= rm["HitRate_CI_High"]).all()
