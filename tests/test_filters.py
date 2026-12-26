import pandas as pd
import pytest

from config import PROCESSED_DIR
from dashboard.filters import apply_selection, full_selection, previous_period

pytestmark = pytest.mark.skipif(not (PROCESSED_DIR / "student_segments.csv").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def data():
    m = pd.read_csv(PROCESSED_DIR / "master_transactions.csv", parse_dates=["TransactionDate"])
    s = pd.read_csv(PROCESSED_DIR / "student_segments.csv")
    m["Segment"] = m["UserID"].map(s.set_index("UserID")["Segment"])
    return m, s


def test_full_selection_keeps_everything(data):
    m, s = data
    fm, fs = apply_selection(m, s, full_selection(m, s))
    assert len(fm) == len(m) and len(fs) == len(s)


def test_category_filter_only_returns_that_category(data):
    m, s = data
    sel = full_selection(m, s)
    sel.categories = ["Finance"]
    fm, fs = apply_selection(m, s, sel)
    assert set(fm["CourseCategory"]) == {"Finance"}
    assert set(fs["UserID"]) <= set(fm["UserID"])


def test_age_and_gender_filters_shrink_the_population(data):
    m, s = data
    sel = full_selection(m, s)
    sel.genders, sel.age_range = ["Female"], (20, 25)
    fm, fs = apply_selection(m, s, sel)
    assert fs["Gender"].eq("Female").all() and fs["Age"].between(20, 25).all()
    assert 0 < len(fm) < len(m)


def test_date_window_is_inclusive(data):
    m, s = data
    sel = full_selection(m, s)
    sel.date_start, sel.date_end = pd.Timestamp("2025-03-01"), pd.Timestamp("2025-03-31")
    fm, _ = apply_selection(m, s, sel)
    assert fm["TransactionDate"].min() >= sel.date_start and fm["TransactionDate"].max() <= sel.date_end


def test_previous_period_is_empty_for_the_full_year(data):
    m, s = data
    assert previous_period(m, s, full_selection(m, s)).empty


def test_previous_period_for_second_half_is_first_half(data):
    m, s = data
    sel = full_selection(m, s)
    sel.date_start, sel.date_end = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-12-31")
    prev = previous_period(m, s, sel)
    assert not prev.empty and prev["TransactionDate"].max() < sel.date_start
