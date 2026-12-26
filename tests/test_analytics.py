import numpy as np
import pandas as pd

from dashboard import analytics as an


def sample():
    return pd.DataFrame({
        "TransactionID": [f"T{i}" for i in range(6)],
        "UserID": ["U1", "U1", "U2", "U3", "U3", "U3"],
        "CourseID": ["C1", "C2", "C1", "C1", "C2", "C3"],
        "CourseLabel": ["A", "B", "A", "A", "B", "C"],
        "CourseCategory": ["X", "X", "X", "Y", "Y", "Y"],
        "TransactionDate": pd.to_datetime(["2025-01-05", "2025-02-05", "2025-01-20", "2025-01-02", "2025-02-02", "2025-03-02"]),
        "Month": ["2025-01", "2025-02", "2025-01", "2025-01", "2025-02", "2025-03"],
        "Amount": [100.0, 0.0, 0.0, 50.0, 50.0, 0.0],
        "IsPaid": [1, 0, 0, 1, 1, 0],
        "CourseRating": [4.0, 3.0, 4.0, 4.0, 3.0, 2.0],
    })


def test_kpis_match_hand_calculation():
    k = an.compute_kpis(sample())
    assert k["revenue"] == 200 and k["enrollments"] == 6 and k["learners"] == 3
    assert k["paid_enrollments"] == 3 and k["aov"] == 200 / 3
    assert np.isclose(k["arpu"], 200 / 3)
    assert np.isclose(k["paying_learner_share"], 2 / 3)
    assert np.isclose(k["repeat_rate"], 2 / 3)            # U1 and U3 enrolled twice or more
    assert k["top_category"] in {"X", "Y"}


def test_kpis_on_empty_frame_do_not_crash():
    k = an.compute_kpis(sample().iloc[0:0])
    assert k["revenue"] == 0 and k["top_category"] == "-"


def test_top_share_and_lorenz():
    spend = pd.Series([0, 0, 0, 100.0])
    assert an.top_share(spend, 0.25) == 1.0
    l = an.lorenz_curve(spend)
    assert l["RevenueShare"].iloc[0] == 0 and np.isclose(l["RevenueShare"].iloc[-1], 1)
    assert l["RevenueShare"].is_monotonic_increasing


def test_paid_funnel_is_non_increasing():
    s = pd.DataFrame({"Paid_Enrollments": [0, 1, 2, 3, 5, 9]})
    f = an.paid_funnel(s)["Learners"].tolist()
    assert f == sorted(f, reverse=True) and f[0] == 6


def test_classify_courses_labels_all_four_groups():
    cs = pd.DataFrame({"CourseRating": [4.5, 4.4, 1.5, 1.4], "Enrollments": [100, 5, 90, 4]})
    assert an.classify_courses(cs)["Quadrant"].tolist() == ["Stars", "Hidden gems", "Fix quality", "Low impact"]


def test_cohort_matrix_values():
    p = an.cohort_matrix(sample())
    assert (p[0] == 100).all()
    # January cohort = U1, U2, U3. Next month U1 and U3 enroll again; two months later only U3.
    assert np.isclose(p.loc["2025-01", 1], 200 / 3)
    assert np.isclose(p.loc["2025-01", 2], 100 / 3)


def test_last_month_revenue_and_growth():
    k = an.compute_kpis(sample())
    assert k["last_month_revenue"] == 0.0                 # March has only a free enrollment
    assert k["mom_growth"] == -1.0                        # 0 vs 50 in February


def test_note_converts_bold_markers():
    import types
    fake = types.SimpleNamespace(markdown=lambda html, unsafe_allow_html=False: captured.append(html))
    captured = []
    from dashboard import ui
    original = ui.st
    ui.st = fake
    try:
        ui.note("**Data Science** leads")
    finally:
        ui.st = original
    assert "<b>Data Science</b>" in captured[0] and "**" not in captured[0]
