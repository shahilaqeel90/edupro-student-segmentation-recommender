import numpy as np
import pandas as pd
import pytest

from recommendation import HybridRecommender, rule_based_scores


@pytest.fixture
def tiny():
    courses = pd.DataFrame({
        "CourseID": ["C1", "C2", "C3", "C4", "C5"],
        "CourseLabel": ["Py", "SQL", "Design", "Ads", "ML"],
        "CourseCategory": ["Data", "Data", "Design", "Marketing", "Data"],
        "CourseLevel": ["Beginner", "Intermediate", "Beginner", "Advanced", "Advanced"],
        "CourseType": ["Free", "Paid", "Free", "Paid", "Paid"],
        "CoursePrice": [0, 100, 0, 50, 80],
        "CourseRating": [4.5, 3.0, 4.0, 2.0, 4.8],
    })
    tx = pd.DataFrame({"UserID": ["U1", "U1", "U2", "U2", "U3", "U3", "U3"],
                       "CourseID": ["C1", "C2", "C1", "C3", "C1", "C2", "C3"]})
    return HybridRecommender(courses, tx)


def test_owned_courses_never_recommended(tiny):
    recs = tiny.recommend("U1", top_n=5)
    assert not {"C1", "C2"} & set(recs["CourseID"])


def test_top_n_is_respected_and_ranked(tiny):
    recs = tiny.recommend("U1", top_n=2)
    assert len(recs) == 2
    assert recs["Score"].is_monotonic_decreasing
    assert list(recs["Rank"]) == [1, 2]


def test_every_recommendation_has_a_reason(tiny):
    assert tiny.recommend("U2")["Reason"].str.len().gt(0).all()


def test_unknown_student_is_treated_as_cold_start(tiny):
    recs = tiny.recommend("NEW", top_n=3)
    assert len(recs) == 3
    assert (recs["Content"] == 0).all() and (recs["Collaborative"] == 0).all()


def test_student_who_took_everything_gets_empty_frame(tiny):
    assert tiny.recommend("U3", top_n=5).shape[0] == 2        # C4 and C5 remain
    full = HybridRecommender(tiny.courses, pd.DataFrame({"UserID": ["X"] * 5, "CourseID": tiny.course_ids}))
    assert full.recommend("X").empty


def test_weights_are_normalised(tiny):
    a = tiny.recommend("U1", weights={"content": 1, "collaborative": 1, "popularity": 1, "quality": 1})
    b = tiny.recommend("U1", weights={"content": 5, "collaborative": 5, "popularity": 5, "quality": 5})
    assert np.allclose(a["Score"], b["Score"])


def test_quality_only_weights_rank_by_rating(tiny):
    recs = tiny.recommend("NEW", top_n=5, weights={"content": 0, "collaborative": 0, "popularity": 0, "quality": 1})
    assert list(recs["CourseID"]) == ["C5", "C1", "C3", "C2", "C4"]


def test_scores_are_between_zero_and_one(tiny):
    s = tiny.score("U1")
    assert s["Score"].between(0, 1).all()


def test_similar_courses_excludes_itself(tiny):
    sim = tiny.similar_courses("C1", top_n=3)
    assert "C1" not in set(sim["CourseID"])
    assert sim["Similarity"].is_monotonic_decreasing


def test_rule_based_scoring_prefers_matching_category(tiny):
    s = rule_based_scores(tiny, "Design", "Beginner")
    assert tiny.course_ids[int(np.argmax(s))] == "C3"
