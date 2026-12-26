"""Pure-pandas helpers: KPIs, per-course / per-teacher tables, cohorts and more.

Nothing in this file imports Streamlit or Plotly, so it is easy to unit-test.
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# KPIs
# ----------------------------------------------------------------------------
def compute_kpis(m: pd.DataFrame) -> dict:
    """Headline numbers for a (filtered) enrollment table."""
    if m.empty:
        return {k: 0 for k in ["revenue", "enrollments", "learners", "paid_enrollment_share",
                               "paying_learner_share", "arpu", "aov", "avg_rating",
                               "repeat_rate", "enroll_per_learner", "free_share", "mom_growth", "last_month_revenue"]} | {
            "top_category": "-", "top_course": "-", "paid_enrollments": 0}
    paid = m[m["IsPaid"] == 1]
    per_learner = m.groupby("UserID").agg(n=("TransactionID", "count"), paid=("IsPaid", "sum"))
    monthly = m.groupby("Month")["Amount"].sum().sort_index()
    growth = (monthly.iloc[-1] / monthly.iloc[-2] - 1) if len(monthly) >= 2 and monthly.iloc[-2] > 0 else np.nan
    revenue = float(m["Amount"].sum())
    return {
        "revenue": revenue,
        "enrollments": int(len(m)),
        "learners": int(per_learner.shape[0]),
        "paid_enrollments": int(len(paid)),
        "paid_enrollment_share": float(m["IsPaid"].mean()),
        "paying_learner_share": float((per_learner["paid"] > 0).mean()),
        "arpu": revenue / per_learner.shape[0],
        "aov": revenue / len(paid) if len(paid) else 0.0,
        "avg_rating": float(m["CourseRating"].mean()),
        "repeat_rate": float((per_learner["n"] >= 2).mean()),
        "enroll_per_learner": float(per_learner["n"].mean()),
        "free_share": float(1 - m["IsPaid"].mean()),
        "mom_growth": float(growth) if not np.isnan(growth) else None,
        "last_month_revenue": float(monthly.iloc[-1]),
        "top_category": m["CourseCategory"].value_counts().idxmax(),
        "top_course": m["CourseLabel"].value_counts().idxmax(),
    }


# ----------------------------------------------------------------------------
# Course / teacher tables
# ----------------------------------------------------------------------------
def course_stats(m: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """One row per catalogue course with enrollments and revenue inside ``m``."""
    g = m.groupby("CourseID").agg(Enrollments=("TransactionID", "count"), Revenue=("Amount", "sum"),
                                  Learners=("UserID", "nunique")).reset_index()
    out = courses.merge(g, on="CourseID", how="left")
    out[["Enrollments", "Revenue", "Learners"]] = out[["Enrollments", "Revenue", "Learners"]].fillna(0)
    return out


def classify_courses(cs: pd.DataFrame) -> pd.DataFrame:
    """Rating x demand quadrant using the catalogue medians as cut-offs."""
    cs = cs.copy()
    hi_rating = cs["CourseRating"] >= cs["CourseRating"].median()
    hi_demand = cs["Enrollments"] >= cs["Enrollments"].median()
    cs["Quadrant"] = np.select(
        [hi_rating & hi_demand, hi_rating & ~hi_demand, ~hi_rating & hi_demand],
        ["Stars", "Hidden gems", "Fix quality"], default="Low impact")
    return cs


def teacher_stats(m: pd.DataFrame, teachers: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby("TeacherID").agg(Enrollments=("TransactionID", "count"), Revenue=("Amount", "sum"),
                                   Learners=("UserID", "nunique"),
                                   Courses=("CourseID", "nunique"),
                                   Match_Rate=("TeacherMatchesCategory", "mean")).reset_index()
    out = teachers.merge(g, on="TeacherID", how="left")
    out[["Enrollments", "Revenue", "Learners", "Courses", "Match_Rate"]] = \
        out[["Enrollments", "Revenue", "Learners", "Courses", "Match_Rate"]].fillna(0)
    return out


# ----------------------------------------------------------------------------
# Student-level analytics
# ----------------------------------------------------------------------------
def paid_funnel(students: pd.DataFrame) -> pd.DataFrame:
    stages = [("All learners", students.shape[0]),
              ("Bought 1+ paid course", int((students["Paid_Enrollments"] >= 1).sum())),
              ("Bought 2+ paid courses", int((students["Paid_Enrollments"] >= 2).sum())),
              ("Bought 3+ paid courses", int((students["Paid_Enrollments"] >= 3).sum())),
              ("Bought 5+ paid courses", int((students["Paid_Enrollments"] >= 5).sum()))]
    return pd.DataFrame(stages, columns=["Stage", "Learners"])


def lorenz_curve(spend: pd.Series) -> pd.DataFrame:
    """Cumulative share of learners (poorest-first) vs cumulative share of revenue."""
    s = spend.sort_values().to_numpy()
    total = s.sum()
    cum = np.insert(np.cumsum(s) / total, 0, 0) if total > 0 else np.linspace(0, 1, len(s) + 1)
    return pd.DataFrame({"LearnerShare": np.linspace(0, 1, len(s) + 1), "RevenueShare": cum})


def top_share(spend: pd.Series, fraction: float) -> float:
    s = spend.sort_values(ascending=False)
    if s.sum() == 0:
        return 0.0
    n = max(1, int(round(len(s) * fraction)))
    return float(s.iloc[:n].sum() / s.sum())


def cohort_matrix(m: pd.DataFrame) -> pd.DataFrame:
    """% of each first-enrollment-month cohort that enrolls again N months later."""
    d = m[["UserID", "TransactionDate"]].copy()
    d["period"] = d["TransactionDate"].dt.to_period("M")
    first = d.groupby("UserID")["period"].min().rename("cohort")
    d = d.join(first, on="UserID")
    d["offset"] = (d["period"] - d["cohort"]).apply(lambda x: x.n)
    active = d.drop_duplicates(["UserID", "offset"]).groupby(["cohort", "offset"]).size().unstack(fill_value=0)
    size = active[0]
    pct = active.div(size, axis=0) * 100
    # blank out cells that lie beyond the last month of data
    last = d["period"].max()
    for cohort in pct.index:
        max_offset = (last - cohort).n
        pct.loc[cohort, pct.columns > max_offset] = np.nan
    pct.index = pct.index.astype(str)
    return pct


def segment_labels(m: pd.DataFrame, students: pd.DataFrame) -> pd.DataFrame:
    """Attach the student's segment to every enrollment row."""
    return m.merge(students[["UserID", "Segment", "Engagement_Tier"]], on="UserID", how="left")


def age_gender_table(students: pd.DataFrame) -> pd.DataFrame:
    return students.groupby(["AgeGroup", "Gender"]).size().reset_index(name="Students")
