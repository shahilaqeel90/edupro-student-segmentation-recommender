"""Tabs: Overview, Revenue, Courses."""
import pandas as pd
import streamlit as st

from dashboard import analytics as an
from dashboard import charts_sales as cs
from dashboard.theme import money
from dashboard.ui import kpi_card, note, section, show


def _change(now, before):
    return None if before in (0, None) or before != before else (now - before) / before


def takeaways(m: pd.DataFrame, cstats: pd.DataFrame) -> list[str]:
    """Short findings that update with the slicers."""
    if m.empty:
        return []
    out = []
    enr = m["CourseCategory"].value_counts()
    rev = m.groupby("CourseCategory")["Amount"].sum().sort_values(ascending=False)
    out.append(f"**{enr.index[0]}** has the most enrollments ({enr.iloc[0]:,}); **{rev.index[0]}** earns the most "
               f"({money(rev.iloc[0])}, {rev.iloc[0] / max(rev.sum(), 1):.0%} of revenue).")
    spend = m.groupby("UserID")["Amount"].sum()
    out.append(f"The top 10% of learners generate **{an.top_share(spend, .10):.0%}** of revenue; "
               f"{(spend == 0).mean():.0%} of learners spent nothing.")
    weak = cstats[(cstats["CoursePrice"] > 0) & (cstats["CourseRating"] < 2.5) & (cstats["Revenue"] > 0)]
    if len(weak):
        out.append(f"**{len(weak)} paid course(s) rated below 2.5** still earned {money(weak['Revenue'].sum())} "
                   f"({weak['Revenue'].sum() / max(m['Amount'].sum(), 1):.0%} of revenue).")
    return out


def overview(ctx):
    m, k, kp = ctx["m"], ctx["k"], ctx["kp"]
    section("Key figures")
    row1 = st.columns(4)
    with row1[0]: kpi_card("Revenue", money(k["revenue"]), _change(k["revenue"], kp["revenue"]), suffix="vs prior period")
    with row1[1]: kpi_card("Enrollments", f"{k['enrollments']:,}", _change(k["enrollments"], kp["enrollments"]), suffix="vs prior period")
    with row1[2]: kpi_card("Active learners", f"{k['learners']:,}", _change(k["learners"], kp["learners"]), suffix="vs prior period")
    with row1[3]: kpi_card("Revenue per learner", money(k["arpu"]))
    st.write("")
    row2 = st.columns(4)
    with row2[0]: kpi_card("Average paid order", money(k["aov"]))
    with row2[1]: kpi_card("Average course rating", f"{k['avg_rating']:.2f} / 5")
    with row2[2]: kpi_card("Paying learners", f"{k['paying_learner_share']:.1%}")
    with row2[3]: kpi_card("Repeat learners (2+)", f"{k['repeat_rate']:.1%}")
    st.write("")
    if m.empty:
        st.warning("No enrollments match the current slicers. Widen the filters in the sidebar.")
        return
    for line in takeaways(m, ctx["cstats"]):
        note(line)
    a, b = st.columns([3, 2])
    with a: show(cs.monthly_revenue_enrollments(m))
    with b: show(cs.revenue_by_category(m))
    a, b = st.columns(2)
    with a: show(cs.enrollments_by_category(m))
    with b: show(cs.free_vs_paid_monthly(m))


def revenue(ctx):
    m = ctx["m"]
    note("Only paid courses produce revenue; free enrollments count towards demand but not income.")
    a, b = st.columns(2)
    with a: show(cs.revenue_category_level(m))
    with b: show(cs.pareto_courses(m))
    show(cs.price_vs_enrollment_bubble(m))


def courses(ctx):
    cstats = ctx["cstats"]
    note("Medians split the catalogue into four groups: <b>Stars</b> (good rating, high demand), <b>Hidden gems</b> "
         "(good rating, low demand), <b>Fix quality</b> (high demand, weak rating) and <b>Low impact</b>.")
    a, b = st.columns(2)
    with a: show(cs.quality_quadrant(cstats))
    with b: show(cs.rating_vs_enrollment(cstats))
    show(cs.overpriced_courses_bar(cstats))
    section("Course scorecard")
    q = an.classify_courses(cstats)
    table = q[["CourseID", "CourseLabel", "CourseCategory", "CourseLevel", "CourseType", "CoursePrice", "CourseRating",
               "Enrollments", "Revenue", "Quadrant"]].sort_values("Enrollments", ascending=False)
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Download scorecard (CSV)", table.to_csv(index=False).encode("utf-8"), "edupro_course_scorecard.csv", "text/csv")
