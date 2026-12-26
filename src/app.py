"""EduPro analytics dashboard.

Run:  python -m streamlit run src/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from config import CURRENCY
from dashboard import analytics as an
from dashboard import theme, ui, views_models, views_sales
from dashboard.data import load_all
from dashboard.filters import Selection, apply_selection, full_selection, previous_period
from recommendation import HybridRecommender

st.set_page_config(page_title="EduPro | Learning Analytics", page_icon="🎓", layout="wide", initial_sidebar_state="collapsed")
ui.inject_css()


@st.cache_data(show_spinner="Loading EduPro data...")
def get_data():
    return load_all()


@st.cache_resource(show_spinner="Training recommender...")
def get_recommender(_courses, _transactions):
    return HybridRecommender(_courses, _transactions)


try:
    data = get_data()
except Exception as exc:  # missing files etc.
    st.error(f"Could not load the project data: {exc}")
    st.info("Run the pipeline first:  `python src/run_pipeline.py`")
    st.stop()

theme.register_categories(data["courses"]["CourseCategory"].unique())
master, students = data["master"], data["students"]
default = full_selection(master, students)


# ------------------------------------------------------------------ sidebar --
def reset_filters():
    for key in [k for k in st.session_state if k.startswith("f_")]:
        del st.session_state[key]


def pick(label, options, key, container=st.sidebar):
    chosen = container.multiselect(label, options, default=[], placeholder="All", key=f"f_{key}")
    return chosen or list(options)       # nothing picked means "all"


with st.sidebar:
    st.markdown("## 🎓 EduPro")
    st.caption("LEARNING ANALYTICS")
    st.divider()
    st.markdown("### Filters")
    d_min, d_max = default.date_start.date(), default.date_end.date()
    dates = st.date_input("Date range", value=(d_min, d_max), min_value=d_min, max_value=d_max, key="f_dates")
    start, end = (dates[0], dates[-1]) if isinstance(dates, (tuple, list)) and len(dates) else (d_min, d_max)
    categories = pick("Course category", default.categories, "cat")
    types = pick("Course type", default.types, "type")
    levels = pick("Course level", default.levels, "level")
    with st.expander("Learner filters", expanded=True):
        age_range = st.slider("Age range", default.age_range[0], default.age_range[1], default.age_range, key="f_age")
        segs = pick("Segment", default.segments, "seg", st)
    st.button("Reset filters", on_click=reset_filters, width="stretch")
    st.divider()
    st.caption(f"Currency assumed: {CURRENCY} (the workbook has no currency column).")

sel = Selection(date_start=pd.Timestamp(start), date_end=pd.Timestamp(end), categories=categories, levels=levels,
                types=types, payments=default.payments, expertise=default.expertise, genders=default.genders,
                age_range=tuple(age_range), segments=segs, tiers=default.tiers)
m, s = apply_selection(master, students, sel)
prev_m = previous_period(master, students, sel)

k = an.compute_kpis(m)
kp = an.compute_kpis(prev_m) if not prev_m.empty else {key: None for key in k}
courses_all = data["courses"]
ctx = {
    "data": data, "m": m, "s": s, "k": k, "kp": kp,
    "courses_f": courses_all[courses_all["CourseCategory"].isin(categories) & courses_all["CourseLevel"].isin(levels)
                             & courses_all["CourseType"].isin(types)],
}
ctx["cstats"] = an.course_stats(m, ctx["courses_f"])
ctx["recommender"] = get_recommender(data["courses"], data["transactions"])

# ------------------------------------------------------------------- header --
st.markdown('<div class="main-title">EduPro Learning Analytics</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">Revenue, courses, learners, segments and recommendations · '
            f'{start:%d %b %Y} to {end:%d %b %Y} · {k["enrollments"]:,} enrollments in view</div>', unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Revenue", "Courses", "Learners & Segments", "Recommender", "Model Evaluation", "Insights & Data"])
with tabs[0]: views_sales.overview(ctx)
with tabs[1]: views_sales.revenue(ctx)
with tabs[2]: views_sales.courses(ctx)
with tabs[3]: views_models.segments(ctx)
with tabs[4]: views_models.recommender(ctx)
with tabs[5]: views_models.evaluation(ctx)
with tabs[6]: views_models.insights_data(ctx)

st.markdown('<div class="footer"><b>EduPro Learning Analytics</b> · Python, scikit-learn, Plotly and Streamlit</div>',
            unsafe_allow_html=True)
