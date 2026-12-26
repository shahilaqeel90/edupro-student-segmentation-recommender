"""Tabs: Learners and segments, Recommender, Model evaluation, Insights and data."""
import pandas as pd
import streamlit as st

from config import DEFAULT_WEIGHTS, REPORT_DIR, TOP_N
from dashboard import charts_models as cm
from dashboard import charts_people as cp
from dashboard.theme import money
from dashboard.ui import kpi_card, note, section, show

PLAYBOOK = {
    "Power Learners": "Protect and grow: bundles, early access, loyalty perks, ask for reviews and referrals.",
    "Active Casual Learners": "Convert: offer a first or second paid course soon after enrollment.",
    "Lapsed Casual Learners": "Win back: re-engagement mail featuring a top-rated free course.",
}


def segments(ctx):
    s, m = ctx["s"], ctx["m"]
    if s.empty:
        st.warning("No learners match the current slicers.")
        return
    note("Segments come from K-Means on recency, frequency and spend and describe full-year behaviour; "
         "the slicers decide which learners are counted below.")
    live = s.groupby("Segment").agg(Learners=("UserID", "count"), Avg_Enrollments=("Total_Enrollments", "mean"),
                                    Avg_Spend=("Total_Spending", "mean"), Revenue=("Total_Spending", "sum"),
                                    Avg_Days_Since_Last=("Recency_Days", "mean")).reset_index().sort_values("Avg_Enrollments", ascending=False)
    live["Student_Share"] = live["Learners"] / live["Learners"].sum()
    live["Revenue_Share"] = live["Revenue"] / max(live["Revenue"].sum(), 1)
    for col, r in zip(st.columns(len(live)), live.itertuples()):
        with col:
            kpi_card(r.Segment, f"{r.Learners:,} learners", wrap=True,
                     sub=f"{r.Avg_Enrollments:.1f} enrollments · {money(r.Avg_Spend)} avg spend · {r.Avg_Days_Since_Last:.0f} days since last")
    a, b = st.columns([2, 3])
    with a: show(cp.segment_donut(s))
    with b: show(cp.segment_share_compare(live))
    a, b = st.columns(2)
    with a: show(cp.enrollments_per_student(s))
    with b: show(cp.lorenz_chart(m))
    a, b = st.columns(2)
    with a: show(cp.segment_pca_scatter(s))
    with b: show(cp.segment_profile_bars(live.rename(columns={"Avg_Enrollments": "Average_Enrollments", "Avg_Spend": "Average_Spending",
                                                              "Avg_Days_Since_Last": "Avg_Recency_Days"})))
    section("Suggested action per segment")
    for r in live.itertuples():
        note(f"<b>{r.Segment}</b> ({r.Learners:,} learners): {PLAYBOOK.get(r.Segment, 'Review the profile and decide an action.')}")


def recommender(ctx):
    s, rec, m_all = ctx["s"], ctx["recommender"], ctx["data"]["master"]
    if s.empty:
        st.warning("No learners match the current slicers.")
        return
    note("Score = weighted mix of content fit, collaborative filtering, popularity and rating. "
         "Change the weights to see how the ranking reacts.")
    with st.expander("Adjust weights"):
        cols = st.columns(4)
        weights = {name: cols[i].slider(name.capitalize(), 0.0, 1.0, float(DEFAULT_WEIGHTS[name]), 0.05, key=f"w_{name}")
                   for i, name in enumerate(DEFAULT_WEIGHTS)}
        if sum(weights.values()) == 0:
            st.warning("All weights are zero; using the defaults.")
            weights = dict(DEFAULT_WEIGHTS)
    top_n = st.slider("Courses to recommend", 3, 10, TOP_N, key="rec_top_n")
    ids = s.sort_values("UserID")
    labels = {r.UserID: f"{r.UserID} · {r.Segment} · {int(r.Total_Enrollments)} enrollment{'s' if r.Total_Enrollments != 1 else ''}"
              for r in ids.itertuples()}
    chosen = st.selectbox("Learner", list(labels), format_func=labels.get, key="rec_student")
    row = ids[ids["UserID"] == chosen].iloc[0]
    cols = st.columns(4)
    with cols[0]: kpi_card("Segment", row["Segment"], wrap=True)
    with cols[1]: kpi_card("Enrollments", f"{int(row['Total_Enrollments'])}")
    with cols[2]: kpi_card("Total spend", money(row["Total_Spending"]))
    with cols[3]: kpi_card("Preferred category", row["Preferred_Category"], wrap=True)
    st.write("")
    history = m_all[m_all["UserID"] == chosen][["TransactionDate", "CourseLabel", "CourseCategory", "CourseLevel", "CourseType", "Amount"]]
    history = history.assign(TransactionDate=history["TransactionDate"].dt.date)
    recs = rec.recommend(chosen, top_n, weights)
    section(f"Top {top_n} recommendations")
    if recs.empty:
        st.info("This learner has already taken every course in the catalogue.")
    else:
        st.dataframe(recs[["Rank", "CourseLabel", "CourseCategory", "CourseLevel", "CourseType", "CoursePrice", "CourseRating",
                           "Score", "Reason"]], width="stretch", hide_index=True)
        st.download_button("Download (CSV)", recs.to_csv(index=False).encode("utf-8"), f"edupro_recommendations_{chosen}.csv", "text/csv")
    a, b = st.columns([3, 2])
    with a: show(cm.score_breakdown(recs, weights))
    with b: show(cm.history_bars(history))
    with st.expander("Learning history"):
        st.dataframe(history.sort_values("TransactionDate", ascending=False), width="stretch", hide_index=True)
    with st.expander("Batch export for all learners currently shown"):
        if st.button("Generate", key="batch_btn"):
            frames = []
            with st.spinner("Scoring every learner..."):
                for uid in s["UserID"]:
                    r = rec.recommend(uid, top_n, weights)
                    if not r.empty:
                        frames.append(r[["Rank", "CourseID", "CourseLabel", "Score"]].assign(UserID=uid))
            batch = pd.concat(frames) if frames else pd.DataFrame()
            st.success(f"Built {len(batch):,} recommendations for {s.shape[0]:,} learners.")
            st.download_button("Download batch (CSV)", batch.to_csv(index=False).encode("utf-8"), "edupro_batch_recommendations.csv",
                               "text/csv", key="batch_dl")


def evaluation(ctx):
    d = ctx["data"]
    metrics, comp, rm = d["seg_metrics"], d["seg_compare"], d["rec_metrics"]
    if metrics.empty or rm.empty:
        st.error("Evaluation files not found. Run `python src/model_evaluation.py` first.")
        return
    mv = dict(zip(metrics["Metric"], metrics["Value"]))
    section("Segmentation")
    cols = st.columns(4)
    with cols[0]: kpi_card("Clusters (K)", f"{int(mv['Number of Clusters'])}")
    with cols[1]: kpi_card("Silhouette", f"{mv['Silhouette Score']:.3f}")
    with cols[2]: kpi_card("Davies-Bouldin (lower is better)", f"{mv['Davies-Bouldin Score']:.3f}")
    with cols[3]: kpi_card("Stability across seeds (ARI)", f"{comp['Seed_Stability_ARI'].dropna().iloc[0]:.2f}")
    a, b = st.columns(2)
    with a: show(cm.segmentation_comparison_chart(comp))
    with b: show(cp.k_selection_chart(d["k_table"]))
    note("K=2 scores highest on silhouette because learners split cleanly into one-off and heavy learners. K=3 keeps that split and "
         "also separates recent from lapsed casual learners, which is more useful for campaigns.")

    section("Recommender: hide each learner's latest enrollment, is it in the top 5?")
    k5 = rm[rm["K"] == 5].set_index("Method")
    cols = st.columns(4)
    with cols[0]: kpi_card("Learners tested", f"{int(k5['EvalStudents'].iloc[0]):,}")
    with cols[1]: kpi_card("Random", f"{k5.loc['Random', 'HitRate']:.1%}")
    with cols[2]: kpi_card("First version (rules)", f"{k5.loc['Rule-based (v1)', 'HitRate']:.1%}")
    with cols[3]: kpi_card("Hybrid", f"{k5.loc['Hybrid (v2)', 'HitRate']:.1%}")
    show(cm.recommender_hit_bars(rm, 5))
    h, r1, rnd = k5.loc["Hybrid (v2)"], k5.loc["Rule-based (v1)"], k5.loc["Random"]
    if h["HitRate_CI_Low"] > r1["HitRate_CI_High"]:
        verdict = "The hybrid model is clearly better than the first rule-based version."
    elif h["HitRate"] > r1["HitRate"]:
        verdict = ("The hybrid model scores higher than the first version, but the intervals overlap, so treat it as "
                   "'at least as good', not as a proven improvement.")
    else:
        verdict = "The hybrid model does not beat the first version on this data."
    note(f"A random list already hits {rnd['HitRate']:.1%} of the time; the hybrid reaches {h['HitRate']:.1%}. {verdict} "
         f"Its main advantages are broader catalogue coverage ({h['Coverage']:.0%} vs {k5.loc['Popularity', 'Coverage']:.0%} for "
         "popularity) and a stated reason for every suggestion.", warn=True)
    with st.expander("Full metrics table"):
        st.dataframe(rm.round(4), width="stretch", hide_index=True)


def insights_data(ctx):
    section("Key insights")
    path = REPORT_DIR / "key_insights.md"
    if path.exists():
        body = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                if not ln.startswith("# ") and not ln.startswith("_Generated by")]
        with st.expander("Read the findings", expanded=True):
            st.markdown("\n".join(body))
    else:
        st.info("Run `python src/insights.py` to generate the written findings.")

    section("Data quality")
    dq = ctx["data"]["dq"]
    if dq.empty:
        st.info("Run `python src/data_quality.py` first.")
    else:
        counts = dq["Status"].value_counts()
        cols = st.columns(4)
        for col, status in zip(cols, ["PASS", "WARN", "FAIL", "INFO"]):
            with col: kpi_card(status, f"{int(counts.get(status, 0))}")
        note("Two warnings affect interpretation: some course names are shared by two different courses, and teachers are linked "
             "to courses only through transactions.", warn=True)
        with st.expander("All checks"):
            st.dataframe(dq, width="stretch", hide_index=True)

    section("Data explorer")
    options = {"Enrollments (filtered)": ctx["m"], "Learners (filtered)": ctx["s"],
               "Courses": ctx["data"]["courses"], "Teachers": ctx["data"]["teachers"]}
    pick = st.selectbox("Table", list(options), key="explorer_table")
    df = options[pick]
    df = df.assign(**{c: df[c].dt.date for c in df.columns if str(df[c].dtype).startswith("datetime")})
    st.caption(f"{len(df):,} rows x {df.shape[1]} columns")
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download as CSV", df.to_csv(index=False).encode("utf-8"), "edupro_export.csv", "text/csv")
