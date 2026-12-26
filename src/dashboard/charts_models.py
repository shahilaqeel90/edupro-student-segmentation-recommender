"""Charts for the recommender and the model-evaluation tab."""
import plotly.express as px
import plotly.graph_objects as go

from dashboard.theme import AMBER, BLACK, BLUE, GREY, RED, TEAL, empty_fig, style

METHOD_COLORS = {"Random": "#A3A3A3", "Popularity": GREY, "Top Rated": "#D1D5DB", "Rule-based (v1)": AMBER,
                 "Item-CF": BLUE, "Hybrid (v2)": TEAL}


def score_breakdown(recs, weights):
    """Stacked bar showing how much each signal adds to the final score."""
    if recs is None or recs.empty:
        return empty_fig("No recommendations available")
    total = sum(weights.values()) or 1
    fig = go.Figure()
    colors = {"Content": TEAL, "Collaborative": BLUE, "Popularity": AMBER, "Quality": BLACK}
    for name, color in colors.items():
        fig.add_bar(y=recs["CourseLabel"], x=recs[name] * weights[name.lower()] / total, name=name, orientation="h", marker_color=color)
    fig.update_layout(barmode="stack", title="Contribution of each signal to the score")
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="Score")
    return style(fig, height=360)


def history_donut(history):
    if history is None or history.empty:
        return empty_fig("No enrollments yet")
    g = history["CourseCategory"].value_counts().reset_index()
    g.columns = ["Category", "Courses"]
    fig = px.pie(g, names="Category", values="Courses", hole=0.55, title="This learner's category mix")
    return style(fig, height=340)


def recommender_hit_bars(metrics, k=5):
    d = metrics[metrics["K"] == k]
    if d.empty:
        return empty_fig("Run python src/model_evaluation.py first")
    fig = go.Figure()
    for r in d.itertuples():
        fig.add_bar(x=[r.Method], y=[r.HitRate * 100], marker_color=METHOD_COLORS.get(r.Method, GREY), name=r.Method, showlegend=False,
                    error_y=dict(type="data", symmetric=False, array=[(r.HitRate_CI_High - r.HitRate) * 100],
                                 arrayminus=[(r.HitRate - r.HitRate_CI_Low) * 100], color="#404040"))
        fig.add_annotation(x=r.Method, y=r.HitRate_CI_High * 100 + 0.6, text=f"<b>{r.HitRate:.1%}</b>", showarrow=False)
    rnd = d[d["Method"] == "Random"]["HitRate"]
    if len(rnd):
        fig.add_scatter(x=list(d["Method"]), y=[float(rnd.iloc[0]) * 100] * len(d), mode="lines", name="Random guessing",
                        line=dict(color=RED, dash="dot"))
    fig.update_yaxes(title=f"Hit rate @ {k} (%)", range=[0, d["HitRate_CI_High"].max() * 100 * 1.2])
    fig.update_layout(title=f"Is the hidden course in the top {k}? (bars show 95% intervals)")
    return style(fig)






def segmentation_comparison_chart(comp):
    if comp.empty:
        return empty_fig()
    names = {"baseline": "First version<br>(9 features, K=2)", "same K": "RFM features<br>K=2", "chosen": "RFM features<br>K=3 (chosen)"}
    labels = [next((v for key, v in names.items() if key in setup), setup) for setup in comp["Setup"]]
    fig = go.Figure(go.Bar(x=labels, y=comp["Silhouette"], marker_color=[AMBER, BLUE, TEAL][:len(comp)],
                           text=comp["Silhouette"].round(3), textposition="outside", cliponaxis=False))
    fig.update_yaxes(title="Silhouette score", range=[0, comp["Silhouette"].max() * 1.2])
    fig.update_layout(title="Silhouette: first version vs RFM features")
    return style(fig, legend=False)


def history_bars(history):
    if history is None or history.empty:
        return empty_fig("No enrollments yet")
    g = history["CourseCategory"].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h", marker_color=TEAL, text=g.values, textposition="outside",
                           cliponaxis=False))
    fig.update_xaxes(range=[0, g.max() * 1.2], dtick=1)
    fig.update_layout(title="Categories this learner has taken")
    return style(fig, height=360, legend=False)
