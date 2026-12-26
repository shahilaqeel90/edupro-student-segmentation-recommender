"""Learner and segment charts."""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard import analytics as an
from dashboard.theme import (AMBER, BLACK, GREY, SEGMENT_COLORS, TEAL, TIER_COLORS, empty_fig, style)


# students


def enrollments_per_student(s):
    if s.empty:
        return empty_fig()
    g = s.groupby(["Total_Enrollments", "Engagement_Tier"]).size().reset_index(name="Learners")
    fig = px.bar(g, x="Total_Enrollments", y="Learners", color="Engagement_Tier", color_discrete_map=TIER_COLORS,
                 labels={"Total_Enrollments": "Enrollments per learner", "Engagement_Tier": ""},
                 title="Enrollments per learner (nobody has 5 to 8)")
    fig.update_xaxes(dtick=1)
    return style(fig)


def lorenz_chart(m):
    spend = m.groupby("UserID")["Amount"].sum()
    if spend.empty or spend.sum() == 0:
        return empty_fig("No spending in the selection")
    l = an.lorenz_curve(spend)
    t10, t20 = an.top_share(spend, 0.10), an.top_share(spend, 0.20)
    fig = go.Figure()
    fig.add_scatter(x=l["LearnerShare"] * 100, y=l["RevenueShare"] * 100, fill="tozeroy", name="Actual",
                    line=dict(color=TEAL), fillcolor="rgba(15,118,110,0.18)")
    fig.add_scatter(x=[0, 100], y=[0, 100], name="Perfect equality", line=dict(color=GREY, dash="dash"))
    fig.add_annotation(xref="paper", yref="paper", x=0.03, y=0.97, showarrow=False, align="left", bgcolor="#FFFFFF",
                       text=f"Top 10% of learners: <b>{t10:.0%}</b> of revenue<br>Top 20% of learners: <b>{t20:.0%}</b> of revenue")
    fig.update_xaxes(title="Cumulative % of learners (lowest spenders first)")
    fig.update_yaxes(title="Cumulative % of revenue")
    fig.update_layout(title="Revenue concentration (Lorenz curve)")
    return style(fig)


# segments
def segment_donut(s):
    if s.empty:
        return empty_fig()
    g = s["Segment"].value_counts().reset_index()
    g.columns = ["Segment", "Learners"]
    fig = go.Figure(go.Pie(labels=g["Segment"], values=g["Learners"], hole=0.6, sort=False,
                           marker=dict(colors=[SEGMENT_COLORS.get(x, GREY) for x in g["Segment"]]), textinfo="percent"))
    fig.update_layout(title="Student segments")
    return style(fig)


def segment_profile_bars(summary):
    if summary.empty:
        return empty_fig()
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Avg enrollments", "Avg spend", "Days since last enrollment"))
    for col, metric in enumerate(["Average_Enrollments", "Average_Spending", "Avg_Recency_Days"], start=1):
        fig.add_bar(x=summary["Segment"], y=summary[metric], marker_color=[SEGMENT_COLORS.get(x, GREY) for x in summary["Segment"]],
                    text=summary[metric].round(1), textposition="outside", cliponaxis=False, name="", row=1, col=col,
                    hovertemplate="%{x}: %{y:,.1f}<extra></extra>")
        fig.update_yaxes(range=[0, summary[metric].max() * 1.2], row=1, col=col)
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(title="What defines each segment (teal = Power, blue = Active casual, amber = Lapsed)")
    return style(fig, height=380, legend=False)


def segment_share_compare(summary):
    if summary.empty:
        return empty_fig()
    long = summary.melt(id_vars="Segment", value_vars=["Student_Share", "Revenue_Share"], var_name="Measure", value_name="Share")
    long["Measure"] = long["Measure"].map({"Student_Share": "Share of learners", "Revenue_Share": "Share of revenue"})
    fig = px.bar(long, x="Segment", y="Share", color="Measure", barmode="group", text=long["Share"].map("{:.0%}".format),
                 color_discrete_map={"Share of learners": "#A3A3A3", "Share of revenue": TEAL}, title="Learners vs revenue by segment")
    fig.update_yaxes(tickformat=".0%", title="")
    fig.update_xaxes(title="")
    fig.update_layout(legend_title_text="")
    return style(fig)


def segment_pca_scatter(s, max_points=3000):
    if s.empty or "PCA1" not in s:
        return empty_fig()
    d = s.sample(min(len(s), max_points), random_state=1)
    fig = px.scatter(d, x="PCA1", y="PCA2", color="Segment", color_discrete_map=SEGMENT_COLORS, opacity=0.6,
                     hover_data={"UserID": True, "Total_Enrollments": True, "Total_Spending": ":,.0f", "Recency_Days": True,
                                 "PCA1": False, "PCA2": False}, labels={"Segment": ""}, title="Segments in two dimensions (PCA)")
    return style(fig, height=430)


def k_selection_chart(k_table):
    d = k_table[k_table["Setup"].str.startswith("RFM")]
    if d.empty:
        return empty_fig()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Silhouette (higher is better)", "Inertia (elbow view)"))
    fig.add_scatter(x=d["K"], y=d["Silhouette"], mode="lines+markers", line=dict(color=TEAL), name="Silhouette, RFM features", row=1, col=1)
    fig.add_scatter(x=d["K"], y=d["Inertia"], mode="lines+markers", line=dict(color=BLACK), name="Inertia, RFM features", row=1, col=2)
    base = k_table[k_table["Setup"].str.startswith("Baseline")]
    if not base.empty:
        fig.add_scatter(x=base["K"], y=base["Silhouette"], mode="lines+markers", line=dict(color=AMBER, dash="dot"),
                        name="Silhouette, first version", row=1, col=1)
    fig.update_xaxes(title="Number of clusters (K)", dtick=1)
    fig.update_layout(title="Choosing the number of segments")
    style(fig, height=400, legend=True)
    fig.update_layout(legend=dict(x=0.5, xanchor="center", y=-0.28, yanchor="top"), margin=dict(t=70, b=90))
    return fig
