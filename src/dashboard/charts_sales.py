"""Revenue, enrollment and course charts (all Plotly, all pure functions)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import CURRENCY
from dashboard import analytics as an
from dashboard.theme import (BLACK, GREY, LEVEL_COLORS, LEVEL_ORDER, QUADRANT_COLORS, RED, TEAL, TYPE_COLORS,
                             category_colors, empty_fig, style)

MONEY_AXIS = dict(tickprefix=CURRENCY, separatethousands=True)


def _month_label(months: pd.Series) -> pd.Series:
    """'2025-03' -> 'Mar 25' (kept as text so the axis stays categorical)."""
    return pd.to_datetime(months + "-01").dt.strftime("%b %y")


def _short_money(v: float) -> str:
    return f"{CURRENCY}{v / 1000:,.0f}K" if v >= 1000 else f"{CURRENCY}{v:,.0f}"


# overview
def monthly_revenue_enrollments(m):
    """Revenue bars with an enrollment line on a second axis (both axes start at zero)."""
    if m.empty:
        return empty_fig()
    g = m.groupby("Month").agg(Revenue=("Amount", "sum"), Enrollments=("TransactionID", "count")).reset_index()
    g["Label"] = _month_label(g["Month"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=g["Label"], y=g["Revenue"], name="Revenue", marker_color=TEAL,
                hovertemplate=f"%{{x}}<br>Revenue: {CURRENCY}%{{y:,.0f}}<extra></extra>")
    fig.add_scatter(x=g["Label"], y=g["Enrollments"], name="Enrollments", mode="lines+markers",
                    line=dict(color=BLACK, width=2.5), secondary_y=True)
    fig.update_yaxes(title_text="Revenue", secondary_y=False, rangemode="tozero", **MONEY_AXIS)
    fig.update_yaxes(title_text="Enrollments", secondary_y=True, showgrid=False, range=[0, g["Enrollments"].max() * 1.25])
    fig.update_xaxes(type="category")
    fig.update_layout(title="Monthly revenue and enrollments")
    return style(fig)


def revenue_share_donut(m):
    paid = m[m["Amount"] > 0]
    if paid.empty:
        return empty_fig("No paid enrollments for the selected filters")
    g = paid.groupby("CourseCategory")["Amount"].sum().reset_index().sort_values("Amount", ascending=False)
    cmap = category_colors()
    fig = go.Figure(go.Pie(labels=g["CourseCategory"], values=g["Amount"], hole=0.58, sort=False,
                           marker=dict(colors=[cmap.get(c) for c in g["CourseCategory"]]),
                           textinfo="percent", hovertemplate="%{label}<br>" + CURRENCY + "%{value:,.0f}<extra></extra>"))
    fig.update_layout(title="Revenue share by category")
    return style(fig, legend=True)


def enrollments_by_category(m):
    if m.empty:
        return empty_fig()
    g = m.groupby("CourseCategory").size().sort_values()
    fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h", marker_color="#404040", text=g.values,
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} enrollments<extra></extra>"))
    fig.update_xaxes(range=[0, g.max() * 1.15])
    fig.update_layout(title="Enrollments by category")
    return style(fig, legend=False)


def free_vs_paid_monthly(m):
    if m.empty:
        return empty_fig()
    g = m.groupby(["Month", "CourseType"]).size().reset_index(name="Enrollments")
    g["Label"] = _month_label(g["Month"])
    fig = px.bar(g, x="Label", y="Enrollments", color="CourseType", color_discrete_map=TYPE_COLORS,
                 title="Free vs paid enrollments per month", barmode="stack", labels={"Label": "", "CourseType": ""})
    fig.update_xaxes(type="category")
    return style(fig)


# revenue
def revenue_category_level(m):
    paid = m[m["Amount"] > 0]
    if paid.empty:
        return empty_fig("No paid enrollments for the selected filters")
    g = paid.groupby(["CourseCategory", "CourseLevel"])["Amount"].sum().reset_index()
    order = g.groupby("CourseCategory")["Amount"].sum().sort_values().index
    fig = px.bar(g, x="Amount", y="CourseCategory", color="CourseLevel", orientation="h", barmode="stack",
                 category_orders={"CourseCategory": list(order), "CourseLevel": LEVEL_ORDER},
                 color_discrete_map=LEVEL_COLORS, labels={"Amount": "Revenue", "CourseCategory": "", "CourseLevel": ""},
                 title="Revenue by category and level")
    fig.update_xaxes(**MONEY_AXIS)
    return style(fig, height=430)


def pareto_courses(m, top=25):
    paid = m[m["Amount"] > 0]
    if paid.empty:
        return empty_fig("No paid enrollments for the selected filters")
    g = paid.groupby("CourseLabel")["Amount"].sum().sort_values(ascending=False).head(top).reset_index()
    g["Cumulative"] = g["Amount"].cumsum() / paid["Amount"].sum() * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=g["CourseLabel"], y=g["Amount"], name="Revenue", marker_color=TEAL)
    fig.add_scatter(x=g["CourseLabel"], y=g["Cumulative"], name="Cumulative %", mode="lines+markers",
                    line=dict(color=BLACK), secondary_y=True)
    fig.add_scatter(x=g["CourseLabel"], y=[80] * len(g), name="80% of revenue", mode="lines",
                    line=dict(color=RED, dash="dot"), secondary_y=True)
    fig.update_yaxes(title_text="Revenue", secondary_y=False, **MONEY_AXIS)
    fig.update_yaxes(title_text="Cumulative %", range=[0, 105], tickvals=[0, 20, 40, 60, 80, 100], secondary_y=True, showgrid=False)
    fig.update_xaxes(tickangle=-45)
    fig.update_layout(title="Pareto: how few courses carry the revenue")
    style(fig, height=460)
    fig.update_layout(margin=dict(b=140))
    return fig


def price_vs_enrollment_bubble(m):
    paid = m[m["Amount"] > 0]
    if paid.empty:
        return empty_fig("No paid enrollments for the selected filters")
    g = paid.groupby(["CourseLabel", "CourseCategory", "CoursePrice", "CourseRating"]).agg(
        Enrollments=("TransactionID", "count"), Revenue=("Amount", "sum")).reset_index()
    fig = px.scatter(g, x="CoursePrice", y="Enrollments", size="Revenue", color="CourseCategory",
                     color_discrete_map=category_colors(), hover_name="CourseLabel",
                     hover_data={"CourseRating": ":.2f", "Revenue": ":,.0f"}, size_max=45,
                     labels={"CoursePrice": "Course price", "CourseCategory": ""},
                     title="Paid courses: price vs demand (bubble size = revenue)")
    fig.update_xaxes(tickprefix=CURRENCY)
    style(fig, height=430)
    fig.update_layout(legend=dict(orientation="v", x=1.01, xanchor="left", y=1, yanchor="top"),
                      margin=dict(r=170, t=56))
    return fig


# courses
def rating_vs_enrollment(cs):
    """Course level scatter with a straight-line trend and Pearson r."""
    if cs.empty or cs["Enrollments"].sum() == 0:
        return empty_fig()
    fig = px.scatter(cs, x="CourseRating", y="Enrollments", color="CourseType", color_discrete_map=TYPE_COLORS,
                     hover_name="CourseLabel", hover_data={"CourseCategory": True, "Revenue": ":,.0f"},
                     labels={"CourseRating": "Course rating", "CourseType": ""})
    fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
    r = cs["CourseRating"].corr(cs["Enrollments"])
    if len(cs) > 2 and cs["CourseRating"].nunique() > 1:
        slope, intercept = np.polyfit(cs["CourseRating"], cs["Enrollments"], 1)
        xs = np.array([cs["CourseRating"].min(), cs["CourseRating"].max()])
        fig.add_scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend", line=dict(color=BLACK, dash="dash"))
    fig.update_layout(title=f"Rating vs enrollments (r = {r:.2f})")
    return style(fig, height=430)


def quality_quadrant(cs):
    """Demand vs rating with median cut-offs and a coloured quadrant label."""
    if cs.empty or cs["Enrollments"].sum() == 0:
        return empty_fig()
    q = an.classify_courses(cs)
    fig = px.scatter(q, x="CourseRating", y="Enrollments", color="Quadrant", color_discrete_map=QUADRANT_COLORS,
                     hover_name="CourseLabel", hover_data={"CourseCategory": True, "CourseType": True},
                     labels={"CourseRating": "Course rating", "Quadrant": ""}, title="Course portfolio map")
    fig.add_vline(x=q["CourseRating"].median(), line_dash="dot", line_color=GREY)
    fig.add_hline(y=q["Enrollments"].median(), line_dash="dot", line_color=GREY)
    fig.update_traces(marker=dict(size=13, line=dict(width=1, color="white")))
    return style(fig, height=430)


def overpriced_courses_bar(cs):
    """Paid courses sorted by rating, highlighting those rated below 2.5."""
    paid = cs[cs["CoursePrice"] > 0].copy()
    if paid.empty:
        return empty_fig("No paid courses in the selection")
    paid["Flag"] = np.where(paid["CourseRating"] < 2.5, "Rated below 2.5", "Rated 2.5 or more")
    paid = paid.sort_values("CourseRating")
    fig = px.bar(paid, x="CourseRating", y="CourseLabel", orientation="h", color="Flag",
                 color_discrete_map={"Rated below 2.5": RED, "Rated 2.5 or more": TEAL},
                 hover_data={"CoursePrice": ":,.0f", "Revenue": ":,.0f"},
                 labels={"CourseRating": "Course rating", "CourseLabel": "", "Flag": ""}, title="Paid courses ranked by rating")
    fig.update_xaxes(range=[0, 5])
    return style(fig, height=max(380, 24 * len(paid) + 130))


def revenue_by_category(m):
    paid = m[m["Amount"] > 0]
    if paid.empty:
        return empty_fig("No paid enrollments for the selected filters")
    g = paid.groupby("CourseCategory")["Amount"].sum().sort_values()
    share = g / g.sum()
    fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h", marker_color=TEAL, cliponaxis=False,
                           text=[f"{_short_money(v)} · {s:.0%}" for v, s in zip(g.values, share)], textposition="outside",
                           hovertemplate="%{y}<br>" + CURRENCY + "%{x:,.0f}<extra></extra>"))
    fig.update_xaxes(range=[0, g.max() * 1.3], **MONEY_AXIS)
    fig.update_layout(title="Revenue by category")
    return style(fig, legend=False)
