"""Colours, number formats and shared figure styling."""
import plotly.graph_objects as go

from config import CURRENCY

BLACK, TEAL, GREY = "#171717", "#0F766E", "#737373"
LIGHT, AMBER, BLUE, PINK, VIOLET, RED = "#E5E7EB", "#B45309", "#2563EB", "#DB2777", "#7C3AED", "#DC2626"

CATEGORY_PALETTE = ["#0F766E", "#171717", "#B45309", "#7C3AED", "#2563EB", "#DB2777",
                    "#65A30D", "#DC2626", "#0891B2", "#CA8A04", "#4B5563", "#9333EA"]
LEVEL_ORDER = ["Beginner", "Intermediate", "Advanced"]
LEVEL_COLORS = {"Beginner": TEAL, "Intermediate": AMBER, "Advanced": BLACK}
TYPE_COLORS = {"Free": "#A3A3A3", "Paid": TEAL}
GENDER_COLORS = {"Female": PINK, "Male": BLUE}
PAYMENT_COLORS = {"PayPal": BLUE, "Credit Card": BLACK, "Bank Transfer": TEAL}
SEGMENT_COLORS = {"Power Learners": TEAL, "Active Casual Learners": BLUE, "Lapsed Casual Learners": AMBER}
TIER_COLORS = {"One-time": "#A3A3A3", "Occasional (2-4)": BLUE, "Power (5+)": TEAL}
QUADRANT_COLORS = {"Stars": TEAL, "Hidden gems": BLUE, "Fix quality": RED, "Low impact": "#A3A3A3"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

_category_map: dict = {}


def register_categories(categories) -> None:
    """Fix one colour per category so it never changes when slicers change."""
    _category_map.clear()
    for i, name in enumerate(sorted(set(categories))):
        _category_map[name] = CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)]


def category_colors() -> dict:
    return dict(_category_map)


def money(value: float, short: bool = False) -> str:
    if short:
        if abs(value) >= 1e6:
            return f"{CURRENCY}{value / 1e6:.2f}M"
        if abs(value) >= 1e3:
            return f"{CURRENCY}{value / 1e3:.1f}K"
    return f"{CURRENCY}{value:,.0f}"


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Common look. The legend sits just above the plot area, the title above the legend."""
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Arial, sans-serif", color=BLACK, size=12),
        title=dict(font=dict(size=15, color=BLACK), x=0.01, xanchor="left", y=0.97, yanchor="top"),
        margin=dict(l=20, r=20, t=88 if legend else 56, b=30), showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", title_text="", font=dict(color=BLACK)),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=LIGHT, tickfont=dict(color=BLACK), title_font=dict(color=BLACK))
    fig.update_yaxes(gridcolor="#EFEFEF", zeroline=False, tickfont=dict(color=BLACK), title_font=dict(color=BLACK))
    return fig


def empty_fig(message: str = "No data for the selected filters", height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=GREY),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height, legend=False)
