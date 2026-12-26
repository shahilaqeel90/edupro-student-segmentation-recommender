"""Streamlit presentation helpers: page style, KPI cards, chart wrapper."""
import itertools
import re

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { width: 100%; max-width: none; padding-left: 1.5rem; padding-right: 1.5rem; }
[data-testid="stSidebar"] { min-width: 240px; }
[data-testid="stSidebar"][aria-expanded="true"] { width: 240px; }
[data-testid="stSidebar"][aria-expanded="true"] > div:first-child { width: 240px; }
section[data-testid="stSidebar"] { width: 240px !important; min-width: 240px !important; }
section[data-testid="stSidebar"] > div:first-child { width: 240px !important; }
@media (max-width: 640px) {
  section[data-testid="stSidebar"][aria-expanded="true"] { width: 240px !important; min-width: 240px !important; }
  section[data-testid="stSidebar"][aria-expanded="true"] > div:first-child { width: 240px !important; }
  .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
}
.main-title { font-size: 30px; font-weight: 800; letter-spacing: -1px; margin-bottom: 2px; }
.subtitle { font-size: 14px; color: #737373; margin-bottom: 18px; }
.section-title { font-size: 18px; font-weight: 700; margin: 16px 0 10px 0; }
.kpi { background:#fff; border:1px solid #E5E7EB; border-radius:12px; padding:14px 16px; min-height:104px; }
.kpi-label { font-size:11px; color:#737373; font-weight:700; letter-spacing:.3px; text-transform:uppercase;
             overflow-wrap:normal; word-break:normal; hyphens:none; }
.kpi-value { font-size:clamp(18px, 1.7vw, 25px); font-weight:800; margin-top:6px; line-height:1.15;
             white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:#171717; }
.kpi-value.wrap { white-space:normal; }
.kpi-sub { font-size:12px; color:#737373; margin-top:6px; line-height:1.35; }
.kpi-delta { font-size:12px; margin-top:6px; font-weight:600; }
.up { color:#0F766E; } .down { color:#DC2626; } .flat { color:#737373; }
.note { background:#fff; border-left:4px solid #0F766E; border-radius:6px; padding:10px 14px; font-size:13.5px;
        color:#262626; margin:6px 0 12px 0; }
.warn { border-left-color:#B45309; }
div[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #E5E7EB; border-radius:12px; padding:8px; }
[data-testid="stExpander"] h2 { font-size: 17px; margin-top: 14px; padding-top: 4px; }
.footer { text-align:center; color:#888; font-size:12px; padding-top:26px; border-top:1px solid #E5E7EB; margin-top:30px; }
</style>
"""

_counter = itertools.count()


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def section(text: str):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def note(text: str, warn: bool = False):
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)      # markdown is not parsed inside raw HTML
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def show(fig):
    """Render a Plotly figure full width with an automatic unique key."""
    # theme=None keeps the colours defined in theme.style() whatever light/dark theme the browser uses
    st.plotly_chart(fig, width="stretch", theme=None, key=f"chart_{next(_counter)}")


def kpi_card(label: str, value: str, delta: float | None = None, kind: str = "pct", suffix: str = "",
             sub: str | None = None, wrap: bool = False):
    """``delta`` is a ratio change ('pct') or a percentage-point change ('pp'); ``sub`` is small text under the value."""
    if delta is None:
        delta_html = ""
    else:
        cls = "up" if delta > 0.0005 else "down" if delta < -0.0005 else "flat"
        arrow = "▲" if cls == "up" else "▼" if cls == "down" else "■"
        txt = f"{delta * 100:+.1f}%" if kind == "pct" else f"{delta * 100:+.1f} pp"
        delta_html = f'<div class="kpi-delta {cls}">{arrow} {txt} {suffix}</div>'
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    value_cls = "kpi-value wrap" if wrap else "kpi-value"
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="{value_cls}">{value}</div>'
                f'{sub_html}{delta_html}</div>', unsafe_allow_html=True)
