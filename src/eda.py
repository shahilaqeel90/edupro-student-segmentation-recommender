"""Exploratory analysis outputs.

1. Six static PNG charts in ``reports/eda`` (same file names as before, now
   computed from the master table and with duplicate course names separated).
2. One interactive HTML page per chart in ``reports/charts_html`` plus a single
   scrollable report, ``reports/EduPro_Interactive_Report.html``, so the results
   can be opened without starting Streamlit.

Run:  python src/eda.py
"""
import html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.offline as pyo

from config import CURRENCY, EDA_DIR, EVAL_DIR, HTML_DIR, PROCESSED_DIR, REPORT_DIR
from dashboard import analytics as an
from dashboard import charts_models as cm
from dashboard import charts_people as cp
from dashboard import charts_sales as cs
from dashboard import theme

TEAL, BLACK, GREY = theme.TEAL, theme.BLACK, theme.GREY


# ---------------------------------------------------------------- static PNGs --
def _bar_style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def static_charts(m: pd.DataFrame, users: pd.DataFrame) -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for gender, color in theme.GENDER_COLORS.items():
        ax.hist(users.loc[users["Gender"] == gender, "Age"], bins=range(15, 37), alpha=0.65, label=gender, color=color, edgecolor="white")
    ax.legend()
    _bar_style(ax, "Student age distribution by gender", "Age", "Students")
    fig.tight_layout(); fig.savefig(EDA_DIR / "age_distribution.png", dpi=150); plt.close(fig)

    g = users["Gender"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(g.index, g.values, color=[theme.GENDER_COLORS.get(x, GREY) for x in g.index])
    for i, v in enumerate(g.values):
        ax.text(i, v + 15, f"{v:,} ({v / g.sum():.1%})", ha="center")
    _bar_style(ax, "Gender distribution", "", "Students")
    fig.tight_layout(); fig.savefig(EDA_DIR / "gender_distribution.png", dpi=150); plt.close(fig)

    cat = m.groupby("CourseCategory").size().sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(cat.index, cat.values, color=[theme.category_colors().get(c, TEAL) for c in cat.index])
    for i, v in enumerate(cat.values):
        ax.text(v + 5, i, f"{v:,}", va="center", fontsize=9)
    _bar_style(ax, "Enrollments by course category", "Enrollments", "")
    fig.tight_layout(); fig.savefig(EDA_DIR / "category_popularity.png", dpi=150); plt.close(fig)

    lvl = m["CourseLevel"].value_counts().reindex(theme.LEVEL_ORDER)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.bar(lvl.index, lvl.values, color=[theme.LEVEL_COLORS[x] for x in lvl.index])
    for i, v in enumerate(lvl.values):
        ax.text(i, v + 20, f"{v:,}", ha="center")
    _bar_style(ax, "Enrollments by course level", "", "Enrollments")
    fig.tight_layout(); fig.savefig(EDA_DIR / "course_levels.png", dpi=150); plt.close(fig)

    mon = m.groupby("Month").agg(Enrollments=("TransactionID", "count"), Revenue=("Amount", "sum"))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(mon.index, mon["Enrollments"], marker="o", color=TEAL, label="Enrollments")
    ax.set_ylim(0, mon["Enrollments"].max() * 1.25)
    ax2 = ax.twinx()
    ax2.bar(mon.index, mon["Revenue"], alpha=0.18, color=BLACK, label=f"Revenue ({CURRENCY})")
    ax2.set_ylabel(f"Revenue ({CURRENCY})")
    _bar_style(ax, "Monthly enrollments and revenue", "Month", "Enrollments")
    ax2.spines["top"].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(EDA_DIR / "monthly_transactions.png", dpi=150); plt.close(fig)

    top = m.groupby("CourseLabel").size().sort_values(ascending=False).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top.index, top.values, color=TEAL)
    for i, v in enumerate(top.values):
        ax.text(v + 2, i, f"{v}", va="center", fontsize=9)
    _bar_style(ax, "Top 10 courses by enrollments", "Enrollments", "")
    fig.tight_layout(); fig.savefig(EDA_DIR / "top_courses.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------- interactive report --
def build_figures():
    """Return ({section: [(file name, figure), ...]}, kpis)."""
    m = pd.read_csv(PROCESSED_DIR / "master_transactions.csv", parse_dates=["TransactionDate"])
    st = pd.read_csv(PROCESSED_DIR / "student_segments.csv")
    c = pd.read_csv(PROCESSED_DIR / "courses.csv")
    theme.register_categories(c["CourseCategory"].unique())
    cstats, k = an.course_stats(m, c), an.compute_kpis(m)
    seg = pd.read_csv(EVAL_DIR / "cluster_summary.csv")
    ktab = pd.read_csv(EVAL_DIR / "k_selection.csv")
    rm = pd.read_csv(EVAL_DIR / "recommender_metrics.csv")
    comp = pd.read_csv(EVAL_DIR / "segmentation_comparison.csv")
    return {
        "Overview": [("monthly_revenue_enrollments", cs.monthly_revenue_enrollments(m)),
                     ("revenue_by_category", cs.revenue_by_category(m)),
                     ("enrollments_by_category", cs.enrollments_by_category(m)),
                     ("free_vs_paid_monthly", cs.free_vs_paid_monthly(m))],
        "Revenue": [("revenue_category_level", cs.revenue_category_level(m)), ("pareto_courses", cs.pareto_courses(m)),
                    ("price_vs_enrollment_bubble", cs.price_vs_enrollment_bubble(m))],
        "Courses": [("quality_quadrant", cs.quality_quadrant(cstats)), ("rating_vs_enrollment", cs.rating_vs_enrollment(cstats)),
                    ("overpriced_courses", cs.overpriced_courses_bar(cstats))],
        "Learners and segments": [("segment_donut", cp.segment_donut(st)), ("segment_share", cp.segment_share_compare(seg)),
                                  ("enrollments_per_student", cp.enrollments_per_student(st)), ("lorenz", cp.lorenz_chart(m)),
                                  ("segment_pca", cp.segment_pca_scatter(st)), ("segment_profile", cp.segment_profile_bars(seg))],
        "Model evaluation": [("k_selection", cp.k_selection_chart(ktab)), ("segmentation_comparison", cm.segmentation_comparison_chart(comp)),
                             ("recommender_hit_rate", cm.recommender_hit_bars(rm, 5))],
    }, k


REPORT_CSS = """
body{font-family:Inter,Arial,sans-serif;background:#F7F8FA;color:#171717;margin:0}
.wrap{max-width:1300px;margin:auto;padding:28px 20px}
h1{font-size:30px;margin:0}h2{font-size:21px;margin:34px 0 12px;border-bottom:2px solid #0F766E;padding-bottom:6px}
.sub{color:#737373;margin-bottom:20px}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:14px}.kpi b{display:block;font-size:24px;margin-top:6px}
.kpi span{font-size:11px;color:#737373;text-transform:uppercase;letter-spacing:.4px;font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:16px}
.card{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:6px;overflow:hidden}
.insights{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:6px 22px;line-height:1.55}
"""


def md_to_html(text: str) -> str:
    """Tiny markdown subset (headings, bullets, bold) so the report needs no extra package."""
    import re
    out, in_list = [], False
    for line in text.splitlines():
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(line))
        esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
        if line.startswith("- ") or re.match(r"^\d+\. ", line):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{re.sub(r'^(- |\d+\. )', '', esc)}</li>")
            continue
        if in_list:
            out.append("</ul>"); in_list = False
        if line.startswith("# "):
            continue
        out.append(f"<h3>{esc[3:]}</h3>" if line.startswith("## ") else (f"<p>{esc}</p>" if line.strip() else ""))
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def write_html(sections: dict, k: dict) -> None:
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    js = f"https://cdn.plot.ly/plotly-{pyo.get_plotlyjs_version()}.min.js"
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>EduPro Interactive Report</title>"
             f"<script src='{js}'></script><style>{REPORT_CSS}</style></head><body><div class='wrap'>",
             "<h1>EduPro Interactive Report</h1><div class='sub'>The charts from the dashboard in one page. "
             "Hover, zoom and click legends; an internet connection is needed once to load Plotly.</div>"]
    kp = [("Revenue", f"{CURRENCY}{k['revenue']:,.0f}"), ("Enrollments", f"{k['enrollments']:,}"), ("Learners", f"{k['learners']:,}"),
          ("Revenue / learner", f"{CURRENCY}{k['arpu']:,.0f}"), ("Avg paid order", f"{CURRENCY}{k['aov']:,.0f}"),
          ("Avg rating", f"{k['avg_rating']:.2f}"), ("Paying learners", f"{k['paying_learner_share']:.1%}"),
          ("Repeat learners", f"{k['repeat_rate']:.1%}")]
    parts.append("<div class='kpis'>" + "".join(f"<div class='kpi'><span>{a}</span><b>{b}</b></div>" for a, b in kp) + "</div>")
    insights_path = REPORT_DIR / "key_insights.md"
    if insights_path.exists():
        parts.append("<h2>Key insights</h2><div class='insights'>" + md_to_html(insights_path.read_text(encoding="utf-8")) + "</div>")
    count = 0
    for section, figs in sections.items():
        parts.append(f"<h2>{section}</h2><div class='grid'>")
        for name, fig in figs:
            fig.write_html(HTML_DIR / f"{name}.html", include_plotlyjs="cdn")
            parts.append("<div class='card'>" + fig.to_html(full_html=False, include_plotlyjs=False,
                                                            config={"displaylogo": False}) + "</div>")
            count += 1
        parts.append("</div>")
    parts.append("</div></body></html>")
    (REPORT_DIR / "EduPro_Interactive_Report.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {count} chart pages to {HTML_DIR} and the combined report.")


def main():
    m = pd.read_csv(PROCESSED_DIR / "master_transactions.csv", parse_dates=["TransactionDate"])
    users = pd.read_csv(PROCESSED_DIR / "users.csv")
    theme.register_categories(m["CourseCategory"].unique())
    static_charts(m, users)
    print("Saved 6 static charts to", EDA_DIR)
    sections, k = build_figures()
    write_html(sections, k)


if __name__ == "__main__":
    main()
