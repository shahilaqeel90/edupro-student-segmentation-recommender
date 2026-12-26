# EduPro – Learning Analytics, Student Segmentation and Course Recommendation

EduPro is an end-to-end analytics project on an online-learning platform. It cleans the raw data, studies revenue, courses,
and learners, groups learners into behavioural segments with K-Means, recommends courses with a hybrid model, and
presents everything in a Streamlit dashboard with filters, KPI cards and 21 focused charts.

> **Headline finding:** 15% of learners (the *Power Learners*) bring 62% of revenue, almost half of all learners have never
> paid for a course, and the course catalogue contains seven paid courses rated below 2.5 that still earn 30% of revenue.
> Full list of findings: [`reports/key_insights.md`](reports/key_insights.md).

## What is in the dashboard

| Tab | Contents |
|---|---|
| Overview | 8 KPI cards (revenue, enrollments and active learners compare with the previous period), short written takeaways, monthly revenue and enrollments, revenue share, enrollments by category, free vs paid per month |
| Revenue | Revenue by category and level, Pareto of courses, price vs demand |
| Courses | Portfolio map (Stars / Hidden gems / Fix quality / Low impact), rating vs demand, paid courses ranked by rating, scorecard download |
| Learners & Segments | Segment cards, learners vs revenue share, enrollments per learner, revenue concentration (Lorenz curve), PCA map, segment profile, suggested action per segment |
| Recommender | Pick a learner, adjust the four weights, see why each course was suggested, batch export |
| Model Evaluation | Segmentation first version vs RFM, K selection, recommender hit rate with 95% intervals |
| Insights & Data | Written findings, data-quality checks, data explorer with CSV download |

**Filters (sidebar, apply to every tab):** date range, course category, course type, course level, learner age range and segment, plus a reset button.

## Quick start

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python src/run_pipeline.py           # rebuilds every table, model, report and chart
python -m streamlit run src/app.py   # opens the dashboard
```

Other useful commands

```powershell
python src/recommendation.py U00009  # recommendations for one learner in the terminal
python -m pytest tests               # 38 automated tests
```

Open `reports/EduPro_Interactive_Report.html` in a browser to see all charts and the findings without running Streamlit.

## Project structure

```text
├── data/raw/EduPro_Online_Platform.xlsx      source workbook (4 sheets)
├── data/processed/                           clean tables, master_transactions.csv, student_features.csv, student_segments.csv
├── models/kmeans_model.pkl                   K-Means + scaler + segment names (one bundle)
├── notebooks/                                EduPro_EDA.ipynb (v1) and EduPro_Upgraded_Analysis.ipynb (v2)
├── reports/
│   ├── key_insights.md                       written findings, generated from the data
│   ├── EduPro_Interactive_Report.html        all charts in one page
│   ├── charts_html/                          one interactive file per chart
│   ├── eda/                                  six static PNG charts
│   ├── model_evaluation/                     K selection, segment summary, recommender metrics (CSV)
│   └── data_quality/                         check results and cleaning log
├── src/
│   ├── config.py                             paths and constants (scripts run from any folder)
│   ├── data_quality.py → data_cleaning.py → feature_engineering.py → clustering.py → model_evaluation.py
│   ├── recommendation.py                     HybridRecommender class + command-line tool
│   ├── insights.py, eda.py, run_pipeline.py
│   ├── app.py                                Streamlit entry point
│   └── dashboard/                            theme, filters, analytics helpers, chart functions, tab views
├── .streamlit/config.toml                    colour theme (run Streamlit from the project root so it is picked up)
├── tests/                                    pytest suite
└── docs/                                     Methodology.md, UPGRADE_NOTES.md, EduPro_Learner_Segmentation_Revenue_Concentration_and_Recommendations.docx
```

## Data

| Sheet | Rows | Content |
|---|---:|---|
| Users | 3,000 | age (15–35), gender |
| Teachers | 60 | expertise, experience, rating |
| Courses | 60 | 12 categories × 5 courses, level, free/paid, price, duration, rating |
| Transactions | 10,000 | one row per enrollment, 1 Jan – 30 Dec 2025, payment method, teacher |

The workbook has no currency column; amounts are shown in ₹ as in the first version of the project.

## Results

**Segments (K-Means on recency, frequency and spend, K = 3)**

| Segment | Learners | Share | Avg enrollments | Avg spend | Days since last enrollment | Share of revenue |
|---|---:|---:|---:|---:|---:|---:|
| Power Learners | 452 | 15.1% | 13.4 | ₹1,255 | 24 | 62.3% |
| Active Casual Learners | 1,469 | 49.0% | 1.8 | ₹158 | 79 | 25.4% |
| Lapsed Casual Learners | 1,079 | 36.0% | 1.2 | ₹104 | 258 | 12.3% |

Silhouette 0.53, Davies-Bouldin 0.63, identical segments across ten random seeds (ARI = 1.0). The first version scored 0.41
(two clusters, nine features).

**Recommender (hide each learner's latest enrollment, is it in the top 5? 1,380 learners)**

| Method | Hit rate @5 | 95% interval | Catalogue coverage |
|---|---:|---|---:|
| Random | 8.8% | 7.3 – 10.3% | 100% |
| Popularity | 10.3% | 8.6 – 11.9% | 20% |
| Rule-based (first version) | 10.3% | 8.6 – 11.8% | 100% |
| Item-based CF | 10.7% | 9.1 – 12.4% | 100% |
| **Hybrid (this version)** | **11.7%** | 10.1 – 13.4% | 93% |

The hybrid model has the highest hit rate, but its interval overlaps the first version's, so the honest claim is "at least as
accurate, much broader coverage, and every suggestion comes with a reason". Enrollments in this dataset contain little
predictive signal, which is itself a finding worth reporting.

## Limitations

* One year of data, no trend or seasonality, so forecasting was not attempted.
* The Courses sheet has no teacher column; teachers are linked to courses only through transactions (about 15 teachers per course, expertise matches the category in 41% of cases).
* Ratings are course-level averages, not ratings given by each learner.
* The recommender is evaluated offline only; real impact needs an A/B test.

## Technologies

Python · pandas · NumPy · SciPy · scikit-learn · Plotly · Matplotlib · Streamlit · pytest

## Author

**Shahil Aqeel**
B.Tech – Computer Science and Engineering (Data Science), ABES Engineering College

- GitHub: [shahilaqeel90](https://github.com/shahilaqeel90)
- LinkedIn: [Shahil Aqeel](https://www.linkedin.com/in/shahil-aqeel-872a213b4/)
