# EduPro Methodology

This document explains what was done, why, and how to reproduce it. Numbers quoted here are produced by the code in `src/`
and saved in `reports/`.

## 1. Data

`data/raw/EduPro_Online_Platform.xlsx` has four sheets: Users (3,000), Teachers (60), Courses (60) and Transactions (10,000).
A transaction is one enrollment: it carries the student, course, teacher, date, amount and payment method. The workbook has no
currency column; amounts are reported in ₹.

## 2. Data-quality audit (`src/data_quality.py`)

Thirty-four checks cover completeness, duplicate keys, referential integrity, value ranges and business rules
(for example "amount equals course price"). Result: 26 PASS, 6 INFO, 2 WARN, 0 FAIL. The two warnings matter for interpretation:

* **Course names are not unique** – *Deep Learning* and *Natural Language Processing* each exist in two categories. All charts use a
  `CourseLabel` (name plus category when needed) so two different courses are never merged.
* **Teacher–course link is loose** – the Courses sheet has no teacher column; each course is served by about 15 different
  teachers in the transactions and the teacher's expertise equals the course category in only 41% of rows.

## 3. Cleaning (`src/data_cleaning.py`)

Text is trimmed, dates and numbers are parsed, duplicate or missing keys and broken references would be dropped (none exist, and
`reports/data_quality/cleaning_log.csv` proves it), e-mail addresses are left out of processed files, and a wide
`master_transactions.csv` (one row per enrollment with student, course and teacher attributes plus date parts) is built for the
dashboard.

## 4. Features (`src/feature_engineering.py`)

One row per student (all 3,000 are kept): enrollments, paid/free enrollments, paid share, total and average spending, average
rating and duration of courses taken, number of distinct categories, first/last purchase, **recency** (days from the last
enrollment to 30 Dec 2025), tenure, preferred category and level, and two rule-based labels:

* *Engagement tier*: One-time (1), Occasional (2–4), Power (5+). The 5+ cut-off follows a real gap: no student has 5–8 enrollments.
* *Monetisation*: Paying vs Free-only.

Preferred category/level is the most frequent value; **ties are broken by the most recent purchase** (the first version broke
ties alphabetically, which decided the preference of 1,015 of 1,380 repeat learners).

## 5. Segmentation (`src/clustering.py`)

* Features: recency, total enrollments, total spending (RFM), standardised.
* K from 2 to 8 evaluated with silhouette, Davies-Bouldin, Calinski-Harabasz and inertia (`reports/model_evaluation/k_selection.csv`).
* **Why K = 3.** K = 2 has the best silhouette (0.66) because learners fall into one-off and heavy groups. Two groups are too coarse
  for campaigns, so the rule is "best silhouette among K ≥ 3" (0.53). The third cluster separates *recent* from *lapsed* casual learners.
* Names come from the cluster profile: highest enrollments = Power Learners; of the others, the more recent = Active Casual, the
  other = Lapsed Casual.
* Checks: ten different random seeds give identical clusters (adjusted Rand index 1.0). 452 learners are Power Learners (K-Means) while
  454 are in the 5+ enrollment tier; the two extra learners enrolled many times long ago, so their recency puts them elsewhere.

| Setup | K | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|
| First version (9 features incl. one-hot gender/category/level) | 2 | 0.412 | 0.980 |
| RFM, same K | 2 | 0.663 | 0.508 |
| RFM, chosen | 3 | 0.525 | 0.627 |

Why the first version scored lower: *Unique_Courses* equals *Total_Enrollments* for every student (nobody bought the same course
twice), so enrollments were counted twice, and the one-hot columns for gender and preferences add noise rather than structure.

## 6. Recommendation (`src/recommendation.py`)

Each course the student has not taken receives four signals, each scaled 0–1 across the candidates:

| Signal | Meaning | Default weight |
|---|---|---:|
| Content | 0.7 × share of the student's past enrollments in the course's category + 0.3 × share in its level | 0.30 |
| Collaborative | item-based cosine similarity between course enrollment vectors, summed over the student's courses | 0.35 |
| Popularity | log(1 + enrollments) | 0.20 |
| Quality | course rating | 0.15 |

The final score is the weighted sum; weights are normalised so they always add up to one. New students without history fall back to
popularity plus quality. Each recommendation gets a plain-English reason. The default weights were fixed **before** the evaluation and
were not tuned on the test split; the dashboard lets you change them.

### Offline evaluation (`src/model_evaluation.py`)

Leave-last-out: for the 1,380 students with at least two enrollments the most recent one is hidden, models are fitted on the rest, and
we check whether the hidden course is in the top K. Reported: hit rate, NDCG, MRR, catalogue coverage, and a 95% bootstrap interval
(1,000 resamples). Baselines: random, popularity, top-rated, the first version's rule, item-CF alone.

Result at K = 5: random 8.8%, rule-based v1 10.3%, hybrid 11.7% (interval 10.1–13.4%). The hybrid is nominally best but its interval overlaps
v1's, so it is described as "at least as accurate", with much better coverage (93% of the catalogue versus 20% for popularity) and explanations.

## 7. Dashboard (`src/app.py`, `src/dashboard/`)

Charts are pure functions that take a DataFrame and return a Plotly figure, so the same code feeds the dashboard, the static HTML
report and the tests. Slicers filter the enrollment table first; learner-level views then show the learners who remain. KPI cards compare
with the previous period of equal length when earlier data exists (not available for the full year, which is the whole dataset).

## 8. Reproducibility

`python src/run_pipeline.py` rebuilds everything from the raw workbook; random seeds are fixed (`config.RANDOM_STATE`). Pickles depend on the
scikit-learn version, so `requirements.txt` sets minimum versions and the segment table is also saved as CSV.
`python -m pytest tests` runs 38 checks, including a headless start of the dashboard under several slicer combinations.

## 9. Limitations

* One year of data without trend or seasonality; no forecasting.
* Ratings are course averages, not per-learner ratings; there are no timestamps beyond the transaction date.
* Teacher analysis reflects who handled a transaction, not who authored a course.
* Segments describe 2025 behaviour; recency is measured at 30 Dec 2025.
* Offline recommender metrics cannot prove business impact; an A/B test is needed.
