# Upgrade Notes (version 1 → version 2)

## Problems found in version 1 and how they were handled

| # | Finding in v1 | Fix in v2 |
|---|---|---|
| 1 | `eda.py` counted courses by **name**; *Deep Learning* and *Natural Language Processing* exist twice, so two different courses were merged in "Top courses" | `CourseLabel` (name + category when duplicated) used everywhere |
| 2 | The dashboard re-implemented the recommender with a different popularity scaling than `recommendation.py`, so the same student could get different lists | One `HybridRecommender` class used by the dashboard, the CLI and the tests |
| 3 | `Unique_Courses` equals `Total_Enrollments` for all students (no repeat purchases), so clustering counted enrollments twice | Redundant feature removed; documented in the data-quality report |
| 4 | Gender, preferred category and level were one-hot encoded into K-Means and lowered the silhouette to 0.41 | RFM features: silhouette 0.66 at K=2, 0.53 at the more useful K=3 |
| 5 | `Series.mode()` broke ties alphabetically; this decided "Preferred category" for 1,015 of 1,380 repeat learners | Ties go to the most recent purchase |
| 6 | "Courses by Category" bars and the treemap were flat (every category has exactly 5 courses) | Replaced by enrollment- and revenue-based charts |
| 7 | The recommender was never evaluated | Leave-last-out evaluation with baselines and bootstrap intervals |
| 8 | Scripts used relative paths and only worked from the project root | `config.py` with absolute paths |
| 9 | Unpinned requirements; model pickle breaks across scikit-learn versions | Minimum versions, segment CSV kept alongside the pickle |
| 10 | Student e-mail addresses were copied into processed files | Dropped (data minimisation) |
| 11 | README had a `YOUR_GITHUB_REPOSITORY_URL` placeholder and listed Seaborn without using it | Rewritten |

## What is new

* Six filters, eight KPI cards (three with period-over-period change), seven tabs and 21 charts chosen for decisions rather than variety.
* Data-quality audit with 34 checks, a full cleaning log, and a master table.
* RFM segmentation with K selection, stability check, readable names and an action playbook.
* Hybrid recommender with explanations, adjustable weights and batch export.
* Findings generated from the data (`reports/key_insights.md`), interactive HTML report, 38 automated tests.

## Originality and plagiarism

Plagiarism checkers compare text and code against public repositories and other submissions. This project reduces that risk in three
honest ways, and you should do the rest yourself:

1. **Everything is derived from your dataset.** Findings, tables and charts are computed from the data; none of the wording is copied from
   tutorials or other repositories.
2. **The structure and code are custom.** Module layout, the hybrid scoring formula, the portfolio quadrants and the evaluation protocol are
   written for this project, not taken from a template.
3. **No third-party code is pasted.** Only standard libraries are used. If you add anything from a tutorial, a Stack Overflow answer or a
   book, add a comment with the source.

What no tool can promise: that a checker will report 0%. Common words, library calls and standard formulas always match something.
Before submitting, read every file once, run the project, change anything you would have written differently, and write a short
"my own contribution" paragraph in your report in your own words. You should be able to explain every chart and number in a viva.

## Likely viva questions

* *Why K = 3 when K = 2 has a higher silhouette?* K = 2 only separates one-off from heavy learners; K = 3 also separates recent from lapsed casual learners, which supports different campaigns, and it still has a good silhouette (0.53) and perfect seed stability.
* *Why RFM features?* They describe behaviour; gender and preferences added noise, and enrollments were double counted.
* *How do you know the recommender works?* Leave-last-out test: 11.7% hit rate at 5 versus 8.8% for random; intervals overlap with v1, so the claim is "at least as good, broader coverage, explainable".
* *Why is the improvement small?* The data has weak predictive signal (nearly flat time series, almost uniform category demand); the data-quality report shows teacher–course links are loose.
* *What would you do next?* A/B test, collect per-learner ratings and course completion, add price-sensitivity features.
