"""Run the whole project in the right order.

    python src/run_pipeline.py            # everything
    python src/run_pipeline.py --fast     # skip the (slower) recommender evaluation and HTML export
"""
import sys
import time

import clustering
import data_cleaning
import data_quality
import eda
import feature_engineering
import insights
import model_evaluation

STEPS = [
    ("1/7 Data quality audit", data_quality.main, False),
    ("2/7 Cleaning and master table", data_cleaning.main, False),
    ("3/7 Feature engineering", feature_engineering.main, False),
    ("4/7 Segmentation (K-Means)", clustering.main, False),
    ("5/7 Model evaluation", model_evaluation.main, True),
    ("6/7 Written insights", insights.main, True),
    ("7/7 Charts and HTML report", eda.main, True),
]


def main(fast: bool = False):
    for title, step, optional in STEPS:
        if fast and optional:
            print(f"\n--- skipped: {title}")
            continue
        print(f"\n{'=' * 8} {title} {'=' * 8}")
        start = time.time()
        step()
        print(f"[done in {time.time() - start:.1f}s]")
    print("\nPipeline finished. Start the dashboard with:  python -m streamlit run src/app.py")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
