"""Build one row of behavioural features per student.

Compared with the first version this adds recency, paid/free behaviour,
category diversity and two rule-based labels (engagement tier, monetisation).
Students are never dropped: someone without transactions simply gets zeros
and ``No Preference``.

Run:  python src/feature_engineering.py
"""
import pandas as pd

from config import PROCESSED_DIR


def _preferred(group: pd.DataFrame, column: str) -> str:
    """Most frequent value; ties are broken by the most recent purchase.

    (``Series.mode()`` breaks ties alphabetically, which silently favours
    categories such as 'Artificial Intelligence'.)
    """
    counts = group[column].value_counts()
    tied = counts[counts == counts.max()].index
    recent = group[group[column].isin(tied)].sort_values("TransactionDate")
    return recent[column].iloc[-1]


def build_features(master: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    ref_date = master["TransactionDate"].max()

    g = master.groupby("UserID")
    agg = g.agg(
        Total_Enrollments=("TransactionID", "count"),
        Unique_Courses=("CourseID", "nunique"),
        Paid_Enrollments=("IsPaid", "sum"),
        Total_Spending=("Amount", "sum"),
        Average_Spending=("Amount", "mean"),
        Average_Course_Rating=("CourseRating", "mean"),
        Avg_Course_Duration=("CourseDuration", "mean"),
        Distinct_Categories=("CourseCategory", "nunique"),
        First_Purchase=("TransactionDate", "min"),
        Last_Purchase=("TransactionDate", "max"),
        Active_Months=("Month", "nunique"),
    )
    agg["Free_Enrollments"] = agg["Total_Enrollments"] - agg["Paid_Enrollments"]
    agg["Paid_Share"] = agg["Paid_Enrollments"] / agg["Total_Enrollments"]
    agg["Recency_Days"] = (ref_date - agg["Last_Purchase"]).dt.days
    agg["Tenure_Days"] = (agg["Last_Purchase"] - agg["First_Purchase"]).dt.days
    agg["Preferred_Category"] = g.apply(_preferred, column="CourseCategory", include_groups=False)
    agg["Preferred_Level"] = g.apply(_preferred, column="CourseLevel", include_groups=False)
    top_share = g["CourseCategory"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    agg["Top_Category_Share"] = top_share
    agg = agg.reset_index()

    feats = users[["UserID", "Age", "AgeGroup", "Gender"]].merge(agg, on="UserID", how="left")

    zero_cols = ["Total_Enrollments", "Unique_Courses", "Paid_Enrollments", "Free_Enrollments",
                 "Total_Spending", "Average_Spending", "Average_Course_Rating",
                 "Avg_Course_Duration", "Distinct_Categories", "Paid_Share", "Tenure_Days",
                 "Active_Months", "Top_Category_Share"]
    feats[zero_cols] = feats[zero_cols].fillna(0)
    feats["Recency_Days"] = feats["Recency_Days"].fillna((ref_date - master["TransactionDate"].min()).days + 1)
    feats["Preferred_Category"] = feats["Preferred_Category"].fillna("No Preference")
    feats["Preferred_Level"] = feats["Preferred_Level"].fillna("No Preference")
    feats["Gender"] = feats["Gender"].fillna("Unknown")

    # Rule-based labels.  The thresholds follow a gap in the data: no student
    # has between 5 and 8 enrollments (see reports/key_insights.md).
    feats["Engagement_Tier"] = pd.cut(
        feats["Total_Enrollments"], bins=[-1, 1, 4, 10_000],
        labels=["One-time", "Occasional (2-4)", "Power (5+)"]).astype(str)
    feats["Monetisation"] = (feats["Total_Spending"] > 0).map({True: "Paying", False: "Free-only"})
    return feats


def main():
    master = pd.read_csv(PROCESSED_DIR / "master_transactions.csv", parse_dates=["TransactionDate"])
    users = pd.read_csv(PROCESSED_DIR / "users.csv")
    feats = build_features(master, users)
    feats.to_csv(PROCESSED_DIR / "student_features.csv", index=False)
    print("Feature table:", feats.shape)
    print(feats[["Total_Enrollments", "Total_Spending", "Recency_Days", "Paid_Share"]].describe().round(2))
    print(feats["Engagement_Tier"].value_counts().to_string())
    print(feats["Monetisation"].value_counts().to_string())


if __name__ == "__main__":
    main()
