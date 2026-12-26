"""Clean the raw workbook and build the analysis tables.

Outputs (all in ``data/processed``):
    users.csv, teachers.csv, courses.csv, transactions.csv
    master_transactions.csv   <- one wide row per enrollment (used by the dashboard)

Design choices
* Rows are only dropped when a key is missing or a reference is broken; the raw
  data has neither problem, but the log in ``reports/data_quality`` proves it.
* E-mail addresses are not carried into processed files (data minimisation).
* Duplicate course names (e.g. "Deep Learning" exists in two categories) get a
  readable ``CourseLabel`` so charts never merge two different courses.

Run:  python src/data_cleaning.py
"""
import pandas as pd

from config import AGE_BINS, AGE_LABELS, DQ_DIR, PROCESSED_DIR
from data_quality import load_raw


def _strip_text(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
    return df


def clean_tables(raw: dict):
    log = []

    def record(table, step, before, after):
        log.append({"Table": table, "Step": step, "RowsBefore": before, "RowsAfter": after})

    users, teachers = _strip_text(raw["Users"].copy()), _strip_text(raw["Teachers"].copy())
    courses, tx = _strip_text(raw["Courses"].copy()), _strip_text(raw["Transactions"].copy())

    # Types ------------------------------------------------------------------
    tx["TransactionDate"] = pd.to_datetime(tx["TransactionDate"], errors="coerce")
    tx["Amount"] = pd.to_numeric(tx["Amount"], errors="coerce")
    for col in ["CoursePrice", "CourseDuration", "CourseRating"]:
        courses[col] = pd.to_numeric(courses[col], errors="coerce")
    teachers["TeacherRating"] = pd.to_numeric(teachers["TeacherRating"], errors="coerce")

    # Duplicates and missing keys --------------------------------------------
    for name, df, key in [("Users", users, "UserID"), ("Teachers", teachers, "TeacherID"),
                          ("Courses", courses, "CourseID"), ("Transactions", tx, "TransactionID")]:
        n0 = len(df)
        df.drop_duplicates(subset=key, inplace=True)
        record(name, f"drop duplicate {key}", n0, len(df))
        n1 = len(df)
        df.dropna(subset=[key], inplace=True)
        record(name, f"drop missing {key}", n1, len(df))

    n0 = len(tx)
    tx = tx.dropna(subset=["TransactionDate", "Amount"])
    record("Transactions", "drop unparsable date/amount", n0, len(tx))
    n0 = len(tx)
    tx = tx[tx["UserID"].isin(users["UserID"]) & tx["CourseID"].isin(courses["CourseID"])
            & tx["TeacherID"].isin(teachers["TeacherID"])]
    record("Transactions", "drop broken references", n0, len(tx))

    # Derived columns --------------------------------------------------------
    users["AgeGroup"] = pd.cut(users["Age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    users = users.drop(columns=["Email"])

    dup_name = courses["CourseName"].duplicated(keep=False)
    courses["CourseLabel"] = courses["CourseName"].where(
        ~dup_name, courses["CourseName"] + " (" + courses["CourseCategory"] + ")")
    courses["PriceBand"] = pd.cut(
        courses["CoursePrice"], bins=[-0.01, 0, 150, 300, 10_000],
        labels=["Free", "Low (<=150)", "Mid (151-300)", "Premium (>300)"]).astype(str)

    return users, teachers, courses, tx.reset_index(drop=True), pd.DataFrame(log)


def build_master(users, teachers, courses, tx) -> pd.DataFrame:
    """Join everything into one wide enrollment-level table."""
    m = tx.merge(users[["UserID", "Age", "AgeGroup", "Gender"]], on="UserID", how="left")
    m = m.merge(courses[["CourseID", "CourseName", "CourseLabel", "CourseCategory", "CourseType",
                         "CourseLevel", "CoursePrice", "CourseDuration", "CourseRating",
                         "PriceBand"]], on="CourseID", how="left")
    t = teachers.rename(columns={"TeacherName": "TeacherName", "Expertise": "TeacherExpertise",
                                 "YearsOfExperience": "TeacherExperience"})
    m = m.merge(t[["TeacherID", "TeacherName", "TeacherExpertise", "TeacherExperience",
                   "TeacherRating"]], on="TeacherID", how="left")

    d = m["TransactionDate"]
    m["Month"] = d.dt.to_period("M").astype(str)
    m["MonthNum"] = d.dt.month
    m["MonthName"] = d.dt.strftime("%b")
    m["Quarter"] = "Q" + d.dt.quarter.astype(str)
    m["Weekday"] = d.dt.day_name()
    m["WeekdayNum"] = d.dt.dayofweek
    m["IsPaid"] = (m["Amount"] > 0).astype(int)
    m["TeacherMatchesCategory"] = (m["TeacherExpertise"] == m["CourseCategory"]).astype(int)
    return m.sort_values(["TransactionDate", "TransactionID"]).reset_index(drop=True)


def main():
    raw = load_raw()
    users, teachers, courses, tx, log = clean_tables(raw)
    master = build_master(users, teachers, courses, tx)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DQ_DIR.mkdir(parents=True, exist_ok=True)
    users.to_csv(PROCESSED_DIR / "users.csv", index=False)
    teachers.to_csv(PROCESSED_DIR / "teachers.csv", index=False)
    courses.to_csv(PROCESSED_DIR / "courses.csv", index=False)
    tx.to_csv(PROCESSED_DIR / "transactions.csv", index=False)
    master.to_csv(PROCESSED_DIR / "master_transactions.csv", index=False)
    log.to_csv(DQ_DIR / "cleaning_log.csv", index=False)

    print(log.to_string(index=False))
    print(f"\nusers {users.shape} | teachers {teachers.shape} | courses {courses.shape} "
          f"| transactions {tx.shape} | master {master.shape}")


if __name__ == "__main__":
    main()
