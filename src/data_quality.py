"""Data-quality audit for the EduPro workbook.

Runs a fixed list of checks (completeness, uniqueness, referential integrity,
business rules) and writes the outcome to ``reports/data_quality``.  The same
table is shown in the dashboard's *Data Quality* tab.

Run:  python src/data_quality.py
"""
import re

import pandas as pd

from config import DQ_DIR, RAW_FILE, SHEETS

EMAIL_PATTERN = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")


def load_raw() -> dict:
    """Read every sheet of the source workbook into a dict of DataFrames."""
    return {sheet: pd.read_excel(RAW_FILE, sheet_name=sheet) for sheet in SHEETS}


def _row(table, check, value, status, note=""):
    return {"Table": table, "Check": check, "Result": value, "Status": status, "Note": note}


def run_checks(raw: dict | None = None) -> pd.DataFrame:
    """Return a tidy table with one row per check (PASS / WARN / FAIL / INFO)."""
    raw = raw or load_raw()
    users, teachers = raw["Users"], raw["Teachers"]
    courses, tx = raw["Courses"], raw["Transactions"]
    rows = []

    # 1. Size, completeness and duplicates -----------------------------------
    for name, df in raw.items():
        rows.append(_row(name, "Row count", len(df), "INFO"))
        nulls = int(df.isna().sum().sum())
        rows.append(_row(name, "Missing cells", nulls, "PASS" if nulls == 0 else "FAIL"))
        dups = int(df.duplicated().sum())
        rows.append(_row(name, "Fully duplicated rows", dups, "PASS" if dups == 0 else "FAIL"))

    # 2. Primary keys ---------------------------------------------------------
    for name, key in [("Users", "UserID"), ("Teachers", "TeacherID"),
                      ("Courses", "CourseID"), ("Transactions", "TransactionID")]:
        d = int(raw[name][key].duplicated().sum())
        rows.append(_row(name, f"Duplicate {key}", d, "PASS" if d == 0 else "FAIL"))

    # 3. Referential integrity ------------------------------------------------
    for col, ref, ref_name in [("UserID", users, "Users"),
                               ("CourseID", courses, "Courses"),
                               ("TeacherID", teachers, "Teachers")]:
        orphan = int((~tx[col].isin(ref[col])).sum())
        rows.append(_row("Transactions", f"{col} missing in {ref_name}", orphan,
                         "PASS" if orphan == 0 else "FAIL"))
    no_tx = int((~users["UserID"].isin(tx["UserID"])).sum())
    rows.append(_row("Users", "Students without any transaction", no_tx,
                     "PASS" if no_tx == 0 else "INFO",
                     "Every student is retained in feature engineering either way."))

    # 4. Value ranges ---------------------------------------------------------
    bad_age = int((~users["Age"].between(10, 80)).sum())
    rows.append(_row("Users", "Age outside 10-80", bad_age, "PASS" if bad_age == 0 else "WARN",
                     f"Observed range {users['Age'].min()}-{users['Age'].max()}"))
    for name, col in [("Courses", "CourseRating"), ("Teachers", "TeacherRating")]:
        bad = int((~raw[name][col].between(0, 5)).sum())
        rows.append(_row(name, f"{col} outside 0-5", bad, "PASS" if bad == 0 else "FAIL"))
    neg = int((courses["CoursePrice"] < 0).sum() + (tx["Amount"] < 0).sum())
    rows.append(_row("Courses/Transactions", "Negative price or amount", neg,
                     "PASS" if neg == 0 else "FAIL"))
    bad_mail = int((~users["Email"].astype(str).str.match(EMAIL_PATTERN)).sum())
    rows.append(_row("Users", "Malformed e-mail addresses", bad_mail,
                     "PASS" if bad_mail == 0 else "WARN"))
    dup_mail = int(users["Email"].duplicated().sum())
    rows.append(_row("Users", "Duplicate e-mail addresses", dup_mail,
                     "PASS" if dup_mail == 0 else "WARN"))

    # 5. Business rules -------------------------------------------------------
    merged = tx.merge(courses, on="CourseID", how="left")
    mismatch = int((~(merged["Amount"] - merged["CoursePrice"]).abs().lt(0.01)).sum())
    rows.append(_row("Transactions", "Amount differs from course price", mismatch,
                     "PASS" if mismatch == 0 else "WARN"))
    free_paid = int(((courses["CourseType"] == "Free") & (courses["CoursePrice"] > 0)).sum())
    paid_free = int(((courses["CourseType"] == "Paid") & (courses["CoursePrice"] <= 0)).sum())
    rows.append(_row("Courses", "Free courses with a price", free_paid,
                     "PASS" if free_paid == 0 else "WARN"))
    rows.append(_row("Courses", "Paid courses priced at zero", paid_free,
                     "PASS" if paid_free == 0 else "WARN"))
    repeat = int(tx.duplicated(["UserID", "CourseID"]).sum())
    rows.append(_row("Transactions", "Same student buying same course twice", repeat,
                     "PASS" if repeat == 0 else "WARN",
                     "No repeat purchases, so 'Unique_Courses' equals 'Total_Enrollments'."))
    span = (tx["TransactionDate"].max() - tx["TransactionDate"].min()).days
    rows.append(_row("Transactions", "Date span (days)", span, "INFO",
                     f"{tx['TransactionDate'].min():%d %b %Y} to {tx['TransactionDate'].max():%d %b %Y}"))

    # 6. Things worth knowing before interpreting results --------------------
    dup_names = courses[courses["CourseName"].duplicated(keep=False)]
    rows.append(_row("Courses", "Course names used by more than one course",
                     dup_names["CourseName"].nunique(), "WARN" if len(dup_names) else "PASS",
                     "Names: " + ", ".join(sorted(dup_names["CourseName"].unique()))
                     + ". Course names are NOT unique keys; use CourseID or a label."))
    teachers_per_course = tx.groupby("CourseID")["TeacherID"].nunique()
    rows.append(_row("Transactions", "Average teachers linked to one course",
                     round(float(teachers_per_course.mean()), 1), "INFO",
                     "The Courses sheet has no TeacherID; the teacher is stored per transaction."))
    tm = tx.merge(teachers[["TeacherID", "Expertise"]], on="TeacherID").merge(
        courses[["CourseID", "CourseCategory"]], on="CourseID")
    match_rate = float((tm["Expertise"] == tm["CourseCategory"]).mean())
    rows.append(_row("Transactions", "Teacher expertise equals course category (%)",
                     round(100 * match_rate, 1), "WARN" if match_rate < 0.8 else "PASS",
                     "Teacher-level analysis should be read as 'who handled the transaction'."))
    out = pd.DataFrame(rows)
    out["Result"] = out["Result"].map(
        lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v}")
    return out


def write_report(checks: pd.DataFrame) -> None:
    DQ_DIR.mkdir(parents=True, exist_ok=True)
    checks.to_csv(DQ_DIR / "data_quality_checks.csv", index=False)
    counts = checks["Status"].value_counts().to_dict()
    lines = ["# Data Quality Report", "",
             f"Checks run: **{len(checks)}**  |  "
             + "  |  ".join(f"{k}: **{v}**" for k, v in counts.items()), "",
             "| Table | Check | Result | Status | Note |", "|---|---|---:|---|---|"]
    for r in checks.itertuples(index=False):
        lines.append(f"| {r.Table} | {r.Check} | {r.Result} | {r.Status} | {r.Note} |")
    (DQ_DIR / "data_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    checks = run_checks()
    write_report(checks)
    print(checks.to_string(index=False))
    print("\nSaved to", DQ_DIR)


if __name__ == "__main__":
    main()
