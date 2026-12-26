# Data Quality Report

Checks run: **34**  |  PASS: **26**  |  INFO: **6**  |  WARN: **2**

| Table | Check | Result | Status | Note |
|---|---|---:|---|---|
| Users | Row count | 3,000 | INFO |  |
| Users | Missing cells | 0 | PASS |  |
| Users | Fully duplicated rows | 0 | PASS |  |
| Teachers | Row count | 60 | INFO |  |
| Teachers | Missing cells | 0 | PASS |  |
| Teachers | Fully duplicated rows | 0 | PASS |  |
| Courses | Row count | 60 | INFO |  |
| Courses | Missing cells | 0 | PASS |  |
| Courses | Fully duplicated rows | 0 | PASS |  |
| Transactions | Row count | 10,000 | INFO |  |
| Transactions | Missing cells | 0 | PASS |  |
| Transactions | Fully duplicated rows | 0 | PASS |  |
| Users | Duplicate UserID | 0 | PASS |  |
| Teachers | Duplicate TeacherID | 0 | PASS |  |
| Courses | Duplicate CourseID | 0 | PASS |  |
| Transactions | Duplicate TransactionID | 0 | PASS |  |
| Transactions | UserID missing in Users | 0 | PASS |  |
| Transactions | CourseID missing in Courses | 0 | PASS |  |
| Transactions | TeacherID missing in Teachers | 0 | PASS |  |
| Users | Students without any transaction | 0 | PASS | Every student is retained in feature engineering either way. |
| Users | Age outside 10-80 | 0 | PASS | Observed range 15-35 |
| Courses | CourseRating outside 0-5 | 0 | PASS |  |
| Teachers | TeacherRating outside 0-5 | 0 | PASS |  |
| Courses/Transactions | Negative price or amount | 0 | PASS |  |
| Users | Malformed e-mail addresses | 0 | PASS |  |
| Users | Duplicate e-mail addresses | 0 | PASS |  |
| Transactions | Amount differs from course price | 0 | PASS |  |
| Courses | Free courses with a price | 0 | PASS |  |
| Courses | Paid courses priced at zero | 0 | PASS |  |
| Transactions | Same student buying same course twice | 0 | PASS | No repeat purchases, so 'Unique_Courses' equals 'Total_Enrollments'. |
| Transactions | Date span (days) | 363 | INFO | 01 Jan 2025 to 30 Dec 2025 |
| Courses | Course names used by more than one course | 2 | WARN | Names: Deep Learning, Natural Language Processing. Course names are NOT unique keys; use CourseID or a label. |
| Transactions | Average teachers linked to one course | 14.8 | INFO | The Courses sheet has no TeacherID; the teacher is stored per transaction. |
| Transactions | Teacher expertise equals course category (%) | 41.1 | WARN | Teacher-level analysis should be read as 'who handled the transaction'. |
