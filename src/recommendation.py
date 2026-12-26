"""Hybrid course recommender.

Score of a course for a student = weighted sum of four signals, each scaled
0-1 across the courses the student has *not* taken yet:

    content        how well the course matches the student's own history
                   (share of past enrollments in the same category / level)
    collaborative  item-based collaborative filtering (cosine similarity between
                   course enrollment vectors): "learners with a similar history
                   also took this"
    popularity     log-scaled number of enrollments on the platform
    quality        course rating

The weights live in ``config.DEFAULT_WEIGHTS`` and can be changed per call.
Brand-new students (no history) fall back to popularity + quality.

Run:  python src/recommendation.py U00009
"""
import sys

import numpy as np
import pandas as pd

from config import DEFAULT_WEIGHTS, PROCESSED_DIR, TOP_N

COMPONENTS = ["content", "collaborative", "popularity", "quality"]


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min() if len(values) else 0
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


class HybridRecommender:
    """Fit once on a transactions table, then ask for recommendations."""

    def __init__(self, courses: pd.DataFrame, transactions: pd.DataFrame, weights: dict | None = None):
        self.courses = courses.reset_index(drop=True).copy()
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.course_ids = self.courses["CourseID"].tolist()
        self.course_pos = {c: i for i, c in enumerate(self.course_ids)}

        tx = transactions[["UserID", "CourseID"]].drop_duplicates()
        tx = tx[tx["CourseID"].isin(self.course_pos)]
        self.user_ids = sorted(tx["UserID"].unique())
        self.user_pos = {u: i for i, u in enumerate(self.user_ids)}

        self.R = np.zeros((len(self.user_ids), len(self.course_ids)))
        self.R[tx["UserID"].map(self.user_pos).to_numpy(), tx["CourseID"].map(self.course_pos).to_numpy()] = 1

        self.popularity = self.R.sum(axis=0)
        norms = np.sqrt((self.R ** 2).sum(axis=0))
        self.similarity = (self.R.T @ self.R) / (np.outer(norms, norms) + 1e-9)
        np.fill_diagonal(self.similarity, 0.0)

        self._category = self.courses["CourseCategory"].to_numpy()
        self._level = self.courses["CourseLevel"].to_numpy()
        self._rating = self.courses["CourseRating"].astype(float).to_numpy()

    # ------------------------------------------------------------------ helpers
    def owned(self, user_id: str) -> np.ndarray:
        """Boolean mask of courses the student already took."""
        if user_id not in self.user_pos:
            return np.zeros(len(self.course_ids), dtype=bool)
        return self.R[self.user_pos[user_id]] > 0

    def _content_signal(self, owned_mask: np.ndarray) -> np.ndarray:
        if not owned_mask.any():
            return np.zeros(len(self.course_ids))
        cat_share = pd.Series(self._category[owned_mask]).value_counts(normalize=True)
        lvl_share = pd.Series(self._level[owned_mask]).value_counts(normalize=True)
        cat = pd.Series(self._category).map(cat_share).fillna(0).to_numpy()
        lvl = pd.Series(self._level).map(lvl_share).fillna(0).to_numpy()
        return 0.7 * cat + 0.3 * lvl

    # ------------------------------------------------------------------- scoring
    def score(self, user_id: str, weights: dict | None = None) -> pd.DataFrame:
        """Return every course the student has not taken, with all four signals."""
        w = {**self.weights, **(weights or {})}
        total = sum(w[c] for c in COMPONENTS) or 1.0
        w = {c: w[c] / total for c in COMPONENTS}

        owned = self.owned(user_id)
        cand = ~owned
        if not cand.any():
            return pd.DataFrame()

        raw = {
            "content": self._content_signal(owned),
            "collaborative": (self.R[self.user_pos[user_id]] @ self.similarity) if owned.any() else np.zeros(len(owned)),
            "popularity": np.log1p(self.popularity),
            "quality": self._rating,
        }
        frame = self.courses[cand].copy()
        for name in COMPONENTS:
            frame[name.capitalize()] = _minmax(raw[name][cand])
        frame["Score"] = sum(w[c] * frame[c.capitalize()] for c in COMPONENTS)

        return frame.sort_values(["Score", "CourseRating", "CourseID"], ascending=[False, False, True])

    def recommend(self, user_id: str, top_n: int = TOP_N, weights: dict | None = None) -> pd.DataFrame:
        """Top-N courses with the four signal scores and a plain-English reason."""
        scored = self.score(user_id, weights)
        if scored.empty:
            return scored
        cols = ["CourseID", "CourseLabel", "CourseCategory", "CourseLevel", "CourseType",
                "CoursePrice", "CourseRating", "Score", "Content", "Collaborative",
                "Popularity", "Quality", "Reason"]
        top = scored.head(top_n)
        owned = self.owned(user_id)
        top_cat = pd.Series(self._category[owned]).mode() if owned.any() else pd.Series(dtype=str)
        taken_by_cat = pd.Series(self._category[owned]).value_counts().to_dict() if owned.any() else {}
        top = top.assign(Reason=[self._reason(r, taken_by_cat, top_cat) for _, r in top.iterrows()])
        out = top[cols].reset_index(drop=True)
        out.insert(0, "Rank", range(1, len(out) + 1))
        return out

    def similar_courses(self, course_id: str, top_n: int = 5) -> pd.DataFrame:
        """Courses most often taken by the same students as ``course_id``."""
        i = self.course_pos[course_id]
        order = [j for j in np.argsort(-self.similarity[i], kind="stable") if j != i][:top_n]
        out = self.courses.iloc[order][["CourseID", "CourseLabel", "CourseCategory", "CourseLevel",
                                        "CourseRating"]].copy()
        out["Similarity"] = self.similarity[i][order]
        return out.reset_index(drop=True)

    @staticmethod
    def _reason(row, taken_by_cat: dict, top_cat: pd.Series) -> str:
        reasons = []
        n_same = taken_by_cat.get(row["CourseCategory"], 0)
        if len(top_cat) and row["CourseCategory"] in set(top_cat):
            reasons.append(f"Your top interest: {row['CourseCategory']}")
        elif n_same:
            reasons.append(f"You already took {n_same} {row['CourseCategory']} course(s)")
        if row["Collaborative"] >= 0.6:
            reasons.append("Learners with a similar history also enrolled")
        if row["Popularity"] >= 0.7:
            reasons.append("Popular on the platform")
        if row["CourseRating"] >= 4.0:
            reasons.append(f"Highly rated ({row['CourseRating']:.1f}/5)")
        if row["CourseType"] == "Free":
            reasons.append("Free to start")
        return "; ".join(reasons[:3]) if reasons else "Balanced pick across popularity and rating"


# ----------------------------------------------------------------------------
# The first version's scoring rule, kept so the evaluation can compare against it
# ----------------------------------------------------------------------------
def rule_based_scores(rec: HybridRecommender, preferred_category: str, preferred_level: str) -> np.ndarray:
    """+3 category match, +2 level match, rating/5, scaled log-popularity."""
    pop = np.log1p(rec.popularity)
    pop = pop / pop.max() if pop.max() > 0 else pop
    return (3 * (rec._category == preferred_category) + 2 * (rec._level == preferred_level)
            + rec._rating / 5 + pop)


# ----------------------------------------------------------------------------
# Convenience loader + CLI
# ----------------------------------------------------------------------------
def load_recommender(weights: dict | None = None) -> HybridRecommender:
    courses = pd.read_csv(PROCESSED_DIR / "courses.csv")
    tx = pd.read_csv(PROCESSED_DIR / "transactions.csv")
    return HybridRecommender(courses, tx, weights)


def recommend_courses(user_id: str, top_n: int = TOP_N, recommender: HybridRecommender | None = None):
    """Print and return the recommendations for one student ID (e.g. 'U00009')."""
    user_id = str(user_id).strip()
    students = pd.read_csv(PROCESSED_DIR / "student_segments.csv")
    row = students[students["UserID"] == user_id]
    if row.empty:
        print(f"Student ID '{user_id}' not found.")
        return pd.DataFrame()
    s = row.iloc[0]
    rec = recommender or load_recommender()
    out = rec.recommend(user_id, top_n)
    print("\n========== STUDENT PROFILE ==========")
    print(f"Student ID: {user_id} | Segment: {s['Segment']} | Enrollments: {int(s['Total_Enrollments'])}")
    print(f"Preferred category: {s['Preferred_Category']} | Preferred level: {s['Preferred_Level']}")
    print("\n========== RECOMMENDED COURSES ==========")
    if out.empty:
        print("No new courses available for recommendation.")
    else:
        print(out[["Rank", "CourseLabel", "CourseCategory", "CourseLevel", "CourseRating",
                   "Score", "Reason"]].to_string(index=False))
    return out


if __name__ == "__main__":
    recommend_courses(sys.argv[1] if len(sys.argv) > 1 else "U00009")
