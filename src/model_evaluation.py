"""Evaluate both models and save the numbers used by the dashboard.

1. Segmentation  - compares the first project's setup with the RFM setup and
                   checks how stable the segments are across random seeds.
2. Recommender   - offline "leave-last-out" test.  For every student with at
                   least two enrollments the most recent one is hidden, the
                   models are fitted on everything else, and we check whether
                   the hidden course appears in the top-K list.

Reported with 95% bootstrap intervals, because differences of one or two
percentage points are not meaningful on ~1,400 test students.

Run:  python src/model_evaluation.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from config import EVAL_DIR, MODEL_DIR, PROCESSED_DIR, RANDOM_STATE, SEGMENT_FEATURES
from recommendation import HybridRecommender, rule_based_scores

RNG = np.random.default_rng(RANDOM_STATE)
METHODS = ["Random", "Popularity", "Top Rated", "Rule-based (v1)", "Item-CF", "Hybrid (v2)"]


# ----------------------------------------------------------------------------
# Segmentation
# ----------------------------------------------------------------------------
def evaluate_segmentation() -> pd.DataFrame:
    features = pd.read_csv(PROCESSED_DIR / "student_segments.csv")
    k_table = pd.read_csv(EVAL_DIR / "k_selection.csv")
    bundle = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    k = bundle["model"].n_clusters

    X = StandardScaler().fit_transform(features[SEGMENT_FEATURES])
    reference = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X)
    ari = [adjusted_rand_score(reference, KMeans(n_clusters=k, random_state=s, n_init=10).fit_predict(X))
           for s in range(10)]

    base = k_table[(k_table["Setup"] == "Baseline (9 features)") & (k_table["K"] == 2)].iloc[0]
    rfm2 = k_table[(k_table["Setup"] == "RFM (3 features)") & (k_table["K"] == 2)].iloc[0]
    rfm = k_table[(k_table["Setup"] == "RFM (3 features)") & (k_table["K"] == k)].iloc[0]
    out = pd.DataFrame([
        {"Setup": "v1 baseline (9 features, K=2)", "K": 2, "Silhouette": base["Silhouette"],
         "Davies_Bouldin": base["Davies_Bouldin"], "Calinski_Harabasz": base["Calinski_Harabasz"]},
        {"Setup": "RFM, K=2 (same K as v1)", "K": 2, "Silhouette": rfm2["Silhouette"],
         "Davies_Bouldin": rfm2["Davies_Bouldin"], "Calinski_Harabasz": rfm2["Calinski_Harabasz"]},
        {"Setup": f"RFM, K={k} (chosen)", "K": k, "Silhouette": rfm["Silhouette"],
         "Davies_Bouldin": rfm["Davies_Bouldin"], "Calinski_Harabasz": rfm["Calinski_Harabasz"]},
    ])
    out["Seed_Stability_ARI"] = [np.nan, np.nan, float(np.mean(ari))]
    out.to_csv(EVAL_DIR / "segmentation_comparison.csv", index=False)
    return out


# ----------------------------------------------------------------------------
# Recommender
# ----------------------------------------------------------------------------
def _split_last_out(tx: pd.DataFrame):
    tx = tx.sort_values(["UserID", "TransactionDate", "TransactionID"])
    held = tx.groupby("UserID").tail(1)
    train = tx.drop(held.index)
    held = held[held["UserID"].isin(train["UserID"])]       # needs >= 1 earlier enrollment
    return train, held


def _method_scores(method: str, rec: HybridRecommender, user: str, prefs: dict) -> np.ndarray:
    if method == "Random":
        return RNG.random(len(rec.course_ids))
    if method == "Popularity":
        return rec.popularity.copy()
    if method == "Top Rated":
        return rec._rating.copy()
    if method == "Rule-based (v1)":
        return rule_based_scores(rec, *prefs[user])
    if method == "Item-CF":
        return rec.R[rec.user_pos[user]] @ rec.similarity
    scored = rec.score(user)                               # Hybrid (v2)
    out = np.full(len(rec.course_ids), -np.inf)
    out[[rec.course_pos[c] for c in scored["CourseID"]]] = scored["Score"].to_numpy()
    return out


def _bootstrap_ci(values: np.ndarray, n: int = 1000):
    means = [RNG.choice(values, size=len(values), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_recommender(ks=(5, 10)):
    master = pd.read_csv(PROCESSED_DIR / "master_transactions.csv", parse_dates=["TransactionDate"])
    courses = pd.read_csv(PROCESSED_DIR / "courses.csv")
    feats = pd.read_csv(PROCESSED_DIR / "student_segments.csv")[["UserID", "Engagement_Tier"]]

    train, held = _split_last_out(master)
    rec = HybridRecommender(courses, train)

    # v1 used the *mode* of the training history as the preference
    tm = train.merge(courses[["CourseID", "CourseCategory", "CourseLevel"]], on="CourseID", suffixes=("", "_c"))
    pref_cat = tm.groupby("UserID")["CourseCategory"].agg(lambda s: s.mode().iloc[0])
    pref_lvl = tm.groupby("UserID")["CourseLevel"].agg(lambda s: s.mode().iloc[0])
    prefs = {u: (pref_cat[u], pref_lvl[u]) for u in held["UserID"]}

    tier = feats.set_index("UserID")["Engagement_Tier"]
    rows, group_rows = [], []
    for method in METHODS:
        ranks, recommended = [], {k: set() for k in ks}
        for user, target in zip(held["UserID"], held["CourseID"]):
            s = _method_scores(method, rec, user, prefs).astype(float)
            s[rec.owned(user)] = -np.inf
            order = np.argsort(-s, kind="stable")
            pos = int(np.where(order == rec.course_pos[target])[0][0]) + 1
            ranks.append(pos)
            for k in ks:
                recommended[k].update(order[:k].tolist())
        ranks = np.array(ranks)
        for k in ks:
            hit = (ranks <= k).astype(float)
            ndcg = np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0)
            mrr = np.where(ranks <= k, 1 / ranks, 0.0)
            lo, hi = _bootstrap_ci(hit)
            rows.append({"Method": method, "K": k, "HitRate": hit.mean(), "HitRate_CI_Low": lo,
                         "HitRate_CI_High": hi, "NDCG": ndcg.mean(), "MRR": mrr.mean(),
                         "Coverage": len(recommended[k]) / len(rec.course_ids),
                         "EvalStudents": len(ranks)})
            if k == ks[0]:
                for t in ["Occasional (2-4)", "Power (5+)"]:
                    mask = held["UserID"].map(tier).to_numpy() == t
                    group_rows.append({"Method": method, "Tier": t, "K": k,
                                       "HitRate": hit[mask].mean(), "Students": int(mask.sum())})
    result = pd.DataFrame(rows)
    result.to_csv(EVAL_DIR / "recommender_metrics.csv", index=False)
    pd.DataFrame(group_rows).to_csv(EVAL_DIR / "recommender_metrics_by_tier.csv", index=False)
    return result


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    seg = evaluate_segmentation()
    print("\n=== Segmentation ===")
    print(seg.round(4).to_string(index=False))
    res = evaluate_recommender()
    print("\n=== Recommender (leave-last-out) ===")
    print(res[res["K"] == 5].round(4).to_string(index=False))
    random_hit = res[(res["Method"] == "Random") & (res["K"] == 5)]["HitRate"].iloc[0]
    print(f"\nRandom guessing already hits {random_hit:.1%} at K=5; read every gain against that line.")


if __name__ == "__main__":
    main()
