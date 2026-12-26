"""Student segmentation with K-Means (RFM style behaviour features).

What changed from the first version
* Features: recency, frequency (enrollments) and monetary value.  The earlier
  run also one-hot encoded gender / preferred category / level.  On this data
  those columns carry almost no behavioural signal and dragged the silhouette
  score down (0.41), while 'Unique_Courses' duplicated 'Total_Enrollments'
  one-for-one, so enrollments were counted twice.
* The K search now stores silhouette, Davies-Bouldin, Calinski-Harabasz and
  inertia for every K so the elbow and silhouette charts can be drawn.
* Segment names are generated from the cluster profile instead of a hard-coded
  two-way mapping.
* The original 'baseline' configuration is re-run for an honest comparison.

Run:  python src/clustering.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (EVAL_DIR, K_RANGE, MIN_CLUSTERS, MODEL_DIR, PROCESSED_DIR, RANDOM_STATE,
                    SEGMENT_FEATURES)

BASELINE_NUMERIC = ["Total_Enrollments", "Unique_Courses", "Total_Spending",
                    "Average_Spending", "Average_Course_Rating", "Age"]
BASELINE_CATEGORICAL = ["Gender", "Preferred_Category", "Preferred_Level"]


def _scores(X, k):
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
    labels = model.labels_
    return {
        "K": k,
        "Silhouette": silhouette_score(X, labels),
        "Davies_Bouldin": davies_bouldin_score(X, labels),
        "Calinski_Harabasz": calinski_harabasz_score(X, labels),
        "Inertia": model.inertia_,
        "Smallest_Cluster_Share": np.bincount(labels).min() / len(labels),
    }


def baseline_scores(features: pd.DataFrame) -> pd.DataFrame:
    """Re-create the first project's setup (K=2..8, 9 features incl. one-hot)."""
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         BASELINE_NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore"))]), BASELINE_CATEGORICAL),
    ])
    X = pre.fit_transform(features)
    return pd.DataFrame([_scores(X, k) for k in K_RANGE]).assign(Setup="Baseline (9 features)")


def name_segments(profile: pd.DataFrame) -> dict:
    """Give each cluster a business-readable name based on its averages."""
    names = {}
    power = profile["Total_Enrollments"].idxmax()
    names[power] = "Power Learners"
    rest = profile.drop(index=power).sort_values("Recency_Days")
    if len(rest) == 2:
        names[rest.index[0]] = "Active Casual Learners"
        names[rest.index[1]] = "Lapsed Casual Learners"
    else:
        for rank, idx in enumerate(rest.index, start=1):
            names[idx] = f"Casual Segment {rank}"
    return names


def main():
    features = pd.read_csv(PROCESSED_DIR / "student_features.csv")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    X = scaler.fit_transform(features[SEGMENT_FEATURES])

    search = pd.DataFrame([_scores(X, k) for k in K_RANGE]).assign(Setup="RFM (3 features)")
    baseline = baseline_scores(features)
    pd.concat([search, baseline]).to_csv(EVAL_DIR / "k_selection.csv", index=False)

    eligible = search[search["K"] >= MIN_CLUSTERS]
    best_k = int(eligible.loc[eligible["Silhouette"].idxmax(), "K"])
    print(search.round(4).to_string(index=False))
    print(f"\nSelected K = {best_k} (best silhouette with K >= {MIN_CLUSTERS})")

    model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10).fit(X)
    features["Cluster"] = model.labels_
    profile = features.groupby("Cluster")[SEGMENT_FEATURES].mean()
    names = name_segments(profile)
    features["Segment"] = features["Cluster"].map(names)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    features["PCA1"], features["PCA2"] = coords[:, 0], coords[:, 1]

    final = _scores(X, best_k)
    summary = (features.groupby("Segment").agg(
        Students=("UserID", "count"),
        Avg_Recency_Days=("Recency_Days", "mean"),
        Average_Enrollments=("Total_Enrollments", "mean"),
        Average_Spending=("Total_Spending", "mean"),
        Total_Revenue=("Total_Spending", "sum"),
        Paying_Share=("Monetisation", lambda s: (s == "Paying").mean()),
        Avg_Age=("Age", "mean"),
    ).reset_index().sort_values("Average_Enrollments", ascending=False))
    summary["Student_Share"] = summary["Students"] / summary["Students"].sum()
    summary["Revenue_Share"] = summary["Total_Revenue"] / summary["Total_Revenue"].sum()
    summary.to_csv(EVAL_DIR / "cluster_summary.csv", index=False)

    metrics = pd.DataFrame({
        "Metric": ["Number of Clusters", "Silhouette Score", "Calinski-Harabasz Score",
                   "Davies-Bouldin Score", "PCA variance explained (2 components)"],
        "Value": [best_k, final["Silhouette"], final["Calinski_Harabasz"],
                  final["Davies_Bouldin"], float(pca.explained_variance_ratio_.sum())]})
    metrics.to_csv(EVAL_DIR / "evaluation_metrics.csv", index=False)

    features.to_csv(PROCESSED_DIR / "student_segments.csv", index=False)
    joblib.dump({"model": model, "scaler": scaler, "features": SEGMENT_FEATURES,
                 "segment_names": names}, MODEL_DIR / "kmeans_model.pkl")
    # The earlier project stored a separate preprocessor.pkl; the scaler now lives
    # inside the model bundle, so the stale file is removed to avoid confusion.
    (MODEL_DIR / "preprocessor.pkl").unlink(missing_ok=True)

    print("\n", summary.round(3).to_string(index=False))
    print("\nSaved: student_segments.csv, kmeans_model.pkl, cluster_summary.csv, k_selection.csv")


if __name__ == "__main__":
    main()
