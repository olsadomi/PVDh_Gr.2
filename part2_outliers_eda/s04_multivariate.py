"""Step 4 - Multivariate outlier detection (the four families of lecture Week VI-VII).

A business can look normal on every variable separately but be unusual in COMBINATION (e.g. 239 owners, 1 employee).
All methods use the same standardised feature matrix (StandardScaler: distance-based methods need equal scales).

| Family        | Method             | Score                                                 | Data          |
|---------------|--------------------|-------------------------------------------------------|---------------|
| Statistical   | Mahalanobis        | distance to the mean, taking the covariance into account | full       |
| (model-based) | Isolation Forest   | outliers are isolated with few random splits          | full          |
| Proximity     | KNN distance       | mean distance to the k = 5 nearest neighbours         | 10% sample    |
| Density       | LOF                | local density relative to the neighbours' density     | 10% sample    |
| Clustering    | K-Means distance   | distance to the nearest centroid                      | 10% sample    |
| Boundary      | One-Class SVM      | outside the smallest region that encloses the data    | 10% sample    |

Distance/density methods are O(n^2), so they run on the stratified sample from Part I.
Every method flags the same share (0.5%), so the methods can be compared directly.
Checks: Mahalanobis vs the chi-square threshold (is the Gaussian assumption reasonable?), KNN with the mean vs the
k-th neighbour and Euclidean vs Manhattan distance, LOF sensitivity to n_neighbors.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from common.columns import C
from common.config import OUT_PART2, RANDOM_STATE, SAMPLE_CSV
from common.utils import save_csv, save_figure, show, step
from common.values import FormGroup

CONTAMINATION = 0.005
FULL_METHODS = {"Isolation Forest": "out_iforest", "Mahalanobis": "out_mahalanobis"}
SAMPLE_METHODS = {"LOF": "out_lof_sample", "KNN distance": "out_knn_sample",
                  "K-Means distance": "out_kmeans_sample", "One-Class SVM": "out_ocsvm_sample"}


def feature_matrix(df):
    f = pd.DataFrame({
        "log_employees": df["log_employees"],
        "log_owners": np.log1p(df["owners_total"]),
        "female_share": df["female_owner_share"].fillna(0),
        "age_years": df["age_years"].fillna(df["age_years"].median()),
        "is_sole_proprietorship": (df["legal_form_group"] == FormGroup.INDIVIDUAL).astype(int),
    })
    return StandardScaler().fit_transform(f)


def top_share(score, share=CONTAMINATION):
    """1 for the `share` of points with the highest score (percentile threshold), else 0."""
    return (score > np.percentile(score, 100 * (1 - share))).astype(int)


# ---------- full data ----------
def isolation_forest(df, X):
    iso = IsolationForest(n_estimators=300, contamination=CONTAMINATION, random_state=RANDOM_STATE, n_jobs=-1).fit(X)
    df["if_score"] = -iso.score_samples(X)
    df["out_iforest"] = (iso.predict(X) == -1).astype(int)
    print(f"Isolation Forest ({CONTAMINATION:.1%}): {df['out_iforest'].sum()} outliers")


def mahalanobis(df, X):
    """D^2 = (x - mean)' S^-1 (x - mean). Under a multivariate normal, D^2 ~ chi-square(p)."""
    diff = X - X.mean(axis=0)
    d2 = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(np.cov(X, rowvar=False)), diff)
    df["mahalanobis_d2"] = d2
    df["out_mahalanobis"] = top_share(d2)
    crit = stats.chi2.ppf(0.999, X.shape[1])
    above = int((d2 > crit).sum())
    print(f"Mahalanobis (top {CONTAMINATION:.1%}): {df['out_mahalanobis'].sum()} outliers | "
          f"D^2 > chi2(0.999, {X.shape[1]}) = {crit:.1f}: {above:,} ({above / len(d2):.2%}, expected 0.1% if Gaussian)")
    print("   -> many more than 0.1% exceed the chi-square threshold: the data is not Gaussian, so a fixed")
    print("      statistical threshold is not usable here; the percentile (top 0.5%) is used instead.")


# ---------- 10% sample ----------
def lof(Xs, k=35):
    return (LocalOutlierFactor(n_neighbors=k, contamination=CONTAMINATION).fit_predict(Xs) == -1).astype(int)


def knn_distances(Xs, k=5, metric="euclidean"):
    """Distances to the k nearest neighbours (the first neighbour is the point itself, so it is dropped)."""
    dist, _ = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(Xs).kneighbors(Xs)
    return dist[:, 1:]


def kmeans_distance(Xs):
    """Distance to the nearest K-Means centroid; k chosen by silhouette (computed on 5,000 points)."""
    sil = {}
    for k in range(2, 9):
        labels = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)
        sil[k] = silhouette_score(Xs, labels, sample_size=5000, random_state=RANDOM_STATE)
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    sizes = np.bincount(km.labels_)
    print("K-Means silhouette:", {kk: round(v, 3) for kk, v in sil.items()}, "-> k =", k,
          "| cluster sizes:", sizes.tolist())
    return km.transform(Xs).min(axis=1)


def one_class_svm(Xs):
    """nu = upper bound on the share of points outside the boundary (= contamination)."""
    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=CONTAMINATION).fit(Xs)
    return top_share(-oc.decision_function(Xs))


def jaccard(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return (a & b).sum() / max(1, (a | b).sum())


def knn_variants(Xs):
    """Mean of k distances vs distance to the k-th neighbour (lecture); Euclidean (L2) vs Manhattan (L1)."""
    l2, l1 = knn_distances(Xs), knn_distances(Xs, metric="manhattan")
    flags = {"L2 - mean of 5": top_share(l2.mean(axis=1)), "L2 - 5th neighbour": top_share(l2[:, -1]),
             "L1 - mean of 5": top_share(l1.mean(axis=1)), "L1 - 5th neighbour": top_share(l1[:, -1])}
    ref = flags["L2 - mean of 5"]
    t = pd.DataFrame({"flags": {k: int(v.sum()) for k, v in flags.items()},
                      "Jaccard with L2 - mean of 5": {k: round(jaccard(v, ref), 3) for k, v in flags.items()}})
    print("\nKNN variants (same 0.5% threshold):"); show(t)
    save_csv(t, OUT_PART2 / "15_knn_variants.csv", index=True)
    return l2.mean(axis=1)


def lof_sensitivity(Xs, ks=(5, 10, 20, 35, 50), ref=35):
    """How much the LOF flags change with n_neighbors (Jaccard overlap with the reference k)."""
    flags = {k: lof(Xs, k) for k in ks}
    t = pd.DataFrame({
        "flags": {k: int(f.sum()) for k, f in flags.items()},
        f"common with k={ref}": {k: int((f & flags[ref]).sum()) for k, f in flags.items()},
        f"Jaccard with k={ref}": {k: round(jaccard(f, flags[ref]), 3) for k, f in flags.items()},
    })
    t.index.name = "n_neighbors"
    print("\nLOF sensitivity to n_neighbors:"); show(t)
    save_csv(t, OUT_PART2 / "08_lof_sensitivity.csv", index=True)


def sample_methods(df, X):
    sample = pd.read_csv(SAMPLE_CSV, usecols=[C.ID], dtype=str)
    pos = np.flatnonzero(df[C.ID].isin(sample[C.ID]).to_numpy())    # positions in X
    idx = df.index[pos]
    Xs = X[pos]
    df["in_sample"] = 0
    df.loc[idx, "in_sample"] = 1

    knn_score = knn_variants(Xs)
    scores = {"out_lof_sample": lof(Xs), "out_knn_sample": top_share(knn_score),
              "out_kmeans_sample": top_share(kmeans_distance(Xs)), "out_ocsvm_sample": one_class_svm(Xs)}
    for col, v in scores.items():
        df[col] = np.nan
        df.loc[idx, col] = v
    df["knn_distance"] = np.nan
    df.loc[idx, "knn_distance"] = knn_score
    print(f"Sample: {len(idx):,} rows | " + " | ".join(f"{n}: {int(df[c].sum())}" for n, c in SAMPLE_METHODS.items()))
    lof_sensitivity(Xs)

    s = df.loc[idx, list(FULL_METHODS.values()) + list(SAMPLE_METHODS.values())].astype(int)
    s.columns = list(FULL_METHODS) + list(SAMPLE_METHODS)
    agree = pd.DataFrame({a: {b: int((s[a] & s[b]).sum()) for b in s.columns} for a in s.columns})
    print("\nAgreement between the multivariate methods on the sample (diagonal = flags of each method):")
    show(agree)
    save_csv(agree, OUT_PART2 / "09_multivariate_agreement.csv", index=True)
    votes = s.sum(axis=1)
    print("Points flagged by k methods:", votes.value_counts().sort_index().to_dict())
    df["multivariate_votes"] = np.nan
    df.loc[idx, "multivariate_votes"] = votes
    return idx, s


def plot_methods(df, idx, s):
    d = df.loc[idx]
    x, y = d["log_employees"], np.log1p(d["owners_total"])
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey=True)
    for ax, col in zip(axes.ravel(), s.columns):
        f = s[col].astype(bool)
        ax.scatter(x[~f], y[~f], s=5, c="#9ec5f4", label="normal")
        ax.scatter(x[f], y[f], s=14, c="#e34948", marker="x", label=f"outlier ({f.sum()})")
        ax.set_title(col); ax.legend(loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("log(1 + employees)")
    for ax in axes[:, 0]:
        ax.set_ylabel("log(1 + owners)")
    fig.suptitle("Multivariate methods on the 10% stratified sample (0.5% flagged by each)")
    fig.tight_layout(); save_figure(fig, OUT_PART2 / "fig08_multivariate_methods.png")


def detect(df):
    step("4. MULTIVARIATE DETECTION")
    X = feature_matrix(df)
    isolation_forest(df, X)
    mahalanobis(df, X)
    idx, s = sample_methods(df, X)

    sample = df.sample(30000, random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sample["log_employees"], np.log1p(sample["owners_total"]),
               c=sample["out_iforest"].map({0: "#9ec5f4", 1: "#e34948"}), s=6)
    ax.set_xlabel("log(1 + employees)"); ax.set_ylabel("log(1 + owners)")
    ax.set_title("Isolation Forest: outliers (red), 30k sample"); fig.tight_layout()
    save_figure(fig, OUT_PART2 / "fig02_isolation_forest.png")
    plot_methods(df, idx, s)

    print("Profile (median) of the Isolation Forest outliers:")
    show(df[df["out_iforest"] == 1].groupby("legal_form_group")[[C.EMPLOYEES, "owners_total", "age_years"]].median())
    return df
