"""Step 9 - Exploration: multivariate analysis.

9.1 Kaplan-Meier by legal form. Event: "Shuar" with a known closure date; censoring: active businesses (to today) and
    passive ones (to passivation). It accounts for time, event and group at once; a simple mean lifespan of closed
    businesses would be biased (survivorship bias).
9.2 K-Means of municipalities on Part I's PCA + dynamics indicators; k chosen by silhouette.
    The small cluster = municipalities founded or integrated into ARBK late (Junik, Kllokot, Mamushë, Partesh,
    Ranillug, Mitrovicë Veriore): younger, mostly active businesses. This is the most likely explanation, not a
    verified fact.
9.3 Multidimensional pivot: region x registration period x status.
9.4 Similarity between municipalities (lecture Weeks VIII-IX):
    - cosine similarity of the sector-count vectors (size-independent: Prishtinë and Junik can be similar in profile);
    - Minkowski distances L1 / L2 / L-inf on standardised indicators (does the nearest municipality change?);
    - binary profiles "sector over-represented vs Kosovo (location quotient > 1)": SMC vs Jaccard. SMC also counts
      the 0-0 matches (both NOT specialised), so it is always >= Jaccard and less informative for sparse profiles.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common.columns import C
from common.config import OUT_PART2, PROCESSED, RANDOM_STATE, UNKNOWN
from common.utils import save_csv, save_figure, show, step
from common.values import Status

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def kaplan_meier(t, e):
    d = pd.DataFrame({"t": np.round(t, 1), "e": e}).groupby("t")["e"].agg(["sum", "count"]).sort_index()
    at_risk = d["count"][::-1].cumsum()[::-1]
    return (1 - d["sum"] / at_risk).cumprod()


def survival(a):
    step("9.1 MULTIVARIATE - KAPLAN-MEIER")
    d = a.dropna(subset=["age_years"])
    d = d[~((d["status"] == Status.CLOSED) & d[C.CLOSURE_DATE].isna())]
    fig, ax = plt.subplots(figsize=(9, 5)); tab = {}
    for (form, g), c in zip(d.groupby("legal_form_group"), PALETTE):
        S = kaplan_meier(g["age_years"], g["is_closed"])
        ax.step(S.index, S.values, where="post", color=c, lw=2, label=f"{form} (n={len(g):,})")
        tab[form] = {f"S({k} yrs)": round(S[S.index <= k].iloc[-1], 3) for k in [1, 5, 10, 20]}
    ax.set_xlabel("Years since registration"); ax.set_ylabel("S(t)"); ax.set_ylim(0.5, 1.01); ax.legend()
    ax.set_title("Kaplan-Meier: business survival by legal form"); fig.tight_layout()
    save_figure(fig, OUT_PART2 / "fig06_kaplan_meier.png")
    km = pd.DataFrame(tab).T; show(km); save_csv(km, OUT_PART2 / "05_kaplan_meier_survival.csv", index=True)
    return km


def cluster_municipalities(a):
    step("9.2 MULTIVARIATE - K-MEANS OF MUNICIPALITIES")
    pca = pd.read_csv(PROCESSED / "pca_municipalities.csv").set_index(C.MUNICIPALITY)
    dyn = a[a[C.MUNICIPALITY] != UNKNOWN].groupby(C.MUNICIPALITY).agg(
        active_share=("is_active", "mean"), female_owner_share=("has_female_owner", "mean"),
        mean_age=("age_years", "mean"), businesses=(C.ID, "count"),
        population=("population_2024", "first"), region=("region", "first"))
    X = StandardScaler().fit_transform(pca[["PC1", "PC2", "PC3"]].join(dyn[["active_share", "female_owner_share", "mean_age"]]))
    sil = {k: silhouette_score(X, KMeans(k, n_init=50, random_state=RANDOM_STATE).fit_predict(X)) for k in range(2, 8)}
    k = max(sil, key=sil.get)
    print("Silhouette:", {kk: round(v, 3) for kk, v in sil.items()}, "-> k =", k)
    dyn["cluster"] = KMeans(k, n_init=50, random_state=RANDOM_STATE).fit(X).labels_
    prof = dyn.groupby("cluster").agg(municipalities=("businesses", "size"), active_share=("active_share", "mean"),
                                      female_owner_share=("female_owner_share", "mean"), mean_age=("mean_age", "mean")).round(3)
    prof["examples"] = dyn.groupby("cluster").apply(lambda g: ", ".join(g.nlargest(4, "businesses").index))
    show(prof)

    ms = pd.read_csv(PROCESSED / "agg_municipality_sector.csv").set_index(C.MUNICIPALITY).drop(columns="X", errors="ignore")
    ms = ms.div(ms.sum(axis=1), axis=0).loc[dyn.index]
    fig, ax = plt.subplots(figsize=(13, 3.5))
    sns.heatmap(ms.groupby(dyn["cluster"]).mean().mul(100).round(1), annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set_title("Average sector structure of each cluster (%)"); fig.tight_layout()
    save_figure(fig, OUT_PART2 / "fig07_clusters_by_sector.png")
    return dyn


def pivot(a):
    step("9.3 MULTIVARIATE - PIVOT region x period x status")
    pv = pd.pivot_table(a[a["region"] != UNKNOWN], index="region", columns="registration_period",
                        values="is_active", aggfunc="mean").mul(100).round(1)
    print("% still active:"); show(pv)


def similarity(a, dyn):
    step("9.4 SIMILARITY BETWEEN MUNICIPALITIES")
    ms = pd.read_csv(PROCESSED / "agg_municipality_sector.csv").set_index(C.MUNICIPALITY).drop(columns="X", errors="ignore")
    ms = ms.loc[dyn.index]
    names = ms.index

    # Cosine similarity of the sector-count vectors
    V = ms.to_numpy(float)
    cos = pd.DataFrame(1 - cdist(V, V, metric="cosine"), index=names, columns=names)
    upper = cos.where(np.triu(np.ones(cos.shape, bool), k=1)).stack()
    print("Most similar sector profiles (cosine):"); show(upper.sort_values(ascending=False).head(5).round(3))
    print("Least similar sector profiles (cosine):"); show(upper.sort_values().head(5).round(3))

    # Minkowski distances on standardised indicators: nearest municipality under L1, L2, L-inf
    Z = StandardScaler().fit_transform(dyn[["active_share", "female_owner_share", "mean_age"]])
    nearest = {}
    for label, metric in {"L1 (Manhattan)": "cityblock", "L2 (Euclidean)": "euclidean", "L-inf (Chebyshev)": "chebyshev"}.items():
        D = cdist(Z, Z, metric=metric); np.fill_diagonal(D, np.inf)
        nearest[label] = pd.Series(names[D.argmin(axis=1)], index=names)
    nearest = pd.DataFrame(nearest)
    changed = nearest[nearest.nunique(axis=1) > 1]
    print(f"\nNearest municipality by metric: it changes for {len(changed)} of {len(nearest)} municipalities, e.g.:")
    show(changed.head(8))

    # Binary specialisation profile: sector share above the Kosovo share (location quotient > 1)
    share = ms.div(ms.sum(axis=1), axis=0)
    B = (share > ms.sum() / ms.sum().sum()).astype(int).to_numpy()
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m11 = int((B[i] & B[j]).sum()); m00 = int(((1 - B[i]) & (1 - B[j])).sum())
            m10 = int((B[i] & (1 - B[j])).sum()); m01 = int(((1 - B[i]) & B[j]).sum())
            rows.append({"municipality 1": names[i], "municipality 2": names[j], "M11": m11, "M00": m00,
                         "M10": m10, "M01": m01, "SMC": (m11 + m00) / B.shape[1],
                         "Jaccard": m11 / max(1, m11 + m10 + m01), "cosine (sector counts)": cos.iloc[i, j]})
    pairs = pd.DataFrame(rows).round(3)
    print(f"\nSMC vs Jaccard on {B.shape[1]} sectors: mean SMC = {pairs['SMC'].mean():.3f}, "
          f"mean Jaccard = {pairs['Jaccard'].mean():.3f} (SMC >= Jaccard because of the 0-0 matches)")
    show(pairs.sort_values("Jaccard", ascending=False).head(5))
    save_csv(pairs, OUT_PART2 / "16_municipality_similarity.csv")

    order = cos.mean().sort_values().index
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cos.loc[order, order], cmap="viridis", vmin=cos.values.min(), vmax=1, ax=ax,
                cbar_kws={"label": "cosine similarity"})
    ax.set_title("Cosine similarity of municipal sector profiles"); ax.set_xlabel(""); ax.set_ylabel("")
    fig.tight_layout(); save_figure(fig, OUT_PART2 / "fig12_municipality_cosine_similarity.png")
    return pairs
