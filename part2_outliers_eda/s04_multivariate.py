"""Step 4 - Multivariate outlier detection.

A business can look normal on every variable separately but be unusual in COMBINATION (e.g. 239 owners, 1 employee).
- Isolation Forest: isolates points with random splits; applied to the full dataset.
- LOF: compares local density with the neighbours; O(n^2), so it is applied to the 10% stratified sample from Part I.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from common.columns import C
from common.config import OUT_PART2, RANDOM_STATE, SAMPLE_CSV
from common.utils import save_figure, show, step
from common.values import FormGroup


def feature_matrix(df):
    f = pd.DataFrame({
        "log_employees": df["log_employees"],
        "log_owners": np.log1p(df["owners_total"]),
        "female_share": df["female_owner_share"].fillna(0),
        "age_years": df["age_years"].fillna(df["age_years"].median()),
        "is_sole_proprietorship": (df["legal_form_group"] == FormGroup.INDIVIDUAL).astype(int),
    })
    return StandardScaler().fit_transform(f)


def detect(df, contamination: float = 0.005):
    step("4. MULTIVARIATE DETECTION")
    X = feature_matrix(df)

    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=RANDOM_STATE, n_jobs=-1).fit(X)
    df["if_score"] = -iso.score_samples(X)
    df["out_iforest"] = (iso.predict(X) == -1).astype(int)
    print(f"Isolation Forest ({contamination:.1%}): {df['out_iforest'].sum()} outliers")

    sample = pd.read_csv(SAMPLE_CSV, usecols=[C.ID], dtype=str)
    idx = df.index[df[C.ID].isin(sample[C.ID])]
    df["out_lof_sample"] = 0
    df.loc[idx, "out_lof_sample"] = (LocalOutlierFactor(n_neighbors=35, contamination=contamination)
                                     .fit_predict(X[idx]) == -1).astype(int)
    print(f"LOF on sample: {df['out_lof_sample'].sum()} of {len(idx):,}")
    print("Agreement IForest x LOF on the sample:")
    show(pd.crosstab(df.loc[idx, "out_iforest"], df.loc[idx, "out_lof_sample"], rownames=["IForest"], colnames=["LOF"]))

    s = df.sample(30000, random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(s["log_employees"], np.log1p(s["owners_total"]), c=s["out_iforest"].map({0: "#9ec5f4", 1: "#e34948"}), s=6)
    ax.set_xlabel("log(1 + employees)"); ax.set_ylabel("log(1 + owners)")
    ax.set_title("Isolation Forest: outliers (red), 30k sample"); fig.tight_layout()
    save_figure(fig, OUT_PART2 / "fig02_isolation_forest.png")

    print("Profile (median) of the Isolation Forest outliers:")
    show(df[df["out_iforest"] == 1].groupby("legal_form_group")[[C.EMPLOYEES, "owners_total", "age_years"]].median())
    return df
