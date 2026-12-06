"""Step 8 - Exploration: bivariate analysis.

8.1 Categorical: with ~272k rows every chi-square test gives p ~ 0 -> the p-value says nothing about strength.
    Cramer's V (with Bergsma's bias correction) is used. Finding: status is more strongly related to the
    registration period (~0.35) than to the legal form (~0.26); period x age group ~0.64 -> redundancy (same source);
    size class is related to nothing (98% micro).
8.2 Numeric: Spearman (rank-based), because the distributions are highly skewed; compared with Pearson
    (large differences = non-linear relation or influence of extremes). Covariance vs correlation: covariance
    depends on the units of the variables, correlation is scale-free.    
8.3 Numeric x categorical: Kruskal-Wallis for lifespan by sector (+ epsilon squared).
8.4 Female ownership by sector.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from common.columns import C
from common.config import OUT_PART2
from common.utils import save_csv, save_figure, show, step
from common.values import Status

CATEGORICAL = ["legal_form_group", "status", "section_code", "region", "size_class_final",
               "gender_structure", "registration_period", "age_group"]


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); r, k = ct.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(1e-12, min(kc - 1, rc - 1)))


def categorical(a):
    step("8.1 BIVARIATE - CRAMER'S V")
    V = pd.DataFrame(np.eye(len(CATEGORICAL)), index=CATEGORICAL, columns=CATEGORICAL)
    for i, x in enumerate(CATEGORICAL):
        for y in CATEGORICAL[i + 1:]:
            V.loc[x, y] = V.loc[y, x] = cramers_v(a[x].astype(str), a[y].astype(str))
    show(V.round(2)); save_csv(V.round(3), OUT_PART2 / "06_cramers_v.csv", index=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(V, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Cramer's V"})
    ax.set_title("Associations between categorical variables (Cramer's V)"); fig.tight_layout()
    save_figure(fig, OUT_PART2 / "fig03_cramers_v.png")

    ct = pd.crosstab(a["legal_form_group"], a["status"])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    print(f"\nLegal form x Status: chi2={chi2:,.0f}, df={dof}, p={p:.1e}, V={cramers_v(a['legal_form_group'], a['status']):.3f}")
    show(pd.crosstab(a["legal_form_group"], a["status"], normalize="index").mul(100).round(1))


def numeric(a):
    step("8.2 BIVARIATE - SPEARMAN vs PEARSON")
    c = a[["employees_final", "owners_total", C.OWNERS_M, C.OWNERS_F, "age_years",
           "is_active", "has_trade_name", C.YEAR]]
    rho, r = c.corr(method="spearman"), c.corr(method="pearson")
    show(rho.round(2))

    # Pairs where Pearson and Spearman disagree -> non-linear relation or effect of the extremes
    pairs = [(x, y) for i, x in enumerate(c.columns) for y in c.columns[i + 1:]]
    cmp_ = pd.DataFrame([{"variable 1": x, "variable 2": y, "pearson": r.loc[x, y], "spearman": rho.loc[x, y]}
                         for x, y in pairs])
    cmp_["difference"] = cmp_["pearson"] - cmp_["spearman"]
    cmp_ = cmp_.round(3).sort_values("difference", key=abs, ascending=False)
    print("\nLargest Pearson - Spearman differences:"); show(cmp_.head(8))
    save_csv(cmp_, OUT_PART2 / "11_pearson_vs_spearman.csv")

    # Covariance vs correlation: covariance depends on the units (scale), correlation is standardised to [-1, 1]
    cont = a[["employees_final", "owners_total", C.OWNERS_F, "age_years"]]
    cov = cont.cov()
    print("\nCovariance matrix (units of the variables, not comparable between pairs):"); show(cov.round(2))
    print("Same pairs as Pearson correlation:"); show(cont.corr().round(3))
    save_csv(cov.round(3), OUT_PART2 / "12_covariance.csv", index=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(rho, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0]); axes[0].set_title("Spearman rho")
    sns.heatmap(r, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1]); axes[1].set_title("Pearson r (comparison)")
    fig.tight_layout(); save_figure(fig, OUT_PART2 / "fig04_correlation.png")


def lifespan_by_sector(a):
    step("8.3 BIVARIATE - KRUSKAL-WALLIS (lifespan x sector)")
    cl = a.dropna(subset=["lifespan_closed_years"]); cl = cl[cl["section_code"] != "X"]
    groups = [g["lifespan_closed_years"].values for _, g in cl.groupby("section_code") if len(g) >= 30]
    H, p = stats.kruskal(*groups)
    print(f"H={H:,.0f}, p={p:.1e}, epsilon^2={(H - len(groups) + 1) / (len(cl) - len(groups)):.3f}")
    t = cl.groupby(["section_code", "section_name"])["lifespan_closed_years"].agg(["count", "median", "mean"]).round(2)
    show(t[t["count"] >= 30].sort_values("median"))


def female_ownership(a):
    step("8.4 FEMALE OWNERSHIP BY SECTOR")
    act = a[(a["status"] == Status.REGISTERED) & (a["owners_total"] > 0)]
    f = act.groupby("section_name")["has_female_owner"].agg(["mean", "count"])
    f = f[f["count"] >= 200].sort_values("mean")
    show((f["mean"] * 100).round(1))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(f.index.str[:45], f["mean"] * 100, color="#e34948")
    ax.axvline(act["has_female_owner"].mean() * 100, ls="--", c="k", label="average"); ax.legend()
    ax.set_xlabel("% of active businesses with >= 1 female owner"); ax.set_title("Female ownership by sector")
    fig.tight_layout(); save_figure(fig, OUT_PART2 / "fig05_female_ownership_by_sector.png")


def analyze(a):
    categorical(a); numeric(a); lifespan_by_sector(a); female_ownership(a)