"""Step 8 - Exploration: bivariate analysis.

8.1 Categorical: with ~272k rows every chi-square test gives p ~ 0 -> the p-value says nothing about strength.
    Cramer's V (with Bergsma's bias correction) is used. Finding: status is more strongly related to the
    registration period (~0.35) than to the legal form (~0.26); period x age group ~0.64 -> redundancy (same source);
    size class is related to nothing (98% micro).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from common.config import OUT_PART2
from common.utils import save_csv, save_figure, show, step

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