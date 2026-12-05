"""Step 8 - Exploration: bivariate analysis.

8.1 Categorical: with ~272k rows every chi-square test gives p ~ 0 -> the p-value says nothing about strength.
    Cramer's V (with Bergsma's bias correction) is used. Finding: status is more strongly related to the
    registration period (~0.35) than to the legal form (~0.26); period x age group ~0.64 -> redundancy (same source);
    size class is related to nothing (98% micro).
"""
import numpy as np
import pandas as pd
from scipy import stats


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); r, k = ct.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(1e-12, min(kc - 1, rc - 1)))