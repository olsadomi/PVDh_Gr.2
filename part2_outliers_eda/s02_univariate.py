"""Step 2 - Univariate outlier detection on `Nr. punëtorëve` (number of employees).

| Method              | Rule                                | Assumption                  |
|---------------------|-------------------------------------|-----------------------------|
| IQR (Tukey)         | x < Q1-1.5*IQR or x > Q3+1.5*IQR    | none                        |
| Z-score             | |z| > 3                             | approximately normal        |
| MAD (modified z)    | |0.6745*(x-median)/MAD| > 3.5       | robust to the outliers      |

Findings: on the original scale Q1 = Q3 = 1, so IQR flags every business with 4+ employees; the z-score suffers from
"masking" (the extremes inflate the standard deviation). After the log transform the methods are more reasonable,
but they still CANNOT tell KEK (real) from a taxi with 6,022 employees (error) -> context is needed (steps 3-6).

2.2 Grubbs' test (lecture Week VII). In a sample of N values |z| can never exceed (N - 1) / sqrt(N), so a fixed
    |z| > 3 rule is blind in small samples. Grubbs adapts the critical value to N and removes one outlier at a time.
    It is applied where N is small: active businesses per 1,000 residents in the 38 municipalities (on the log scale,     
    because Grubbs assumes normality). Finding: Partesh (~14 active businesses per 1,000 residents, the lowest) is
    an outlier (G = 3.22 > G_crit = 3.01); after removing it, Ranillug is not (G = 2.58 < 3.00). It is a real
    low value (small municipality that joined the ARBK register late), so it is kept and only reported.
"""
import numpy as np
import pandas as pd

from scipy import stats
from common.columns import C
from common.config import OUT_PART2, UNKNOWN
from common.utils import save_csv, show, step


def iqr_flag(s, k=1.5):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr), (q1 - k * iqr, q3 + k * iqr)


def z_flag(s, t=3):
    return ((s - s.mean()) / s.std()).abs() > t


def mad_flag(s, t=3.5):
    med = s.median(); mad = (s - med).abs().median()
    if mad == 0:  # > 50% identical values -> fall back to the mean absolute deviation
        mad = (s - med).abs().mean() * 0.7979
    return (0.6745 * (s - med) / mad).abs() > t


def grubbs(values: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Iterative two-sided Grubbs' test: remove the most extreme value while G > G_critical."""
    v, rows = values.dropna().astype(float).copy(), []
    while len(v) > 2:
        n, mean, sd = len(v), v.mean(), v.std(ddof=1)
        suspect = (v - mean).abs().idxmax()
        G = abs(v[suspect] - mean) / sd
        t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        G_crit = (n - 1) / np.sqrt(n) * np.sqrt(t ** 2 / (n - 2 + t ** 2))
        rows.append({"N": n, "suspect": suspect, "value": v[suspect], "G": G, "G_critical": G_crit,
                     "max possible |z|": (n - 1) / np.sqrt(n), "outlier": G > G_crit})
        if G <= G_crit:
            break
        v = v.drop(suspect)
    return pd.DataFrame(rows)


def grubbs_municipalities(df):
    step("2.2 GRUBBS' TEST - active businesses per 1,000 residents (38 municipalities)")
    m = df[df[C.MUNICIPALITY] != UNKNOWN].groupby(C.MUNICIPALITY).agg(
        active=("is_active", "sum"), population=("population_2024", "first"))
    m["active_per_1000"] = m["active"] / m["population"] * 1000
    g = grubbs(np.log(m["active_per_1000"]))
    g["value"] = np.exp(g["value"])  # back to businesses per 1,000 residents
    g = g.rename(columns={"suspect": C.MUNICIPALITY, "value": "active_per_1000"}).round(3)
    show(g)
    print(f"Grubbs outliers: {g.loc[g['outlier'], C.MUNICIPALITY].tolist()} | "
          f"the |z| > 3 rule finds: {int((np.abs(stats.zscore(np.log(m['active_per_1000']))) > 3).sum())}")
    save_csv(g, OUT_PART2 / "13_grubbs_municipalities.csv")
    return g