"""Step 7 - Exploration: summary statistics (numeric, categorical, KPIs).

Numeric (lecture Weeks IX-X): location (mean, median, 10% trimmed mean, percentiles), spread (range, std, AAD, MAD,
coefficient of variation), shape (skewness, Pearson SK2 = 3(mean - median)/sd, quartile asymmetry, kurtosis) and a
histogram for each variable. With heavy tails the mean and std are pulled by the extremes, so median/MAD are preferred.
Categorical: number of categories, mode, mode frequency, entropy (how evenly the categories are used).
From here on the analysis uses the `analysis` dataset (errors corrected, legitimate extremes kept).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from common.columns import C
from common.config import KOSOVO_POPULATION_2024, OUT_PART2
from common.utils import save_csv, save_figure, show, step
from common.values import Status


def entropy(s):
    p = s.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()


def summarize(a):
    step("7. SUMMARY STATISTICS")
    num = a[["employees_final", "owners_total", C.OWNERS_F, "female_owner_share", "age_years", "lifespan_closed_years"]]
    sn = num.describe(percentiles=[.25, .5, .75, .95, .99]).T
    sn["range"] = num.max() - num.min()
    sn["trimmed_mean_10%"] = num.apply(lambda c: stats.trim_mean(c.dropna(), 0.10))
    sn["AAD"] = num.apply(lambda c: (c - c.mean()).abs().mean())          # average absolute deviation
    sn["MAD"] = num.apply(lambda c: (c - c.median()).abs().median())      # median absolute deviation
    sn["skewness"], sn["kurtosis"], sn["CV"] = num.skew(), num.kurt(), num.std() / num.mean()
    sn["pearson_SK2"] = 3 * (num.mean() - num.median()) / num.std()       # Pearson's 2nd skewness coefficient
    q1, q2, q3 = num.quantile(.25), num.median(), num.quantile(.75)
    sn["(Q3-Q2)-(Q2-Q1)"] = (q3 - q2) - (q2 - q1)                         # > 0 right skew, < 0 left skew
    show(sn.round(2)); save_csv(sn.round(2), OUT_PART2 / "03_numeric_statistics.csv", index=True)
    print("Skewness > 1 = strong right tail; kurtosis > 3 = heavy tails (many extremes) -> median/MAD are reported")
    print("Note: for employees and owners MAD = 0 (the median business has exactly 1), and for owners Q1 = Q2 = Q3 = 1 -")
    print("      the reason the IQR and MAD outlier rules in step 2 break down on these columns.")

    # Distribution shape: histogram + KDE for each numeric variable
    cols = ["employees_winsorized", "owners_total", "age_years", "lifespan_closed_years"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, col in zip(axes.ravel(), cols):
        v = a[col].dropna()
        counts = col in ("employees_winsorized", "owners_total")   # integer counts: log axis, no KDE
        sns.histplot(v.clip(upper=v.quantile(.999)) if counts else v, bins=40, kde=not counts, ax=ax, color="steelblue")
        if counts:
            ax.set_yscale("log")
        ax.axvline(v.mean(), c="#e34948", ls="--", label=f"mean {v.mean():.1f}")
        ax.axvline(v.median(), c="k", ls=":", label=f"median {v.median():.1f}")
        ax.set_title(f"{col}  (skew {v.skew():.1f}, kurtosis {v.kurt():.1f})"); ax.set_ylabel("Frequency"); ax.legend()
    fig.tight_layout(); save_figure(fig, OUT_PART2 / "fig10_numeric_distributions.png")

    cat = ["legal_form_group", "status", "section_code", "region", C.MUNICIPALITY, "size_class_final",
           "gender_structure", "registration_period", "age_group"]
    sc = pd.DataFrame({
        "categories": [a[c].nunique() for c in cat],
        "mode": [a[c].mode()[0] for c in cat],
        "mode_frequency_%": [round(a[c].value_counts(normalize=True).iloc[0] * 100, 1) for c in cat],
        "entropy_bits": [round(entropy(a[c]), 2) for c in cat],
        "max_entropy": [round(np.log2(a[c].nunique()), 2) for c in cat]}, index=cat)
    show(sc); save_csv(sc, OUT_PART2 / "04_categorical_statistics.csv", index=True)

    act = a[a["status"] == Status.REGISTERED]
    kpi = pd.Series({
        "Businesses in the register": len(a),
        "Active businesses (Regjistruar)": len(act),
        "% active": round(len(act) / len(a) * 100, 1),
        "% with at least one female owner (active)": round(act["has_female_owner"].mean() * 100, 1),
        "Median age of active businesses (years)": round(act["age_years"].median(), 1),
        "Median lifespan of closed businesses (years)": round(a["lifespan_closed_years"].median(), 1),
        "% micro (0-9) among active": round((act["size_class_final"] == "0-9").mean() * 100, 1),
        "Active per 1,000 residents (Kosovo)": round(len(act) / KOSOVO_POPULATION_2024 * 1000, 1),
    }, name="value")
    show(kpi); save_csv(kpi.to_frame(), OUT_PART2 / "07_kpi.csv", index=True)
    return kpi
