"""Step 3 - Contextual and collective outlier detection (lecture Week VI: point / contextual / collective).

3.1 CONTEXTUAL: a value that is extreme WITHIN ITS OWN GROUP. 300 employees is normal for a joint stock company,
    but extreme for a sole proprietorship. MAD on `log_employees` within `legal_form_group x section_code`.
3.2 COLLECTIVE: a group of records that is anomalous together, while each record alone is normal.
    - Monthly registrations: robust z of each month against the 12-month rolling median (seasonality-free).
    - Daily closures and passivations: one day with thousands of status changes = an administrative decision
      (e.g. all "Pasiv" records share the date 09.06.2022), not thousands of independent events.
    Findings: the anomalous months cluster in 2000-2004 (start of the register: mass re-registration in 2000, an
    almost empty February 2003 = a gap in the data entry) and April 2020 (COVID-19 lockdown, real). All 93k passive
    records share ONE date (09.06.2022) -> an administrative decision, so "Pasiv" must not be read as 93k separate
    exits. Closures have no such spike (largest day = 0.2%).
    These records are kept; they are reported because they change how time series must be read in Part III.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.columns import C
from common.config import OUT_PART2
from common.utils import save_csv, save_figure, show, step


def robust_z(s):
    med = s.median(); mad = (s - med).abs().median()
    if mad == 0:
        mad = max((s - med).abs().mean() * 0.7979, 1e-9)
    return 0.6745 * (s - med) / mad


def contextual(df, threshold: float = 3.5):
    step("3.1 CONTEXTUAL DETECTION")
    group = df["legal_form_group"] + "|" + df["section_code"]
    df["z_contextual"] = df["log_employees"].groupby(group).transform(robust_z)
    df["out_contextual"] = (df["z_contextual"] > threshold).astype(int)
    print("Contextual outliers:", df["out_contextual"].sum())
    show(df.loc[df["out_contextual"] == 1].groupby("legal_form_group")[C.EMPLOYEES].describe()[["count", "min", "50%", "max"]])
    return df


def collective(df, threshold: float = 3.5):
    step("3.2 COLLECTIVE DETECTION")
    # Monthly registrations vs the local (12-month) median
    monthly = df.groupby(df["registration_date"].dt.to_period("M")).size()
    monthly = monthly[monthly.index < pd.Period("2026-10", "M")]          # October 2026 is incomplete
    baseline = monthly.rolling(13, center=True, min_periods=6).median()
    resid = np.log(monthly) - np.log(baseline)
    z = robust_z(resid)
    months = pd.DataFrame({"registrations": monthly, "rolling_median": baseline.round(0), "robust_z": z.round(2)})
    flagged = months[months["robust_z"].abs() > threshold]
    print(f"Months with anomalous registration volume (|robust z| > {threshold}): {len(flagged)}")
    show(flagged.sort_values("robust_z", key=abs, ascending=False).head(12))

    # Days with mass status changes
    events = pd.concat([
        df[C.CLOSURE_DATE].dropna().dt.normalize().value_counts().rename("closures (Shuar)"),
        df["passivation_date"].dropna().dt.normalize().value_counts().rename("passivations (Pasiv)"),
    ], axis=1).fillna(0).astype(int)
    for col in events.columns:
        e = events[col][events[col] > 0]
        top = e.idxmax()
        print(f"{col}: {len(e):,} distinct days | largest day {top.date()} = {e.max():,} records "
              f"({e.max() / e.sum():.1%} of all) | median day = {e.median():.0f}")

    out = flagged.reset_index().rename(columns={"registration_date": "month"})
    out["month"] = out["month"].astype(str)
    save_csv(out, OUT_PART2 / "14_collective_months.csv")

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(monthly.index.to_timestamp(), monthly.values, lw=1, c="#2a78d6", label="registrations per month")
    ax.plot(baseline.index.to_timestamp(), baseline.values, lw=1.5, c="k", ls="--", label="12-month rolling median")
    ax.scatter(flagged.index.to_timestamp(), flagged["registrations"], c="#e34948", s=30, zorder=3,
               label=f"collective anomaly ({len(flagged)} months)")
    ax.set_yscale("log"); ax.set_ylabel("registrations (log)"); ax.legend()
    ax.set_title("Collective anomalies: months with unusual registration volume"); fig.tight_layout()
    save_figure(fig, OUT_PART2 / "fig11_collective_registrations.png")
    return months


def detect(df):
    df = contextual(df)
    collective(df)
    return df
