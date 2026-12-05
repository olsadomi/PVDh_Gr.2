"""Step 6 - Removing incorrect detections (false positives) and the final verdict.

A flag is not an error. The process:
 6.1 Refine the name rule (remove the known categories of false positives).
     Methodological note: the first version flagged every word with <= 2 distinct letters and caught ~690 names,
     most of them real (Lili, Titi, Roro Bar). It was narrowed to "a single letter" (Xxxxx, Rrrr) plus an exception
     for acronyms (SHKKF, BSGKS). One suspicious case is lost (DFDSD), because it cannot be told apart from an
     acronym: a deliberate precision vs. recall trade-off, so that no real business is deleted.
 6.2 Domain whitelist + rules for confirmed errors + "needs verification" cases.
 6.3 Precision, recall and F1 of each method against the final verdict.
 6.4 Treatment: test names are removed; implausible employee counts -> median; legitimate extremes are KEPT.
"""
import re

import numpy as np
import pandas as pd

from common.columns import C
from common.config import OUT_PART2, SIZE_CLASSES
from common.utils import save_csv, show, step
from common.values import FormGroup, LegalType
from part2_outliers_eda.s02_univariate import iqr_flag, mad_flag, z_flag
from part2_outliers_eda.s05_name_rules import base_name

ALBANIAN_ABBREVIATIONS = r"(?i)^(NTSH|NTPSH|NPTSH|NTP|NPT|NSHT|NNP|SHPT|DPSH|DPT|DPZ|DPH|NSH|NT)"
LARGE_ENTITY_TYPES = [LegalType.PUBLIC, LegalType.SOCIALLY_OWNED, LegalType.AKM, LegalType.JSC,
                      LegalType.COOPERATIVE, LegalType.FOREIGN_BRANCH]
ERR_NAME = "Test/gibberish name"
ERR_EMPLOYEES = "Implausible employee count for sole proprietorship"


def is_gibberish(t) -> bool:
    t = str(t)
    if re.match(r"(?i)^test", t):                                   # test registrations
        return True
    for w in re.findall(r"[A-Za-zÇçËë]+", t):
        wl = w.lower()
        if re.match(ALBANIAN_ABBREVIATIONS, w):                     # glued Albanian abbreviation
            continue
        if len(wl) >= 4 and len(set(wl)) == 1:                      # 'xxxxx', 'rrrr'
            return True
        vowels = sum(ch in "aeiouyë" for ch in wl) / len(wl)
        home_row = sum(ch in "asdfghjkl" for ch in wl) / len(wl)    # middle row of the keyboard
        acronym = sum(ch.isupper() for ch in w) >= 2
        if len(wl) >= 5 and vowels == 0 and home_row >= 0.8 and not acronym:
            return True                                             # 'Djkfhjk'
        if len(wl) >= 8 and vowels <= 0.15 and home_row >= 0.7:
            return True                                             # 'Sadjhdsjhdsfhds'
    return False


def decide(df):
    step("6. REMOVING INCORRECT DETECTIONS AND FINAL VERDICT")
    # 6.1
    df["gibberish_name"] = base_name(df).apply(is_gibberish).astype(int)
    print(f"Broad rule: {df['suspicious_name_broad'].sum()} -> refined: {df['gibberish_name'].sum()}")
    show(df.loc[df["gibberish_name"] == 1, [C.ID, C.NAME, C.EMPLOYEES, "status"]])

    # 6.2 Explainable rules (not a black box)
    r_sole_thousands = (df["legal_form_group"] == FormGroup.INDIVIDUAL) & (df[C.EMPLOYEES] >= 1000)
    r_taxi = (df["nace_code"] == "4932") & (df["legal_form_group"] == FormGroup.INDIVIDUAL) & (df[C.EMPLOYEES] > 50)
    r_name = df["gibberish_name"] == 1
    df["confirmed_error"] = (r_sole_thousands | r_taxi | r_name).astype(int)
    df["error_type"] = np.select([r_name, r_sole_thousands | r_taxi], [ERR_NAME, ERR_EMPLOYEES], "")
    lx = df["log_employees"]
    stat_flag = (df["out_contextual"] == 1) | (df["out_iforest"] == 1) | mad_flag(lx)
    df["legitimate_extreme"] = (stat_flag & (df["confirmed_error"] == 0)).astype(int)
    df["needs_verification"] = ((df["legal_form_group"] != FormGroup.INDIVIDUAL) & (df[C.EMPLOYEES] >= 500)
                                & (df[C.YEAR] >= 2024)).astype(int)

    print("Confirmed errors:", df["confirmed_error"].sum()); show(df.loc[df["confirmed_error"] == 1, "error_type"].value_counts())
    print("Legitimate extremes (kept):", df["legitimate_extreme"].sum(),
          "| on the whitelist:", int((df["legitimate_extreme"].astype(bool) & df[C.LEGAL_TYPE].isin(LARGE_ENTITY_TYPES)).sum()))
    print("Needs manual verification:", df.loc[df["needs_verification"] == 1, C.NAME].tolist())
    return df


def method_precision(df):
    x = df[C.EMPLOYEES].astype(float)
    methods = {
        "IQR (original)": iqr_flag(x)[0], "Z-score (original)": z_flag(x), "MAD (log)": mad_flag(df["log_employees"]),
        "Contextual (MAD/group)": df["out_contextual"] == 1, "Isolation Forest": df["out_iforest"] == 1,
        "Mahalanobis": df["out_mahalanobis"] == 1,
        "Name - broad rule": df["suspicious_name_broad"] == 1, "Name - refined rule": df["gibberish_name"] == 1,
    }
    err = df["confirmed_error"] == 1
    in_sample = df["in_sample"] == 1
    # LOF, KNN and K-Means ran only on the sample, so they are evaluated against the errors inside the sample
    sample_methods = {"LOF (sample)": "out_lof_sample", "KNN distance (sample)": "out_knn_sample",
                      "K-Means distance (sample)": "out_kmeans_sample", "One-Class SVM (sample)": "out_ocsvm_sample"}
    scope = {k: pd.Series(True, index=df.index) for k in methods}
    for name, col in sample_methods.items():
        methods[name] = df[col] == 1
        scope[name] = in_sample
    p = pd.DataFrame({
        "evaluated on": {k: f"{int(s.sum()):,} rows" for k, s in scope.items()},
        "flags": {k: int(v.sum()) for k, v in methods.items()},
        "real errors caught": {k: int((v & err).sum()) for k, v in methods.items()},
        "errors in scope": {k: int((err & scope[k]).sum()) for k in methods},
    })
    p["incorrect detections"] = p["flags"] - p["real errors caught"]
    precision = p["real errors caught"] / p["flags"].replace(0, np.nan)
    recall = p["real errors caught"] / p["errors in scope"].replace(0, np.nan)
    p["precision_%"] = (precision * 100).round(2)
    p["recall_%"] = (recall * 100).round(1)
    p["F1"] = (2 * precision * recall / (precision + recall)).fillna(0).round(3)
    print("\n6.3 Precision / recall / F1 against the final verdict:"); show(p)
    print("-> Statistical and distance methods: precision < 1%. Automatic deletion would remove KEK, Trepça, Elkos...")
    print("-> Note: the verdict is built partly from the name rule, so its 100% precision is expected, not a test result.")
    save_csv(p, OUT_PART2 / "01_method_precision.csv", index=True)
    return p


def treat(df):
    print("\n6.4 Treatment")
    a = df.copy()
    n0 = len(a)
    a = a[a["error_type"] != ERR_NAME].copy()                                  # (a) not real registrations
    m = a["error_type"] == ERR_EMPLOYEES                                       # (b) real business, wrong number
    a["employees_final"] = a[C.EMPLOYEES].astype(float)
    a.loc[m, "employees_final"] = a.loc[a["legal_form_group"] == FormGroup.INDIVIDUAL, C.EMPLOYEES].median()
    a["flag_employees_corrected"] = m.astype(int)
    p999 = a["employees_final"].quantile(0.999)                               # (c) winsorised copy for charts
    a["employees_winsorized"] = a["employees_final"].clip(upper=p999)
    a["size_class_final"] = pd.cut(a["employees_final"], [-np.inf, 9, 49, 249, np.inf], labels=SIZE_CLASSES)
    print(f"Rows {n0:,} -> {len(a):,} | employee counts corrected: {m.sum()} | winsor p99.9 = {p999:.0f}")
    print(f"Total employees: {df[C.EMPLOYEES].sum():,} -> {a['employees_final'].sum():,.0f}")

    rv = df[(df["confirmed_error"] == 1) | (df[C.EMPLOYEES] >= 1000)][
        [C.ID, C.NAME, C.LEGAL_TYPE, C.EMPLOYEES, "owners_total", "out_contextual",
         "out_iforest", "confirmed_error", "needs_verification", "error_type"]].sort_values(C.EMPLOYEES, ascending=False)
    rv["verdict"] = np.select([rv["confirmed_error"] == 1, rv["needs_verification"] == 1],
                              ["ERROR -> corrected/removed", "UNCERTAIN -> kept + verify"], "LEGITIMATE -> kept")
    show(rv[[C.NAME, C.EMPLOYEES, "verdict"]])
    save_csv(rv, OUT_PART2 / "02_outlier_review.csv")
    return a
