"""Step 5 - Domain-rule detection: test registrations / gibberish business names.

First a BROAD rule (high recall). It also catches many legitimate names: Albanian abbreviations glued to the name
(NTSHJeta, NTPSH), Slavic surnames (Srbljak), German names (Deutschland), brands (ABC Trade, COFFEEEE TIME).
These false detections are handled in step 6.
"""
import re

from common.columns import C
from common.utils import step

LEGAL_SUFFIX = r"(?i)\b(B\.I\.|SH\.P\.K\.?|SH\.A\.|N\.T\.|O\.P\.|L\.L\.C\.|D\.O\.O\.|K\.B\.|N\.P\.|N\.SH\.)"


def base_name(df):
    """Business name without the legal-form suffix (B.I., SH.P.K., ...)."""
    return df[C.NAME].astype(object).str.replace(LEGAL_SUFFIX, "", regex=True).str.strip()


def broad_rule(df):
    step("5. DOMAIN RULES - SUSPICIOUS NAMES (BROAD RULE)")
    base = base_name(df)
    r1 = base.str.contains(r"(?i)[bcdfghjklmnpqrstvwxzç]{5,}")             # 5+ consonants in a row
    r2 = base.apply(lambda t: bool(re.search(r"(.)\1{3,}", str(t))))       # a character repeated 4+ times
    r3 = base.str.contains(r"(?i)^(?:test|asdf|qwer|xxx|abc\b)")            # common "test" words
    df["suspicious_name_broad"] = (r1 | r2 | r3).astype(int)
    print({"5+ consonants": int(r1.sum()), "repeated 4+": int(r2.sum()), "test/abc": int(r3.sum()),
           "TOTAL": int(df["suspicious_name_broad"].sum())})
    print("Sample of flagged names (mostly legitimate):")
    for n in df.loc[df["suspicious_name_broad"] == 1, C.NAME].sample(15, random_state=3):
        print("   ", n)
    return df