"""Step 5 - Domain-rule detection: test registrations / gibberish business names.
"""
from common.columns import C

LEGAL_SUFFIX = r"(?i)\b(B\.I\.|SH\.P\.K\.?|SH\.A\.|N\.T\.|O\.P\.|L\.L\.C\.|D\.O\.O\.|K\.B\.|N\.P\.|N\.SH\.)"


def base_name(df):
    """Business name without the legal-form suffix (B.I., SH.P.K., ...)."""
    return df[C.NAME].astype(object).str.replace(LEGAL_SUFFIX, "", regex=True).str.strip()