"""Step 1 - Load the data and check continuity with Part I."""
import pandas as pd

from common.columns import C
from common.config import CLEAN_CSV, SIZE_CLASSES
from common.utils import step


def load() -> pd.DataFrame:
    step("1. LOAD AND CHECK CONTINUITY WITH PART I")
    if not CLEAN_CSV.exists():
        raise FileNotFoundError("Run Part I first:  python -m part1_preprocessing")
    df = pd.read_csv(CLEAN_CSV, dtype={C.ID: str, "nace_code": str, "nace_division": str},
                     parse_dates=["registration_date", C.CLOSURE_DATE, "passivation_date"], low_memory=False)
    df[C.SIZE] = pd.Categorical(df[C.SIZE], categories=SIZE_CLASSES, ordered=True)

    # Contracts that Part I must have guaranteed
    assert df[C.ID].is_unique, "Business ID must be unique"
    assert df[C.EMPLOYEES].notna().all() and (df[C.EMPLOYEES] >= 0).all()
    assert df[["nace_code", C.MUNICIPALITY, "status", C.SIZE]].notna().all().all()
    print(f"OK: Part I contracts satisfied | {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df
