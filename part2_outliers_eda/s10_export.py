"""Step 10 - Export (the contract with Part III)."""
from common.config import ANALYSIS_CSV, PROCESSED
from common.utils import save_csv, step


def export(a, clusters):
    step("10. EXPORT - INPUT FOR PART III")
    a = a.drop(columns=["suspicious_name_broad"], errors="ignore")
    save_csv(a, ANALYSIS_CSV)
    save_csv(clusters.reset_index(), PROCESSED / "municipality_clusters.csv")
    print(f"arbk_analysis.csv -> {a.shape[0]:,} rows x {a.shape[1]} columns")
