"""
PART II - Outlier detection and exploratory data analysis (10%)

Input:   data/processed/arbk_clean.csv     (output of Part I)
Output:  data/processed/arbk_analysis.csv  -> input of Part III

Central question: which extreme value is an ERROR and which is a RARE BUT REAL case?

Modules:
    s01_load                 - read + contracts (assertions) that Part I must guarantee
    s02_univariate           - IQR, z-score, MAD (original and log scale), histograms, Grubbs' test
    s03_contextual           - contextual (MAD within legal form x sector) and collective (time) anomalies
    s04_multivariate         - Isolation Forest, Mahalanobis (full data); LOF, KNN, K-Means, One-Class SVM (sample)
    s05_name_rules           - broad rule for test / gibberish business names
    s06_false_detections     - removing false positives, final verdict, precision/recall/F1, treatment
    s07_summary_statistics   - numeric and categorical summaries, distributions, KPIs
    s08_bivariate            - Cramer's V, chi-square, Spearman vs Pearson, covariance, Kruskal-Wallis, female ownership
    s09_multivariate_analysis- Kaplan-Meier, K-Means of municipalities, pivot, similarity (cosine, L1/L2/Linf, SMC/Jaccard)
    s10_export               - save the analytical dataset

Run:  python -m part2_outliers_eda
"""
