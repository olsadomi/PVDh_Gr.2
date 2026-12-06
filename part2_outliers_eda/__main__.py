"""PART II - runs all steps in order.   Usage:  python -m part2_outliers_eda"""
import time

from part2_outliers_eda import (s01_load, s02_univariate, s03_contextual, s04_multivariate, s05_name_rules,
                                s06_false_detections, s07_summary_statistics, s08_bivariate,
                                s09_multivariate_analysis, s10_export)

def main():
    t0 = time.time()
    df = s01_load.load()

    # Outlier detection
    s02_univariate.detect(df)
    df = s03_contextual.detect(df)
    df = s04_multivariate.detect(df)
    df = s05_name_rules.broad_rule(df)
    
    # Removing incorrect detections
    df = s06_false_detections.decide(df)
    s06_false_detections.method_precision(df)
    analysis = s06_false_detections.treat(df)

    # Exploration
    s07_summary_statistics.summarize(analysis)
    s08_bivariate.analyze(analysis)
    s09_multivariate_analysis.survival(analysis)
    clusters = s09_multivariate_analysis.cluster_municipalities(analysis)
    s09_multivariate_analysis.pivot(analysis)
    s09_multivariate_analysis.similarity(analysis, clusters)
    s10_export.export(analysis, clusters)
    print(f"\nDONE: PART II finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()