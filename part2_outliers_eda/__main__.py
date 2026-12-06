"""PART II - runs all steps in order.   Usage:  python -m part2_outliers_eda"""
import time

from part2_outliers_eda import (s01_load, s02_univariate, s03_contextual, s04_multivariate, s05_name_rules)


def main():
    t0 = time.time()
    df = s01_load.load()

    # Outlier detection
    s02_univariate.detect(df)
    df = s03_contextual.detect(df)
    df = s04_multivariate.detect(df)
    df = s05_name_rules.broad_rule(df)

    print(f"\nDONE: PART II finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()