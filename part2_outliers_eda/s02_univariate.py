"""Step 2 - Univariate outlier detection on `Nr. punëtorëve` (number of employees).

| Method              | Rule                                | Assumption                  |
|---------------------|-------------------------------------|-----------------------------|
| IQR (Tukey)         | x < Q1-1.5*IQR or x > Q3+1.5*IQR    | none                        |
| Z-score             | |z| > 3                             | approximately normal        |
| MAD (modified z)    | |0.6745*(x-median)/MAD| > 3.5       | robust to the outliers      |

Findings: on the original scale Q1 = Q3 = 1, so IQR flags every business with 4+ employees; the z-score suffers from
"masking" (the extremes inflate the standard deviation). After the log transform the methods are more reasonable,
but they still CANNOT tell KEK (real) from a taxi with 6,022 employees (error) -> context is needed (steps 3-6).
"""


def iqr_flag(s, k=1.5):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr), (q1 - k * iqr, q3 + k * iqr)

def z_flag(s, t=3):
    return ((s - s.mean()) / s.std()).abs() > t

def mad_flag(s, t=3.5):
    med = s.median(); mad = (s - med).abs().median()
    if mad == 0:  # > 50% identical values -> fall back to the mean absolute deviation
        mad = (s - med).abs().mean() * 0.7979
    return (0.6745 * (s - med) / mad).abs() > t