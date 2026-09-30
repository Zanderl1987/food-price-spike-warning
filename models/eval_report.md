# Evaluation — model 20260930-741edd3

Best params: `{'max_depth': 6, 'min_child_weight': 20}`, best round 63

## Test set (scored once), 95% CIs by country x calendar-year block bootstrap

| scorer | average precision | top-5% precision |
|---|---|---|
| model | 0.4015 [0.3799, 0.4255] | 0.5248 [0.4976, 0.5556] |
| rule | 0.3577 [0.3358, 0.3811] | 0.4663 [0.4362, 0.4974] |
| logistic | 0.3727 [0.3473, 0.4007] | 0.5015 [0.4634, 0.5451] |
| base rate | 0.1909 [0.1741, 0.2085] | 0.1909 [0.1741, 0.2085] |

Model minus rule average precision (paired): +0.0438 [+0.0316, +0.0576]

Calibrated model Brier score on test: 0.1387

## By test year (average precision)

| year | model | rule | logistic | base rate |
|---|---|---|---|---|
| 2022 | 0.4622 | 0.4468 | 0.4482 | 0.2900 |
| 2023 | 0.4157 | 0.3889 | 0.3875 | 0.2210 |
| 2024 | 0.4060 | 0.3611 | 0.3659 | 0.1944 |
| 2025 | 0.3346 | 0.2844 | 0.3029 | 0.1380 |
| 2026 | 0.3401 | 0.2801 | 0.2981 | 0.1255 |
