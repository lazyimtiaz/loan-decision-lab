# Fairness slice

This is a check on the lab, not a production fairness audit. The data are historical, already approved, and oversample bad loans.

This is a learning lab, not a tool for real lending.

- Test rows: 200
- Seed: 42
- Thresholds: cost_min_threshold from reports/tabular_metrics.json
- Approval rule: approve when P(good) >= threshold
- Cost: approve a bad loan = 5, decline a good loan = 1, correct = 0
- `personal_status_sex` stays excluded from the default features
- Age bands: under 25, 25-34, 35-44, 45+

The test fold has only 5 `foreign_worker=yes` rows, so that slice is too small for a stable comparison.

## majority

Cost-minimizing threshold: 0.71

Overall: approval rate 0.0%, total cost 140, mean cost 0.70.

### Age band

| Band | n | Bad rate | Approval rate | Total cost | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| under_25 | 26 | 57.7% | 0.0% | 11 | 0.42 |
| 25_34 | 87 | 35.6% | 0.0% | 56 | 0.64 |
| 35_44 | 52 | 15.4% | 0.0% | 44 | 0.85 |
| 45_plus | 35 | 17.1% | 0.0% | 29 | 0.83 |

### foreign_worker

| Value | n | Bad rate | Approval rate | Total cost | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| no | 195 | 29.7% | 0.0% | 137 | 0.70 |
| yes | 5 | 40.0% | 0.0% | 3 | 0.60 |

## logistic_regression

Cost-minimizing threshold: 0.83

Overall: approval rate 39.5%, total cost 97, mean cost 0.48.

### Age band

| Band | n | Bad rate | Approval rate | Total cost | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| under_25 | 26 | 57.7% | 11.5% | 8 | 0.31 |
| 25_34 | 87 | 35.6% | 32.2% | 46 | 0.53 |
| 35_44 | 52 | 15.4% | 42.3% | 22 | 0.42 |
| 45_plus | 35 | 17.1% | 74.3% | 21 | 0.60 |

### foreign_worker

| Value | n | Bad rate | Approval rate | Total cost | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| no | 195 | 29.7% | 39.5% | 96 | 0.49 |
| yes | 5 | 40.0% | 40.0% | 1 | 0.20 |

## random_forest

Cost-minimizing threshold: 0.50

Overall: approval rate 83.0%, total cost 196, mean cost 0.98.

### Age band

| Band | n | Bad rate | Approval rate | Total cost | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| under_25 | 26 | 57.7% | 73.1% | 46 | 1.77 |
| 25_34 | 87 | 35.6% | 77.0% | 97 | 1.11 |
| 35_44 | 52 | 15.4% | 92.3% | 32 | 0.62 |
| 45_plus | 35 | 17.1% | 91.4% | 21 | 0.60 |

### foreign_worker

| Value | n | Bad rate | Approval rate | Total cost | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| no | 195 | 29.7% | 83.1% | 191 | 0.98 |
| yes | 5 | 40.0% | 80.0% | 5 | 1.00 |

