# Holdout report

Holdout: 61,503 applicants the model never saw, default rate 8.07%.
Threshold 0.165 was picked on out-of-fold predictions from the training split, not on this holdout.

## Ranking

| model | auc | gini | ks | brier |
|---|---|---|---|---|
| Logistic regression (25 features) | 0.7425 | 0.485 | 0.3597 | 0.06866 |
| LightGBM + isotonic calibration | 0.7904 | 0.5809 | 0.4364 | 0.06545 |

## Calibration (LightGBM, deciles of predicted risk)

Expected calibration error: 0.0022

| decile | count | predicted | actual | gap |
|---|---|---|---|---|
| 1.0 | 6151.0 | 0.0086 | 0.0086 | 0.0 |
| 2.0 | 6150.0 | 0.0146 | 0.0143 | -0.0003 |
| 3.0 | 6150.0 | 0.0208 | 0.0242 | 0.0035 |
| 4.0 | 6150.0 | 0.0299 | 0.0275 | -0.0025 |
| 5.0 | 6151.0 | 0.0394 | 0.0392 | -0.0002 |
| 6.0 | 6150.0 | 0.0541 | 0.0532 | -0.0009 |
| 7.0 | 6150.0 | 0.076 | 0.0761 | 0.0001 |
| 8.0 | 6150.0 | 0.1057 | 0.101 | -0.0048 |
| 9.0 | 6150.0 | 0.1562 | 0.1522 | -0.0041 |
| 10.0 | 6151.0 | 0.3051 | 0.311 | 0.0059 |

## Money (assumed margin 12%, loss given default 60%)

| policy | approval_rate | profit |
|---|---|---|
| approve everyone | 1.0 | 2413.6 M |
| baseline, p < 0.165 | 0.892 | 2626.4 M |
| LightGBM, p < 0.165 | 0.866 | 2744.0 M |

## Counter-offers

Checked 2,000 of 8,215 holdout applicants above the threshold.
- Got a counter-offer: **50.8%**
- Median offer: 75% of the amount asked for
- Actual default rate, with offer: 19.67%, without offer: 34.08%

The default rate with offer is from the loans they actually took (full amount), so it is an upper bound for the smaller loan, not a measured result.

## Fairness at the chosen threshold

Gender is not a model input. It is used here only to check outcomes.

### By gender
| group | count | default_rate | approval_rate | wrongly_rejected | defaults_caught | auc |
|---|---|---|---|---|---|---|
| F | 40561 | 0.0699 | 0.8868 | 0.0902 | 0.4193 | 0.7856 |
| M | 20940 | 0.1017 | 0.827 | 0.135 | 0.5092 | 0.7884 |

### By age
| group | count | default_rate | approval_rate | wrongly_rejected | defaults_caught | auc |
|---|---|---|---|---|---|---|
| 30-40 | 16491 | 0.0957 | 0.8229 | 0.1403 | 0.5241 | 0.7954 |
| 40-50 | 15299 | 0.0758 | 0.8786 | 0.0947 | 0.4466 | 0.7966 |
| 50-60 | 13620 | 0.0634 | 0.921 | 0.0616 | 0.3356 | 0.7729 |
| 60+ | 7188 | 0.0497 | 0.9565 | 0.0348 | 0.2101 | 0.7524 |
| <30 | 8905 | 0.113 | 0.7699 | 0.1881 | 0.5596 | 0.7668 |

### Thin file vs credit history
| group | count | default_rate | approval_rate | wrongly_rejected | defaults_caught | auc |
|---|---|---|---|---|---|---|
| has credit history | 52727 | 0.0773 | 0.8756 | 0.0975 | 0.4454 | 0.7911 |
| thin file (no history) | 8776 | 0.1014 | 0.8112 | 0.152 | 0.5146 | 0.7792 |
