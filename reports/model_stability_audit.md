# Model Stability Audit

## 1. Executive Summary

Three-fold stratified cross-validation was completed on all 307,511 labelled applicants with the frozen 226-feature candidate and unchanged LightGBM parameters. Mean ROC-AUC was 0.780498 with sample standard deviation 0.000471. The fixed holdout ROC-AUC of 0.783187 was outside the observed fold range. No explicit active leakage was found in the implemented feature logic. Static data cannot prove production extract/as-of timing, so source-system timestamp validation remains required.

**Decision: Freeze with documented limitations.**

## 2. Current Candidate Model

Application + Bureau + Installments LightGBM with 125 Application, 51 Bureau and 50 Installments features (226 total after cleaning). Fixed holdout ROC-AUC / PR-AUC / KS: 0.783187 / 0.280047 / 0.427268.

## 3. Cross-Validation Design

`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` was applied to the full labelled application population. Every customer appears in exactly one out-of-fold validation partition. Each fold instantiated a fresh existing cleaner/category/model wrapper; preprocessing and category vocabularies were fitted only on fold training rows. Existing parameters and early stopping were unchanged. No fold model was saved.

## 4. Cross-Validation Results

| Fold | Train | Valid | ROC-AUC | PR-AUC | KS | Best iteration |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 205,007 | 102,504 | 0.780291 | 0.273646 | 0.422456 | 526 |
| 2 | 205,007 | 102,504 | 0.781037 | 0.268483 | 0.424443 | 610 |
| 3 | 205,008 | 102,503 | 0.780166 | 0.270238 | 0.424314 | 678 |

| Metric | Mean | Std | Min | Max | Fixed holdout | Fixed - CV mean |
|---|---:|---:|---:|---:|---:|---:|
| roc_auc | 0.780498 | 0.000471 | 0.780166 | 0.781037 | 0.783187 | +0.002689 |
| pr_auc | 0.270789 | 0.002626 | 0.268483 | 0.273646 | 0.280047 | +0.009258 |
| ks | 0.423738 | 0.001112 | 0.422456 | 0.424443 | 0.427268 | +0.003530 |
| log_loss | 0.509415 | 0.006180 | 0.502683 | 0.514831 | 0.511304 | +0.001889 |
| brier_score | 0.169085 | 0.002428 | 0.166461 | 0.171252 | 0.169787 | +0.000702 |
| best_iteration | 604.666667 | 76.140222 | 526.000000 | 678.000000 | 644.000000 | +39.333333 |

AUC standard deviation does not exceed 0.01. Maximum absolute fold AUC deviation from the CV mean is 0.000539; no fold is materially anomalous from the observed evidence.

## 5. Fixed Holdout vs Cross-Validation

The fixed holdout AUC is +0.002689 versus the CV mean and is outside the three observed fold results. The small absolute gap does not indicate a gross single-split accident, but the fixed holdout is mildly optimistic relative to all three CV folds and should not be treated as the expected production value.

## 6. Point-in-Time Audit

TARGET and SK_ID_CURR are excluded from model features. Bureau factual dates DAYS_CREDIT and DAYS_ENDDATE_FACT have no positive values; positive DAYS_CREDIT_UPDATE records are converted to missing by the existing module. Positive DAYS_CREDIT_ENDDATE values are planned contract dates, not realized outcomes. Bureau Balance months and Installments scheduled/payment dates are non-positive. Recent Installments windows are ordered by DAYS_INSTALMENT descending and are not selected using TARGET. No definite leakage was found. Bureau extract snapshot fields, DAYS_CREDIT, DAYS_CREDIT_UPDATE, DAYS_ENDDATE_FACT, DAYS_CREDIT_ENDDATE, bureau_balance.MONTHS_BALANCE, DAYS_INSTALMENT and DAYS_ENTRY_PAYMENT still require source-system timestamp validation before production use. Detailed evidence is in `outputs/tables/feature_point_in_time_audit.csv`.

## 7. Installments Recent-Window Review

| Window | Feature coverage | Complete-window coverage | Max 3-IQR extreme rate | Mean correlation with full history | Mean correlation with recent 12 |
|---:|---:|---:|---:|---:|---:|
| 3 | 94.77% | 94.40% | 17.13% | 0.5512 | 0.6986 |
| 6 | 94.83% | 89.88% | 24.08% | 0.6596 | 0.8435 |
| 12 | 94.83% | 72.41% | 12.23% | 0.7949 | 1.0000 |

There are 0 recent-vs-12 feature pairs with absolute correlation at least 0.95. Windows use up to N events, so feature-level coverage can remain high even when a customer lacks N complete records; complete-window coverage is reported separately. Several delinquency variables have median and interquartile range equal to zero, so the three-IQR rule labels any positive delinquency as an extreme; the reported extreme rates therefore describe zero-inflated tails and are not evidence of corrupt values by themselves. No feature is removed in this audit.

## 8. Identified Risks

- Production source extract/as-of timestamps are not present in the static dataset.
- Relative dates support but do not prove operational availability at scoring time.
- Recent windows can be correlated and customers with short histories contribute fewer than N events.
- Random stratified CV does not replace future out-of-time monitoring.
- Class-weighted probabilities are not interpreted as calibrated PDs in this audit.

## 9. Model Freeze Decision

**Freeze with documented limitations.** The observed ranking metrics are stable enough for a v1 model freeze, while timestamp provenance, mildly optimistic fixed-holdout performance, incomplete 12-event histories and zero-inflated window tails remain documented limitations. The v1 feature scope is frozen; this review does not add, remove or tune features.

## 10. Recommended Next Step

Document source-system as-of timestamp contracts and establish future out-of-time performance monitoring for the frozen model. Do not change the frozen feature set based solely on this three-fold descriptive audit.
