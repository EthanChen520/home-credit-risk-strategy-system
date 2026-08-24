# Final Project Report

## 1. Executive Summary

**Verified fact.** This project turns a public Home Credit default-ranking exercise into a reproducible analytical workflow: data quality controls, customer-level feature engineering, model comparison, stability validation, risk segmentation, candidate approval strategies, and offline profit simulation. The frozen first-version candidate is **Application + Bureau + Installments LightGBM** with fixed-holdout ROC-AUC 0.783187, PR-AUC 0.280047, and KS 0.427268.

**Inference.** Three-fold ROC-AUC of 0.780498 ± 0.000471 indicates stable ranking across random folds. The fixed holdout is mildly more optimistic than the CV mean (+0.002689 AUC), so the appropriate decision is **Freeze with documented limitations**, not an unconditional production claim.

## 2. Business Context

Credit risk ranking is an input to decisions, not the decision itself. A lender must trade approval volume, approved-population risk, bad-customer capture, good-customer rejection, and economics. This project therefore evaluates ranking quality first and then applies validation-backtest segmentation and candidate strategy rules.

## 3. Original Legacy Project Problems

The legacy audit found broken paths, train-plus-Kaggle-test preprocessing leakage, unclear Bureau outputs, and fragile Notebook dependencies. The rebuilt workflow uses root-relative paths, a fixed customer split, train-only fitting, explicit feature modules, and traceable tables. See [legacy audit](01_project_audit.md).

## 4. Data and Scope

**Verified fact.** Used tables are `application_train`, `bureau`, `bureau_balance`, and `installments_payments`; the application base contains 307,511 customers. `previous_application`, `POS_CASH_balance`, and `credit_card_balance` were deliberately excluded from the frozen first version to manage redundancy and effort, not because they lack value.

## 5. Data Quality Controls

The preparation workflow validates required columns, non-empty input, customer-key uniqueness, binary/non-missing `TARGET`, missingness, non-finite numeric values, and the `DAYS_EMPLOYED=365243` sentinel. Zero denominators are handled through safe division; customer-level auxiliary aggregates preserve one row per `SK_ID_CURR`.

## 6. Train/Validation Design

**Verified fact.** A fixed 80/20 stratified customer split with `random_state=42` is reused. The index files retain only `SK_ID_CURR` and `TARGET`. Imputation/encoding/category vocabularies are fitted on training rows only, while validation rows are transformed using fitted state. `TARGET` and customer ID are excluded from inputs.

## 7. Logistic Regression Baseline

The application-only Logistic Regression baseline uses balanced class weighting and achieved ROC-AUC 0.751858, PR-AUC 0.233198, and KS 0.374572 on 61,503 validation customers. Its role is transparent linear comparison rather than final ranking performance.

## 8. Application-only LightGBM

Application-only LightGBM improved the fixed-holdout result to ROC-AUC 0.770292, PR-AUC 0.260391, and KS 0.401309 using 125 features. This established a nonlinear baseline before expanding the data scope.

## 9. Bureau Feature Engineering

`bureau` and `bureau_balance` are aggregated to customer level, adding 51 features such as account counts, active/closed composition, debt-to-credit measures, overdue history, and monthly delinquency states. Application + Bureau LightGBM reached ROC-AUC 0.775871, PR-AUC 0.270322, and KS 0.413218 (176 features).

## 10. Installments Feature Engineering

`installments_payments` is consolidated at duplicate scheduled-installment keys before customer aggregation. Features include payment delay, shortfall, early payment, 7/30/60/90 DPD, and recent 3/6/12-record windows. This added 50 features for a final 226-feature scope.

## 11. Ablation Results

| Scope | Features | ROC-AUC | PR-AUC | KS |
|---|---:|---:|---:|---:|
| Application | 125 | 0.770292 | 0.260391 | 0.401309 |
| Application + Bureau | 176 | 0.775871 | 0.270322 | 0.413218 |
| Application + Bureau + Installments | 226 | **0.783187** | **0.280047** | **0.427268** |

**Verified fact.** Installments adds +0.007316 ROC-AUC, +0.009725 PR-AUC, and +0.014050 KS versus Application + Bureau. Fixed-holdout log loss and Brier score were slightly worse versus the Bureau model, consistent with class-weighted, uncalibrated scores; ranking metrics drive model selection here.

## 12. Model Stability

| Fold | ROC-AUC | PR-AUC | KS | Best iteration |
|---:|---:|---:|---:|---:|
| 1 | 0.780291 | 0.273646 | 0.422456 | 526 |
| 2 | 0.781037 | 0.268483 | 0.424443 | 610 |
| 3 | 0.780166 | 0.270238 | 0.424314 | 678 |

The fold ROC-AUC mean/std is 0.780498/0.000471. No fold is materially anomalous by ranking performance. Fixed holdout exceeds the mean by 0.002689 AUC, 0.009258 PR-AUC, and 0.003530 KS.

## 13. Final Model Freeze Decision

**Decision: Freeze with documented limitations.** The scope is stable under three folds, and the final feature increment improves all ranking metrics. However, production as-of timestamps are unavailable in the static public data, and weighted scores are not calibrated probabilities. The frozen scope excludes additional tables and does not assert real-world deployment readiness.

## 14. Risk Decile Analysis

**Verified fact.** Validation predictions ordered from low to high risk have strictly monotonic actual bad rates: D1 = 0.9104%, D10 = 29.6911%, Spearman = 1.0000. This supports using the score for rank-based segmentation on this validation backtest.

## 15. A–E Risk Grades

Five equal-size grades are formed from two deciles each. Grades D+E capture 78.0866% of observed bad customers. This is a descriptive validation-set result, not a prospective portfolio guarantee.

## 16. Approval Strategy Design

| Strategy | Approval | Approved bad rate | Bad capture | Good rejection |
|---|---:|---:|---:|---:|
| No Rejection | 100.00% | 8.07% | 0.00% | 0.00% |
| Lenient | 85.00% | 4.95% | 47.90% | 12.11% |
| Balanced | 75.00% | 3.94% | 63.36% | 21.63% |
| Strict | 55.00% | 2.67% | 81.79% | 41.77% |

**Inference.** Balanced is a useful candidate trade-off for discussion because it reduces approved-population bad rate while retaining about three quarters of applications. It does not establish a live operating cutoff.

## 17. Profit Simulation

**Simulated assumption.** The offline model uses segment empirical bad rates as `SEGMENT_PD`, annual interest 18%, funding cost 6%, LGD 70%, EAD 1, and specified acquisition/operating/collection costs. Base-scenario total expected profit is largest near 20% rejection; expected profit per approved customer and return are largest near 70% rejection. These results quantify trade-offs under assumptions, not observed lender profitability.

## 18. Key Business Tradeoffs

- More rejection lowers approved bad rate and increases bad capture, but also raises good rejection and reduces scale.
- Total simulated profit favors an intermediate rejection rate; unit economics favor a much stricter rate.
- Ranking performance is stable in random folds, while absolute probability interpretation remains limited without calibration and production-time validation.

## 19. Model Governance and Limitations

- Public static data cannot prove live feature availability; source-system as-of timestamps are required, particularly for Bureau updates/end dates and installment payment events.
- Class weighting improves minority-class learning but means the score is not a calibrated PD.
- Results are from a fixed holdout and random-fold validation rather than time-based out-of-time validation.
- No reject inference, fairness analysis, capital/operational constraints, monitoring, or production deployment has been performed.

## 20. Final Conclusions

The final LightGBM is a credible first-version ranking model for a portfolio-analysis demonstration, with verified feature uplift and low cross-fold AUC variability. Its most defensible use in this repository is rank-based validation backtesting and scenario analysis under documented limitations.

## 21. Recommended Future Work

1. Obtain source-system timestamps and run a formal point-in-time availability review.
2. Add temporal/out-of-time validation and probability calibration after the target operating use is defined.
3. Validate candidate cutoffs with business constraints, reject inference design, fairness review, and realized outcome monitoring.

### Evidence Sources

- [Model comparison](../outputs/tables/model_comparison.csv)
- [Bureau ablation](../outputs/tables/bureau_ablation_comparison.csv)
- [Installments ablation](../outputs/tables/installments_ablation_comparison.csv)
- [Cross-validation summary](../outputs/tables/cross_validation_summary.csv)
- [Risk and strategy tables](../docs/result_index.md)
