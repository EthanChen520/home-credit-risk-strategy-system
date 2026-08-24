# Project Methodology

## Leakage controls

The workflow fixes a customer-level stratified holdout before model fitting. `TARGET` and `SK_ID_CURR` are excluded from model inputs; validation data only receive transformations fitted on train data. Auxiliary tables are aggregated to one row per customer before joins, and the stability audit rebuilds preprocessing separately within each CV fold.

## Why fixed holdout plus three-fold CV

The fixed holdout makes ablation comparisons consistent across the project. Three-fold stratified CV tests whether that one split is unusually favorable. It is complementary evidence, not a replacement for future time-based validation.

## Model choices

Logistic Regression provides a simple, interpretable linear benchmark. LightGBM is the main ranking model because it handles nonlinearities, interactions, missingness patterns, and categorical structure more flexibly. Both use class weighting because defaults are rare; accuracy is therefore not a suitable primary metric.

## Why scores are not directly PD

Class weighting deliberately changes the training objective. The resulting scores are useful for ranking but their mean is much higher than the observed default rate, so they must not be described as calibrated probabilities of default. Calibration was intentionally left outside this frozen version.

## Feature scope and customer aggregation

Application fields are customer-level. Bureau/Bureau Balance and Installments histories are aggregated by `SK_ID_CURR` using counts, rates, moments, recency windows and delinquency measures. `previous_application` was not added in v1 because the objective was a controlled, auditable feature scope—not because it is useless.

## Data robustness

Safe division converts zero denominators into missing values rather than infinities. Quality checks report missingness and finite values; `DAYS_EMPLOYED=365243` is treated as a known sentinel/anomaly. Duplicate installment schedule keys are consolidated before behavioral aggregation.

## Time-point review

The implementation checks that recent installment windows sort by scheduled installment time and documents candidate Bureau/Installments time fields. Static public files cannot prove that all fields were available at application time; source-system timestamps are required before a production claim.

## Segmentation and strategy metrics

Validation predictions are ranked into D1–D10, then paired into equal-size A–E grades. Candidate strategies choose nested high-risk rejection portions. Key measures are approval rate, approved bad rate, bad capture rate, and good rejection rate. A 0.5 score cutoff is inappropriate because the score is uncalibrated and business costs are asymmetric.

## Offline profit construction

The simulation derives `SEGMENT_PD` from observed decile bad rates, then computes interest income, funding/operating/acquisition cost, and expected credit loss (`PD × LGD × EAD`) under stated assumptions. Total-profit and return-optimal rejection rates differ because total value rewards scale whereas unit return rewards selectivity. These are scenario comparisons, not actual P&L forecasts.
