# Profit Simulation Report

## 1. Executive Summary

This portfolio-project scenario uses frozen validation strategies and simulated economics only. Base total expected profit is maximized at a 20% target rejection rate (80.00% approval). Maximum expected profit per approved customer and expected return on credit both occur at 70% target rejection, illustrating the scale-versus-unit-economics tradeoff.

## 2. Scope and Non-Production Disclaimer

All economic parameters are simulated assumptions, not Home Credit facts. Results are offline validation backtests and cannot be used for real lending price, capital, provisioning, accounting, or approval decisions.

## 3. Input Data

The analysis merges 61,503 frozen strategy customers one-to-one with the allowed application fields SK_ID_CURR, AMT_CREDIT, AMT_ANNUITY and TARGET. TARGET matches the frozen strategy result exactly; no customer is deleted for missing annuity or amount review findings.

## 4. Economic Assumptions

| Parameter | Base value | Unit | Source type |
|---|---:|---|---|
| annual_interest_yield | 0.18 | rate | Simulated assumption |
| funding_cost_rate | 0.06 | rate | Simulated assumption |
| operating_cost_per_approved_loan | 500.0 | currency per approved loan | Simulated assumption |
| acquisition_cost_per_approved_loan | 300.0 | currency per approved loan | Simulated assumption |
| collection_cost_per_defaulted_loan | 1000.0 | currency per defaulted loan | Simulated assumption |
| lgd | 0.7 | rate | Simulated assumption |
| ead_factor | 1.0 | rate | Simulated assumption |
| revenue_realization_factor_for_defaulted_loans | 0.25 | rate | Simulated assumption |

## 5. Realized Backtest Method

Realized backtest profit uses historical TARGET: observed defaults incur EAD×LGD loss and collection cost, and realize only the simulated default revenue factor. It compares past labels under hypothetical acceptance sets and is not future profit.

## 6. Expected Profit Method

Expected profit substitutes SEGMENT_PD for TARGET in interest realization, credit loss and collection cost. Rejected customers contribute zero revenue, cost, loss and profit because rejection is assumed before disbursement.

## 7. Segment PD Construction

SEGMENT_PD is the validation-set empirical bad rate of each existing risk decile. It preserves ranking granularity but is an in-sample estimate with optimistic bias; it is not formal probability calibration and cannot be used for production pricing or capital measurement.

## 8. Customer-Level Profit Logic

EAD equals AMT_CREDIT times the simulated EAD factor. Gross interest and funding costs are credit-rate products; fixed business cost is operating plus acquisition cost. Realized and expected profits subtract the respective interest shortfall, credit loss and collection cost. AMT_CREDIT 1% / median / 99% quantiles are 76,410 / 512,064 / 1,832,911.

## 9. Approval Curve Results

Across all frozen cutoff candidates, expected total profit peaks at 20% rejection; expected profit per approved customer peaks at 70%; expected return on credit peaks at 70%. These optima differ because total profit rewards retained scale while unit metrics reward lower-risk approved customers.

## 10. Strategy Profit Comparison

| Strategy | Approval | Total realized profit | Total expected profit | Expected profit / approved | Expected return on credit | Expected credit-loss reduction |
|---|---:|---:|---:|---:|---:|---:|
| No Rejection | 100.00% | 2,040,218,525 | 2,057,388,561 | 33,452 | 5.60% | 0.00% |
| Lenient | 85.00% | 2,498,443,364 | 2,481,538,392 | 47,468 | 7.76% | 42.89% |
| Balanced | 75.00% | 2,455,923,102 | 2,448,371,020 | 53,079 | 8.57% | 59.13% |
| Strict | 55.00% | 2,055,533,191 | 2,049,808,659 | 60,597 | 9.60% | 78.92% |

## 11. Total Profit vs Unit Economics

The total expected-profit optimum is not automatically the lowest-risk or best unit-economics option. Total realized and expected profit orderings across the four named strategies are not identical: realized=['Lenient', 'Balanced', 'Strict', 'No Rejection']; expected=['Lenient', 'Balanced', 'No Rejection', 'Strict'].

## 12. Sensitivity Analysis

All 27 LGD/yield/funding scenarios and four fixed strategies were evaluated.

| Strategy | Best total profit scenarios | Best return-on-credit scenarios |
|---|---:|---:|
| Balanced | 8 | 0 |
| Lenient | 12 | 0 |
| No Rejection | 2 | 0 |
| Strict | 5 | 27 |

The sensitivity heatmap fixes funding cost at the base 6% and labels the total-expected-profit winner by LGD and yield. No strategy rejection rate is changed inside a sensitivity scenario.

## 13. Business Interpretation

The simulation shows the economic tradeoff between volume, residual credit risk and unit return under transparent assumptions. It does not assert that any strategy is economically optimal for Home Credit or another lender.

## 14. Limitations

- TARGET is a historical backtest label, not a future outcome guarantee.
- SEGMENT_PD is an in-sample empirical rate, not a calibrated PD.
- Prepayment, term structure, recovery timing, discounting, taxes, capital use and operational capacity are not modeled.
- No reject inference, fairness, regulation or production decision process is modeled.
- Total-profit optimization does not equal minimum risk or a real business-optimal approval line.

## 15. Recommended Next Step

Obtain approved economics, risk appetite and governance constraints before any production cutoff decision; retain this artifact as a transparent portfolio-project illustration of strategy tradeoffs.
