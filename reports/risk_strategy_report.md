# Risk Segmentation and Approval Strategy Report

## 1. Executive Summary

The frozen validation ranking forms a fully monotonic ten-decile risk ladder (Spearman 1.0000). D1 and D10 historical bad rates are 0.91% and 29.69%. Rule-based strategy selection chose target rejection rates of 15%, 25% and 45% for Lenient, Balanced and Strict.

## 2. Input Prediction Data

The only input is the saved validation prediction file with 61,503 unique customers, 4,965 historical bad labels and portfolio bad rate 8.07%. Scores contain 61,503 unique values and 0 rows involved in ties.

## 3. Risk Ranking Definition

Higher `PRED_DEFAULT` means higher predicted default risk and is rejected first. Equal scores are ordered by `SK_ID_CURR` ascending. TARGET evaluates outcomes only after score-only boundaries are fixed; it does not fit deciles, grades or rejection cutoffs. The class-weighted model score is used for ranking and is not interpreted as a calibrated probability of default.

## 4. Decile Segmentation

D1 is lowest risk and D10 highest risk. Group sizes differ by at most one customer. Historical bad rates are monotonic. D10 captures 36.78% of all bad customers.

## 5. A–E Risk Grades

| Grade | Deciles | Customer share | Bad rate | Portfolio lift | Bad-customer share |
|---|---|---:|---:|---:|---:|
| A | D1–D2 | 20.00% | 1.11% | 0.14x | 2.76% |
| B | D3–D4 | 20.00% | 3.02% | 0.37x | 7.47% |
| C | D5–D6 | 20.00% | 4.72% | 0.58x | 11.68% |
| D | D7–D8 | 20.00% | 8.88% | 1.10x | 21.99% |
| E | D9–D10 | 20.00% | 22.64% | 2.80x | 56.09% |

Grade E bad rate is 2.80 times the portfolio rate. Grades D and E together contain 78.09% of all historical bad customers.

## 6. Approval Cutoff Analysis

Thirteen candidate rejection shares from 0% to 70% were simulated by rejecting the deterministic highest-risk customer count. The cutoff table reports approval, residual bad rate, bad capture, good rejection, misses and KS at every boundary. Because scores are uncalibrated, no 0.5 probability rule is used.

## 7. Lenient Strategy

Lenient: reject target 15%, approve 85.00%, approved bad rate 4.95%, capture 47.90% of bad customers, reject 12.11% of good customers. Selection rule: Among approval_rate >= 85%, maximize bad_capture_rate; ties prefer higher approval, then higher bad capture. Main tradeoff: High approval with limited risk reduction.

## 8. Balanced Strategy

Balanced: reject target 25%, approve 75.00%, approved bad rate 3.94%, capture 63.36% of bad customers, reject 21.63% of good customers. Selection rule: Within 70%-85% approval, maximize bad_capture_rate - good_rejection_rate; ties prefer higher approval, then higher bad capture. Main tradeoff: Moderate approval sacrifice for stronger risk reduction.

## 9. Strict Strategy

Strict: reject target 45%, approve 55.00%, approved bad rate 2.67%, capture 81.79% of bad customers, reject 41.77% of good customers. Selection rule: Within 50%-70% approval, minimize approved_bad_rate; ties prefer higher approval, then higher bad capture. Main tradeoff: Largest risk reduction with the most good-customer rejection.

## 10. Strategy Comparison

| Strategy | Target rejection | Approval | Approved bad rate | Bad capture | Good rejection | Relative bad-rate reduction |
|---|---:|---:|---:|---:|---:|---:|
| No Rejection | 0% | 100.00% | 8.07% | 0.00% | 0.00% | 0.00% |
| Lenient | 15% | 85.00% | 4.95% | 47.90% | 12.11% | 38.70% |
| Balanced | 25% | 75.00% | 3.94% | 63.36% | 21.63% | 51.15% |
| Strict | 45% | 55.00% | 2.67% | 81.79% | 41.77% | 66.90% |

Customer-level rejection sets are nested: Strict contains Balanced, and Balanced contains Lenient.

## 11. Business Interpretation

The model produces useful ordinal separation: progressively stricter rejection captures more historical bad customers and lowers the bad rate among approved customers, while also rejecting more historical good customers. These results are offline validation-set simulations, not observed production approvals.

## 12. Limitations

- TARGET is the historical Home Credit label and is used only for retrospective strategy evaluation.
- The score is not calibrated and is not a true PD estimate.
- The simulation omits interest rates, term, loan amount, exposure, LGD, funding cost and acquisition cost.
- No operational capacity, fairness, regulatory or reject-inference analysis is included.
- Validation-set performance cannot directly determine a real business-optimal approval cutoff.

## 13. Recommended Next Step

Obtain business economics, risk appetite and governance constraints, then review these frozen offline scenarios with decision owners before selecting any production cutoff.
