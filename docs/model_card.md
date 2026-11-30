# Model Card: Consumer Loan Default (PD) Model

## Intended use
Estimate the 12-month probability of default for consumer loan applications, to
support approve/decline decisions and adverse-action reason codes. It must not
be used for pricing or any decision outside the population it was developed on.

## Data and validation design
- Out-of-time split: train on the oldest months; validation (calibration and cutoff
  choice) on the next 3 months; test on the most recent 6 months, which include a
  macro-economic risk shift.
- The protected attribute `group` is excluded from model inputs and used only
  for the fairness audit below.

## Performance on the out-of-time test set
|  | auc | gini | ks | brier | ece |
|---|---|---|---|---|---|
| scorecard | 0.719 | 0.438 | 0.324 | 0.095 | 0.017 |
| xgb_monotone_raw | 0.720 | 0.440 | 0.340 | 0.096 | 0.026 |
| xgb_monotone_calibrated | 0.718 | 0.437 | 0.345 | 0.095 | 0.018 |

## Stability
- Score PSI train → test: **0.001** (< 0.10 stable, 0.10–0.25 monitor, > 0.25 investigate)
- Default rate: 9.85% in train vs 11.50% in test

## Decision policy
Cutoff chosen on validation to maximize expected profit (margin and LGD assumptions in config):
approve if PD ≤ **0.15**.
On test: approval rate 83.5%, bad rate among approved
8.28%, realized profit 7,882,740
vs 6,207,581 if everyone were approved.

## Fairness audit at the cutoff
| group | n | default_rate | approval_rate | tpr_good | fpr_bad | disparate_impact | equal_opportunity_gap |
|---|---|---|---|---|---|---|---|
| A | 4879 | 0.111 | 0.847 | 0.875 | 0.627 | 1.000 | 0.000 |
| B | 2599 | 0.122 | 0.811 | 0.846 | 0.557 | 0.957 | -0.029 |

A disparate-impact ratio below 0.8 fails the four-fifths rule of thumb and needs review,
for example by checking proxy features, comparing alternative models, or adjusting the
cutoff with legal guidance.

## Constraints and explainability
- Monotone constraints enforced in the model: risk never decreases with DTI, utilization,
  delinquencies or inquiries, and never increases with income or credit history.
- Violations found by sweeping each feature on 400 test applicants: {'income': 0, 'debt_to_income': 0, 'credit_history_months': 0, 'utilization': 0, 'num_delinquencies': 0, 'num_inquiries_6m': 0}
- Reason codes come from exact TreeSHAP contributions (XGBoost `pred_contribs`).

## Limitations
Synthetic data. Real deployment needs reject inference (declined applicants have no
outcome), periodic recalibration, and monitoring of PSI and realized default rates.
