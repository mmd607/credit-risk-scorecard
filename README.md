# Credit Risk Scorecard & Monotone XGBoost

A probability-of-default (PD) model built the way a regulated lender has to build one. Accuracy is only one of the requirements. The model must also be **stable over time, calibrated, monotone in the features where the business logic demands it, explainable for each applicant, fair across groups, and documented**.

This project builds two models and puts both through the same validation:

| | WoE scorecard | Monotone XGBoost |
|---|---|---|
| Model | logistic regression on Weight-of-Evidence bins | gradient boosting with `monotone_constraints` |
| Output | integer points per bin (600 points = 50:1 odds, PDO 20) | PD with isotonic calibration |
| Explanation | the points table itself | exact TreeSHAP reason codes per applicant |

![Diagnostics](docs/diagnostics.png)

## Validation design

- **Out-of-time split.** The model trains on the oldest months, uses the next 3 months for calibration and cutoff choice, and is tested on the **most recent 6 months**. Default risk rises in the test period (a simulated macro shock), so the test checks how the model holds up when conditions change.
- **No protected attributes as inputs.** `group` is excluded from the features. Because it correlates with income, the fairness audit checks whether the model still treats the groups differently through proxy features.

## Results (30,000 applications, out-of-time test)

| Model | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|
| WoE scorecard | 0.719 | 0.438 | 0.324 | 0.0948 | **0.017** |
| XGBoost monotone (raw) | **0.720** | **0.440** | 0.340 | 0.0957 | 0.026 |
| XGBoost monotone + isotonic | 0.718 | 0.437 | **0.345** | 0.0948 | 0.018 |

- **The two models score almost the same.** The true default process here is additive in log-odds, which is exactly what a scorecard assumes, so boosting has little left to find. On data with real interactions the gap would grow. The point of the comparison is that the transparent model is shown to be enough, not assumed to be.
- **Calibration matters.** Isotonic calibration cuts XGBoost's calibration error (ECE) by about 30%. That matters because the PD feeds a profit calculation.
- **Scores are stable over time.** Score PSI from train to test is 0.001, while the default rate rose from 9.9% to 11.5%. The applicant mix is stable and the risk level moved, which is the signal to recalibrate rather than redevelop.

**Monotonicity.** Each constrained feature was swept across its range for 400 test applicants. There were **0 violations**: risk never falls as DTI, utilization, delinquencies or inquiries rise, and never rises with income or credit history.

**Decision policy.** The cutoff is chosen on validation to maximize expected profit (margin 12%, LGD 65%). The rule is approve if PD ≤ 0.15. On the test period:

| | Approval rate | Bad rate (approved) | Realized profit |
|---|---|---|---|
| Approve everyone | 100% | 11.5% | 6.21M |
| **Model cutoff** | 83.5% | 8.3% | **7.88M (+27%)** |

**Fairness at the cutoff**

| Group | Default rate | Approval rate | Approval rate among non-defaulters | Disparate impact |
|---|---|---|---|---|
| A | 11.1% | 84.7% | 87.5% | 1.00 |
| B | 12.2% | 81.1% | 84.6% | 0.96 |

Group B passes the four-fifths rule (0.96 ≥ 0.8). The 2.9-point equal-opportunity gap comes through income, a legitimate feature that correlates with group. The audit makes this visible so it can be reviewed and accepted deliberately.

**Reason codes** for declined applicants come from TreeSHAP, for example `num_delinquencies, debt_to_income, credit_history_months`.

The full write-up is generated for every run: [docs/model_card.md](docs/model_card.md).

## Quick start

```bash
pip install -e ".[dev]"
creditrisk run --out outputs            # add --gpu to train XGBoost on CUDA
pytest
```

The run writes `outputs/model_card.md`, `scorecard_points.csv`, `profit_curve_test.csv`, `summary.json` and `diagnostics.png`.

## Implementation notes

- **WoE binning.** Features are pre-binned into quantiles, then adjacent bins are merged until the bad rate is **monotone** and every bin holds at least 5% of rows. Features with information value below 0.02 are dropped.
- **Points.** Each bin gets `points = factor·(β·WoE + α/k) + offset/k`, rounded to an integer. A test checks that +PDO points exactly halves the odds of default.
- **Calibration.** Isotonic regression is itself monotone, so calibrating cannot break the monotone constraints. A test checks this.
- **Reason codes.** XGBoost `pred_contribs` gives exact TreeSHAP values without the `shap` package. Reasons are the top features with positive (risk-increasing) contributions.

## Layout

```
src/creditrisk/
  data.py         synthetic applications, out-of-time split, monotone spec
  scorecard.py    WoE binning, IV, points-based scorecard
  gbm.py          monotone XGBoost, isotonic calibration, TreeSHAP reason codes
  evaluation.py   AUC/Gini/KS/ECE, PSI, profit curve, fairness, monotonicity sweep
  pipeline.py     end-to-end run, model card, diagnostics plot
  cli.py          `creditrisk run`
tests/            11 tests: split ordering, bin monotonicity, PDO math, constraints,
                  calibration, reason codes, metrics, fairness, CLI
```

## License

MIT
