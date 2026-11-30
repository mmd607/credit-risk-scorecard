"""End-to-end model development: train, compare, choose a cutoff, audit, document."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CATEGORICAL, FEATURES, MONOTONE, NUMERIC, TARGET, make_applications, out_of_time_split
from .evaluation import (
    discrimination,
    fairness_report,
    monotonicity_violations,
    profit_curve,
    psi,
)
from .gbm import MonotoneGBM
from .scorecard import Scorecard


@dataclass
class Results:
    metrics: pd.DataFrame
    stability: dict
    cutoff: dict
    fairness: pd.DataFrame
    monotonicity: dict
    iv: pd.Series
    points: pd.DataFrame
    reasons: pd.DataFrame
    curves: dict


def run(n: int = 30000, seed: int = 0, use_gpu: bool = False, margin: float = 0.12, lgd: float = 0.65) -> Results:
    df = make_applications(n, seed=seed)
    tr, va, te = out_of_time_split(df)
    ytr, yva, yte = tr[TARGET], va[TARGET], te[TARGET]

    sc = Scorecard(NUMERIC, CATEGORICAL).fit(tr[FEATURES], ytr)
    gbm = MonotoneGBM(seed=seed, use_gpu=use_gpu).fit(tr[FEATURES], ytr, va[FEATURES], yva)

    preds = {
        "scorecard": (sc.predict_proba(va[FEATURES]), sc.predict_proba(te[FEATURES])),
        "xgb_monotone_raw": (gbm.predict_proba(va[FEATURES], False), gbm.predict_proba(te[FEATURES], False)),
        "xgb_monotone_calibrated": (gbm.predict_proba(va[FEATURES]), gbm.predict_proba(te[FEATURES])),
    }
    metrics = pd.DataFrame({name: discrimination(yte, p_te) for name, (_, p_te) in preds.items()}).T

    p_tr = gbm.predict_proba(tr[FEATURES])
    p_va, p_te = preds["xgb_monotone_calibrated"]
    stability = {
        "score_psi_train_vs_test": psi(p_tr, p_te),
        "scorecard_psi_train_vs_test": psi(sc.score(tr[FEATURES]), sc.score(te[FEATURES])),
        "default_rate_train": float(ytr.mean()),
        "default_rate_test": float(yte.mean()),
    }

    # Cutoff chosen on validation (expected profit), then applied unchanged to test.
    curve_va = profit_curve(p_va, va["loan_amount"].to_numpy(), margin=margin, lgd=lgd)
    best = curve_va.loc[curve_va["expected_profit"].idxmax()]
    cut = float(best["cutoff"])
    curve_te = profit_curve(p_te, te["loan_amount"].to_numpy(), yte, margin=margin, lgd=lgd)
    at_cut = curve_te.iloc[(curve_te["cutoff"] - cut).abs().argmin()]
    approve_all = float(np.sum(np.where(yte == 1, -lgd, margin) * te["loan_amount"]))
    cutoff = {
        "cutoff_pd": cut,
        "test_approval_rate": float(at_cut["approval_rate"]),
        "test_bad_rate_approved": float(at_cut["bad_rate_approved"]),
        "test_realized_profit": float(at_cut["realized_profit"]),
        "test_profit_approve_all": approve_all,
    }

    approved = p_te <= cut
    fairness = fairness_report(yte, approved, te["group"])

    sample = te[FEATURES].sample(min(400, len(te)), random_state=seed)
    mono = {f: monotonicity_violations(lambda X: gbm.predict_proba(X), sample, f, d) for f, d in MONOTONE.items() if d}

    declined = te[~approved].head(5)
    reasons = pd.DataFrame(
        {
            "app_id": declined["app_id"].to_numpy(),
            "p_default": p_te[~approved][:5].round(3),
            "reasons": [", ".join(r) for r in gbm.reason_codes(declined[FEATURES])],
        }
    )

    return Results(
        metrics=metrics,
        stability=stability,
        cutoff=cutoff,
        fairness=fairness,
        monotonicity=mono,
        iv=sc.iv_,
        points=sc.points_.drop(columns="label_key"),
        reasons=reasons,
        curves={"valid": curve_va, "test": curve_te, "p_test": p_te, "y_test": yte.to_numpy(), "p_sc_test": preds["scorecard"][1]},
    )


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: format(v, floatfmt))
    header = "| " + " | ".join(map(str, [d.index.name or ""] + list(d.columns))) + " |"
    sep = "|" + "---|" * (len(d.columns) + 1)
    rows = ["| " + " | ".join(map(str, [i, *r])) + " |" for i, r in zip(d.index, d.to_numpy())]
    return "\n".join([header, sep, *rows])


def write_report(res: Results, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res.points.to_csv(out / "scorecard_points.csv", index=False)
    res.curves["test"].to_csv(out / "profit_curve_test.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "metrics_test": res.metrics.round(4).to_dict(orient="index"),
                "stability": res.stability,
                "cutoff": res.cutoff,
                "fairness": res.fairness.round(4).to_dict(orient="index"),
                "monotonicity_violations": res.monotonicity,
                "information_value": res.iv.round(4).to_dict(),
            },
            indent=2,
        )
    )
    card = f"""# Model Card: Consumer Loan Default (PD) Model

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
{_md(res.metrics)}

## Stability
- Score PSI train → test: **{res.stability['score_psi_train_vs_test']:.3f}** (< 0.10 stable, 0.10–0.25 monitor, > 0.25 investigate)
- Default rate: {res.stability['default_rate_train']:.2%} in train vs {res.stability['default_rate_test']:.2%} in test

## Decision policy
Cutoff chosen on validation to maximize expected profit (margin and LGD assumptions in config):
approve if PD ≤ **{res.cutoff['cutoff_pd']:.2f}**.
On test: approval rate {res.cutoff['test_approval_rate']:.1%}, bad rate among approved
{res.cutoff['test_bad_rate_approved']:.2%}, realized profit {res.cutoff['test_realized_profit']:,.0f}
vs {res.cutoff['test_profit_approve_all']:,.0f} if everyone were approved.

## Fairness audit at the cutoff
{_md(res.fairness)}

A disparate-impact ratio below 0.8 fails the four-fifths rule of thumb and needs review,
for example by checking proxy features, comparing alternative models, or adjusting the
cutoff with legal guidance.

## Constraints and explainability
- Monotone constraints enforced in the model: risk never decreases with DTI, utilization,
  delinquencies or inquiries, and never increases with income or credit history.
- Violations found by sweeping each feature on 400 test applicants: {res.monotonicity}
- Reason codes come from exact TreeSHAP contributions (XGBoost `pred_contribs`).

## Limitations
Synthetic data. Real deployment needs reject inference (declined applicants have no
outcome), periodic recalibration, and monitoring of PSI and realized default rates.
"""
    (out / "model_card.md").write_text(card, encoding="utf-8")


def plot(res: Results, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, p, psc = res.curves["y_test"], res.curves["p_test"], res.curves["p_sc_test"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    lim = 0.0
    for name, pp, color in (("XGBoost (calibrated)", p, "#2563eb"), ("Scorecard", psc, "#f59e0b")):
        q = pd.qcut(pp, 10, duplicates="drop")
        g = pd.DataFrame({"p": pp, "y": y, "q": q}).groupby("q", observed=True).mean()
        ax[0].plot(g["p"], g["y"], "o-", label=name, color=color)
        lim = max(lim, g["p"].max(), g["y"].max())
    lim *= 1.1
    ax[0].plot([0, lim], [0, lim], "--", color="#888", lw=1)
    ax[0].set(xlabel="Predicted PD (decile mean)", ylabel="Observed default rate", title="Calibration on out-of-time test")
    ax[0].legend()
    c = res.curves["test"]
    ax[1].plot(c["cutoff"], c["realized_profit"] / 1e6, color="#16a34a", label="realized (test)")
    ax[1].plot(c["cutoff"], c["expected_profit"] / 1e6, color="#16a34a", ls="--", label="expected (model)")
    ax[1].axvline(res.cutoff["cutoff_pd"], color="#555", lw=1)
    ax[1].set(xlabel="PD cutoff (approve if PD ≤ cutoff)", ylabel="Profit (millions)", title="Profit vs cutoff")
    ax[1].legend()
    fig.tight_layout()
    path = out / "diagnostics.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
