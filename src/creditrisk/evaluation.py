"""Discrimination, calibration, stability, fairness and business-cutoff analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    """Max distance between the score CDFs of defaulters and non-defaulters."""
    order = np.argsort(p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / max(y.sum(), 1)
    cum_good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def expected_calibration_error(y, p, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(np.mean(p[m]) - np.mean(np.asarray(y)[m]))
    return float(err)


def discrimination(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of a score between development and recent data."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def profit_curve(p_default, amount, y=None, margin=0.12, lgd=0.65, grid=None) -> pd.DataFrame:
    """Expected profit of approving everyone with P(default) <= cutoff.

    Per approved loan: (1 - p) * margin * amount - p * lgd * amount.
    If true labels y are given, realized profit is reported as well.
    """
    grid = np.linspace(0.02, 0.5, 49) if grid is None else grid
    rows = []
    for c in grid:
        ok = p_default <= c
        exp_profit = np.sum(((1 - p_default) * margin - p_default * lgd) * amount * ok)
        row = {"cutoff": float(c), "approval_rate": float(ok.mean()), "expected_profit": float(exp_profit)}
        if y is not None:
            y = np.asarray(y)
            row["realized_profit"] = float(np.sum(np.where(y == 1, -lgd, margin) * amount * ok))
            row["bad_rate_approved"] = float(y[ok].mean()) if ok.any() else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def fairness_report(y, approved, group) -> pd.DataFrame:
    """Group metrics at the chosen cutoff. Approval = favourable outcome.

    disparate_impact: approval rate / reference group's approval rate (the 4/5 rule flags < 0.8).
    tpr_good: share of actual non-defaulters approved (equal-opportunity view).
    """
    df = pd.DataFrame({"y": np.asarray(y), "approved": np.asarray(approved), "group": np.asarray(group)})
    rows = []
    for g, d in df.groupby("group"):
        good = d[d["y"] == 0]
        bad = d[d["y"] == 1]
        rows.append(
            {
                "group": g,
                "n": len(d),
                "default_rate": d["y"].mean(),
                "approval_rate": d["approved"].mean(),
                "tpr_good": good["approved"].mean() if len(good) else np.nan,
                "fpr_bad": bad["approved"].mean() if len(bad) else np.nan,
            }
        )
    out = pd.DataFrame(rows).set_index("group")
    ref = out["approval_rate"].max()
    out["disparate_impact"] = out["approval_rate"] / ref
    out["equal_opportunity_gap"] = out["tpr_good"] - out["tpr_good"].max()
    return out


def monotonicity_violations(predict, X: pd.DataFrame, feature: str, direction: int, n_points: int = 25, tol: float = 1e-6) -> int:
    """Sweep one feature over its range for every row; count rows whose risk moves the wrong way."""
    if direction == 0:
        return 0
    grid = np.quantile(X[feature], np.linspace(0.01, 0.99, n_points))
    preds = []
    for v in grid:
        Xv = X.copy()
        Xv[feature] = v
        preds.append(predict(Xv))
    P = np.vstack(preds)  # n_points x rows
    diffs = np.diff(P, axis=0) * direction
    # Tolerance absorbs float32 rounding in summed tree outputs.
    return int((diffs < -tol).any(axis=0).sum())
