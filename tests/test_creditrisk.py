import numpy as np
import pandas as pd
import pytest

from creditrisk.cli import main
from creditrisk.data import CATEGORICAL, FEATURES, MONOTONE, NUMERIC, TARGET, make_applications, out_of_time_split
from creditrisk.evaluation import (
    discrimination,
    expected_calibration_error,
    fairness_report,
    ks_statistic,
    monotonicity_violations,
    profit_curve,
    psi,
)
from creditrisk.gbm import MonotoneGBM
from creditrisk.scorecard import Scorecard, fit_numeric_bins


@pytest.fixture(scope="module")
def splits():
    return out_of_time_split(make_applications(12000, seed=3))


@pytest.fixture(scope="module")
def gbm(splits):
    tr, va, _ = splits
    return MonotoneGBM(seed=0, n_estimators=300).fit(tr[FEATURES], tr[TARGET], va[FEATURES], va[TARGET])


@pytest.fixture(scope="module")
def scorecard(splits):
    tr, _, _ = splits
    return Scorecard(NUMERIC, CATEGORICAL).fit(tr[FEATURES], tr[TARGET])


def test_out_of_time_split_is_ordered(splits):
    tr, va, te = splits
    assert tr["month"].max() < va["month"].min() <= va["month"].max() < te["month"].min()
    assert "group" not in FEATURES


def test_numeric_bins_are_monotone(splits):
    tr, _, _ = splits
    fb = fit_numeric_bins(tr["utilization"], tr[TARGET])
    rates = fb.table.drop(index=-1, errors="ignore")["bad_rate"].to_numpy()
    d = np.diff(rates)
    assert (d >= 0).all() or (d <= 0).all()
    assert fb.iv > 0.05


def test_scorecard_points_and_direction(splits, scorecard):
    _, _, te = splits
    s = scorecard.score(te[FEATURES])
    assert np.issubdtype(scorecard.points_["points"].dtype, np.integer)
    # Higher score = safer: defaulters must score lower on average.
    assert s[te[TARGET] == 1].mean() < s[te[TARGET] == 0].mean()
    assert discrimination(te[TARGET], scorecard.predict_proba(te[FEATURES]))["auc"] > 0.65


def test_pdo_doubles_odds(scorecard):
    # +pdo points must halve the implied default odds.
    p1 = 1 / (1 + np.exp((600 - scorecard.offset_) / scorecard.factor_))
    p2 = 1 / (1 + np.exp((600 + scorecard.pdo - scorecard.offset_) / scorecard.factor_))
    assert (p1 / (1 - p1)) / (p2 / (1 - p2)) == pytest.approx(2.0)


def test_gbm_respects_monotone_constraints(splits, gbm):
    _, _, te = splits
    sample = te[FEATURES].head(150)
    for f, d in MONOTONE.items():
        assert monotonicity_violations(lambda X: gbm.predict_proba(X), sample, f, d) == 0, f


def test_calibration_improves_or_holds(splits, gbm):
    _, va, _ = splits
    y = va[TARGET].to_numpy()
    raw = expected_calibration_error(y, gbm.predict_proba(va[FEATURES], calibrated=False))
    cal = expected_calibration_error(y, gbm.predict_proba(va[FEATURES]))
    assert cal <= raw + 1e-9


def test_reason_codes_are_risk_increasing(splits, gbm):
    _, _, te = splits
    X = te[FEATURES].head(20)
    contrib = gbm.contributions(X)
    for (i, row), reasons in zip(contrib.iterrows(), gbm.reason_codes(X)):
        assert all(row[r] > 0 for r in reasons)


def test_ks_and_psi_basics():
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6
    assert psi(x, x + 1) > 0.25


def test_profit_curve_monotone_approval():
    p = np.linspace(0, 0.6, 100)
    c = profit_curve(p, np.full(100, 1000.0), y=(p > 0.3).astype(int))
    assert c["approval_rate"].is_monotonic_increasing
    assert {"realized_profit", "bad_rate_approved"} <= set(c.columns)


def test_fairness_report():
    r = fairness_report([0, 0, 1, 0, 0, 1], [1, 1, 0, 1, 0, 0], ["A", "A", "A", "B", "B", "B"])
    assert r.loc["A", "approval_rate"] == pytest.approx(2 / 3)
    assert r.loc["B", "disparate_impact"] == pytest.approx(0.5)
    assert r.loc["A", "equal_opportunity_gap"] == 0


def test_cli_writes_model_card(tmp_path):
    assert main(["run", "--n", "8000", "--out", str(tmp_path), "--no-plot"]) == 0
    card = (tmp_path / "model_card.md").read_text(encoding="utf-8")
    assert "Fairness audit" in card and "Model Card" in card
    pts = pd.read_csv(tmp_path / "scorecard_points.csv")
    assert {"feature", "bin", "points"} <= set(pts.columns)
