"""Weight-of-Evidence binning and a points-based logistic scorecard.

The classic regulated-lending model: every feature is binned, each bin gets a
WoE value, a logistic regression on WoE features gives coefficients, and the
coefficients turn into integer points. The total score maps to odds:
`base_score` at `base_odds` (good:bad), with every `pdo` points doubling the odds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 0.5  # Laplace smoothing for empty bins


@dataclass
class FeatureBins:
    name: str
    kind: str  # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)  # numeric: inner edges
    woe: dict = field(default_factory=dict)  # bin label -> WoE
    iv: float = 0.0
    table: pd.DataFrame | None = None

    def bin_labels(self, s: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            idx = np.searchsorted(self.edges, s.to_numpy(float), side="right")
            labels = pd.Series(idx, index=s.index)
            return labels.where(s.notna(), -1)
        return s.astype(str).fillna("<missing>")

    def transform(self, s: pd.Series) -> np.ndarray:
        labels = self.bin_labels(s)
        return labels.map(self.woe).fillna(0.0).to_numpy(float)


def _woe_table(labels: pd.Series, y: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame({"bin": labels, "y": y}).groupby("bin")["y"].agg(["count", "sum"])
    t.columns = ["n", "bad"]
    t["good"] = t["n"] - t["bad"]
    good_tot, bad_tot = t["good"].sum(), t["bad"].sum()
    t["dist_good"] = (t["good"] + EPS) / (good_tot + EPS * len(t))
    t["dist_bad"] = (t["bad"] + EPS) / (bad_tot + EPS * len(t))
    t["woe"] = np.log(t["dist_good"] / t["dist_bad"])
    t["iv"] = (t["dist_good"] - t["dist_bad"]) * t["woe"]
    t["bad_rate"] = t["bad"] / t["n"]
    return t


def fit_numeric_bins(x: pd.Series, y: pd.Series, max_bins: int = 8, min_frac: float = 0.05) -> FeatureBins:
    """Quantile pre-binning, then merge adjacent bins until bad rate is monotone.

    Monotone bins make the scorecard explainable ("more utilization, fewer
    points") and stop the model from fitting noise in sparse bins.
    """
    qs = np.unique(np.quantile(x.dropna(), np.linspace(0, 1, max_bins + 1))[1:-1])
    edges = list(qs)
    while True:
        fb = FeatureBins(x.name, "numeric", edges)
        t = _woe_table(fb.bin_labels(x), y).drop(index=-1, errors="ignore")
        rates = t["bad_rate"].to_numpy()
        small = (t["n"] / len(x)).to_numpy() < min_frac
        diffs = np.diff(rates)
        monotone = (diffs >= 0).all() or (diffs <= 0).all()
        if (monotone and not small.any()) or len(edges) == 0:
            break
        # Merge the adjacent pair with the smallest bad-rate gap (or a too-small bin).
        if small.any():
            i = int(np.argmax(small))
            j = min(max(i - 1, 0), len(edges) - 1)
        else:
            j = int(np.argmin(np.abs(diffs)))
        edges.pop(j)
    t = _woe_table(fb.bin_labels(x), y)
    fb.woe = t["woe"].to_dict()
    fb.iv = float(t["iv"].sum())
    fb.table = t
    return fb


def fit_categorical_bins(x: pd.Series, y: pd.Series) -> FeatureBins:
    fb = FeatureBins(x.name, "categorical")
    t = _woe_table(fb.bin_labels(x), y)
    fb.woe = t["woe"].to_dict()
    fb.iv = float(t["iv"].sum())
    fb.table = t
    return fb


class Scorecard:
    def __init__(self, numeric, categorical, base_score=600, base_odds=50, pdo=20, min_iv=0.02):
        self.numeric, self.categorical = list(numeric), list(categorical)
        self.base_score, self.base_odds, self.pdo, self.min_iv = base_score, base_odds, pdo, min_iv

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        bins = {c: fit_numeric_bins(X[c], y) for c in self.numeric}
        bins |= {c: fit_categorical_bins(X[c], y) for c in self.categorical}
        self.iv_ = pd.Series({c: b.iv for c, b in bins.items()}).sort_values(ascending=False)
        self.selected_ = [c for c in self.iv_.index if self.iv_[c] >= self.min_iv]
        self.bins_ = {c: bins[c] for c in self.selected_}
        W = self._woe(X)
        # Predict "good" so positive WoE (more goods) gets positive weight.
        self.lr_ = LogisticRegression(C=1.0, max_iter=1000).fit(W, 1 - y)
        self._build_points()
        return self

    def _woe(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.bins_[c].transform(X[c]) for c in self.selected_])

    def _build_points(self):
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        k = len(self.selected_)
        rows = []
        for coef, c in zip(self.lr_.coef_[0], self.selected_):
            for label, w in self.bins_[c].woe.items():
                pts = factor * (coef * w + self.lr_.intercept_[0] / k) + offset / k
                rows.append({"feature": c, "bin": self._describe(c, label), "label_key": label, "woe": w, "points": int(round(pts))})
        self.points_ = pd.DataFrame(rows)
        self._lookup = {(r.feature, r.label_key): r.points for r in self.points_.itertuples()}
        self.factor_, self.offset_ = factor, offset

    def _describe(self, c, label):
        b = self.bins_[c]
        if b.kind == "categorical":
            return str(label)
        if label == -1:
            return "missing"
        e = [-np.inf, *b.edges, np.inf]
        return f"[{e[label]:.4g}, {e[label + 1]:.4g})"

    def score(self, X: pd.DataFrame) -> np.ndarray:
        total = np.zeros(len(X))
        for c in self.selected_:
            labels = self.bins_[c].bin_labels(X[c])
            total += labels.map(lambda lab: self._lookup.get((c, lab), 0)).to_numpy(float)
        return total

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """P(default) implied by the integer score (score -> log-odds of good)."""
        log_odds_good = (self.score(X) - self.offset_) / self.factor_
        return 1 / (1 + np.exp(log_odds_good))
