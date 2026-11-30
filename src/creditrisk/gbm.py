"""Monotone-constrained XGBoost with post-hoc calibration and reason codes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from .data import CATEGORICAL, MONOTONE, NUMERIC


def encode(X: pd.DataFrame) -> pd.DataFrame:
    out = X[NUMERIC].astype(float).copy()
    for c in CATEGORICAL:
        out[c] = pd.Categorical(X[c].astype(str))
    return out


class MonotoneGBM:
    def __init__(self, seed: int = 0, n_estimators: int = 600, use_gpu: bool = False):
        cols = NUMERIC + CATEGORICAL
        constraints = tuple(MONOTONE.get(c, 0) for c in cols)
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            monotone_constraints=constraints,
            enable_categorical=True,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            eval_metric="auc",
            early_stopping_rounds=50,
            random_state=seed,
        )
        self.calibrator = None

    def fit(self, X_tr, y_tr, X_va, y_va) -> "MonotoneGBM":
        self.model.fit(encode(X_tr), y_tr, eval_set=[(encode(X_va), y_va)], verbose=False)
        raw = self.model.predict_proba(encode(X_va))[:, 1]
        # Isotonic is monotone, so calibrating never breaks the monotone constraints.
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(raw, y_va)
        return self

    def predict_proba(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        p = self.model.predict_proba(encode(X))[:, 1]
        return self.calibrator.predict(p) if calibrated and self.calibrator is not None else p

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP contributions (log-odds) from XGBoost itself; last column is the bias."""
        booster = self.model.get_booster()
        dm = xgb.DMatrix(encode(X), enable_categorical=True)
        c = booster.predict(dm, pred_contribs=True, iteration_range=(0, self.model.best_iteration + 1))
        return pd.DataFrame(c[:, :-1], columns=NUMERIC + CATEGORICAL, index=X.index)

    def reason_codes(self, X: pd.DataFrame, k: int = 3) -> list[list[str]]:
        """Top-k features pushing each applicant toward default (adverse-action reasons)."""
        contrib = self.contributions(X)
        out = []
        for _, row in contrib.iterrows():
            top = row[row > 0].sort_values(ascending=False).head(k)
            out.append(list(top.index))
        return out
