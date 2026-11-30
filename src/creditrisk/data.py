"""Synthetic consumer-loan applications with a known, monotone default process.

Each application has a month (for out-of-time validation), credit features, a
loan amount, and a protected attribute `group` that is NOT a model input. It is
used only for the fairness audit. `group` is correlated with income, so a model
can still treat groups differently through proxies, which is the realistic case
the audit has to detect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PURPOSES = ["debt_consolidation", "home_improvement", "car", "business", "other"]
EMPLOYMENT = ["salaried", "self_employed", "contract", "unemployed"]


def make_applications(n: int = 30000, months: int = 24, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    month = np.sort(rng.integers(0, months, n))
    group = rng.choice(["A", "B"], n, p=[0.65, 0.35])
    income = rng.lognormal(10.9 - 0.18 * (group == "B"), 0.45, n)
    age = rng.integers(19, 75, n)
    history = np.clip(rng.normal((age - 18) * 7, 30), 0, None).round()
    utilization = rng.beta(2, 3, n)
    delinq = rng.poisson(0.35 + 0.6 * utilization, n)
    inquiries = rng.poisson(1.2, n)
    dti = np.clip(rng.normal(0.32, 0.12, n) + 0.08 * (income < 40000), 0.01, 0.95)
    employment = rng.choice(EMPLOYMENT, n, p=[0.62, 0.18, 0.15, 0.05])
    purpose = rng.choice(PURPOSES, n, p=[0.4, 0.15, 0.2, 0.1, 0.15])
    amount = np.round(np.clip(income * rng.uniform(0.1, 0.6, n), 1000, 60000), -2)

    # Mild macro drift: risk rises in the last months (tests out-of-time robustness).
    macro = 0.25 * (month >= months - 6)
    logit = (
        -3.1
        + 2.6 * (dti - 0.32)
        + 1.9 * (utilization - 0.4)
        + 0.45 * delinq
        + 0.12 * inquiries
        - 0.004 * (history - 150)
        - 0.55 * (np.log(income) - 10.9)
        + pd.Series(employment).map({"salaried": 0, "self_employed": 0.35, "contract": 0.3, "unemployed": 1.1}).to_numpy()
        + pd.Series(purpose).map({"debt_consolidation": 0.15, "home_improvement": -0.1, "car": -0.15, "business": 0.4, "other": 0.1}).to_numpy()
        + macro
    )
    default = rng.random(n) < 1 / (1 + np.exp(-logit))

    return pd.DataFrame(
        {
            "app_id": np.arange(n),
            "month": month,
            "age": age,
            "income": income.round(2),
            "debt_to_income": dti.round(4),
            "credit_history_months": history.astype(int),
            "utilization": utilization.round(4),
            "num_delinquencies": delinq,
            "num_inquiries_6m": inquiries,
            "employment_type": employment,
            "loan_purpose": purpose,
            "loan_amount": amount,
            "group": group,
            "default": default.astype(int),
        }
    )


NUMERIC = [
    "age",
    "income",
    "debt_to_income",
    "credit_history_months",
    "utilization",
    "num_delinquencies",
    "num_inquiries_6m",
    "loan_amount",
]
CATEGORICAL = ["employment_type", "loan_purpose"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "default"

# Domain-required direction of each numeric feature's effect on default risk.
# +1: risk must not decrease as the feature grows; -1: must not increase; 0: free.
MONOTONE = {
    "age": 0,
    "income": -1,
    "debt_to_income": 1,
    "credit_history_months": -1,
    "utilization": 1,
    "num_delinquencies": 1,
    "num_inquiries_6m": 1,
    "loan_amount": 0,
}


def out_of_time_split(df: pd.DataFrame, valid_months: int = 3, test_months: int = 6):
    """Train on the oldest months, validate (calibration/cutoff) next, test on the most recent."""
    last = df["month"].max()
    test = df[df["month"] > last - test_months]
    valid = df[(df["month"] > last - test_months - valid_months) & (df["month"] <= last - test_months)]
    train = df[df["month"] <= last - test_months - valid_months]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
