"""Develop, validate and document a credit default model."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .pipeline import plot, run, write_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="creditrisk", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full development + validation run")
    r.add_argument("--n", type=int, default=30000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--gpu", action="store_true", help="train XGBoost on CUDA")
    r.add_argument("--margin", type=float, default=0.12, help="profit per good loan, fraction of amount")
    r.add_argument("--lgd", type=float, default=0.65, help="loss given default, fraction of amount")
    r.add_argument("--out", type=Path, default=Path("outputs"))
    r.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    res = run(a.n, a.seed, a.gpu, a.margin, a.lgd)
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print("Out-of-time test performance:")
        print(res.metrics.round(4).to_string())
        print("\nInformation value (scorecard feature selection):")
        print(res.iv.round(3).to_string())
        print(f"\nStability: {({k: round(v, 4) for k, v in res.stability.items()})}")
        print(f"Cutoff policy: {({k: round(v, 4) for k, v in res.cutoff.items()})}")
        print("\nFairness at cutoff (group is not a model input):")
        print(res.fairness.round(3).to_string())
        print(f"\nMonotonicity violations: {res.monotonicity}")
        print("\nExample adverse-action reason codes:")
        print(res.reasons.to_string(index=False))
    write_report(res, a.out)
    if not a.no_plot:
        plot(res, a.out)
    print(f"\nWrote model card, scorecard points and summary to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
