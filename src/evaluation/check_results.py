"""Check that the published result tables are internally consistent.

For every row it recomputes each class F1 from the stored precision and recall,
and the macro-F1 from the class F1 scores, and compares them with the stored
values. It only reads the CSV files and never changes them.

Usage:
    python -m src.evaluation.check_results            # checks results/
    python -m src.evaluation.check_results --tol 1e-6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import CLASSES, f1_score, macro_f1

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

# Tables with one row per (model, split) and wide per-class columns
WIDE_TABLES = (
    "9_3_gold_transformer_evaluation.csv",
    "9_4_gold_rule_classifier_evaluation.csv",
)
# Table with one row per class
LONG_TABLE = "9_2_relation_evaluation_metrics.csv"


def check_wide(df: pd.DataFrame, name: str, tol: float) -> list[str]:
    problems = []
    for i, row in df.iterrows():
        f1s = []
        for cls in CLASSES:
            expected = f1_score(row[f"{cls}_precision"], row[f"{cls}_recall"])
            if abs(expected - row[f"{cls}_f1"]) > tol:
                problems.append(f"{name} row {i}: {cls}_f1 {row[f'{cls}_f1']:.4f} != {expected:.4f}")
            f1s.append(row[f"{cls}_f1"])
        expected_macro = macro_f1(f1s)
        if abs(expected_macro - row["macro_f1"]) > tol:
            problems.append(f"{name} row {i}: macro_f1 {row['macro_f1']:.4f} != {expected_macro:.4f}")
    return problems


def check_long(df: pd.DataFrame, name: str, tol: float) -> list[str]:
    problems = []
    for _, row in df[df["relation_class"].isin(CLASSES)].iterrows():
        expected = f1_score(row["precision"], row["recall"])
        if abs(expected - row["f1"]) > tol:
            problems.append(f"{name} {row['relation_class']}: f1 {row['f1']:.4f} != {expected:.4f}")
    return problems


def check_all(results_dir: Path = RESULTS_DIR, tol: float = 1e-9) -> list[str]:
    problems = []
    for name in WIDE_TABLES:
        problems += check_wide(pd.read_csv(results_dir / name), name, tol)
    problems += check_long(pd.read_csv(results_dir / LONG_TABLE), LONG_TABLE, tol)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--tol", type=float, default=1e-9, help="allowed absolute difference")
    args = parser.parse_args(argv)

    problems = check_all(args.results_dir, args.tol)
    for p in problems:
        print(p)
    print("OK: all result tables are consistent" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
