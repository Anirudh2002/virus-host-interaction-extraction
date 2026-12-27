"""Tests for the result table checker in ``src/evaluation/check_results.py``.

The published tables in ``results/`` are only read. Every test that needs a
broken table edits an in-memory copy or a copy written to pytest's tmp_path.
"""
import shutil

import pandas as pd
import pytest

from src.evaluation.check_results import (
    LONG_TABLE,
    RESULTS_DIR,
    WIDE_TABLES,
    check_all,
    check_long,
    check_wide,
    main,
)


@pytest.fixture
def results_copy(tmp_path):
    """A temporary copy of the three tables the checker reads."""
    for name in (*WIDE_TABLES, LONG_TABLE):
        shutil.copy(RESULTS_DIR / name, tmp_path / name)
    return tmp_path


def read_long():
    return pd.read_csv(RESULTS_DIR / LONG_TABLE)


def test_check_long_passes_on_published_table():
    assert check_long(read_long(), LONG_TABLE, 1e-9) == []


def test_check_long_flags_a_wrong_class_f1():
    df = read_long()
    df.loc[df["relation_class"] == "resistance", "f1"] = 0.9
    problems = check_long(df, "edited", 1e-9)
    assert len(problems) == 1
    assert problems[0].startswith("edited resistance: f1")


def test_check_long_ignores_summary_rows():
    # accuracy, macro_avg and weighted_avg rows are not per-class rows, so
    # changing them must not be reported by the per-class F1 check.
    df = read_long()
    df.loc[df["relation_class"] == "macro_avg", "f1"] = 0.1
    df.loc[df["relation_class"] == "weighted_avg", "f1"] = 0.1
    assert check_long(df, "edited", 1e-9) == []


def test_check_wide_flags_a_class_f1_that_does_not_match_precision_and_recall():
    df = pd.read_csv(RESULTS_DIR / "9_4_gold_rule_classifier_evaluation.csv")
    df.loc[1, "unknown_precision"] = 0.2
    problems = check_wide(df, "edited", 1e-9)
    assert len(problems) == 1
    assert "row 1: unknown_f1" in problems[0]


def test_check_wide_respects_tolerance():
    df = pd.read_csv(RESULTS_DIR / "9_4_gold_rule_classifier_evaluation.csv")
    df.loc[0, "macro_f1"] += 1e-4
    assert len(check_wide(df, "edited", 1e-9)) == 1
    assert check_wide(df, "edited", 1e-3) == []


def test_check_all_passes_on_a_copy_of_the_results(results_copy):
    assert check_all(results_copy) == []


def test_check_all_names_the_broken_table(results_copy):
    name = WIDE_TABLES[0]
    df = pd.read_csv(results_copy / name)
    df.loc[0, "macro_f1"] = 0.0
    df.to_csv(results_copy / name, index=False)
    problems = check_all(results_copy)
    assert len(problems) == 1
    assert problems[0].startswith(name)


def test_check_all_raises_when_a_table_is_missing(results_copy):
    (results_copy / LONG_TABLE).unlink()
    with pytest.raises(FileNotFoundError):
        check_all(results_copy)


def test_cli_reports_problems_and_exits_with_1(results_copy, capsys):
    df = pd.read_csv(results_copy / LONG_TABLE)
    df.loc[df["relation_class"] == "infection", "f1"] = 0.5
    df.to_csv(results_copy / LONG_TABLE, index=False)
    assert main(["--results-dir", str(results_copy)]) == 1
    out = capsys.readouterr().out
    assert "infection: f1" in out
    assert "1 problem(s)" in out


def test_cli_tol_flag_accepts_small_differences(results_copy, capsys):
    name = WIDE_TABLES[1]
    df = pd.read_csv(results_copy / name)
    df.loc[0, "macro_f1"] += 1e-4
    df.to_csv(results_copy / name, index=False)
    assert main(["--results-dir", str(results_copy), "--tol", "1e-3"]) == 0
    assert "OK" in capsys.readouterr().out
