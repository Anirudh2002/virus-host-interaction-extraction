"""Edge cases for ``src/evaluation/metrics.py`` and the checker's module entry point.

These complement ``test_metrics.py``: they pin the behaviour for classes that
never appear, custom class lists, mismatched label lists in ``accuracy``, the
immutability of ``ClassScores``, and running the checker with ``python -m``.
"""
import dataclasses
import runpy
import sys

import pytest

from src.evaluation.check_results import RESULTS_DIR
from src.evaluation.metrics import CLASSES, ClassScores, accuracy, f1_score, per_class_scores


def test_accuracy_rejects_lists_of_different_length():
    with pytest.raises(ValueError, match="same length"):
        accuracy(["infection", "unknown"], ["infection"])


def test_accuracy_counts_partial_matches():
    gold = ["infection", "resistance", "unknown", "unknown"]
    pred = ["infection", "unknown", "unknown", "resistance"]
    assert accuracy(gold, pred) == pytest.approx(0.5)


def test_class_absent_from_gold_and_predictions_scores_zero():
    scores = per_class_scores(["infection", "unknown"], ["infection", "unknown"])
    resistance = scores["resistance"]
    assert resistance == ClassScores(precision=0.0, recall=0.0, f1=0.0, support=0)


def test_over_predicting_a_class_lowers_its_precision_only():
    gold = ["resistance", "infection", "infection", "infection"]
    pred = ["resistance", "resistance", "resistance", "infection"]
    res = per_class_scores(gold, pred)["resistance"]
    assert res.recall == 1.0
    assert res.precision == pytest.approx(1 / 3)
    assert res.f1 == pytest.approx(f1_score(1 / 3, 1.0))
    assert res.support == 1


def test_scores_are_returned_in_class_order():
    scores = per_class_scores(["unknown"], ["unknown"])
    assert tuple(scores) == CLASSES


def test_custom_class_list_is_respected():
    scores = per_class_scores(["a", "b", "a"], ["a", "a", "a"], classes=("a", "b"))
    assert tuple(scores) == ("a", "b")
    assert scores["a"].precision == pytest.approx(2 / 3)
    assert scores["b"].support == 1
    with pytest.raises(ValueError, match="outside the class list"):
        per_class_scores(["a"], ["c"], classes=("a", "b"))


def test_class_scores_are_immutable():
    s = ClassScores(precision=1.0, recall=1.0, f1=1.0, support=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.f1 = 0.0


def test_checker_runs_as_a_module(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["check_results", "--results-dir", str(RESULTS_DIR)]
    )
    monkeypatch.delitem(sys.modules, "src.evaluation.check_results", raising=False)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("src.evaluation.check_results", run_name="__main__")
    assert exc.value.code == 0
    assert "OK: all result tables are consistent" in capsys.readouterr().out
