import pandas as pd
import pytest

from src.evaluation.check_results import RESULTS_DIR, check_all, check_wide, main
from src.evaluation.metrics import accuracy, f1_score, macro_f1, per_class_scores


def test_f1_is_harmonic_mean():
    assert f1_score(0.5, 1.0) == pytest.approx(2 / 3)
    assert f1_score(1.0, 1.0) == 1.0


def test_f1_is_zero_when_nothing_is_found():
    assert f1_score(0.0, 0.0) == 0.0


@pytest.mark.parametrize("p,r", [(-0.1, 0.5), (0.5, 1.1)])
def test_f1_rejects_out_of_range(p, r):
    with pytest.raises(ValueError):
        f1_score(p, r)


def test_macro_f1_is_unweighted_mean():
    assert macro_f1([1.0, 0.0, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        macro_f1([])


def test_majority_baseline_never_finds_resistance():
    gold = ["infection"] * 5 + ["resistance"] * 2 + ["unknown"] * 3
    pred = ["infection"] * 10
    scores = per_class_scores(gold, pred)
    assert scores["infection"].recall == 1.0
    assert scores["infection"].precision == pytest.approx(0.5)
    assert scores["resistance"].f1 == 0.0
    assert scores["resistance"].support == 2
    assert accuracy(gold, pred) == pytest.approx(0.5)


def test_per_class_scores_perfect_prediction():
    labels = ["infection", "resistance", "unknown", "resistance"]
    scores = per_class_scores(labels, labels)
    assert all(s.f1 == 1.0 for s in scores.values())


def test_per_class_scores_rejects_bad_input():
    with pytest.raises(ValueError):
        per_class_scores(["infection"], [])
    with pytest.raises(ValueError):
        per_class_scores(["infection"], ["negative"])
    with pytest.raises(ValueError):
        accuracy([], [])


def test_published_result_tables_are_consistent():
    assert check_all(RESULTS_DIR) == []


def test_reported_rule_based_test_scores():
    df = pd.read_csv(RESULTS_DIR / "9_4_gold_rule_classifier_evaluation.csv")
    test = df[df["split"] == "test"].iloc[0]
    assert test["n"] == 54
    assert test["macro_f1"] == pytest.approx(0.697, abs=5e-4)
    assert test["resistance_f1"] == pytest.approx(0.75)


def test_check_wide_flags_a_wrong_macro_f1():
    df = pd.read_csv(RESULTS_DIR / "9_4_gold_rule_classifier_evaluation.csv")
    df.loc[0, "macro_f1"] = 0.99
    problems = check_wide(df, "edited", 1e-9)
    assert len(problems) == 1
    assert "macro_f1" in problems[0]


def test_cli_exit_code(capsys):
    assert main([]) == 0
    assert "OK" in capsys.readouterr().out
