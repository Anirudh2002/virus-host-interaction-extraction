"""Pure metric helpers used to check the result tables in ``results/``.

Nothing here loads models or abstract text. The functions work on plain numbers
and label lists, so they are cheap to test and safe to import.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

CLASSES = ("infection", "resistance", "unknown")


@dataclass(frozen=True)
class ClassScores:
    precision: float
    recall: float
    f1: float
    support: int


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall, 0.0 when both are 0."""
    if precision < 0 or recall < 0 or precision > 1 or recall > 1:
        raise ValueError("precision and recall must be between 0 and 1")
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def macro_f1(class_f1: Sequence[float]) -> float:
    """Unweighted mean of per-class F1 scores (the dissertation's headline metric)."""
    if not class_f1:
        raise ValueError("need at least one class F1 score")
    return sum(class_f1) / len(class_f1)


def per_class_scores(
    gold: Sequence[str],
    predicted: Sequence[str],
    classes: Sequence[str] = CLASSES,
) -> dict[str, ClassScores]:
    """Precision, recall, F1 and support for each class from two label lists."""
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted must have the same length")
    unknown = (set(gold) | set(predicted)) - set(classes)
    if unknown:
        raise ValueError(f"labels outside the class list: {sorted(unknown)}")

    scores = {}
    for cls in classes:
        tp = sum(g == cls and p == cls for g, p in zip(gold, predicted))
        pred_pos = sum(p == cls for p in predicted)
        support = sum(g == cls for g in gold)
        precision = tp / pred_pos if pred_pos else 0.0
        recall = tp / support if support else 0.0
        scores[cls] = ClassScores(precision, recall, f1_score(precision, recall), support)
    return scores


def accuracy(gold: Sequence[str], predicted: Sequence[str]) -> float:
    """Share of positions where the prediction matches the gold label."""
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted must have the same length")
    if not gold:
        raise ValueError("need at least one label")
    return sum(g == p for g, p in zip(gold, predicted)) / len(gold)
