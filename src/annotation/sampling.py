"""Deterministic, stratified sampling utilities for building annotation exports.

Generic over label column and class list so the same functions serve both the
relation-annotation export (six relation classes, RESISTANCE oversampled) and
the NER-annotation export (virus/host entity types, no oversampling). Nothing
here is specific to `classified_relation_results.csv` -- callers pass column
names and a DataFrame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd


def drop_duplicate_examples(df: pd.DataFrame, dedup_keys: Sequence[str]) -> pd.DataFrame:
    """Remove duplicate rows sharing the same values across `dedup_keys`.

    Sorts by every column (dedup keys first, then all remaining columns as
    tie-breakers) before dropping duplicates, so which row of a duplicate
    group survives is a function of the rows' full content, never of
    incidental input order -- the same input rows always yield the same
    deduplicated output regardless of what order the source CSV happens to
    list them in on a given regeneration. Requires all columns to be
    sortable (plain scalars); this holds for the CSV-sourced frames this
    module is built for.

    Raises:
        ValueError: if any of `dedup_keys` is not a column of `df`.
    """
    missing = [key for key in dedup_keys if key not in df.columns]
    if missing:
        raise ValueError(f"dedup_keys not found in dataframe columns: {missing}")

    other_columns = [c for c in df.columns if c not in dedup_keys]
    sort_columns = [*dedup_keys, *other_columns]
    sorted_df = df.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    deduped = sorted_df.drop_duplicates(subset=list(dedup_keys), keep="first")
    return deduped.reset_index(drop=True)


def _compute_quotas(
    counts: Mapping[str, int],
    classes: Sequence[str],
    total_target: int,
    min_per_class: int,
    class_oversample_multipliers: Mapping[str, float],
) -> dict[str, int]:
    """Per-class sample sizes: an equal share of `total_target`, scaled by that
    class's oversample multiplier (default 1.0), floored at `min_per_class`,
    and capped at how many examples of that class actually exist.

    The multiplier makes the resulting total generally larger than
    `total_target` when any multiplier exceeds 1.0 -- `total_target` is a
    baseline used to derive each class's equal share, not a hard cap on the
    final sample size. This is intentional: oversampling a minority class
    should not come at the cost of shrinking the other classes below their
    own equal share.
    """
    if len(classes) == 0:
        raise ValueError("classes must be non-empty")

    base_target = total_target / len(classes)
    quotas: dict[str, int] = {}
    for cls in classes:
        multiplier = class_oversample_multipliers.get(cls, 1.0)
        desired = max(round(base_target * multiplier), min_per_class)
        available = counts.get(cls, 0)
        quotas[cls] = min(desired, available)
    return quotas


def stratified_sample(
    df: pd.DataFrame,
    *,
    label_column: str,
    classes: Sequence[str],
    seed: int,
    total_target: int,
    min_per_class: int = 0,
    class_oversample_multipliers: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Deterministically sample `df`, stratified by `label_column`.

    Args:
        df: source rows; must contain `label_column`.
        label_column: column holding each row's class.
        classes: the full set of classes to sample for, in output order.
            Classes not present in `df` simply contribute 0 rows.
        seed: passed through to pandas' `random_state` for reproducibility --
            identical `df`/args always yields an identical output DataFrame.
        total_target: baseline total sample size; see `_compute_quotas` for
            how oversample multipliers interact with it.
        min_per_class: floor on how many rows of each class to include, if
            that many are available. Guarantees every class with enough
            source examples is represented in the sample.
        class_oversample_multipliers: e.g. `{"resistance": 3.0}` to sample
            resistance at 3x its equal share before the availability cap.
            Classes not listed default to a multiplier of 1.0.

    Returns:
        A new DataFrame with all of `df`'s columns, containing only sampled
        rows. Row order follows `classes` order, then original `df` order
        within each class.

    Raises:
        ValueError: if `label_column` is not a column of `df`, or `classes`
            is empty.
    """
    if label_column not in df.columns:
        raise ValueError(f"label_column '{label_column}' not found in dataframe columns")

    multipliers = dict(class_oversample_multipliers or {})
    counts = df[label_column].value_counts().to_dict()
    quotas = _compute_quotas(counts, classes, total_target, min_per_class, multipliers)

    sampled_parts = []
    for cls in classes:
        n = quotas[cls]
        if n <= 0:
            continue
        class_rows = df[df[label_column] == cls]
        sampled_parts.append(class_rows.sample(n=n, random_state=seed))

    if not sampled_parts:
        return df.iloc[0:0].copy()

    return pd.concat(sampled_parts, ignore_index=True)


def assign_double_annotation_slots(
    df: pd.DataFrame,
    *,
    fraction: float,
    seed: int,
    id_column: str,
) -> pd.DataFrame:
    """Duplicate a deterministic subset of rows into two annotator slots.

    `fraction` of `df`'s rows (by count, rounded down) are selected via a
    seeded sample and appear twice in the output -- once with
    `annotator_slot="A"`, once with `annotator_slot="B"` -- so independent
    annotations of the same example can later be compared with Cohen's
    kappa. The remaining rows appear once, with `annotator_slot="A"` only.

    Adds two columns: `annotator_slot` (str) and `is_double_annotated` (bool).
    Does not mutate `df`.

    Raises:
        ValueError: if `fraction` is outside [0, 1], or `id_column` is not a
            column of `df`.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction}")
    if id_column not in df.columns:
        raise ValueError(f"id_column '{id_column}' not found in dataframe columns")

    n_double = int(len(df) * fraction)
    double_ids = set(df.sample(n=n_double, random_state=seed)[id_column])

    slot_a = df.copy()
    slot_a["annotator_slot"] = "A"
    slot_a["is_double_annotated"] = slot_a[id_column].isin(double_ids)

    slot_b = df[df[id_column].isin(double_ids)].copy()
    slot_b["annotator_slot"] = "B"
    slot_b["is_double_annotated"] = True

    combined = pd.concat([slot_a, slot_b], ignore_index=True)
    return combined.sort_values(
        [id_column, "annotator_slot"], kind="mergesort"
    ).reset_index(drop=True)
