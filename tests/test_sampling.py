import pandas as pd
import pytest

from src.annotation.constants import RELATION_CLASSES, RESISTANCE_CLASS
from src.annotation.sampling import (
    assign_double_annotation_slots,
    drop_duplicate_examples,
    stratified_sample,
)


def make_synthetic_relations(counts: dict[str, int]) -> pd.DataFrame:
    """Build a synthetic classified_relation_results-shaped frame with
    `counts[label]` rows for each label, distinct PMID/sentence per row."""
    rows = []
    pmid = 1_000_000
    for label, n in counts.items():
        for i in range(n):
            rows.append(
                {
                    "PMID": pmid,
                    "sentence_number": 1,
                    "virus": f"virus_{label}_{i}",
                    "host": f"host_{label}_{i}",
                    "relation_type": label,
                }
            )
            pmid += 1
    return pd.DataFrame(rows)


# Mirrors the real class-imbalance shape (three-class scheme, 2026-08-17):
# infection/unknown dominate, resistance is the minority class.
REALISTIC_COUNTS = {
    "infection": 200,
    "unknown": 190,
    "resistance": 50,
}


class TestDropDuplicateExamples:
    def test_removes_exact_duplicates(self):
        df = pd.DataFrame(
            {
                "PMID": [1, 1, 2],
                "sentence_number": [1, 1, 1],
                "virus": ["v1", "v1", "v2"],
                "host": ["h1", "h1", "h2"],
            }
        )
        deduped = drop_duplicate_examples(df, ["PMID", "sentence_number", "virus", "host"])
        assert len(deduped) == 2

    def test_no_duplicate_key_combination_remains(self):
        df = pd.DataFrame(
            {
                "PMID": [1, 1, 1, 2],
                "sentence_number": [1, 1, 2, 1],
                "virus": ["v1", "v1", "v1", "v2"],
                "host": ["h1", "h1", "h1", "h2"],
            }
        )
        deduped = drop_duplicate_examples(df, ["PMID", "sentence_number", "virus", "host"])
        keys = deduped[["PMID", "sentence_number", "virus", "host"]]
        assert not keys.duplicated().any()

    def test_deterministic_regardless_of_input_order(self):
        df = pd.DataFrame(
            {
                "PMID": [2, 1, 1],
                "sentence_number": [1, 1, 1],
                "virus": ["v2", "v1", "v1"],
                "host": ["h2", "h1", "h1"],
                "note": ["second", "first-a", "first-b"],
            }
        )
        shuffled = df.sample(frac=1, random_state=99).reset_index(drop=True)
        a = drop_duplicate_examples(df, ["PMID", "sentence_number", "virus", "host"])
        b = drop_duplicate_examples(shuffled, ["PMID", "sentence_number", "virus", "host"])
        pd.testing.assert_frame_equal(
            a.reset_index(drop=True), b.reset_index(drop=True)
        )

    def test_missing_dedup_key_raises(self):
        df = pd.DataFrame({"PMID": [1], "virus": ["v1"]})
        with pytest.raises(ValueError):
            drop_duplicate_examples(df, ["PMID", "sentence_number"])


class TestStratifiedSample:
    def test_deterministic_across_repeated_calls(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        a = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=5,
        )
        b = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=5,
        )
        pd.testing.assert_frame_equal(a, b)

    def test_different_seed_can_change_output(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        a = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=1, total_target=60, min_per_class=5,
        )
        b = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=2, total_target=60, min_per_class=5,
        )
        assert not a["PMID"].tolist() == b["PMID"].tolist()

    def test_resistance_oversampled_relative_to_equal_share(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        equal_share = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=0,
        )
        oversampled = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=0,
            class_oversample_multipliers={RESISTANCE_CLASS: 3.0},
        )
        equal_resistance_n = (equal_share["relation_type"] == RESISTANCE_CLASS).sum()
        oversampled_resistance_n = (oversampled["relation_type"] == RESISTANCE_CLASS).sum()
        assert oversampled_resistance_n > equal_resistance_n

    def test_oversampling_never_exceeds_available_rows(self):
        # resistance only has 15 rows available; a huge multiplier must not
        # fabricate rows beyond what exists.
        df = make_synthetic_relations(REALISTIC_COUNTS)
        sampled = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=0,
            class_oversample_multipliers={RESISTANCE_CLASS: 100.0},
        )
        resistance_n = (sampled["relation_type"] == RESISTANCE_CLASS).sum()
        assert resistance_n <= REALISTIC_COUNTS[RESISTANCE_CLASS]

    def test_no_duplicate_rows_sampled(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        sampled = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=5,
        )
        assert not sampled["PMID"].duplicated().any()

    def test_all_classes_present_when_available(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        sampled = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=5,
        )
        present = set(sampled["relation_type"].unique())
        assert present == set(RELATION_CLASSES)

    def test_min_per_class_floor_respected(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        sampled = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=12, min_per_class=8,
        )
        counts = sampled["relation_type"].value_counts()
        for cls in RELATION_CLASSES:
            assert counts.get(cls, 0) >= min(8, REALISTIC_COUNTS[cls])

    def test_missing_label_column_raises(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        with pytest.raises(ValueError):
            stratified_sample(
                df, label_column="does_not_exist", classes=RELATION_CLASSES,
                seed=42, total_target=60,
            )

    def test_class_absent_from_data_contributes_zero_rows(self):
        counts = dict(REALISTIC_COUNTS)
        del counts["unknown"]
        df = make_synthetic_relations(counts)
        sampled = stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, min_per_class=5,
        )
        assert (sampled["relation_type"] == "unknown").sum() == 0

    def test_empty_class_list_raises(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        with pytest.raises(ValueError, match="classes must be non-empty"):
            stratified_sample(
                df, label_column="relation_type", classes=(),
                seed=42, total_target=60,
            )

    def test_no_matching_rows_returns_empty_frame_with_same_columns(self):
        df = make_synthetic_relations({"infection": 5})
        sampled = stratified_sample(
            df, label_column="relation_type", classes=("resistance", "unknown"),
            seed=42, total_target=10,
        )
        assert sampled.empty
        assert list(sampled.columns) == list(df.columns)

    def test_rows_grouped_in_class_order(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        classes = ("unknown", "resistance", "infection")
        sampled = stratified_sample(
            df, label_column="relation_type", classes=classes,
            seed=42, total_target=30,
        )
        labels = sampled["relation_type"].tolist()
        first_seen = list(dict.fromkeys(labels))
        assert first_seen == list(classes)
        assert labels == sorted(labels, key=classes.index)

    def test_does_not_mutate_input(self):
        df = make_synthetic_relations(REALISTIC_COUNTS)
        before = df.copy()
        stratified_sample(
            df, label_column="relation_type", classes=RELATION_CLASSES,
            seed=42, total_target=60, class_oversample_multipliers={RESISTANCE_CLASS: 3.0},
        )
        pd.testing.assert_frame_equal(df, before)


class TestAssignDoubleAnnotationSlots:
    def test_fraction_of_rows_appear_twice(self):
        df = pd.DataFrame({"id": [f"s{i}" for i in range(20)]})
        result = assign_double_annotation_slots(df, fraction=0.5, seed=42, id_column="id")
        double_ids = result.loc[result["is_double_annotated"], "id"].unique()
        assert len(double_ids) == 10
        for sid in double_ids:
            slots = set(result.loc[result["id"] == sid, "annotator_slot"])
            assert slots == {"A", "B"}

    def test_single_annotated_rows_appear_once_as_slot_a(self):
        df = pd.DataFrame({"id": [f"s{i}" for i in range(10)]})
        result = assign_double_annotation_slots(df, fraction=0.2, seed=42, id_column="id")
        single_ids = result.loc[~result["is_double_annotated"], "id"]
        assert (result[result["id"].isin(single_ids)]["annotator_slot"] == "A").all()

    def test_deterministic(self):
        df = pd.DataFrame({"id": [f"s{i}" for i in range(20)]})
        a = assign_double_annotation_slots(df, fraction=0.3, seed=7, id_column="id")
        b = assign_double_annotation_slots(df, fraction=0.3, seed=7, id_column="id")
        pd.testing.assert_frame_equal(a, b)

    def test_zero_fraction_never_doubles(self):
        df = pd.DataFrame({"id": [f"s{i}" for i in range(10)]})
        result = assign_double_annotation_slots(df, fraction=0.0, seed=42, id_column="id")
        assert len(result) == 10
        assert not result["is_double_annotated"].any()

    def test_invalid_fraction_raises(self):
        df = pd.DataFrame({"id": ["s1"]})
        with pytest.raises(ValueError):
            assign_double_annotation_slots(df, fraction=1.5, seed=42, id_column="id")

    def test_missing_id_column_raises(self):
        df = pd.DataFrame({"id": ["s1", "s2"]})
        with pytest.raises(ValueError, match="id_column 'sentence_id' not found"):
            assign_double_annotation_slots(df, fraction=0.5, seed=42, id_column="sentence_id")

    def test_full_fraction_doubles_every_row(self):
        df = pd.DataFrame({"id": [f"s{i}" for i in range(6)]})
        result = assign_double_annotation_slots(df, fraction=1.0, seed=42, id_column="id")
        assert len(result) == 12
        assert result["is_double_annotated"].all()
        for sid in df["id"]:
            assert result.loc[result["id"] == sid, "annotator_slot"].tolist() == ["A", "B"]

    def test_does_not_mutate_input(self):
        df = pd.DataFrame({"id": [f"s{i}" for i in range(8)]})
        before = df.copy()
        assign_double_annotation_slots(df, fraction=0.5, seed=42, id_column="id")
        pd.testing.assert_frame_equal(df, before)
        assert "annotator_slot" not in df.columns
