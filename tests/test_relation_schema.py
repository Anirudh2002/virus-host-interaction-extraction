import pandas as pd
import pytest

from src.annotation.relation_schema import (
    RELATION_PROVENANCE_COLUMNS,
    RELATION_WORKING_COLUMNS,
    build_relation_annotation_frame,
    validate_relation_label,
)


def sampled_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "PMID": 212503,
                "sentence_number": 4,
                "virus": "vaccinia virus",
                "host": "mus musculus",
                # deliberately mirrors real data: "vaccinia virus" (singular)
                # has no literal match against "vaccinia ... viruses" (plural).
                "evidence_sentence": "vaccinia and sendai viruses are studied in mus musculus strains.",
                "relation_type": "resistance",
                "confidence": 0.7,
                "annotator_slot": "A",
                "is_double_annotated": False,
            },
            {
                "PMID": 999,
                "sentence_number": 1,
                "virus": "sheeppox virus",
                "host": "cattle",
                "evidence_sentence": "sheeppox virus failed to replicate in cattle.",
                "relation_type": "resistance",
                "confidence": 0.9,
                "annotator_slot": "A",
                "is_double_annotated": False,
            },
        ]
    )


class TestValidateRelationLabel:
    def test_accepts_all_three_classes(self):
        for label in ["infection", "resistance", "unknown"]:
            validate_relation_label(label)  # should not raise

    def test_rejects_invalid_label(self):
        with pytest.raises(ValueError):
            validate_relation_label("negative")

    def test_rejects_empty_string(self):
        with pytest.raises(ValueError):
            validate_relation_label("")

    def test_rejects_wrong_case(self):
        # data is lowercase; validation should not silently accept "RESISTANCE"
        with pytest.raises(ValueError):
            validate_relation_label("RESISTANCE")


class TestBuildRelationAnnotationFrame:
    def test_has_all_working_columns(self):
        frame = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        assert list(frame.columns) == RELATION_WORKING_COLUMNS

    def test_annotation_columns_start_empty(self):
        frame = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        assert (frame["gold_relation"] == "").all()
        assert (frame["annotator_id"] == "").all()

    def test_offset_not_found_for_normalised_mismatch(self):
        frame = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        row = frame[frame["PMID"] == 212503].iloc[0]
        assert row["virus_offset_status"] == "not_found"
        assert pd.isna(row["virus_char_start"])

    def test_offset_found_when_literal_match_exists(self):
        frame = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        row = frame[frame["PMID"] == 999].iloc[0]
        assert row["virus_offset_status"] == "matched"
        text = "sheeppox virus failed to replicate in cattle."
        assert text[int(row["virus_char_start"]) : int(row["virus_char_end"])] == "sheeppox virus"

    def test_sample_id_deterministic(self):
        a = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        b = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        assert a["sample_id"].tolist() == b["sample_id"].tolist()

    def test_provenance_columns_exclude_sentence_text(self):
        assert "evidence_sentence" not in RELATION_PROVENANCE_COLUMNS
        # every provenance column must actually be produced by the builder
        # (order doesn't need to match working-column order, just presence)
        frame = build_relation_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            virus_column="virus", host_column="host",
            sentence_text_column="evidence_sentence", label_column="relation_type",
            confidence_column="confidence",
        )
        non_metadata_provenance_cols = [
            c for c in RELATION_PROVENANCE_COLUMNS
            if c not in {"config_hash", "generated_at_utc", "seed", "source_file"}
        ]
        for col in non_metadata_provenance_cols:
            assert col in frame.columns
