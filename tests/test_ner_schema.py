import pandas as pd
import pytest

from src.annotation.ner_schema import (
    NER_PROVENANCE_COLUMNS,
    NER_WORKING_COLUMNS,
    build_ner_annotation_frame,
    validate_entity_type,
)


def sampled_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "PMID": 5865,
                "sentence_number": 1,
                # mirrors real data: predicted_entity is a normalised form
                # ("homo sapiens") not literally present in the sentence.
                "sentence": "tonsils excised from human beings for chronic tonsillitis.",
                "predicted_entity": "homo sapiens",
                "predicted_entity_type": "host",
                "annotator_slot": "A",
                "is_double_annotated": False,
            },
            {
                "PMID": 999,
                "sentence_number": 1,
                "sentence": "sheeppox virus failed to replicate in cattle.",
                "predicted_entity": "sheeppox virus",
                "predicted_entity_type": "virus",
                "annotator_slot": "A",
                "is_double_annotated": False,
            },
        ]
    )


class TestValidateEntityType:
    def test_accepts_virus_and_host(self):
        validate_entity_type("virus")
        validate_entity_type("host")

    def test_rejects_invalid_type(self):
        with pytest.raises(ValueError):
            validate_entity_type("gene")

    def test_rejects_empty_string(self):
        with pytest.raises(ValueError):
            validate_entity_type("")


class TestBuildNerAnnotationFrame:
    def test_has_all_working_columns(self):
        frame = build_ner_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            entity_text_column="predicted_entity", entity_type_column="predicted_entity_type",
            sentence_text_column="sentence",
        )
        assert list(frame.columns) == NER_WORKING_COLUMNS

    def test_offset_not_found_for_normalised_entity(self):
        frame = build_ner_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            entity_text_column="predicted_entity", entity_type_column="predicted_entity_type",
            sentence_text_column="sentence",
        )
        row = frame[frame["PMID"] == 5865].iloc[0]
        assert row["offset_status"] == "not_found"
        assert pd.isna(row["entity_char_start"])

    def test_offset_found_for_literal_entity(self):
        frame = build_ner_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            entity_text_column="predicted_entity", entity_type_column="predicted_entity_type",
            sentence_text_column="sentence",
        )
        row = frame[frame["PMID"] == 999].iloc[0]
        assert row["offset_status"] == "matched"
        text = "sheeppox virus failed to replicate in cattle."
        assert text[int(row["entity_char_start"]) : int(row["entity_char_end"])] == "sheeppox virus"

    def test_annotation_columns_start_empty(self):
        frame = build_ner_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            entity_text_column="predicted_entity", entity_type_column="predicted_entity_type",
            sentence_text_column="sentence",
        )
        assert (frame["gold_entity_text"] == "").all()
        assert (frame["gold_entity_type"] == "").all()

    def test_provenance_columns_exclude_all_free_text(self):
        assert "sentence" not in NER_PROVENANCE_COLUMNS
        assert "predicted_entity" not in NER_PROVENANCE_COLUMNS
        assert "gold_entity_text" not in NER_PROVENANCE_COLUMNS

    def test_one_row_per_entity_span(self):
        frame = build_ner_annotation_frame(
            sampled_frame(),
            pmid_column="PMID", sentence_number_column="sentence_number",
            entity_text_column="predicted_entity", entity_type_column="predicted_entity_type",
            sentence_text_column="sentence",
        )
        assert len(frame) == len(sampled_frame())
