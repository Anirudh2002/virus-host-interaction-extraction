"""Direct tests for the identifier and run-metadata helpers in src.annotation."""

import re

import pandas as pd

from src.annotation.ids import make_sample_id, slugify
from src.annotation.provenance import (
    attach_provenance_metadata,
    config_hash,
    utc_timestamp,
)


class TestSlugify:
    def test_lowercases_and_hyphenates(self):
        assert slugify("Vaccinia Virus") == "vaccinia-virus"

    def test_collapses_repeated_and_edge_whitespace(self):
        assert slugify("  Monkeypox \t  virus\n") == "monkeypox-virus"

    def test_single_word_unchanged_apart_from_case(self):
        assert slugify("Mice") == "mice"

    def test_non_string_is_stringified(self):
        assert slugify(12345) == "12345"

    def test_empty_string(self):
        assert slugify("") == ""


class TestMakeSampleId:
    def test_joins_parts_with_underscores(self):
        assert make_sample_id(12345, 3, "Vaccinia Virus", "Mus musculus") == (
            "12345_3_vaccinia-virus_mus-musculus"
        )

    def test_is_deterministic(self):
        parts = (987, 0, "Cowpox virus", "Homo sapiens")
        assert make_sample_id(*parts) == make_sample_id(*parts)

    def test_non_string_parts_are_not_slugified(self):
        assert make_sample_id(1.5, None) == "1.5_None"

    def test_different_parts_give_different_ids(self):
        assert make_sample_id(1, "a") != make_sample_id(1, "b")


class TestConfigHash:
    def test_independent_of_key_order(self):
        a = {"seed": 42, "model": "biobert", "lr": 2e-5}
        b = {"lr": 2e-5, "model": "biobert", "seed": 42}
        assert config_hash(a) == config_hash(b)

    def test_is_twelve_hex_characters(self):
        assert re.fullmatch(r"[0-9a-f]{12}", config_hash({"seed": 1}))

    def test_changes_when_a_value_changes(self):
        assert config_hash({"seed": 1}) != config_hash({"seed": 2})

    def test_nested_dicts_are_order_independent(self):
        a = {"paths": {"in": "x.csv", "out": "y.csv"}}
        b = {"paths": {"out": "y.csv", "in": "x.csv"}}
        assert config_hash(a) == config_hash(b)

    def test_non_json_values_are_handled(self):
        from pathlib import Path

        assert len(config_hash({"path": Path("data/file.csv")})) == 12


class TestUtcTimestamp:
    def test_iso_8601_second_precision_with_z_suffix(self):
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", utc_timestamp())


class TestAttachProvenanceMetadata:
    def _attach(self, df):
        return attach_provenance_metadata(
            df,
            config_hash_value="abc123def456",
            generated_at_utc="2026-01-01T00:00:00Z",
            seed=42,
            source_file="relations.csv",
        )

    def test_adds_four_constant_columns(self):
        df = pd.DataFrame({"pmid": [1, 2, 3]})
        result = self._attach(df)
        assert list(result.columns) == [
            "pmid",
            "config_hash",
            "generated_at_utc",
            "seed",
            "source_file",
        ]
        assert (result["config_hash"] == "abc123def456").all()
        assert (result["seed"] == 42).all()
        assert (result["source_file"] == "relations.csv").all()

    def test_does_not_modify_input(self):
        df = pd.DataFrame({"pmid": [1, 2]})
        self._attach(df)
        assert list(df.columns) == ["pmid"]

    def test_preserves_original_values_and_row_count(self):
        df = pd.DataFrame({"pmid": [10, 20], "label": ["INFECTION", "RESISTANCE"]})
        result = self._attach(df)
        assert len(result) == 2
        assert result["label"].tolist() == ["INFECTION", "RESISTANCE"]

    def test_empty_frame_keeps_zero_rows(self):
        result = self._attach(pd.DataFrame({"pmid": []}))
        assert len(result) == 0
        assert "config_hash" in result.columns
