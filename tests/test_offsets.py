import pytest

from src.annotation.offsets import find_mention_offsets, validate_offsets


class TestFindMentionOffsets:
    def test_exact_match(self):
        match = find_mention_offsets("vaccinia virus infects mice.", "vaccinia virus")
        assert match is not None
        assert match.start == 0
        assert match.end == 14
        assert match.status == "matched"

    def test_case_insensitive_match(self):
        match = find_mention_offsets("Vaccinia Virus infects mice.", "vaccinia virus")
        assert match is not None
        assert match.start == 0

    def test_recovers_original_casing_span(self):
        text = "Vaccinia Virus infects mice."
        match = find_mention_offsets(text, "vaccinia virus")
        assert text[match.start : match.end] == "Vaccinia Virus"

    def test_no_match_returns_none(self):
        # "vaccinia virus" vs a sentence that only has the plural -- the
        # real failure mode seen in classified_relation_results.csv.
        match = find_mention_offsets("vaccinia and sendai viruses are studied.", "vaccinia virus")
        assert match is None

    def test_empty_text_returns_none(self):
        assert find_mention_offsets("", "vaccinia virus") is None

    def test_empty_mention_returns_none(self):
        assert find_mention_offsets("vaccinia virus infects mice.", "") is None

    def test_ambiguous_when_mention_repeats(self):
        text = "vaccinia virus and vaccinia virus again."
        match = find_mention_offsets(text, "vaccinia virus")
        assert match is not None
        assert match.status == "ambiguous"
        assert match.start == 0  # first occurrence


class TestValidateOffsets:
    def test_valid_span_passes(self):
        validate_offsets(text_length=20, start=0, end=5)  # should not raise

    def test_negative_start_raises(self):
        with pytest.raises(ValueError):
            validate_offsets(text_length=20, start=-1, end=5)

    def test_end_not_greater_than_start_raises(self):
        with pytest.raises(ValueError):
            validate_offsets(text_length=20, start=5, end=5)

    def test_end_before_start_raises(self):
        with pytest.raises(ValueError):
            validate_offsets(text_length=20, start=5, end=3)

    def test_end_beyond_text_length_raises(self):
        with pytest.raises(ValueError):
            validate_offsets(text_length=10, start=0, end=11)

    def test_end_equal_to_text_length_passes(self):
        validate_offsets(text_length=10, start=0, end=10)  # should not raise
