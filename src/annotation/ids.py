"""Deterministic identifier construction shared by the relation and NER schemas."""

from __future__ import annotations


def slugify(value: str) -> str:
    """Lowercase `value` and collapse internal whitespace to single hyphens.

    Used only for building stable, human-legible sample IDs -- not a general
    text-normalisation utility.
    """
    return "-".join(str(value).lower().split())


def make_sample_id(*parts: object) -> str:
    """Join `parts` into a stable identifier, slugifying any string parts.

    Non-string parts (e.g. PMID, sentence_number as int) are stringified as-is.
    Two calls with equal `parts` always produce the same ID.
    """
    pieces = [slugify(part) if isinstance(part, str) else str(part) for part in parts]
    return "_".join(pieces)
