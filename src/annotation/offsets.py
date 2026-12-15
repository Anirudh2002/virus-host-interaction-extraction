"""Character-offset lookup and validation for entity mentions inside a sentence.

Predicted virus/host/entity strings are frequently normalised or synonym forms of
what actually appears in the sentence text (e.g. the NER dictionary emits
"homo sapiens" for a sentence that says "human beings"; "vaccinia virus" for a
sentence that only contains the plural "vaccinia ... viruses"). A literal
substring match therefore fails often -- that is expected, real behaviour of
this corpus, not a bug, and callers must surface it as a status rather than
silently guessing at an offset.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OffsetMatch:
    """A located character span. `status` is "matched" (unique) or "ambiguous"
    (mention occurs more than once in `text`; `start`/`end` point at the first
    occurrence only)."""

    start: int
    end: int
    status: str


def find_mention_offsets(text: str, mention: str) -> OffsetMatch | None:
    """Locate the first case-insensitive literal occurrence of `mention` in `text`.

    Args:
        text: sentence (or other span) to search within, in original casing.
        mention: entity string to locate, e.g. a virus or host name.

    Returns:
        None if `mention` is empty, `text` is empty, or no literal match exists
        (common for normalised entity names -- expected, not an error).
        Otherwise an `OffsetMatch` with 0-indexed `start`/`end` (end exclusive,
        i.e. `text[start:end]` recovers the matched substring case-insensitively)
        and `status` set to "ambiguous" if `mention` occurs more than once.
    """
    if not text or not mention:
        return None

    lowered_text = text.lower()
    lowered_mention = mention.lower()

    first = lowered_text.find(lowered_mention)
    if first == -1:
        return None

    occurrences = lowered_text.count(lowered_mention)
    end = first + len(mention)
    status = "matched" if occurrences == 1 else "ambiguous"
    return OffsetMatch(start=first, end=end, status=status)


def validate_offsets(text_length: int, start: int, end: int) -> None:
    """Raise ValueError unless `0 <= start < end <= text_length`.

    `text_length` is the length in characters of the text the offsets are
    claimed to index into.
    """
    if start < 0:
        raise ValueError(f"start offset {start} is negative")
    if end <= start:
        raise ValueError(f"end offset {end} must be greater than start offset {start}")
    if end > text_length:
        raise ValueError(f"end offset {end} exceeds text length {text_length}")
