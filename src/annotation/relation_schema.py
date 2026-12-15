"""Schema and export-frame construction for the relation-annotation gold set.

Two views are produced from the same annotation-ready frame:

- the *working* columns (`RELATION_WORKING_COLUMNS`) include the evidence
  sentence text a human annotator actually needs to read -- intended to stay
  local (see `retain_sentence_context_locally` in
  configs/gold_annotation_sampling.yaml and README.md's "Open decisions").
  Never commit a file built from these columns.
- the *provenance* columns (`RELATION_PROVENANCE_COLUMNS`) carry only PMID,
  sentence number, entity names' character offsets, predicted label, and run
  metadata -- no sentence text -- safe to commit per PROJECT_BRIEF.md's "never
  commit PubMed abstract text" rule.

Both views share the same annotation columns (empty; for a human to fill):
gold_relation, is_ambiguous_or_multilabel, annotator_id, annotation_date,
certainty, adjudication_status, notes. The exact encoding for ambiguous or
multi-label evidence is an open annotation-guideline decision (see README)
-- this schema reserves the column, it does not define the policy.
"""

from __future__ import annotations

import pandas as pd

from src.annotation.constants import RELATION_CLASSES
from src.annotation.ids import make_sample_id
from src.annotation.offsets import find_mention_offsets

ANNOTATION_COLUMNS: list[str] = [
    "gold_relation",
    "is_ambiguous_or_multilabel",
    "annotator_id",
    "annotation_date",
    "certainty",
    "adjudication_status",
    "notes",
]

_PROVENANCE_METADATA_COLUMNS: list[str] = [
    "config_hash",
    "generated_at_utc",
    "seed",
    "source_file",
]

_SHARED_COLUMNS: list[str] = [
    "sample_id",
    "PMID",
    "sentence_number",
    "virus",
    "host",
    "virus_char_start",
    "virus_char_end",
    "virus_offset_status",
    "host_char_start",
    "host_char_end",
    "host_offset_status",
    "predicted_relation",
    "predicted_confidence",
    "annotator_slot",
    "is_double_annotated",
]

RELATION_WORKING_COLUMNS: list[str] = [
    *_SHARED_COLUMNS[:5],
    "evidence_sentence",
    *_SHARED_COLUMNS[5:],
    *ANNOTATION_COLUMNS,
]

RELATION_PROVENANCE_COLUMNS: list[str] = [
    *_SHARED_COLUMNS,
    *ANNOTATION_COLUMNS,
    *_PROVENANCE_METADATA_COLUMNS,
]


def validate_relation_label(label: str) -> None:
    """Raise ValueError if `label` is not one of the six live relation classes
    defined in `src.annotation.constants.RELATION_CLASSES`."""
    if label not in RELATION_CLASSES:
        raise ValueError(
            f"invalid relation label {label!r}; expected one of {RELATION_CLASSES}"
        )


def build_relation_annotation_frame(
    sampled: pd.DataFrame,
    *,
    pmid_column: str,
    sentence_number_column: str,
    virus_column: str,
    host_column: str,
    sentence_text_column: str,
    label_column: str,
    confidence_column: str,
) -> pd.DataFrame:
    """Turn a sampled slice of `classified_relation_results.csv` into an
    annotation-ready frame: offsets computed, `sample_id` assigned, empty
    annotation columns added.

    Character offsets are computed against `sentence_text_column` and are
    frequently null or "ambiguous" -- entity mentions are often normalised
    (e.g. "homo sapiens" for a sentence that says "human beings") and won't
    always have a literal match. This is expected corpus behaviour, not an
    error; it's surfaced via `virus_offset_status`/`host_offset_status`
    rather than guessed at.

    `sampled` is expected to already carry `annotator_slot` and
    `is_double_annotated` (from
    `src.annotation.sampling.assign_double_annotation_slots`); rows missing
    those columns default to slot "A", not double-annotated.

    Returns:
        A DataFrame with every column in `RELATION_WORKING_COLUMNS`. Callers
        select `RELATION_WORKING_COLUMNS` (local, has text) or
        `RELATION_PROVENANCE_COLUMNS` (commit-safe, needs provenance metadata
        attached first via `src.annotation.provenance.attach_provenance_metadata`).
    """
    rows: list[dict[str, object]] = []
    for _, row in sampled.iterrows():
        text = str(row[sentence_text_column])
        virus = str(row[virus_column])
        host = str(row[host_column])

        virus_match = find_mention_offsets(text, virus)
        host_match = find_mention_offsets(text, host)

        pmid = row[pmid_column]
        sentence_number = row[sentence_number_column]

        rows.append(
            {
                "sample_id": make_sample_id(pmid, sentence_number, virus, host),
                "PMID": pmid,
                "sentence_number": sentence_number,
                "virus": virus,
                "host": host,
                "evidence_sentence": text,
                "virus_char_start": virus_match.start if virus_match else None,
                "virus_char_end": virus_match.end if virus_match else None,
                "virus_offset_status": virus_match.status if virus_match else "not_found",
                "host_char_start": host_match.start if host_match else None,
                "host_char_end": host_match.end if host_match else None,
                "host_offset_status": host_match.status if host_match else "not_found",
                "predicted_relation": row[label_column],
                "predicted_confidence": row[confidence_column],
                "annotator_slot": row["annotator_slot"] if "annotator_slot" in sampled.columns else "A",
                "is_double_annotated": row["is_double_annotated"] if "is_double_annotated" in sampled.columns else False,
                "gold_relation": "",
                "is_ambiguous_or_multilabel": "",
                "annotator_id": "",
                "annotation_date": "",
                "certainty": "",
                "adjudication_status": "",
                "notes": "",
            }
        )

    return pd.DataFrame(rows, columns=RELATION_WORKING_COLUMNS)
