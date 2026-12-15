"""Schema and export-frame construction for the NER span-annotation gold set.

One row per predicted entity span, built from
`outputs/tables/4_5_ner_entity_expert_review.csv` (already one predicted
entity mention per row) -- deliberately NOT from `expert_missed_entities` in
`outputs/tables/9_1_ner_expert_review.csv`. That column is free-text prose
written for the old sentence-level review workflow and cannot be reliably
parsed into entity spans without fabricating offsets.

Consequence: this export can only validate/correct spans the dictionary NER
already found. It cannot surface entities NER missed entirely -- that gap is
a real limitation on measurable entity-level recall until a separate "blind"
annotation pass (mark all entities in a raw sentence, no predictions shown)
is designed. See README.md "Remaining blockers".

Column-view split mirrors `relation_schema`: *working* columns include
sentence and entity text (local only); *provenance* columns are text-free
(commit-safe). `gold_entity_text` is also excluded from the provenance view
-- annotators will write the actual mention text there, which is abstract
-derived text.
"""

from __future__ import annotations

import pandas as pd

from src.annotation.constants import NER_ENTITY_TYPES
from src.annotation.ids import make_sample_id
from src.annotation.offsets import find_mention_offsets

ANNOTATION_COLUMNS: list[str] = [
    "gold_entity_text",
    "gold_entity_type",
    "gold_char_start",
    "gold_char_end",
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

_TEXT_ANNOTATION_COLUMNS: list[str] = ["gold_entity_text"]

_SHARED_COLUMNS: list[str] = [
    "sample_id",
    "PMID",
    "sentence_number",
    "predicted_entity_type",
    "entity_char_start",
    "entity_char_end",
    "offset_status",
    "annotator_slot",
    "is_double_annotated",
]

NER_WORKING_COLUMNS: list[str] = [
    *_SHARED_COLUMNS[:3],
    "sentence",
    "predicted_entity",
    *_SHARED_COLUMNS[3:],
    *ANNOTATION_COLUMNS,
]

NER_PROVENANCE_COLUMNS: list[str] = [
    *_SHARED_COLUMNS,
    *[c for c in ANNOTATION_COLUMNS if c not in _TEXT_ANNOTATION_COLUMNS],
    *_PROVENANCE_METADATA_COLUMNS,
]


def validate_entity_type(entity_type: str) -> None:
    """Raise ValueError if `entity_type` is not one of
    `src.annotation.constants.NER_ENTITY_TYPES` ("virus", "host")."""
    if entity_type not in NER_ENTITY_TYPES:
        raise ValueError(
            f"invalid entity type {entity_type!r}; expected one of {NER_ENTITY_TYPES}"
        )


def build_ner_annotation_frame(
    sampled: pd.DataFrame,
    *,
    pmid_column: str,
    sentence_number_column: str,
    entity_text_column: str,
    entity_type_column: str,
    sentence_text_column: str,
) -> pd.DataFrame:
    """Turn a sampled slice of `4_5_ner_entity_expert_review.csv` into an
    annotation-ready frame: offsets computed, `sample_id` assigned, empty
    annotation columns added.

    Offsets are computed against `sentence_text_column` the same way as
    `relation_schema.build_relation_annotation_frame` and are frequently
    null/"ambiguous" for the same reason (normalised entity names). See that
    function's docstring.

    `sampled` is expected to already carry `annotator_slot` and
    `is_double_annotated` (from
    `src.annotation.sampling.assign_double_annotation_slots`); rows missing
    those columns default to slot "A", not double-annotated.

    Returns:
        A DataFrame with every column in `NER_WORKING_COLUMNS`.
    """
    rows: list[dict[str, object]] = []
    for _, row in sampled.iterrows():
        text = str(row[sentence_text_column])
        entity_text = str(row[entity_text_column])
        entity_type = row[entity_type_column]

        match = find_mention_offsets(text, entity_text)
        pmid = row[pmid_column]
        sentence_number = row[sentence_number_column]

        rows.append(
            {
                "sample_id": make_sample_id(pmid, sentence_number, entity_text, entity_type),
                "PMID": pmid,
                "sentence_number": sentence_number,
                "sentence": text,
                "predicted_entity": entity_text,
                "predicted_entity_type": entity_type,
                "entity_char_start": match.start if match else None,
                "entity_char_end": match.end if match else None,
                "offset_status": match.status if match else "not_found",
                "annotator_slot": row["annotator_slot"] if "annotator_slot" in sampled.columns else "A",
                "is_double_annotated": row["is_double_annotated"] if "is_double_annotated" in sampled.columns else False,
                "gold_entity_text": "",
                "gold_entity_type": "",
                "gold_char_start": "",
                "gold_char_end": "",
                "annotator_id": "",
                "annotation_date": "",
                "certainty": "",
                "adjudication_status": "",
                "notes": "",
            }
        )

    return pd.DataFrame(rows, columns=NER_WORKING_COLUMNS)
