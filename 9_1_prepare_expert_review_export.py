import os
import pandas as pd

print("libraries loaded")


NER_INPUT_PATH = "outputs/tables/4_5_sentence_level_ner_review.csv"
RELATION_INPUT_PATH = "outputs/tables/classified_relation_results.csv"

NER_OUTPUT_PATH = "outputs/tables/9_1_ner_expert_review.csv"
RELATION_OUTPUT_PATH = "outputs/tables/9_1_relation_expert_review.csv"

os.makedirs("outputs/tables", exist_ok=True)


RANDOM_SEED = 42

RELATION_CLASS_CAPS = {
    "resistance": 200,
    "unknown": 60,
    "infection": 60,
}

NER_SAMPLE_SIZE = 150


if not os.path.exists(NER_INPUT_PATH):
    raise FileNotFoundError(
        f"NER input not found: {NER_INPUT_PATH}"
    )

if not os.path.exists(RELATION_INPUT_PATH):
    raise FileNotFoundError(
        f"Relation input not found: {RELATION_INPUT_PATH}"
    )

ner_df = pd.read_csv(NER_INPUT_PATH)
relation_df = pd.read_csv(RELATION_INPUT_PATH)

print(f"\nNER sentences available: {len(ner_df)}")
print(f"Relation candidates available: {len(relation_df)}")


print("\n=== Building relation sample ===")

print(
    "\nFull prediction distribution:"
)

print(
    relation_df["relation_type"].value_counts()
)

relation_parts = []

for relation_type, cap in RELATION_CLASS_CAPS.items():

    available = relation_df[
        relation_df["relation_type"] == relation_type
    ]

    if len(available) == 0:
        continue

    n = min(
        cap,
        len(available)
    )

    sampled = available.sample(
        n=n,
        random_state=RANDOM_SEED
    )

    relation_parts.append(sampled)


relation_sample = pd.concat(
    relation_parts,
    ignore_index=True
)


ner_by_pmid_sentence = (
    ner_df
    .drop_duplicates(
        subset=[
            "PMID",
            "sentence_number"
        ]
    )
    .set_index(
        [
            "PMID",
            "sentence_number"
        ]
    )["sentence"]
)


def surrounding_context(row):

    try:
        pmid = row["PMID"]
        sentence_number = int(
            row["sentence_number"]
        )
    except (TypeError, ValueError):
        return ""

    parts = []

    for offset in (-1, 1):

        key = (
            pmid,
            sentence_number + offset
        )

        if key in ner_by_pmid_sentence.index:
            parts.append(
                ner_by_pmid_sentence.loc[key]
            )

    return " / ".join(parts)


relation_sample[
    "surrounding_context"
] = relation_sample.apply(
    surrounding_context,
    axis=1
)

relation_sample["expert_relation"] = ""
relation_sample["expert_correct"] = ""
relation_sample["expert_comments"] = ""

relation_sample[
    "review_instruction"
] = (
    "Read evidence_sentence (and surrounding_context if needed). "
    "Decide the correct relation for the virus-host pair independently. "
    "Enter the judgement in expert_relation (infection / resistance / "
    "unknown), yes/no in expert_correct against relation_type, and "
    "reasoning in expert_comments."
)


relation_columns = [
    "PMID",
    "sentence_number",
    "evidence_sentence",
    "surrounding_context",
    "virus",
    "host",
    "relation_type",
    "confidence",
    "matched_keywords",
    "reason",
    "expert_relation",
    "expert_correct",
    "expert_comments",
    "review_instruction",
]

relation_sample = (
    relation_sample[
        relation_columns
    ]
    .sample(
        frac=1,
        random_state=RANDOM_SEED
    )
    .reset_index(drop=True)
)

relation_sample.to_csv(
    RELATION_OUTPUT_PATH,
    index=False
)

print(
    f"\nRelation sample size: "
    f"{len(relation_sample)}"
)

print(
    relation_sample[
        "relation_type"
    ].value_counts()
)

print(
    f"Saved: {RELATION_OUTPUT_PATH}"
)


print(
    "\n=== Building NER sample ==="
)

ner_df = ner_df.copy()

ner_df["total_entities"] = (
    ner_df["virus_count"]
    + ner_df["host_count"]
)

bucket_targets = {

    "no_entities": (
        ner_df["total_entities"] == 0,
        NER_SAMPLE_SIZE // 5
    ),

    "one_entity": (
        ner_df["total_entities"] == 1,
        NER_SAMPLE_SIZE // 5
    ),

    "two_entities": (
        ner_df["total_entities"] == 2,
        NER_SAMPLE_SIZE // 5
    ),

    "multi_entity": (
        ner_df["total_entities"] > 2,
        NER_SAMPLE_SIZE
        - 3 * (NER_SAMPLE_SIZE // 5)
    ),
}

ner_parts = []

for bucket_name, (mask, target) in bucket_targets.items():

    available = ner_df[mask]

    if len(available) == 0:
        continue

    n = min(
        target,
        len(available)
    )

    sampled = available.sample(
        n=n,
        random_state=RANDOM_SEED
    )

    ner_parts.append(sampled)


ner_sample = pd.concat(
    ner_parts,
    ignore_index=True
)

ner_sample["expert_virus_correct"] = ""
ner_sample["expert_host_correct"] = ""
ner_sample["expert_missed_entities"] = ""
ner_sample["expert_comments"] = ""

ner_sample[
    "review_instruction"
] = (
    "detected_viruses / detected_hosts are model output. "
    "Mark expert_virus_correct and expert_host_correct separately "
    "as yes/no/partial/n_a. Use n_a if there is no virus or host "
    "in the sentence. List missed entities in expert_missed_entities "
    "and explain anything useful in expert_comments."
)


ner_columns = [
    "PMID",
    "sentence_number",
    "sentence",
    "detected_viruses",
    "detected_hosts",
    "virus_count",
    "host_count",
    "expert_virus_correct",
    "expert_host_correct",
    "expert_missed_entities",
    "expert_comments",
    "review_instruction",
]

ner_sample = (
    ner_sample[
        ner_columns
    ]
    .sample(
        frac=1,
        random_state=RANDOM_SEED
    )
    .reset_index(drop=True)
)

ner_sample.to_csv(
    NER_OUTPUT_PATH,
    index=False
)

print(
    f"\nNER sample size: "
    f"{len(ner_sample)}"
)

print(
    f"Saved: {NER_OUTPUT_PATH}"
)


print("\n=== EXPERT REVIEW EXPORT COMPLETE ===")

print(
    f"\nRelation sample: "
    f"{RELATION_OUTPUT_PATH} "
    f"({len(relation_sample)} rows)"
)

print(
    f"NER sample: "
    f"{NER_OUTPUT_PATH} "
    f"({len(ner_sample)} rows)"
)

print(
    "\nBoth files contain model output only. "
    "The expert_* columns are left for independent review."
)
