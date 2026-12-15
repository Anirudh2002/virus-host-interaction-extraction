import os
import re
import pandas as pd
from transformers import pipeline
print("libraries loaded")

DATA_PATH = (
    "data/processed/"
    "cleaned_virus_host_dataset.csv"
)

OUTPUT_PATH = (
    "outputs/tables/"
    "4_10_sentence_level_ner_review.csv"
)
MODEL_NAME = "d4data/biomedical-ner-all"
SAMPLE_SIZE = 300
os.makedirs(
    "outputs/tables",
    exist_ok=True
)
print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print(
    f"Rows available: {len(df)}"
)

if "abstract" not in df.columns:
    raise ValueError(
        "The dataset does not contain an 'abstract' column."
    )

sample_size = min(
    SAMPLE_SIZE,
    len(df)
)

test_df = (
    df.sample(
        sample_size,
        random_state=42
    )
    .reset_index(drop=True)
)

print(
    f"Abstracts selected for NER review: "
    f"{len(test_df)}"
)
def split_sentences(text):

    text = str(text)

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    if not text:
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


print("\nLoading biomedical NER model...")

ner = pipeline(
    "ner",
    model=MODEL_NAME,
    aggregation_strategy="simple"
)

print(
    f"Model loaded: {MODEL_NAME}"
)
def clean_entity_text(text):
    text = str(text)

    text = text.replace(
        "##",
        ""
    )
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def classify_entity_label(label):

    label = str(label).upper()

    if any(
        keyword in label
        for keyword in [
            "VIRUS",
            "VIRAL",
            "ORGANISM"
        ]
    ):

        return "possible_virus_or_organism"

    if any(
        keyword in label
        for keyword in [
            "SPECIES",
            "ANIMAL",
            "CELL",
            "TISSUE"
        ]
    ):

        return "possible_host_or_biological_entity"

    return "other_biomedical_entity"


print(
    "\nRunning sentence-level NER..."
)

review_rows = []


for abstract_index, row in test_df.iterrows():

    abstract = str(
        row["abstract"]
    )

    sentences = split_sentences(
        abstract
    )

    for sentence_number, sentence in enumerate(
        sentences,
        start=1
    ):

        if not sentence:
            continue

        try:

            entities = ner(
                sentence
            )

        except Exception as error:

            print(
                "\nNER error:"
            )

            print(
                error
            )

            continue

        if len(entities) == 0:

            review_rows.append({

                "source_row":
                    abstract_index,

                "PMID":
                    row.get(
                        "PMID",
                        ""
                    ),

                "sentence_number":
                    sentence_number,

                "sentence":
                    sentence,

                "entity":
                    "",

                "model_label":
                    "",

                "entity_category":
                    "",

                "model_score":
                    "",

                "expert_entity_type":
                    "",

                "expert_correct":
                    "",

                "expert_comments":
                    ""
            })

            continue
        for entity in entities:
            entity_text = clean_entity_text(
                entity.get(
                    "word",
                    ""
                )
            )
            model_label = entity.get(
                "entity_group",
                entity.get(
                    "label",
                    ""
                )
            )
            score = entity.get(
                "score",
                None
            )
            if score is not None:

                score = round(
                    float(score),
                    4
                )

            entity_category = classify_entity_label(
                model_label
            )

            review_rows.append({

                "source_row":
                    abstract_index,

                "PMID":
                    row.get(
                        "PMID",
                        ""
                    ),
                "sentence_number":
                    sentence_number,

                "sentence":
                    sentence,

                "entity":
                    entity_text,

                "model_label":
                    model_label,

                "entity_category":
                    entity_category,

                "model_score":
                    score,

                "expert_entity_type":
                    "",

                "expert_correct":
                    "",

                "expert_comments":
                    ""
            })
    if (
        (abstract_index + 1) % 25 == 0
    ):
        print(
            f"Processed abstracts: "
            f"{abstract_index + 1}/"
            f"{len(test_df)}"
        )
review_df = pd.DataFrame(
    review_rows
)


print("\n=== SENTENCE-LEVEL NER RESULTS ===")

print(
    f"Abstracts analysed: "
    f"{len(test_df)}"
)

print(
    f"Sentences/entities recorded: "
    f"{len(review_df)}"
)


review_df[
    "expert_entity_type"
] = review_df[
    "expert_entity_type"
].astype(str)

review_df[
    "expert_correct"
] = review_df[
    "expert_correct"
].astype(str)

review_df[
    "expert_comments"
] = review_df[
    "expert_comments"
].astype(str)

review_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print(
    "\ndone!"
)

print(
    "Expert NER review file saved:"
)

print(
    OUTPUT_PATH
)

print("\n=== IMPORTANT ===")

print(
    "This file does NOT calculate NER precision,"
    " recall or F1."
)

print(
    "The existing virus/host fields in the source"
    "dataset are not treated as gold-standard labels."
)

print(
    "The output contains sentence-level model"
    "predictions so that they can be manually"
    "checked by an expert."
)

print(
    "\nSuggested expert values for"
    "'expert_entity_type':"
)

print("virus")
print("host")
print("other")
print("not_an_entity")

print(
    "\nFor 'expert_correct', use:"
)

print("yes")
print("no")

print(
    "\nUse 'expert_comments' for questionable detections."
)

print(
    "\nNo source dataset label is assumed to be"
    "a gold-standard annotation."
)