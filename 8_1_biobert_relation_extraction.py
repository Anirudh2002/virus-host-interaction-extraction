import json
import os
import re
import random
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import yaml

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

from datasets import Dataset


CONFIG_PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "configs/relation_extraction_biobert.yaml"
)

with open(CONFIG_PATH) as config_file:
    CONFIG = yaml.safe_load(config_file)

_IS_DEFAULT_CONFIG = (
    CONFIG_PATH == "configs/relation_extraction_biobert.yaml"
)

_CONFIG_TAG = (
    os.path.splitext(os.path.basename(CONFIG_PATH))[0]
    .replace("relation_extraction_", "")
)

WEAK_LABELS_FILE = (
    "outputs/tables/"
    "classified_relation_results.csv"
)

ABSTRACTS_FILE = (
    "data/processed/"
    "cleaned_virus_host_dataset.csv"
)

MODEL_NAME = CONFIG["model"]["name"]

MODEL_OUTPUT = (
    "outputs/8_1_biobert_relation_model"
    if _IS_DEFAULT_CONFIG
    else f"outputs/8_1_relation_model_{_CONFIG_TAG}"
)

RESULTS_FILE = (
    "outputs/tables/8_1_relation_results.csv"
    if _IS_DEFAULT_CONFIG
    else f"outputs/tables/8_1_relation_results_{_CONFIG_TAG}.csv"
)

EXPERT_FILE = (
    "outputs/tables/8_1_expert_review.csv"
    if _IS_DEFAULT_CONFIG
    else f"outputs/tables/8_1_expert_review_{_CONFIG_TAG}.csv"
)

RUN_TIMESTAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%SZ")

RUN_DIR = os.path.join(
    "runs",
    RUN_TIMESTAMP
)


SEED = CONFIG["seed"]
MAX_LENGTH = CONFIG["model"]["max_length"]
WINDOW_SIZE = CONFIG["context_window_sentences"]
RELATIONS = CONFIG["relations"]
TEST_SIZE = CONFIG["split"]["test_size"]

RESISTANCE_OVERSAMPLE_MULTIPLIER = (
    CONFIG["class_balancing"][
        "resistance_oversample_multiplier"
    ]
)

EXTRA_RESISTANCE_WEIGHT_MULTIPLIER = (
    CONFIG["class_balancing"].get(
        "extra_resistance_weight_multiplier",
        1.0
    )
)

label_to_id = {
    label: i
    for i, label in enumerate(RELATIONS)
}

id_to_label = {
    i: label
    for label, i in label_to_id.items()
}


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("libraries loaded")
print(f"config: {CONFIG_PATH}")
print(f"run dir: {RUN_DIR}")


print("\n=== LOADING RELATION DATA ===")

relation_df = pd.read_csv(
    WEAK_LABELS_FILE
)

print(
    f"Sentence-level candidate rows: "
    f"{len(relation_df)}"
)

relation_df = (
    relation_df
    .sort_values(
        "confidence",
        ascending=False
    )
    .drop_duplicates(
        subset=[
            "PMID",
            "virus",
            "host"
        ],
        keep="first"
    )
)

print(
    f"Unique (PMID, virus, host) pairs: "
    f"{len(relation_df)}"
)

abstracts = (
    pd.read_csv(ABSTRACTS_FILE)[
        ["PMID", "abstract"]
    ]
    .dropna(
        subset=["abstract"]
    )
    .drop_duplicates(
        subset=["PMID"]
    )
)

relation_df = relation_df.merge(
    abstracts,
    on="PMID",
    how="inner"
)

print(
    f"Rows after joining abstract text: "
    f"{len(relation_df)}"
)
print(
    f"Columns: {len(relation_df.columns)}"
)

required_columns = [
    "virus",
    "host",
    "PMID",
    "abstract",
    "relation_type"
]

for column in required_columns:
    if column not in relation_df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )

print("all required columns found")


print("\n=== CLEANING DATA ===")

relation_df = (
    relation_df
    .dropna(
        subset=required_columns
    )
    .copy()
)

relation_df["virus"] = (
    relation_df["virus"]
    .astype(str)
    .str.lower()
    .str.strip()
)

relation_df["host"] = (
    relation_df["host"]
    .astype(str)
    .str.lower()
    .str.strip()
)

relation_df["abstract"] = (
    relation_df["abstract"]
    .astype(str)
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)

relation_df["relation_type"] = (
    relation_df["relation_type"]
    .astype(str)
    .str.lower()
    .str.strip()
)

relation_df["PMID"] = (
    relation_df["PMID"]
    .astype(str)
    .str.strip()
)

relation_df = relation_df[
    relation_df["relation_type"].isin(
        RELATIONS
    )
].copy()

print("\nSource relation distribution:")
print(
    relation_df[
        "relation_type"
    ].value_counts()
)


print("\n=== PREPARING ENTITY VARIANTS ===")


def normalise_name(name):
    name = str(name).lower().strip()

    return re.sub(
        r"\s+",
        " ",
        name
    )


def make_virus_variants(name):

    name = normalise_name(name)

    variants = {name}

    if name.endswith(" virus"):
        variants.add(
            name[:-6].strip()
        )

    variants.add(
        name.replace("-", " ")
    )

    variants.add(
        name.replace(" ", "-")
    )

    return {
        value
        for value in variants
        if len(value) > 2
    }


def make_host_variants(name):

    name = normalise_name(name)

    variants = {name}

    host_aliases = {

        "homo sapiens": [
            "human",
            "humans",
            "human being",
            "human beings"
        ],

        "bos taurus": [
            "cattle",
            "cow",
            "cows",
            "bovine"
        ],

        "ovis aries": [
            "sheep",
            "ovine"
        ],

        "capra hircus": [
            "goat",
            "goats",
            "caprine"
        ],

        "gallus gallus": [
            "chicken",
            "chickens",
            "poultry"
        ],

        "oryctolagus cuniculus": [
            "rabbit",
            "rabbits"
        ],

        "equus caballus": [
            "horse",
            "horses",
            "equine"
        ],

        "mus musculus": [
            "mouse",
            "mice"
        ],

        "macaca fascicularis": [
            "cynomolgus monkey",
            "cynomolgus monkeys"
        ],

        "macaca mulatta": [
            "rhesus monkey",
            "rhesus monkeys",
            "rhesus macaque",
            "rhesus macaques"
        ],

        "felis catus": [
            "cat",
            "cats",
            "feline"
        ],

        "sus scrofa": [
            "pig",
            "pigs",
            "swine"
        ],

        "rattus norvegicus": [
            "rat",
            "rats"
        ],

        "sciurus vulgaris": [
            "squirrel",
            "squirrels"
        ],

        "procyon lotor": [
            "raccoon",
            "raccoons"
        ]
    }

    if name in host_aliases:
        variants.update(
            host_aliases[name]
        )

    return {
        value
        for value in variants
        if len(value) > 2
    }


virus_variants = {}
host_variants = {}

for virus in relation_df["virus"].unique():
    virus_variants[virus] = make_virus_variants(
        virus
    )

for host in relation_df["host"].unique():
    host_variants[host] = make_host_variants(
        host
    )

print(
    f"Virus names: {len(virus_variants)}"
)
print(
    f"Host names: {len(host_variants)}"
)


def split_sentences(text):

    text = re.sub(
        r"\s+",
        " ",
        str(text)
    ).strip()

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text
    )

    return [
        s.strip()
        for s in sentences
        if s.strip()
    ]


def mask_variant_matches(text, variants):

    masked = text

    for variant in sorted(
        variants,
        key=len,
        reverse=True
    ):

        pattern = (
            r"(?<![a-z])"
            + re.escape(variant)
            + r"(?![a-z])"
        )

        masked = re.sub(
            pattern,
            lambda match: "\0" * len(
                match.group()
            ),
            masked,
            flags=re.IGNORECASE
        )

    return masked


def contains_entity(
    sentence,
    variants,
    exclude_variants=None
):

    sentence = normalise_name(
        sentence
    )

    if exclude_variants:
        sentence = mask_variant_matches(
            sentence,
            exclude_variants
        )

    for variant in sorted(
        variants,
        key=len,
        reverse=True
    ):

        pattern = (
            r"(?<![a-z])"
            + re.escape(variant)
            + r"(?![a-z])"
        )

        if re.search(
            pattern,
            sentence,
            flags=re.IGNORECASE
        ):
            return True

    return False


def find_entity_sentences(
    sentences,
    variants,
    exclude_variants=None
):

    positions = []

    for i, sentence in enumerate(sentences):

        if contains_entity(
            sentence,
            variants,
            exclude_variants=exclude_variants
        ):
            positions.append(i)

    return positions


print("\n=== CREATING RELATION CONTEXTS ===")

candidate_examples = []

for _, row in relation_df.iterrows():

    sentences = split_sentences(
        row["abstract"]
    )

    virus_name = row["virus"]
    host_name = row["host"]

    virus_positions = find_entity_sentences(
        sentences,
        virus_variants[virus_name]
    )

    host_positions = find_entity_sentences(
        sentences,
        host_variants[host_name],
        exclude_variants=virus_variants[
            virus_name
        ]
    )

    if (
        len(virus_positions) == 0
        or len(host_positions) == 0
    ):
        continue

    closest_pair = None
    closest_distance = None

    for virus_position in virus_positions:

        for host_position in host_positions:

            distance = abs(
                virus_position
                - host_position
            )

            if (
                closest_distance is None
                or distance < closest_distance
            ):

                closest_distance = distance

                closest_pair = (
                    virus_position,
                    host_position
                )

    virus_position, host_position = closest_pair

    start_position = max(
        0,
        min(
            virus_position,
            host_position
        ) - WINDOW_SIZE
    )

    end_position = min(
        len(sentences),
        max(
            virus_position,
            host_position
        ) + WINDOW_SIZE + 1
    )

    selected_sentences = sentences[
        start_position:end_position
    ]

    context = " ".join(
        selected_sentences
    )

    if virus_position == host_position:
        sentence_number = str(
            virus_position + 1
        )
    else:
        sentence_number = (
            f"{virus_position + 1}-"
            f"{host_position + 1}"
        )

    candidate_examples.append({

        "PMID": row["PMID"],
        "virus": virus_name,
        "host": host_name,
        "sentence_number": sentence_number,
        "context": context,
        "relation_type": row["relation_type"]
    })


candidate_examples = pd.DataFrame(
    candidate_examples
)

print(
    f"\nContexts found: "
    f"{len(candidate_examples)}"
)

if len(candidate_examples) == 0:
    raise ValueError(
        "No candidate contexts were found."
    )


candidate_examples = (
    candidate_examples
    .drop_duplicates(
        subset=[
            "PMID",
            "virus",
            "host",
            "context",
            "relation_type"
        ]
    )
    .reset_index(drop=True)
)

print(
    f"Unique labelled contexts: "
    f"{len(candidate_examples)}"
)


print("\n=== ADDING ENTITY MARKERS ===")


def mark_entities(text, virus, host):

    text = str(text)

    host_search_text = mask_variant_matches(
        text,
        virus_variants[virus]
    )

    host_variants_list = sorted(
        host_variants[host],
        key=len,
        reverse=True
    )

    host_marked = False

    for variant in host_variants_list:

        pattern = (
            r"(?<![a-z])"
            + re.escape(variant)
            + r"(?![a-z])"
        )

        match = re.search(
            pattern,
            host_search_text,
            flags=re.IGNORECASE
        )

        if match:

            replacement = (
                "[HOST] "
                + match.group()
                + " [/HOST]"
            )

            text = (
                text[:match.start()]
                + replacement
                + text[match.end():]
            )

            host_marked = True
            break

    virus_variants_list = sorted(
        virus_variants[virus],
        key=len,
        reverse=True
    )

    virus_marked = False

    for variant in virus_variants_list:

        pattern = (
            r"(?<![a-z])"
            + re.escape(variant)
            + r"(?![a-z])"
        )

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            replacement = (
                "[VIRUS] "
                + match.group()
                + " [/VIRUS]"
            )

            text = (
                text[:match.start()]
                + replacement
                + text[match.end():]
            )

            virus_marked = True
            break

    return (
        text,
        virus_marked,
        host_marked
    )


marked_results = candidate_examples.apply(
    lambda row: mark_entities(
        row["context"],
        row["virus"],
        row["host"]
    ),
    axis=1
)

candidate_examples["text"] = (
    marked_results.apply(
        lambda x: x[0]
    )
)

candidate_examples["virus_marked"] = (
    marked_results.apply(
        lambda x: x[1]
    )
)

candidate_examples["host_marked"] = (
    marked_results.apply(
        lambda x: x[2]
    )
)

candidate_examples = candidate_examples[
    candidate_examples["virus_marked"]
    &
    candidate_examples["host_marked"]
].copy()

candidate_examples = (
    candidate_examples
    .reset_index(drop=True)
)

print(
    f"Contexts with both entities marked: "
    f"{len(candidate_examples)}"
)

if len(candidate_examples) == 0:
    raise ValueError(
        "No contexts contained both "
        "marked virus and host entities."
    )


print("\n=== CREATING UNKNOWN EXAMPLES ===")

unknown_examples = []

all_hosts = list(
    host_variants.keys()
)

labelled_pairs = set(
    zip(
        candidate_examples["virus"],
        candidate_examples["host"]
    )
)

for _, row in candidate_examples.iterrows():

    context = row["context"]
    possible_other_hosts = []

    for host in all_hosts:

        if host == row["host"]:
            continue

        if (
            row["virus"],
            host
        ) in labelled_pairs:
            continue

        if contains_entity(
            context,
            host_variants[host],
            exclude_variants=virus_variants[
                row["virus"]
            ]
        ):
            possible_other_hosts.append(
                host
            )

    if len(possible_other_hosts) == 0:
        continue

    other_host = sorted(
        possible_other_hosts
    )[0]

    unknown_examples.append({

        "PMID": row["PMID"],
        "virus": row["virus"],
        "host": other_host,
        "sentence_number": row["sentence_number"],
        "context": context,
        "relation_type": "unknown"
    })


unknown_examples = pd.DataFrame(
    unknown_examples
)

if len(unknown_examples) > 0:

    marked_unknown = unknown_examples.apply(
        lambda row: mark_entities(
            row["context"],
            row["virus"],
            row["host"]
        ),
        axis=1
    )

    unknown_examples["text"] = (
        marked_unknown.apply(
            lambda x: x[0]
        )
    )

    unknown_examples["virus_marked"] = (
        marked_unknown.apply(
            lambda x: x[1]
        )
    )

    unknown_examples["host_marked"] = (
        marked_unknown.apply(
            lambda x: x[2]
        )
    )

    unknown_examples = (
        unknown_examples[
            unknown_examples["virus_marked"]
            &
            unknown_examples["host_marked"]
        ]
        .copy()
    )

print(
    f"UNKNOWN examples created: "
    f"{len(unknown_examples)}"
)


if len(unknown_examples) > 0:

    model_data = pd.concat(
        [
            candidate_examples,
            unknown_examples
        ],
        ignore_index=True
    )

else:
    model_data = candidate_examples.copy()

model_data = (
    model_data
    .drop_duplicates(
        subset=[
            "PMID",
            "virus",
            "host",
            "context",
            "relation_type"
        ]
    )
    .reset_index(drop=True)
)


print("\n=== DATASET DIAGNOSTICS ===")

print(
    f"\nTotal examples: {len(model_data)}"
)

print(
    f"Unique PMIDs: "
    f"{model_data['PMID'].nunique()}"
)

print(
    f"Unique virus-host pairs: "
    f"{model_data[['virus', 'host']].drop_duplicates().shape[0]}"
)

print("\nRelation distribution:")
print(
    model_data[
        "relation_type"
    ].value_counts()
)

missing_relations = [
    relation
    for relation in RELATIONS
    if relation not in model_data[
        "relation_type"
    ].values
]

if missing_relations:

    print("\nWARNING:")
    print("Missing relation classes:")
    print(missing_relations)


if len(model_data) < 30:

    raise ValueError(
        "\nToo few examples for relation training.\n"
        f"Only {len(model_data)} examples were created.\n"
        "More labelled sentence-level examples are required."
    )


print("\n=== SAMPLE TRAINING EXAMPLES ===")

sample_size = min(
    20,
    len(model_data)
)

sample_data = model_data.sample(
    sample_size,
    random_state=SEED
)

for _, row in sample_data.iterrows():

    print(
        "\n------------------------------------------"
    )
    print(
        f"PMID: {row['PMID']}"
    )
    print(
        f"Virus: {row['virus']}"
    )
    print(
        f"Host: {row['host']}"
    )
    print(
        f"Relation: {row['relation_type']}"
    )
    print(
        f"Sentence: {row['sentence_number']}"
    )
    print("Text:")
    print(
        row["text"][:1000]
    )


print("\n=== PAPER-LEVEL TRAIN / VALIDATION SPLIT ===")

pmids = (
    model_data["PMID"]
    .astype(str)
    .drop_duplicates()
    .tolist()
)

print(
    f"Unique papers available: "
    f"{len(pmids)}"
)

if len(pmids) < 5:
    raise ValueError(
        "Too few papers for a paper-level split."
    )

resistance_pmids = set(
    model_data.loc[
        model_data["relation_type"] == "resistance",
        "PMID"
    ].astype(str)
)

has_resistance = [
    pmid in resistance_pmids
    for pmid in pmids
]

print(
    f"Papers containing >=1 resistance example: "
    f"{sum(has_resistance)} / {len(pmids)}"
)

train_pmids, validation_pmids = train_test_split(
    pmids,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=has_resistance
)

train_data = model_data[
    model_data["PMID"]
    .astype(str)
    .isin(train_pmids)
].copy()

validation_data = model_data[
    model_data["PMID"]
    .astype(str)
    .isin(validation_pmids)
].copy()

print(
    f"Training examples (before resistance oversampling): "
    f"{len(train_data)}"
)

resistance_train_rows = train_data[
    train_data["relation_type"] == "resistance"
]

if (
    RESISTANCE_OVERSAMPLE_MULTIPLIER > 1
    and len(resistance_train_rows) > 0
):

    extra_copies = pd.concat(
        [resistance_train_rows]
        * (RESISTANCE_OVERSAMPLE_MULTIPLIER - 1),
        ignore_index=True
    )

    train_data = (
        pd.concat(
            [
                train_data,
                extra_copies
            ],
            ignore_index=True
        )
        .sample(
            frac=1,
            random_state=SEED
        )
        .reset_index(drop=True)
    )

print(
    f"Resistance training rows oversampled "
    f"{RESISTANCE_OVERSAMPLE_MULTIPLIER}x: "
    f"{len(resistance_train_rows)} -> "
    f"{len(train_data[train_data['relation_type'] == 'resistance'])}"
)

print(
    f"Training examples (after resistance oversampling): "
    f"{len(train_data)}"
)

print(
    f"Validation examples: "
    f"{len(validation_data)}"
)

print(
    f"Training papers: {len(train_pmids)}"
)

print(
    f"Validation papers: {len(validation_pmids)}"
)


print(
    "\nValidation relation distribution:"
)

print(
    validation_data[
        "relation_type"
    ].value_counts()
)

missing_validation_relations = [
    relation
    for relation in RELATIONS
    if relation not in set(
        validation_data[
            "relation_type"
        ]
    )
]

if missing_validation_relations:

    print("\nWARNING:")
    print(
        "These classes are absent from validation:"
    )
    print(
        missing_validation_relations
    )


print("\n=== LOADING BIOBERT TOKENIZER ===")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


train_dataset = Dataset.from_pandas(
    train_data[
        [
            "text",
            "relation_type"
        ]
    ].copy(),
    preserve_index=False
)

validation_dataset = Dataset.from_pandas(
    validation_data[
        [
            "text",
            "relation_type"
        ]
    ].copy(),
    preserve_index=False
)


def tokenize_batch(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )


print("\nTokenising training data...")

train_dataset = train_dataset.map(
    tokenize_batch,
    batched=True
)

print("Tokenising validation data...")

validation_dataset = validation_dataset.map(
    tokenize_batch,
    batched=True
)


def add_label(example):

    example["labels"] = label_to_id[
        example["relation_type"]
    ]

    return example


train_dataset = train_dataset.map(
    add_label
)

validation_dataset = validation_dataset.map(
    add_label
)

if "relation_type" in train_dataset.column_names:
    train_dataset = (
        train_dataset
        .remove_columns(
            ["relation_type"]
        )
    )

if "relation_type" in validation_dataset.column_names:
    validation_dataset = (
        validation_dataset
        .remove_columns(
            ["relation_type"]
        )
    )

train_dataset.set_format("torch")
validation_dataset.set_format("torch")


print("\n=== LOADING BIOBERT ===")

model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        MODEL_NAME,
        num_labels=len(RELATIONS),
        id2label=id_to_label,
        label2id=label_to_id
    )
)


def compute_metrics(eval_prediction):

    logits = eval_prediction.predictions
    labels = eval_prediction.label_ids

    predictions = np.argmax(
        logits,
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


train_label_counts = (
    train_data["relation_type"]
    .value_counts()
)

class_weights = torch.tensor(
    [
        (
            len(train_data)
            / (
                len(RELATIONS)
                * train_label_counts.get(
                    label,
                    1
                )
            )
        )
        * (
            EXTRA_RESISTANCE_WEIGHT_MULTIPLIER
            if label == "resistance"
            else 1.0
        )
        for label in RELATIONS
    ],
    dtype=torch.float
)

print(
    "\nClass weights "
    "(inverse frequency, resistance extra multiplier="
    f"{EXTRA_RESISTANCE_WEIGHT_MULTIPLIER}x):"
)

for label, weight in zip(
    RELATIONS,
    class_weights.tolist()
):
    print(
        f"  {label}: {weight:.3f}"
    )


class WeightedTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        **kwargs
    ):

        labels = inputs.pop("labels")

        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(
            weight=class_weights.to(
                logits.device
            )
        )

        loss = loss_fct(
            logits.view(
                -1,
                len(RELATIONS)
            ),
            labels.view(-1)
        )

        return (
            (loss, outputs)
            if return_outputs
            else loss
        )


TRAINING_CONFIG = CONFIG["training"]

training_args = TrainingArguments(

    output_dir=MODEL_OUTPUT,

    num_train_epochs=(
        TRAINING_CONFIG[
            "num_train_epochs"
        ]
    ),

    per_device_train_batch_size=(
        TRAINING_CONFIG[
            "per_device_train_batch_size"
        ]
    ),

    per_device_eval_batch_size=(
        TRAINING_CONFIG[
            "per_device_eval_batch_size"
        ]
    ),

    learning_rate=(
        TRAINING_CONFIG[
            "learning_rate"
        ]
    ),

    weight_decay=(
        TRAINING_CONFIG[
            "weight_decay"
        ]
    ),

    eval_strategy=(
        TRAINING_CONFIG[
            "eval_strategy"
        ]
    ),

    save_strategy=(
        TRAINING_CONFIG[
            "save_strategy"
        ]
    ),

    load_best_model_at_end=True,

    metric_for_best_model=(
        TRAINING_CONFIG[
            "metric_for_best_model"
        ]
    ),

    greater_is_better=True,

    logging_steps=10,

    report_to="none",

    fp16=(
        TRAINING_CONFIG[
            "fp16"
        ]
    ),

    seed=SEED
)


print("\n=== TRAINING BIOBERT ===")

print("Training on the available hardware...")

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    compute_metrics=compute_metrics
)

trainer.train()


print("\n=== MODEL EVALUATION ===")

evaluation = trainer.evaluate()

print("\nEvaluation results:")

for key, value in evaluation.items():
    print(
        f"{key}: {value}"
    )


print(
    "\nGenerating validation predictions..."
)

prediction_output = trainer.predict(
    validation_dataset
)

logits = prediction_output.predictions

predicted_ids = np.argmax(
    logits,
    axis=1
)

predicted_labels = [
    id_to_label[prediction]
    for prediction in predicted_ids
]

actual_labels = (
    validation_data[
        "relation_type"
    ].tolist()
)


probabilities = torch.softmax(
    torch.tensor(logits),
    dim=1
).numpy()

confidence = probabilities.max(
    axis=1
)


validation_results = (
    validation_data
    .copy()
    .reset_index(drop=True)
)

validation_results[
    "predicted_relation"
] = predicted_labels

validation_results[
    "confidence"
] = np.round(
    confidence,
    3
)

validation_results[
    "correct"
] = (
    validation_results["relation_type"]
    ==
    validation_results["predicted_relation"]
)


accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

macro_f1 = f1_score(
    actual_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

print("\n=== RELATION EXTRACTION RESULTS ===")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print(
    f"Macro-F1: {macro_f1 * 100:.2f}%"
)

print("\nClassification report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=RELATIONS,
        zero_division=0
    )
)


print("\nConfusion matrix:")

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=RELATIONS
)

confusion = pd.DataFrame(
    cm,
    index=RELATIONS,
    columns=RELATIONS
)

print(confusion)

per_class_report = classification_report(
    actual_labels,
    predicted_labels,
    labels=RELATIONS,
    output_dict=True,
    zero_division=0
)


print(
    "\nPredicted relation distribution:"
)

print(
    pd.Series(
        predicted_labels
    ).value_counts()
)


os.makedirs(
    "outputs/tables",
    exist_ok=True
)

os.makedirs(
    MODEL_OUTPUT,
    exist_ok=True
)

os.makedirs(
    RUN_DIR,
    exist_ok=True
)


print(
    "\nCreating expert-review file..."
)

expert_review = validation_results[
    [
        "PMID",
        "virus",
        "host",
        "sentence_number",
        "context",
        "predicted_relation",
        "confidence"
    ]
].copy()

expert_review[
    "expert_relation"
] = ""

expert_review[
    "expert_correct"
] = ""

expert_review[
    "expert_comments"
] = ""


validation_results.to_csv(
    RESULTS_FILE,
    index=False
)


expert_review.to_csv(
    EXPERT_FILE,
    index=False
)


print(
    f"\nLogging run to {RUN_DIR}..."
)

with open(
    os.path.join(
        RUN_DIR,
        "config.yaml"
    ),
    "w"
) as run_config_file:

    yaml.safe_dump(
        CONFIG,
        run_config_file,
        sort_keys=False
    )

run_metrics = {

    "timestamp_utc":
        RUN_TIMESTAMP,

    "config_path":
        CONFIG_PATH,

    "model_name":
        MODEL_NAME,

    "seed":
        SEED,

    "dataset_size":
        len(model_data),

    "train_examples":
        len(train_data),

    "validation_examples":
        len(validation_data),

    "accuracy":
        accuracy,

    "macro_f1":
        macro_f1,

    "per_class_report":
        per_class_report,

    "confusion_matrix": {
        "labels":
            RELATIONS,

        "matrix":
            cm.tolist()
    }
}

with open(
    os.path.join(
        RUN_DIR,
        "metrics.json"
    ),
    "w"
) as run_metrics_file:

    json.dump(
        run_metrics,
        run_metrics_file,
        indent=2
    )

validation_results.to_csv(
    os.path.join(
        RUN_DIR,
        "predictions.csv"
    ),
    index=False
)


print(
    "\nSaving fine-tuned model..."
)

trainer.save_model(
    MODEL_OUTPUT
)

tokenizer.save_pretrained(
    MODEL_OUTPUT
)


print("\n=== DONE ===")

print("\nDataset summary:")

print(
    f"Total examples: {len(model_data)}"
)

print(
    f"Training examples: {len(train_data)}"
)

print(
    f"Validation examples: "
    f"{len(validation_data)}"
)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)

print(
    f"Macro-F1: {macro_f1 * 100:.2f}%"
)

print("\nModel saved to:")
print(MODEL_OUTPUT)

print("\nResults saved to:")
print(RESULTS_FILE)

print("\nExpert review saved to:")
print(EXPERT_FILE)

print("\nRun logged to:")
print(RUN_DIR)

print("\nIMPORTANT:")

print(
    "The source relation labels were used as "
    "automatically/distantly supervised labels."
)

print(
    "They should not be described as "
    "expert-validated gold-standard labels."
)

print(
    "Use the expert-review file for manual "
    "validation of the model predictions."
)
