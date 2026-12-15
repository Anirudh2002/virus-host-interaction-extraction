import os
import pandas as pd
print("libraries loaded")

INPUT_PATH = (
    "outputs/tables/"
    "classified_relation_results.csv"
)
FULL_OUTPUT_PATH = (
    "outputs/tables/"
    "relation_expert_review.csv"
)

SAMPLE_OUTPUT_PATH = (
    "outputs/tables/"
    "relation_expert_review_sample.csv"
)

os.makedirs("outputs/tables", exist_ok=True)

REVIEW_SAMPLE_SIZE = 600
RANDOM_SEED = 42


print("\nLoading classified relation results...")
print("Input:", INPUT_PATH)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("\nColumns:")
print(df.columns.tolist())

required_columns = [
    "PMID",
    "sentence_number",
    "virus",
    "host",
    "evidence_sentence",
    "relation_type",
    "confidence"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )

print("\nAll required columns found.")

if "expert_relation" not in df.columns:
    df["expert_relation"] = ""

if "expert_correct" not in df.columns:
    df["expert_correct"] = ""

if "expert_comments" not in df.columns:
    df["expert_comments"] = ""

df["review_instruction"] = (
    "Read evidence_sentence. "
    "Decide the biological relation between the listed "
    "virus and host. Enter one of: infection, resistance, unknown. "
    "Then enter yes/no in expert_correct and explain "
    "your decision in expert_comments."
)

preferred_columns = [
    "PMID",
    "sentence_number",
    "virus",
    "host",
    "evidence_sentence",
    "pair_context",
    "relation_type",
    "confidence",
    "matched_keywords",
    "reason",
    "expert_relation",
    "expert_correct",
    "expert_comments",
    "review_instruction"
]

ordered_columns = [
    col for col in preferred_columns
    if col in df.columns
]

remaining_columns = [
    col for col in df.columns
    if col not in ordered_columns
]

df = df[
    ordered_columns + remaining_columns
]

df.to_csv(
    FULL_OUTPUT_PATH,
    index=False
)

print("\n=== FULL EXPERT REVIEW DATASET ===")
print("Rows:", len(df))
print("Saved:", FULL_OUTPUT_PATH)
print("\n=== BASELINE DISTRIBUTION ===")
relation_counts = df["relation_type"].value_counts()
print(relation_counts)

print("\nCreating expert-review sample...")

print("\nAvailable cases by relation:")
print(relation_counts)
sample_parts = []

total_rows = len(df)

for relation, count in relation_counts.items():

    proportion = count / total_rows

    requested = round(
        proportion * REVIEW_SAMPLE_SIZE
    )
    requested = max(requested, 1)

    available = df[
        df["relation_type"] == relation
    ]

    sample_size = min(
        requested,
        len(available)
    )

    sampled = available.sample(
        n=sample_size,
        random_state=RANDOM_SEED
    )

    sample_parts.append(sampled)
review_sample = pd.concat(
    sample_parts,
    ignore_index=True
)

if len(review_sample) < REVIEW_SAMPLE_SIZE:

    remaining_needed = (
        REVIEW_SAMPLE_SIZE
        - len(review_sample)
    )    
    selected_keys = set(
        zip(
            review_sample["PMID"].astype(str),
            review_sample["sentence_number"].astype(str),
            review_sample["virus"].astype(str),
            review_sample["host"].astype(str)
        )
    )

    all_keys = (
        df["PMID"].astype(str)
        + "||"
        + df["sentence_number"].astype(str)
        + "||"
        + df["virus"].astype(str)
        + "||"
        + df["host"].astype(str)
    )

    remaining_mask = ~all_keys.isin(
        {
            "||".join(key)
            for key in selected_keys
        }
    )

    remaining_df = df[remaining_mask]

    if len(remaining_df) > 0:

        extra_n = min(
            remaining_needed,
            len(remaining_df)
        )

        extra = remaining_df.sample(
            n=extra_n,
            random_state=RANDOM_SEED
        )

        review_sample = pd.concat(
            [
                review_sample,
                extra
            ],
            ignore_index=True
        )

review_sample = (
    review_sample
    .sample(
        frac=1,
        random_state=RANDOM_SEED
    )
    .reset_index(drop=True)
)
review_sample.to_csv(
    SAMPLE_OUTPUT_PATH,
    index=False
)

print("\n=== EXPERT REVIEW SAMPLE ===")

print(
    "Requested sample size:",
    REVIEW_SAMPLE_SIZE
)

print(
    "Actual sample size:",
    len(review_sample)
)

print(
    "Saved:",
    SAMPLE_OUTPUT_PATH
)

print("\n=== REVIEW SAMPLE DISTRIBUTION ===")

print(
    review_sample["relation_type"]
    .value_counts()
)

print("\n=== EXPERT REVIEW FORMAT ===")

print("\nFor each row, check:")
print("1. evidence_sentence")
print("2. pair_context (if available)")
print("3. virus")
print("4. host")

print("\nThen fill in:")
print("expert_relation")

print("Allowed labels:")
print("infection")
print("resistance")
print("unknown")

print("\nexpert_correct:")
print("yes / no")

print("\nexpert_comments:")
print("Brief explanation of the decision.")

print("\n=== RELATION EXPERT REVIEW PREPARATION COMPLETE ===")

print("\nFull review file:")
print(FULL_OUTPUT_PATH)

print("\nManual review sample:")
print(SAMPLE_OUTPUT_PATH)

print("\nImportant:")
print("relation_type contains the baseline prediction.")
print("expert_relation must contain the independent expert judgement.")
print("Do NOT overwrite relation_type during annotation.")
print(
    "The expert labels will later be used to calculate "
    "precision, recall, F1-score and a confusion matrix."
)
