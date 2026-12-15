import os
import ast
import pandas as pd
print("libraries loaded")

INPUT_PATH = (
    "outputs/tables/"
    "4_5_sentence_level_ner_review.csv"
)

OUTPUT_PATH = (
    "outputs/tables/"
    "relation_extraction_dataset.csv"
)
os.makedirs(
    "outputs/tables",
    exist_ok=True
)

print("\nLoading sentence-level NER output...")
print("Input:", INPUT_PATH)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded")
print("Rows:", len(df))

print("\nColumns:")
print(df.columns.tolist())


required_columns = [
    "PMID",
    "sentence_number",
    "sentence",
    "detected_viruses",
    "detected_hosts"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )

print("\nAll required columns found.")


def restore_list(value):

    if pd.isna(value):
        return []

    if isinstance(value, list):
        items = value

    else:

        text = str(value).strip()

        if not text:
            return []

        try:

            result = ast.literal_eval(text)

            if isinstance(result, list):
                items = result

            else:
                items = [text]

        except Exception:

            items = [text]

    final_items = []

    for item in items:

        item = str(item).strip()

        if not item:
            continue
        parts = item.split(";")

        for part in parts:

            part = part.strip().lower()

            if part:
                final_items.append(part)

    return final_items


df["detected_viruses"] = (
    df["detected_viruses"]
    .apply(restore_list)
)

df["detected_hosts"] = (
    df["detected_hosts"]
    .apply(restore_list)
)

print("\nEntity lists restored.")


def clean_entities(items):

    cleaned = []

    for item in items:

        item = str(item).strip().lower()

        if not item:
            continue

        if item not in cleaned:
            cleaned.append(item)

    return cleaned


df["detected_viruses"] = (
    df["detected_viruses"]
    .apply(clean_entities)
)

df["detected_hosts"] = (
    df["detected_hosts"]
    .apply(clean_entities)
)
print("\n=== ENTITY FORMAT CHECK ===")

multi_virus_rows = df[
    df["detected_viruses"].apply(len) > 1
]

multi_host_rows = df[
    df["detected_hosts"].apply(len) > 1
]

print(
    "Sentences containing multiple viruses:",
    len(multi_virus_rows)
)

print(
    "Sentences containing multiple hosts:",
    len(multi_host_rows)
)

print("\nExample restored entity lists:")

example_rows = df[
    (
        df["detected_viruses"].apply(len) > 1
    )
    |
    (
        df["detected_hosts"].apply(len) > 1
    )
].head(5)

for _, row in example_rows.iterrows():

    print("\nPMID:", row["PMID"])

    print(
        "Viruses:",
        row["detected_viruses"]
    )

    print(
        "Hosts:",
        row["detected_hosts"]
    )


relation_records = []

print(
    "\nCreating sentence-level relation candidates..."
)

for index, row in df.iterrows():

    viruses = row["detected_viruses"]
    hosts = row["detected_hosts"]

    if not viruses or not hosts:
        continue

    sentence = str(
        row["sentence"]
    ).strip()

    if not sentence:
        continue

    sentence_number = row["sentence_number"]

    is_multi_entity_sentence = (
        len(viruses) > 1
        or len(hosts) > 1
    )

    for virus in viruses:

        for host in hosts:

            relation_records.append({

                "PMID": row["PMID"],

                "sentence_number":
                    sentence_number,

                "evidence_sentence":
                    sentence,

                "virus":
                    virus,

                "host":
                    host,

                "relation_candidate":
                    1,

                "is_multi_entity_sentence":
                    is_multi_entity_sentence
            })

    if (index + 1) % 500 == 0:

        print(
            "Processed sentences:",
            index + 1,
            "/",
            len(df)
        )


relation_df = pd.DataFrame(
    relation_records
)


if not relation_df.empty:

    relation_df = (
        relation_df
        .drop_duplicates(
            subset=[
                "PMID",
                "sentence_number",
                "virus",
                "host"
            ]
        )
        .reset_index(drop=True)
    )

print("\n=== SENTENCE-LEVEL RELATION DATASET ===")
print(
    "NER sentences analysed:",
    len(df)
)
print(
    "Relation candidates:",
    len(relation_df)
)

if not relation_df.empty:
    print(
        "\nUnique PMIDs:",
        relation_df["PMID"].nunique()
    )

    print(
        "Unique virus entities:",
        relation_df["virus"].nunique()
    )
    print(
        "Unique host entities:",
        relation_df["host"].nunique()
    )
    print("\nCandidate examples:")
    print(
        relation_df.head(10).to_string(
            index=False
        )
    )
else:
    print(
        "\nWARNING: No relation candidates were generated."
    )
relation_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n=== SAVED ===")
print(
    OUTPUT_PATH
)
print("\nImportant:")
print(
    "Each row represents one virus-host "
    "candidate pair."
)
print(
    "These are candidate virus-host pairs only."
)
print(
    "They are NOT treated as confirmed "
    "biological relations."
)
print(
    "The evidence_sentence column contains "
    "the text that must be inspected for "
    "relation classification."
)
