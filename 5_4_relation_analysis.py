import os
import pandas as pd
print("libraries loaded")

INPUT_PATH = (
    "outputs/tables/"
    "classified_relation_results.csv"
)

OUTPUT_FOLDER = (
    "outputs/tables/"
)

print("\nLoading relation results...")
print(INPUT_PATH)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        "classified relation file missing"
    )

df = pd.read_csv(INPUT_PATH)

print("\nLoaded!")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nRelation distribution")
print(
    df["relation_type"]
    .value_counts()
)


known_df = df[
    df["relation_type"] != "unknown"
]

print("\nKnown relations:")
print(len(known_df))


interaction_summary = (
    known_df
    .groupby(
        [
            "virus",
            "host",
            "relation_type"
        ]
    )
    .size()
    .reset_index(
        name="evidence_count"
    )
    .sort_values(
        "evidence_count",
        ascending=False
    )
)

print("\nTop virus-host relations:")
print(
    interaction_summary.head(20)
)


summary_path = (
    OUTPUT_FOLDER +
    "virus_host_relation_summary.csv"
)

interaction_summary.to_csv(
    summary_path,
    index=False
)


example_path = (
    OUTPUT_FOLDER +
    "relation_examples.csv"
)

examples = (
    known_df
    .sort_values("relation_type")
    .groupby("relation_type")
    .head(5)
)

examples.to_csv(
    example_path,
    index=False
)

print("\n=== DONE ===")
print("Saved:")
print(summary_path)
print(example_path)
