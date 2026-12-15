import pandas as pd
import os

print("libraries loaded")

INPUT_PATH = (
    "outputs/tables/"
    "classified_relation_results.csv"
)

OUTPUT_PATH = (
    "outputs/tables/"
    "biological_pattern_summary.csv"
)

print("\nLoading dataset...")

df = pd.read_csv(INPUT_PATH)

print("Rows:", len(df))


print("\n=== Relation Distribution ===")

print(
    df["relation_type"]
    .value_counts()
)


print("\n=== Top Virus Host Relations ===")

relations = (
    df[
        df["relation_type"] != "unknown"
    ]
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

print(
    relations.head(10)
)


print("\n=== Resistance Signals ===")

resistance = (
    df[
        df["relation_type"] == "resistance"
    ]
    .groupby(
        [
            "virus",
            "host"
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

print(
    resistance.head(10)
)


summary = pd.concat(
    [
        relations.head(10)
        .assign(
            pattern="virus_host_relation"
        ),

        resistance.head(10)
        .assign(
            pattern="resistance_signal"
        )
    ],
    ignore_index=True
)
summary.to_csv(
    OUTPUT_PATH,
    index=False
)
print("\nSaved:")
print(OUTPUT_PATH)
