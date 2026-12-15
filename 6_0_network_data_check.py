import os
import pandas as pd

print("libraries loaded")

DATA_PATH = (
    "outputs/tables/"
    "classified_relation_results.csv"
)

print("\nchecking file...")
print("loading:", DATA_PATH)


if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("something went wrong - dataset missing")


df = pd.read_csv(DATA_PATH)


print("\nloaded!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


print("\ncolumns:")
print(df.columns.tolist())


print("\n=== First rows ===")

print(df.head())


print("\n=== Missing values ===")

print(df.isnull().sum())


before = len(df)


df = df.dropna(
    subset=[
        "virus",
        "host",
        "relation_type",
    ]
)


after = len(df)


print("\nremoved rows:", before - after)


print("\n=== Entity stats ===")


virus_count = df["virus"].nunique()
host_count = df["host"].nunique()


print("Unique viruses:", virus_count)
print("Unique hosts:", host_count)


print("\nviruses:")
print(
    sorted(
        df["virus"].unique()
    )
)


print("\nhosts:")
print(
    sorted(
        df["host"].unique()
    )
)


print("\n=== Top viruses ===")

print(
    df["virus"]
    .value_counts()
    .head(10)
)


print("\n=== Top hosts ===")

print(
    df["host"]
    .value_counts()
    .head(10)
)


print("\n=== Relation counts ===")

print(
    df["relation_type"]
    .value_counts()
)

print("\n=== Duplicate check ===")

dupes = df.duplicated(
    subset=[
        "virus",
        "host",
        "relation_type",
    ]
).sum()

print(
    "Duplicate relations:",
    dupes
)

print("\ncreating network dataset...")


network_df = (
    df[
        df["relation_type"] != "unknown"
    ]
    .groupby(
        [
            "virus",
            "host",
            "relation_type",
        ]
    )
    .size()
    .reset_index(
        name="evidence_count"
    )
)

print("\n=== Network Dataset ===")

print(network_df.head())


print(
    "\nNetwork edges:",
    len(network_df)
)


print(
    "Network viruses:",
    network_df["virus"].nunique()
)


print(
    "Network hosts:",
    network_df["host"].nunique()
)
OUTPUT_PATH = (
    "outputs/tables/"
    "network_ready_dataset.csv"
)
network_df.to_csv(
    OUTPUT_PATH,
    index=False,
)
print("\nnetwork dataset saved")
print(OUTPUT_PATH)
