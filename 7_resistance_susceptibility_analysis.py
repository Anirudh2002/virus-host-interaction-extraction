import pandas as pd
import os

print("libraries loaded")

OUT = "outputs/tables"
os.makedirs(OUT, exist_ok=True)

INPUT_PATH = "outputs/tables/classified_relation_results.csv"

print("\nLoading:", INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


print("\n=== Relation Distribution ===")
print(df["relation_type"].value_counts())

res = df[df["relation_type"] == "resistance"].copy()

print("\n=== Signal Counts ===")
print("Resistance interactions:", len(res))


res.to_csv(
    f"{OUT}/resistance_interactions.csv",
    index=False
)


print("\n=== Top Resistance Interactions ===")

if len(res) > 0:

    top_res = (
        res.groupby(["virus", "host"])
        .size()
        .reset_index(name="evidence_count")
        .sort_values(
            ["evidence_count", "virus", "host"],
            ascending=[False, True, True]
        )
    )

    print(top_res.head(15))

    top_res.to_csv(
        f"{OUT}/top_resistance_pairs.csv",
        index=False
    )

else:
    print("hmm no resistance interactions found")


print("\n=== Virus Resistance Summary ===")

virus_res = (
    res.groupby("virus")
    .size()
    .reset_index(name="resistance_count")
    .sort_values(
        ["resistance_count", "virus"],
        ascending=[False, True]
    )
)

print(virus_res.head(10))

virus_res.to_csv(
    f"{OUT}/virus_resistance_summary.csv",
    index=False
)


print("\n=== Host Resistance Summary ===")

host_res = (
    res.groupby("host")
    .size()
    .reset_index(name="resistance_count")
    .sort_values(
        ["resistance_count", "host"],
        ascending=[False, True]
    )
)

print(host_res.head(10))

host_res.to_csv(
    f"{OUT}/host_resistance_summary.csv",
    index=False
)


summary = pd.DataFrame({
    "category": ["Resistance"],
    "count": [len(res)]
})

summary.to_csv(
    f"{OUT}/resistance_summary.csv",
    index=False
)


print("\ndone!")

print(
    """
Saved files:

outputs/tables/

- resistance_interactions.csv
- top_resistance_pairs.csv
- virus_resistance_summary.csv
- host_resistance_summary.csv
- resistance_summary.csv
"""
)
