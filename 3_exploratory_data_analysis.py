import os

import matplotlib.pyplot as plt
import pandas as pd

print("libraries ready")

DATA_PATH = "data/processed/cleaned_virus_host_dataset.csv"
OUTPUT_FOLDER = "outputs/figures"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("dataset:", DATA_PATH)
print("saving figures to:", OUTPUT_FOLDER)
df = pd.read_csv(DATA_PATH)

print("\ndone!")
print(f"Rows    : {len(df)}")
print(f"Columns : {len(df.columns)}")

print("\n=== Dataset Summary ===\n")
print(f"Total records     : {len(df)}")
print(f"Unique viruses    : {df['virus'].nunique()}")
print(f"Unique hosts      : {df['host'].nunique()}")
print(f"Publication years : {df['year'].min()} - {df['year'].max()}")

virus_counts = df["virus"].value_counts().head(15)

plt.figure(figsize=(10, 7))

bars = virus_counts.sort_values().plot(kind="barh")

plt.xlabel("Number of Records")
plt.ylabel("Virus")
plt.title("Top 15 Most Frequently Studied Viruses")

for b in bars.patches:
    plt.text(
        b.get_width(),
        b.get_y() + b.get_height() / 2,
        f"{int(b.get_width())}",
        va="center",
    )

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "top_15_viruses.png"),
    dpi=300, 
    bbox_inches="tight",
)

plt.show()

print("saved!")
host_counts = df["host"].value_counts().head(15)

print("\n=== Top 15 Hosts ===\n")
print(host_counts)

plt.figure(figsize=(10, 7))

bars = host_counts.sort_values().plot(kind="barh")

plt.xlabel("Number of Records")
plt.ylabel("Host")
plt.title("Top 15 Most Frequently Studied Hosts")

for b in bars.patches:
    plt.text(
        b.get_width(),
        b.get_y() + b.get_height() / 2,
        f"{int(b.get_width())}",
        va="center",
    )

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "top_15_hosts.png"),
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("saved!")

publication_counts = (
    df["year"]
    .value_counts()
    .sort_index()
)

print("\n=== Publication Trend ===\n")
print(publication_counts)

plt.figure(figsize=(12, 6))

plt.plot(
    publication_counts.index,
    publication_counts.values,
)

plt.xlabel("Publication Year")
plt.ylabel("Number of Records")
plt.title("Poxvirus Research Publications Over Time")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_FOLDER, "publication_trend.png"),
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("saved!")

df["abstract_length"] = df["abstract"].apply(
    lambda x: len(str(x).split())
)

print("\n=== Abstract Length Statistics ===\n")
print(df["abstract_length"].describe())

plt.figure(figsize=(10, 6))

plt.hist(
    df["abstract_length"],
    bins=50,  
)

plt.xlabel("Number of Words")
plt.ylabel("Number of Abstracts")
plt.title("Distribution of Abstract Lengths")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "abstract_length_distribution.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("all done!")