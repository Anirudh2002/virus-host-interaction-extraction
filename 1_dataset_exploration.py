import os
import numpy as np
import pandas as pd
print("libraries loaded")
DATA_PATH = "poxviruses_papers.xlsx"
OUTPUT_PATH = "outputs/tables/"
os.makedirs(OUTPUT_PATH, exist_ok=True)
print("dataset:", DATA_PATH)
print("saving stuff to:", OUTPUT_PATH)

try:
    xls = pd.ExcelFile(DATA_PATH)

    print("done!")
    print("\navailable worksheets:")

    for s in xls.sheet_names:
        print("-", s)

except Exception as err:
    print("something went wrong")
    print(err)
meta_df = pd.read_excel(
    DATA_PATH,
    sheet_name="meta"
)
mammals_df = pd.read_excel(
    DATA_PATH,
    sheet_name="mammals"
)
birds_df = pd.read_excel(
    DATA_PATH,
    sheet_name="birds"
)

print("\nDataset sizes")
print("Meta:", meta_df.shape)
print("Mammals:", mammals_df.shape)
print("Birds:", birds_df.shape)


print("\nMeta Columns:")
print(meta_df.columns.tolist())

print("\nMammals Columns:")
print(mammals_df.columns.tolist())

print("\nBirds Columns:")
print(birds_df.columns.tolist())


print("\nMammals sample")
print(mammals_df.head())

print("\nBirds sample")
print(birds_df.head())
cols = [
    "virus",
    "host",
    "PMID",
    "Title",
    "abstract",
    "year",
]


print("\n=== Mammals First Record ===\n")

for c in cols:
    print(f"{c}:")
    print(mammals_df[c].iloc[0])
    print("-" * 50)


print("\n=== Birds First Record ===\n")

for c in cols:
    print(f"{c}:")
    print(birds_df[c].iloc[0])
    print("-" * 50)
print("\n=== Mammals Missing Values ===\n")
print(mammals_df.isnull().sum())
print("\n=== Birds Missing Values ===\n")
print(birds_df.isnull().sum())
print("\n=== Mammals Duplicate Records ===\n")

cnt = mammals_df.duplicated().sum()
print("Total duplicate rows:", cnt)

print("\n=== Birds Duplicate Records ===\n")

cnt = birds_df.duplicated().sum()
print("Total duplicate rows:", cnt)


print("\n=== Unique Publications ===\n")

print(
    "Mammals unique PMIDs:",
    mammals_df["PMID"].nunique()
)

print(
    "Mammals total records:",
    len(mammals_df)
)

print(
    "\nBirds unique PMIDs:",
    birds_df["PMID"].nunique()
)

print(
    "Birds total records:",
    len(birds_df)
)


print("\n=== Unique Virus-Host Pairs ===\n")

mammal_pairs = (
    mammals_df[["virus", "host"]]
    .drop_duplicates()
)

bird_pairs = (
    birds_df[["virus", "host"]]
    .drop_duplicates()
)

print(
    "Mammals unique virus-host pairs:",
    len(mammal_pairs)
)

print(
    "Birds unique virus-host pairs:",
    len(bird_pairs)
)

combined_df = pd.concat(
    [mammals_df, birds_df],
    ignore_index=True
)

print("Total records:", len(combined_df))
print("Unique viruses:", combined_df["virus"].nunique())
print("Unique hosts:", combined_df["host"].nunique())


print(
    "Publication year range:",
    combined_df["year"].min(),
    "-",
    combined_df["year"].max()
)
