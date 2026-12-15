import os
import re
import pandas as pd

print("libraries ready")

DATA_PATH = "poxviruses_papers.xlsx"

OUTPUT_FOLDER = "data/processed"
OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "cleaned_virus_host_dataset.csv"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("dataset:", DATA_PATH)
print("output:", OUTPUT_FILE)
mammals_df = pd.read_excel(
    DATA_PATH,
    sheet_name="mammals"
)

birds_df = pd.read_excel(
    DATA_PATH,
    sheet_name="birds"
)

print("done!")
print(f"Mammals: {mammals_df.shape}")
print(f"Birds: {birds_df.shape}")

combined_df = pd.concat(
    [mammals_df, birds_df],
    ignore_index=True
)

print("\nmerged ok")
print(f"Combined dataset shape: {combined_df.shape}")


print("\n=== Missing Values ===\n")
print(combined_df.isnull().sum())
before = len(combined_df)

combined_df = combined_df.dropna(
    subset=["abstract"]
)

after = len(combined_df)
removed = before - after

print("\n=== Abstract Filtering ===\n")
print(f"Original records : {before}")
print(f"Remaining records: {after}")
print(f"Removed records  : {removed}")
cnt = combined_df["abstract"].isnull().sum()
print(
    "\nMissing abstracts after cleaning:",
    cnt
)
print(
    "\n=== Sample Abstract (Before Cleaning) ===\n"
)
print(
    combined_df["abstract"].iloc[0]
)
print("\nTitle:")
print(
    combined_df["Title"].iloc[0]
)
def clean_text(txt):
    
    if pd.isna(txt):
        return txt

    txt = str(txt).lower()

    txt = txt.replace("\n", " ")
    txt = txt.replace("\t", " ")

    txt = re.sub(
        r"\s+",
        " ",
        txt
    )

    return txt.strip()

combined_df["Title"] = (
    combined_df["Title"]
    .apply(clean_text)
)

combined_df["abstract"] = (
    combined_df["abstract"]
    .apply(clean_text)
)
print("\ntext cleaned")


print(
    "\n=== Sample Abstract (After Cleaning) ===\n"
)

print(
    combined_df["abstract"].iloc[0]
)

print("\nTitle:")
print(
    combined_df["Title"].iloc[0]
)

combined_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("\nsaved!")
print(f"Location: {OUTPUT_FILE}")
