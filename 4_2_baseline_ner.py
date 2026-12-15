import pandas as pd
from transformers import pipeline

print("libraries loaded")

DATA_PATH = "data/processed/cleaned_virus_host_dataset.csv"

print("dataset:", DATA_PATH)


df = pd.read_csv(DATA_PATH)

print("\nloaded!")
print("Rows:", len(df))
print("Columns:", len(df.columns))
ner_pipeline = pipeline(
    "ner",
    model="d4data/biomedical-ner-all",
    aggregation_strategy="simple",
)

print("\nNER model loaded")
SAMPLE_SIZE = 10

sample_df = df.sample(
    n=SAMPLE_SIZE,
    random_state=42,
).reset_index(drop=True)

print("\nsample ready")
print("abstracts:", len(sample_df))


results = []

for idx, row in sample_df.iterrows():

    text = row["abstract"]

    entities = ner_pipeline(text)

    results.append(
        {
            "PMID": row["PMID"],
            "expected_virus": row["virus"],
            "expected_host": row["host"],
            "entities": entities,
        }
    )

print("\nNER finished")
first_result = results[0]

print("\n=== First Evaluation Result ===")

print(
    "PMID:",
    first_result["PMID"]
)
print(
    "Expected Virus:",
    first_result["expected_virus"]
)
print(
    "Expected Host:",
    first_result["expected_host"]
)
print("\nDetected Entities:")
for ent in first_result["entities"]:
    print(ent)
print("\n=== Baseline Evaluation ===")
virus_correct = 0
host_correct = 0
for res in results:
    detected_text = " ".join(
        [
            x["word"].lower()
            for x in res["entities"]
        ]
    )

    virus = res["expected_virus"].lower()
    host = res["expected_host"].lower()

    if virus in detected_text:
        virus_correct += 1

    if host in detected_text:
        host_correct += 1

cnt = len(results)

virus_accuracy = (virus_correct / cnt) * 100
host_accuracy = (host_correct / cnt) * 100

print("\nTotal samples:", cnt)

print(
    "Virus detection accuracy:",
    round(virus_accuracy, 2),
    "%"
)

print(
    "Host detection accuracy:",
    round(host_accuracy, 2),
    "%"
)
