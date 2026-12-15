import re
import pandas as pd

print("libraries loaded")
DATA_PATH = "data/processed/cleaned_virus_host_dataset.csv"

print("dataset:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

print("\nloaded!")
print("Rows:", len(df))
print("Columns:", len(df.columns))

virus_dictionary = sorted(
    df["virus"]
    .dropna()
    .str.lower()
    .unique(),
    key=len,
    reverse=True,
)
print("\nvirus list ready")
print("Unique viruses:", len(virus_dictionary))
sample_df = df.copy().reset_index(drop=True)
print("\nevaluation data ready")
print("abstracts:", len(sample_df))
host_dictionary = sorted(
    df["host"]
    .dropna()
    .str.lower()
    .unique(),
    key=len,
    reverse=True,
)
print("\nhost list ready")
print("Unique hosts:", len(host_dictionary))

host_synonyms = {
    "homo sapiens": [
        "human",
        "humans",
        "patient",
        "patients",
    ],
    "bos taurus": [
        "bovine",
        "cow",
        "cattle",
        "calf",
    ],
    "mus musculus": [
        "mouse",
        "mice",
    ],
    "ovis aries": [
        "sheep",
        "ovine",
    ],
    "gallus gallus": [
        "chicken",
        "avian",
        "poultry",
    ],
}

print("\nhost synonyms ready")


def find_dictionary_matches(text, dictionary):

    found = []

    text = text.lower()

    for item in dictionary:

        pattern = r"\b" + re.escape(item) + r"\b"

        if re.search(pattern, text):
            found.append(item)

    return found

def find_host_synonym_matches(text):
    found = []
    text = text.lower()
    for name, synonyms in host_synonyms.items():
        for word in synonyms:
            pattern = r"\b" + re.escape(word) + r"\b"
            if re.search(pattern, text):
                found.append(name)
                break

    return found

print("\ndetection functions ready")
results = []

print("\nrunning detection...")

for idx, row in sample_df.iterrows():

    abstract = row["abstract"]

    viruses = find_dictionary_matches(
        abstract,
        virus_dictionary,
    )

    hosts = find_dictionary_matches(
        abstract,
        host_dictionary,
    )

    extra_hosts = find_host_synonym_matches(
        abstract,
    )
    hosts = list(set(hosts + extra_hosts))

    results.append(
        {
            "PMID": row["PMID"],
            "abstract": abstract,
            "expected_virus": row["virus"].lower(),
            "expected_host": row["host"].lower(),
            "detected_virus": viruses,
            "detected_host": hosts,
        }
    )


print("finished!")
print("results:", len(results))


print("\n=== Example Prediction ===")

example = results[0]

print("PMID:")
print(example["PMID"])

print("\nExpected Virus:")
print(example["expected_virus"])

print("\nDetected Virus:")
print(example["detected_virus"])

print("\nExpected Host:")
print(example["expected_host"])

print("\nDetected Host:")
print(example["detected_host"])

virus_correct = 0
host_correct = 0

for res in results:
    virus_text = " ".join(
        res["detected_virus"]
    )
    host_text = " ".join(
        res["detected_host"]
    )
    if res["expected_virus"] in virus_text:
        virus_correct += 1
    if res["expected_host"] in host_text:
        host_correct += 1
total = len(results)

virus_accuracy = (virus_correct / total) * 100
host_accuracy = (host_correct / total) * 100


print("\nTotal samples:", total)

print(
    "Virus detection accuracy:",
    round(virus_accuracy, 2),
    "%",
)

print(
    "Host detection accuracy:",
    round(host_accuracy, 2),
    "%",
)

results_df = pd.DataFrame(results)

OUTPUT_PATH = (
    "outputs/tables/"
    "organism_detection_results.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)
print("\nresults saved")
print(OUTPUT_PATH)
