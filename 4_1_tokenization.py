import pandas as pd
import matplotlib.pyplot as plt
from transformers import BertTokenizer

print("libraries loaded")

DATA_PATH = "data/processed/cleaned_virus_host_dataset.csv"

print("dataset:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

print("\nloaded!")
print("Rows:", len(df))
print("Columns:", len(df.columns))

tokenizer = BertTokenizer.from_pretrained(
    "dmis-lab/biobert-base-cased-v1.1"
)

print("\nBioBERT tokenizer ready")

sample_text = "vaccinia virus infects homo sapiens"

print("\n=== Tokenization Example ===")

print("text:")
print(sample_text)

tokens = tokenizer.tokenize(sample_text)

print("\ntokens:")
print(tokens)

token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("\nids:")
print(token_ids)
encoded_input = tokenizer(
    sample_text,
    add_special_tokens=True
)

print("\n=== Encoded Input ===")
print(encoded_input)

print("\n=== Token Length Analysis ===")

token_lengths = []

for abstract in df["abstract"]:
    tmp = tokenizer.tokenize(str(abstract))
    token_lengths.append(len(tmp))

df["token_length"] = token_lengths

print("\nToken Length Statistics:")
print(df["token_length"].describe())

print("\nMaximum token length:", df["token_length"].max())

too_long = (df["token_length"] > 512).sum()

print("\nAbstracts exceeding 512 tokens:")
print(too_long)

token_stats = df["token_length"].describe()

token_stats.to_csv(
    "outputs/tables/token_length_statistics.csv"
)
print("\nsaved token stats")
plt.figure(figsize=(10, 6))
plt.hist(
    df["token_length"],
    bins=50,  
)
plt.xlabel("Number of BioBERT Tokens")
plt.ylabel("Number of Abstracts")
plt.title("Distribution of BioBERT Token Lengths")
plt.tight_layout()
plt.savefig(
    "outputs/figures/biobert_token_length_distribution.png",
    dpi=300,
)
plt.close()
print("graph saved")