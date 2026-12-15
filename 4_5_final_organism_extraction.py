import os
import re
import pandas as pd

print("libraries loaded")
DATA_PATH = "data/processed/cleaned_virus_host_dataset.csv"
VARIANT_PATH = "data/processed/name_variants_output.csv"
OUTPUT_FOLDER = "outputs/tables"
FINAL_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "final_organism_detection_results.csv"
)

NER_REVIEW_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "4_5_sentence_level_ner_review.csv"
)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("\nLoading cleaned PubMed dataset...")
df = pd.read_csv(DATA_PATH)

print("Rows:", len(df))

required_columns = ["PMID", "abstract", "virus", "host"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Required column missing: {col}")

print("all required columns found")

virus_dictionary = (
    df["virus"]
    .dropna()
    .astype(str)
    .str.lower()
    .str.strip()
    .unique()
    .tolist()
)

host_dictionary = (
    df["host"]
    .dropna()
    .astype(str)
    .str.lower()
    .str.strip()
    .unique()
    .tolist()
)
print("\nViruses:", len(virus_dictionary))
print("Hosts:", len(host_dictionary))

virus_synonyms = {

    "vaccinia virus": [
        "vaccinia",
        "vaccinia virus",
        "vaccinia-virus",
        "vacv"
    ],

    "cowpox virus": [
        "cowpox",
        "cowpox virus",
        "cowpox-virus",
        "cpxv"
    ],

    "monkeypox virus": [
        "monkeypox",
        "monkeypox virus",
        "monkeypox-virus",
        "mpox",
        "mpxv"
    ],

    "variola virus": [
        "variola",
        "variola virus",
        "smallpox",
        "smallpox virus",
        "varv"
    ],

    "orf virus": [
        "orf",
        "orf virus",
        "orf-virus",
        "orfv"
    ],

    "fowlpox virus": [
        "fowlpox",
        "fowlpox virus",
        "fwpv"
    ],

    "lumpy skin disease virus": [
        "lumpy skin disease",
        "lumpy skin disease virus",
        "lsdv"
    ],

    "myxoma virus": [
        "myxoma",
        "myxoma virus",
        "myxv"
    ],

    "ectromelia virus": [
        "ectromelia",
        "mousepox",
        "mousepox virus",
        "ectromelia virus",
        "ectv"
    ],

    "pseudocowpox virus": [
        "pseudocowpox",
        "pseudocowpox virus"
    ],

    "sheeppox virus": [
        "sheeppox",
        "sheep pox",
        "sheeppox virus",
        "sppv"
    ],

    "camelpox virus": [
        "camelpox",
        "camel pox",
        "camelpox virus",
        "cmlv"
    ]
}

print("\nVirus synonym groups:", len(virus_synonyms))


# host names / common names
host_synonyms = {

    "homo sapiens": [
        "human",
        "humans"
    ],

    "bos taurus": [
        "bovine",
        "cow",
        "cattle",
        "calf",
        "calves"
    ],

    "mus musculus": [
        "mouse",
        "mice",
        "murine"
    ],

    "oryctolagus cuniculus": [
        "rabbit",
        "rabbits"
    ],

    "ovis aries": [
        "sheep",
        "ovine",
        "lamb",
        "lambs"
    ],

    "gallus gallus": [
        "chicken",
        "chickens"
    ],

    "macaca mulatta": [
        "rhesus monkey",
        "rhesus macaque",
        "rhesus monkeys"
    ],

    "macaca fascicularis": [
        "cynomolgus monkey",
        "cynomolgus macaque"
    ],

    "equus caballus": [
        "horse",
        "horses",
        "equine"
    ],

    "sus scrofa": [
        "pig",
        "pigs",
        "swine",
        "porcine"
    ],

    "felis catus": [
        "cat",
        "cats",
        "feline"
    ],

    "rattus norvegicus": [
        "rat",
        "rats"
    ],

    "capra hircus": [
        "goat",
        "goats",
        "caprine"
    ],

    "camelus dromedarius": [
        "dromedary",
        "dromedaries"
    ],

    "procyon lotor": [
        "raccoon",
        "raccoons"
    ],

    "sciurus carolinensis": [
        "gray squirrel",
        "grey squirrel"
    ],

    "sylvilagus floridanus": [
        "eastern cottontail"
    ],

    "cavia porcellus": [
        "guinea pig",
        "guinea pigs"
    ]
}

print("Manual host synonym groups:", len(host_synonyms))

if os.path.exists(VARIANT_PATH):

    variants = pd.read_csv(VARIANT_PATH)

    print("\n variant file loaded")
    print("Rows:", len(variants))

    for _, row in variants.iterrows():

        species = str(row["species"]).lower().strip()
        altname = str(row["altname"]).lower().strip()

        if (
            species in host_dictionary
            and altname
            and altname != "nan"
        ):

            if species not in host_synonyms:
                host_synonyms[species] = []

            if altname not in host_synonyms[species]:
                host_synonyms[species].append(altname)

else:
    print("\n variant file not found.")

print("Final host synonym groups:", len(host_synonyms))


def contains_term(text, term):

    text = str(text).lower()
    term = str(term).lower().strip()

    if not term:
        return False

    pattern = (
        r"(?<!\w)"
        + re.escape(term)
        + r"(?!\w)"
    )

    return re.search(pattern, text) is not None


def split_sentences(text):

    text = re.sub(
        r"\s+",
        " ",
        str(text)
    ).strip()
    if not text:
        return []
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

def find_virus_mentions(text):

    mentions = []
    text_lower = str(text).lower()

    for virus in virus_dictionary:

        if contains_term(text_lower, virus):
            mentions.append(virus)

    for canonical, names in virus_synonyms.items():

        for name in names:

            if contains_term(text_lower, name):
                mentions.append(canonical)
                break

    return list(dict.fromkeys(mentions))
MASK_STOPWORDS = (
    "a", "about", "after", "against", "all", "also", "although", "among", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "during", "each", "either", "few", "following",
    "for", "from", "had", "has", "have", "he", "her", "his", "how", "however", "i", "if", "in",
    "into", "is", "it", "its", "may", "might", "more", "most", "must", "neither", "no", "nor",
    "not", "of", "on", "only", "onto", "or", "other", "our", "over", "perhaps", "she", "should",
    "since", "so", "some", "such", "than", "that", "the", "their", "then", "there", "these",
    "they", "this", "those", "though", "through", "thus", "to", "under", "upon", "us", "used",
    "using", "via", "was", "we", "were", "what", "when", "where", "whether", "which", "while",
    "who", "whose", "why", "will", "with", "within", "without", "would", "you", "your",
)

GENERIC_VIRUS_PHRASE_PATTERN = re.compile(
    r"(?<!\w)(?:(?!(?:" + "|".join(MASK_STOPWORDS) + r")(?![a-z0-9]))[a-z0-9]+[\s\-()]+){1,6}virus(?!\w)"
)
def mask_generic_virus_phrases(text):
    return GENERIC_VIRUS_PHRASE_PATTERN.sub(
        lambda match: "#" * len(match.group()),
        text
    )
def mask_virus_mentions(text):

    text_lower = str(text).lower()

    masked = mask_generic_virus_phrases(text_lower)

    all_terms = list(virus_dictionary)

    for names in virus_synonyms.values():
        all_terms.extend(names)
    all_terms = sorted(
        set(all_terms),
        key=len,
        reverse=True
    )

    for term in all_terms:

        term = str(term).strip()

        if not term:
            continue

        pattern = (
            r"(?<!\w)"
            + re.escape(term)
            + r"(?!\w)"
        )

        masked = re.sub(
            pattern,
            lambda match: "#" * len(match.group()),
            masked
        )

    return masked


def find_host_mentions(text):

    mentions = []
    text_lower = str(text).lower()
    masked_text = mask_virus_mentions(text_lower)

    for host in host_dictionary:

        if contains_term(masked_text, host):
            mentions.append(host)

    for canonical, names in host_synonyms.items():

        for name in names:

            if contains_term(masked_text, name):
                mentions.append(canonical)
                break

    mentions = list(dict.fromkeys(mentions))
    specific_genera = {
        mention.split(" ")[0]
        for mention in mentions
        if not mention.endswith(" sp.")
    }

    mentions = [
        mention
        for mention in mentions
        if not (
            mention.endswith(" sp.")
            and mention.split(" ")[0] in specific_genera
        )
    ]
    return mentions
print("\nRunning sentence-level entity extraction...")
sentence_records = []
abstract_records = []

for index, row in df.iterrows():

    pmid = row["PMID"]
    abstract = str(row["abstract"])

    sentences = split_sentences(abstract)

    abstract_virus_set = set()
    abstract_host_set = set()

    for sentence_number, sentence in enumerate(
        sentences,
        start=1
    ):

        viruses = find_virus_mentions(sentence)
        hosts = find_host_mentions(sentence)

        abstract_virus_set.update(viruses)
        abstract_host_set.update(hosts)

        sentence_records.append({
            "PMID": pmid,
            "sentence_number": sentence_number,
            "sentence": sentence,
            "detected_viruses": "; ".join(viruses),
            "detected_hosts": "; ".join(hosts),
            "virus_count": len(viruses),
            "host_count": len(hosts)
        })

    abstract_records.append({
        "PMID": pmid,
        "abstract": abstract,
        "sentence_count": len(sentences),
        "detected_viruses": "; ".join(
            sorted(abstract_virus_set)
        ),
        "detected_hosts": "; ".join(
            sorted(abstract_host_set)
        )
    })

    if (index + 1) % 250 == 0 or index == 0:
        print(
            f"Processed abstracts: {index + 1}/{len(df)}"
        )

sentence_df = pd.DataFrame(sentence_records)
abstract_df = pd.DataFrame(abstract_records)

print("\nCreating NER expert-review dataset...")

ner_review_records = []

for _, row in sentence_df.iterrows():

    detected_viruses = [
        value.strip()
        for value in str(row["detected_viruses"]).split(";")
        if value.strip()
    ]

    detected_hosts = [
        value.strip()
        for value in str(row["detected_hosts"]).split(";")
        if value.strip()
    ]

    for virus in detected_viruses:

        ner_review_records.append({
            "PMID": row["PMID"],
            "sentence_number": row["sentence_number"],
            "sentence": row["sentence"],
            "predicted_entity": virus,
            "predicted_entity_type": "virus",
            "expert_entity": "",
            "expert_entity_type": "",
            "expert_correct": "",
            "expert_comments": ""
        })

    for host in detected_hosts:

        ner_review_records.append({
            "PMID": row["PMID"],
            "sentence_number": row["sentence_number"],
            "sentence": row["sentence"],
            "predicted_entity": host,
            "predicted_entity_type": "host",
            "expert_entity": "",
            "expert_entity_type": "",
            "expert_correct": "",
            "expert_comments": ""
        })

ner_review_df = pd.DataFrame(ner_review_records)

sentence_df.to_csv(
    NER_REVIEW_OUTPUT,
    index=False
)

abstract_df.to_csv(
    FINAL_OUTPUT,
    index=False
)

entity_review_path = os.path.join(
    OUTPUT_FOLDER,
    "4_5_ner_entity_expert_review.csv"
)

ner_review_df.to_csv(
    entity_review_path,
    index=False
)


print("\n=== SENTENCE-LEVEL NER EXTRACTION COMPLETE ===")

print("Abstracts analysed:", len(df))
print("Sentences recorded:", len(sentence_df))
print("Entity detections:", len(ner_review_df))

print("\nSentence-level output:")
print(NER_REVIEW_OUTPUT)

print("\nEntity-level expert review:")
print(entity_review_path)

print("\nAbstract summary:")
print(FINAL_OUTPUT)

print("\n=== IMPORTANT ===")

print("The virus and host columns in the original")
print("dataset are NOT treated as gold-standard")
print("NER annotations.")

print("\nThe sentence-level output contains only")
print("entities detected by the extraction logic.")

print("\nThe expert-review file is intended for")
print("manual validation of those detections.")

print("\nExpert reviewers should assess whether")
print("each detected entity is genuinely a virus,")
print("host, other entity, or incorrect detection.")
