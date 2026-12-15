import os
import re
import pandas as pd

print("libraries loaded")
INPUT_PATH = (
    "outputs/tables/"
    "relation_extraction_dataset.csv"
)

OUTPUT_PATH = (
    "outputs/tables/"
    "classified_relation_results_baseline.csv"
)

print("\nLoading sentence-level relation dataset...")
print("Input:", INPUT_PATH)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f"Relation dataset not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded")
print("Rows:", len(df))

required_columns = [
    "PMID",
    "sentence_number",
    "evidence_sentence",
    "virus",
    "host"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        "Missing required columns: " + ", ".join(missing)
    )

print("\nAll required columns found.")


relation_rules = {
    "infection": [
        r"\binfect(?:s|ed|ing|ion)?\b",
        r"\binfection\b",
        r"\binfected\b",
        r"\binfectious\b",
        r"\bpathogenesis\b",
        r"\bpathogenic\b",
        r"\bdisease\b"
    ],

    "replication": [
        r"\breplicat(?:e|es|ed|ing|ion)\b",
        r"\breplication\b",
        r"\bpropagat(?:e|es|ed|ion)\b",
        r"\bgrow(?:s|th|ing)?\b",
        r"\bcultured\b",
        r"\bculture\b",
        r"\bmultiply\b",
        r"\bmultiplied\b"
    ],

    "transmission": [
        r"\btransmission\b",
        r"\btransmit(?:s|ted|ting)?\b",
        r"\bspread\b",
        r"\bcontact\b",
        r"\boutbreak\b",
        r"\bepidemic\b"
    ],

    "susceptibility": [
        r"\bsusceptib(?:le|ility)\b",
        r"\bsensitive\b",
        r"\bpermissive\b",
        r"\bsupport(?:s|ed|ing)?\b"
    ],

    "resistance": [
        r"\bresistant\b",
        r"\bresistance\b",
        r"\brestricted\b",
        r"\binhibited\b",
        r"\binhibition\b",
        r"\bfailed\b",
        r"\bfailure\b",
        r"\bunable to\b"
    ]
}


strong_keywords = {
    "infection": [
        "infected",
        "infection",
        "infects",
        "infecting",
        "pathogenesis"
    ],

    "replication": [
        "replication",
        "replicated",
        "replicate",
        "propagation",
        "propagated"
    ],

    "transmission": [
        "transmission",
        "transmitted",
        "outbreak",
        "epidemic"
    ],

    "susceptibility": [
        "susceptible",
        "permissive",
        "sensitive"
    ],

    "resistance": [
        "resistant",
        "resistance",
        "restricted",
        "inhibited",
        "unable to"
    ]
}


background_patterns = [
    r"\bmember of\b",
    r"\bmembers of\b",
    r"\bgenus\b",
    r"\bfamily\b",
    r"\bbelong(?:s|ed)? to\b",
    r"\bclassified as\b",
    r"\binclude(?:s|d)?\b",
    r"\balso include\b",
    r"\bknown as\b",
    r"\bdefined as\b"
]

negative_patterns = [
    r"\bnot\b",
    r"\bno evidence\b",
    r"\bwithout\b",
    r"\bfailed to\b",
    r"\bunable to\b",
    r"\bdid not\b",
    r"\bdoes not\b",
    r"\bdo not\b",
    r"\bneither\b",
    r"\babsence of\b"
]


def keyword_present(text, keyword):
    pattern = (
        r"(?<!\w)"
        + re.escape(keyword.lower())
        + r"(?!\w)"
    )

    return re.search(pattern, text) is not None


def relation_score(text, relation):
    score = 0
    matched = []

    for pattern in relation_rules[relation]:
        match = re.search(pattern, text)

        if match:
            keyword = match.group(0)
            matched.append(keyword)

            if keyword in strong_keywords.get(relation, []):
                score += 2
            else:
                score += 1

    return score, matched


def contains_background_language(text):
    for pattern in background_patterns:
        if re.search(pattern, text):
            return True

    return False


def contains_negative_language(text):
    for pattern in negative_patterns:
        if re.search(pattern, text):
            return True

    return False


def classify_relation(row):

    text = str(row["evidence_sentence"]).lower()

    virus = str(row["virus"]).lower()
    host = str(row["host"]).lower()

    scores = {}
    matched_keywords = {}

    for relation in relation_rules:
        score, matches = relation_score(text, relation)

        scores[relation] = score
        matched_keywords[relation] = matches

    if max(scores.values()) == 0:
        return {
            "relation_type": "unknown",
            "confidence": 0.0,
            "matched_keywords": "",
            "reason": "no relation evidence found"
        }

    best_relation = max(
        scores,
        key=scores.get
    )

    best_score = scores[best_relation]

    total_score = sum(scores.values())

    sorted_scores = sorted(
        scores.values(),
        reverse=True
    )

    second_score = (
        sorted_scores[1]
        if len(sorted_scores) > 1
        else 0
    )

    background = contains_background_language(text)
    negative = contains_negative_language(text)

    confidence = 0.40

    if best_score >= 2:
        confidence += 0.20

    if best_score >= 3:
        confidence += 0.15

    if best_score > second_score:
        confidence += 0.10

    if background:
        confidence -= 0.25

    if negative:
        confidence -= 0.20

    confidence = max(
        0.0,
        min(confidence, 0.95)
    )

    if best_score == 1:
        return {
            "relation_type": "unknown",
            "confidence": round(confidence, 2),
            "matched_keywords": "; ".join(
                matched_keywords[best_relation]
            ),
            "reason": "weak keyword evidence"
        }

    if background and best_score < 3:
        return {
            "relation_type": "unknown",
            "confidence": round(confidence, 2),
            "matched_keywords": "; ".join(
                matched_keywords[best_relation]
            ),
            "reason": "possible background or taxonomic statement"
        }

    if best_score == second_score:
        return {
            "relation_type": "unknown",
            "confidence": round(confidence, 2),
            "matched_keywords": "; ".join(
                matched_keywords[best_relation]
            ),
            "reason": "ambiguous relation evidence"
        }

    return {
        "relation_type": best_relation,
        "confidence": round(confidence, 2),
        "matched_keywords": "; ".join(
            matched_keywords[best_relation]
        ),
        "reason": "relation keyword evidence detected"
    }


print("\nRunning evidence-aware baseline classification...")

results = []

for index, row in df.iterrows():

    result = classify_relation(row)
    results.append(result)

    if (index + 1) % 500 == 0:
        print(
            "Processed:",
            index + 1,
            "/",
            len(df)
        )

results_df = pd.DataFrame(results)

df = pd.concat(
    [
        df.reset_index(drop=True),
        results_df
    ],
    axis=1
)


print("\n=== RELATION CLASSIFICATION COMPLETE ===")

print("\nRelation distribution:")
print(df["relation_type"].value_counts())

print("\nAverage confidence:")
print(round(df["confidence"].mean(), 3))


df["expert_relation"] = ""
df["expert_correct"] = ""
df["expert_comments"] = ""


df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:")
print(OUTPUT_PATH)


print("\n=== EXAMPLES ===")

example_columns = [
    "PMID",
    "sentence_number",
    "virus",
    "host",
    "evidence_sentence",
    "relation_type",
    "confidence",
    "matched_keywords",
    "reason"
]

print(
    df[example_columns]
    .head(10)
    .to_string(index=False)
)

print("\n=== IMPORTANT ===")

print("The relation labels are baseline predictions.")
print("They are NOT expert-validated gold-standard labels.")
print("Confidence is a heuristic score, NOT a probability.")
print(
    "The evidence_sentence column is the text "
    "that should be used for expert checking."
)
print(
    "expert_relation, expert_correct and "
    "expert_comments are provided for manual review."
)
