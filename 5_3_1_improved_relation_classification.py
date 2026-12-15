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
    "classified_relation_results.csv"
)

print("\nLoading sentence-level relation dataset...")
print("Input:", INPUT_PATH)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Relation dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))
required_columns = [
    "PMID",
    "sentence_number",
    "evidence_sentence",
    "virus",
    "host"
]
missing_columns = [
    col for col in required_columns
    if col not in df.columns
]
if missing_columns:
    raise ValueError(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )
print("\nAll required columns found.")
relation_rules = {
    "infection": {
        "strong": [
            "infect",
            "infected",
            "infection",
            "infecting",
            "infection of",
            "experimental infection",
            "natural infection",
            "viral infection",
            "virus infection",
            "caused infection",
            "infection occurred",
            "replicate",
            "replicated",
            "replication",
            "replicates",
            "replicating",
            "viral replication",
            "virus replication",
            "growth of",
            "grew in",
            "grown in",
            "propagation",
            "transmission",
            "transmitted",
            "transmit",
            "spread",
            "spreads",
            "spread to",
            "contact transmission",
            "direct transmission",
            "horizontal transmission",
            "susceptible",
            "susceptibility",
            "permissive",
            "permissiveness",
            "supports infection",
            "supports replication",
            "supported infection",
            "supported replication",
            "pathogenic",
            "pathogenicity",
            "induced",
            "induce",
            "induces",
            "causes",
            "cause",
            "causing",
            "causal agent",
            "etiological agent",
            "responsible for",
            "transmissible"
        ],

        "support": [
            "pathogenesis",
            "disease",
            "lesion",
            "clinical signs",
            "clinical disease",
            "developed disease",
            "developed lesions",
            "inoculated",
            "growth",
            "culture",
            "cultured",
            "propagated",
            "produced virus",
            "virus production",
            "virus yield",
            "viral yield",
            "titres",
            "titer",
            "contact",
            "outbreak",
            "epidemic",
            "secondary infection",
            "secondary transmission",
            "sensitive",
            "sensitivity",
            "permissive cells",
            "permissive cell",
            "host range",
            "immunized",
            "immunization"
        ]
    },

    "resistance": {

        "strong": [
            "resistant",
            "resistance",
            "refractory",
            "restricted",
            "restriction",
            "unable to replicate",
            "unable to grow",
            "failed to replicate",
            "failed to grow",
            "did not replicate",
            "did not grow",
            "no replication",
            "no growth",
            "nonpermissive",
            "non-permissive"
        ],

        "support": [
            "inhibited",
            "inhibition",
            "blocked",
            "not susceptible",
            "insensitive"
        ]
    }
}
print("\nRelation categories:")
for relation in relation_rules:
    print("-", relation)

def normalise_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_term_positions(text, term):
    text = normalise_text(text)
    term = normalise_text(term)

    if not term:
        return []

    pattern = (
        r"(?<!\w)"
        + re.escape(term)
        + r"(?!\w)"
    )

    return [
        m.start()
        for m in re.finditer(pattern, text)
    ]


def find_entity_position(text, entity):
    positions = find_term_positions(text, entity)

    if not positions:
        return None

    return positions[0]

def extract_pair_context(
    sentence,
    virus,
    host,
    context_window=100
):

    text = normalise_text(sentence)

    virus_position = find_entity_position(
        text,
        virus
    )

    host_position = find_entity_position(
        text,
        host
    )

    if (
        virus_position is None
        or host_position is None
    ):
        return text, None, None

    pair_start = min(
        virus_position,
        host_position
    )

    pair_end = max(
        virus_position + len(normalise_text(virus)),
        host_position + len(normalise_text(host))
    )

    start = max(
        0,
        pair_start - context_window
    )

    end = min(
        len(text),
        pair_end + context_window
    )

    return (
        text[start:end],
        virus_position,
        host_position
    )
NEGATION_TERMS = [
    "not",
    "no",
    "never",
    "neither",
    "without",
    "did not",
    "does not",
    "do not",
    "was not",
    "were not",
    "could not",
    "cannot",
    "unable to",
    "failed to",
    "failure to"
]
RESTRICTION_FALSE_POSITIVE_TERMS = [
    "mhc",
    "hla",
    "restriction enzyme",
    "restriction site",
    "restriction digest",
    "restriction fragment",
    "restriction endonuclease",
    "rflp",
    "ctl",
    "cytotoxic t lymphocyte",
    "cytotoxic t-lymphocyte",
    "t-cell response",
    "t cell response",
    "immunodominant",
    "epitope",
    "haplotype",
    "class i",
    "class ii",
    "biosafety",
    "select agent",
]

INHIBITION_FALSE_POSITIVE_TERMS = [
    "hemagglutination inhibition",
    "hi antibody",
    "hi titre",
    "hi titer",
    "antibody response",
    "antibody titre",
    "antibody titer",
    "cytotoxic effect",
    "tnf",
    "neutralization",
    "neutralizing antibody",
    "antiviral activity",
    "antiviral response",
    "pkr",
]

NONPERMISSIVE_FALSE_POSITIVE_TERMS = [
    "nonpermissive",
    "non-permissive",
]

RELATION_KEYWORD_FALSE_POSITIVE_FILTERS = {
    "restricted": RESTRICTION_FALSE_POSITIVE_TERMS,
    "restriction": RESTRICTION_FALSE_POSITIVE_TERMS,

    "inhibited": INHIBITION_FALSE_POSITIVE_TERMS,
    "inhibition": INHIBITION_FALSE_POSITIVE_TERMS,
    "blocked": INHIBITION_FALSE_POSITIVE_TERMS,

    "permissive": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
    "permissiveness": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
    "permissive cells": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
    "permissive cell": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
}
def is_restriction_false_positive(context, keyword):
    terms = RELATION_KEYWORD_FALSE_POSITIVE_FILTERS.get(
        keyword
    )

    if not terms:
        return False

    return any(
        term in context
        for term in terms
    )

def has_negation_near_keyword(
    text,
    keyword,
    max_distance=60
):

    text = normalise_text(text)
    keyword = normalise_text(keyword)

    positions = find_term_positions(
        text,
        keyword
    )

    if not positions:
        return False

    for position in positions:

        before_start = max(
            0,
            position - max_distance
        )

        before = text[
            before_start:position
        ]

        for negation in NEGATION_TERMS:

            if re.search(
                r"(?<!\w)"
                + re.escape(negation)
                + r"\s*$",
                before
            ):
                return True

    return False

def score_relation(context, relation):
    context = normalise_text(context)
    strong_score = 0
    support_score = 0
    matched_strong = []
    matched_support = []
    negated_terms = []
    credited_spans = []
    def keyword_spans(keyword):
        length = len(normalise_text(keyword))
        return [
            (pos, pos + length)
            for pos in find_term_positions(
                context,
                keyword
            )
        ]
    def overlaps_credited(spans):
        return any(
            start < credited_end
            and end > credited_start
            for start, end in spans
            for credited_start, credited_end in credited_spans
        )

    for keyword in relation_rules[relation]["strong"]:

        if keyword not in context:
            continue

        if is_restriction_false_positive(
            context,
            keyword
        ):
            continue

        if has_negation_near_keyword(
            context,
            keyword
        ):
            negated_terms.append(keyword)
        else:
            strong_score += 3
            matched_strong.append(keyword)
            credited_spans.extend(
                keyword_spans(keyword)
            )

    for keyword in relation_rules[relation]["support"]:

        if keyword not in context:
            continue
        if is_restriction_false_positive(
            context,
            keyword
        ):
            continue
        if has_negation_near_keyword(
            context,
            keyword
        ):
            negated_terms.append(keyword)
        else:
            support_score += 1
            matched_support.append(keyword)
            credited_spans.extend(
                keyword_spans(keyword)
            )

    if relation == "resistance":

        for keyword in relation_rules["infection"]["strong"]:

            if (
                keyword in context
                and has_negation_near_keyword(
                    context,
                    keyword
                )
            ):

                spans = keyword_spans(keyword)

                if overlaps_credited(spans):
                    continue

                strong_score += 3
                matched_strong.append(
                    "not " + keyword
                )

                credited_spans.extend(spans)

    return {
        "score": strong_score + support_score,
        "strong_score": strong_score,
        "support_score": support_score,
        "matched_strong": matched_strong,
        "matched_support": matched_support,
        "negated_terms": negated_terms
    }


def classify_relation(
    sentence,
    virus,
    host,
    is_multi_entity_sentence=False
):

    context, _, _ = extract_pair_context(
        sentence,
        virus,
        host
    )

    scores = {}

    for relation in relation_rules:
        scores[relation] = score_relation(
            context,
            relation
        )

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1]["score"],
            -item[1]["strong_score"],
            -item[1]["support_score"]
        )
    )

    best_relation = ranked[0][0]
    best_data = ranked[0][1]

    best_score = best_data["score"]

    second_score = (
        ranked[1][1]["score"]
        if len(ranked) > 1
        else 0
    )

    if best_score == 0:
        return {
            "relation_type": "unknown",
            "confidence": 0.0,
            "matched_keywords": "",
            "reason": "no relation evidence found",
            "pair_context": context
        }

    margin = best_score - second_score
    if best_data["strong_score"] >= 6:
        confidence = 0.85
    elif best_data["strong_score"] >= 3:
        confidence = 0.70
    elif best_data["support_score"] >= 2:
        confidence = 0.55
    else:
        confidence = 0.40

    if margin == 0:
        confidence -= 0.20
    elif margin == 1:
        confidence -= 0.10

    if best_data["negated_terms"]:
        confidence -= 0.25

    if is_multi_entity_sentence:
        confidence -= 0.30

    confidence = max(
        0.0,
        min(confidence, 1.0)
    )
    matched_keywords = "; ".join(
        best_data["matched_strong"]
        + best_data["matched_support"]
    )

    if best_data["strong_score"] > 0:
        reason = (
            "strong relation keyword evidence "
            "detected near virus-host pair"
        )
    else:
        reason = (
            "weak/supporting relation keyword "
            "evidence detected near virus-host pair"
        )

    if best_data["negated_terms"]:
        reason += "; possible negation detected"

    if is_multi_entity_sentence:
        reason += (
            "; multi-entity list sentence -- pairing not"
            " confirmed specific to this virus-host pair"
        )

    return {
        "relation_type": best_relation,
        "confidence": round(confidence, 2),
        "matched_keywords": matched_keywords,
        "reason": reason,
        "pair_context": context
    }
print("\nRunning context-aware baseline classification...")

results = []

for index, row in df.iterrows():

    classification = classify_relation(
        row["evidence_sentence"],
        row["virus"],
        row["host"],
        bool(
            row.get(
                "is_multi_entity_sentence",
                False
            )
        )
    )
    results.append(classification)

    if (
        (index + 1) % 500 == 0
        or index == len(df) - 1
    ):
        print(
            "Processed:",
            index + 1,
            "/",
            len(df)
        )
result_df = pd.DataFrame(results)

df["relation_type"] = result_df["relation_type"]
df["confidence"] = result_df["confidence"]
df["matched_keywords"] = result_df["matched_keywords"]
df["reason"] = result_df["reason"]
df["pair_context"] = result_df["pair_context"]

if "expert_relation" not in df.columns:
    df["expert_relation"] = ""

if "expert_correct" not in df.columns:
    df["expert_correct"] = ""

if "expert_comments" not in df.columns:
    df["expert_comments"] = ""


print("\n=== CONTEXT-AWARE RELATION CLASSIFICATION ===")

print("\nRelation distribution:")
print(df["relation_type"].value_counts())

print("\nAverage confidence:")
print(
    round(
        df["confidence"].mean(),
        3
    )
)

print("\nConfidence distribution:")
print(
    df["confidence"]
    .value_counts()
    .sort_index()
)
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
print("The evidence_sentence column is the original")
print("sentence used to generate the candidate pair.")
print("The pair_context column shows the local context")
print("used by this context-aware classifier.")
print("expert_relation, expert_correct and")
print("expert_comments are provided for manual review.")
