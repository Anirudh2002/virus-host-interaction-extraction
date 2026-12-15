import os
import re
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

RELATIONS = ["infection", "resistance", "unknown"]

INFECTION_STRONG = [
    "infect", "infected", "infection", "infecting", "infection of",
    "experimental infection", "natural infection", "viral infection",
    "virus infection", "caused infection", "infection occurred",
    "replicate", "replicated", "replication", "replicates", "replicating",
    "viral replication", "virus replication", "growth of", "grew in",
    "grown in", "propagation", "transmission", "transmitted", "transmit",
    "spread", "spreads", "spread to", "contact transmission",
    "direct transmission", "horizontal transmission", "susceptible",
    "susceptibility", "permissive", "permissiveness", "supports infection",
    "supports replication", "supported infection", "supported replication",
    "pathogenic", "pathogenicity", "induced", "induce", "induces",
    "causes", "cause", "causing", "causal agent", "etiological agent",
    "responsible for", "transmissible",
]

INFECTION_SUPPORT = [
    "pathogenesis", "disease", "lesion", "clinical signs", "clinical disease",
    "developed disease", "developed lesions", "inoculated", "growth",
    "culture", "cultured", "propagated", "produced virus", "virus production",
    "virus yield", "viral yield", "titres", "titer", "contact", "outbreak",
    "epidemic", "secondary infection", "secondary transmission", "sensitive",
    "sensitivity", "permissive cells", "permissive cell", "host range",
    "immunized", "immunization",
]

RESISTANCE_STRONG = [
    "resistant", "resistance", "refractory", "restricted", "restriction",
    "unable to replicate", "unable to grow", "failed to replicate",
    "failed to grow", "did not replicate", "did not grow", "no replication",
    "no growth",
    "nonpermissive", "non-permissive",
]

RESISTANCE_SUPPORT = [
    "inhibited", "inhibition", "blocked", "not susceptible", "insensitive",
]

relation_rules = {
    "infection": {"strong": INFECTION_STRONG, "support": INFECTION_SUPPORT},
    "resistance": {"strong": RESISTANCE_STRONG, "support": RESISTANCE_SUPPORT},
}

RESTRICTION_FP_TERMS = [
    "mhc", "hla", "restriction enzyme", "restriction site", "restriction digest",
    "restriction fragment", "restriction endonuclease", "rflp",
    "ctl", "cytotoxic t lymphocyte", "cytotoxic t-lymphocyte",
    "t-cell response", "t cell response", "immunodominant", "epitope",
    "haplotype", "class i", "class ii",
    "biosafety", "select agent",
]

INHIBITION_FP_TERMS = [
    "hemagglutination inhibition", "hi antibody", "hi titre", "hi titer",
    "antibody response", "antibody titre", "antibody titer",
    "cytotoxic effect", "tnf", "neutralization", "neutralizing antibody",
    "antiviral activity", "antiviral response", "pkr",
]

NONPERMISSIVE_FP_TERMS = ["nonpermissive", "non-permissive"]

FP_FILTERS = {
    "restricted": RESTRICTION_FP_TERMS,
    "restriction": RESTRICTION_FP_TERMS,
    "inhibited": INHIBITION_FP_TERMS,
    "inhibition": INHIBITION_FP_TERMS,
    "blocked": INHIBITION_FP_TERMS,
    "permissive": NONPERMISSIVE_FP_TERMS,
    "permissiveness": NONPERMISSIVE_FP_TERMS,
    "permissive cells": NONPERMISSIVE_FP_TERMS,
    "permissive cell": NONPERMISSIVE_FP_TERMS,
}

NEGATION_TERMS = [
    "not", "no", "never", "neither", "without", "did not", "does not",
    "do not", "was not", "were not", "could not", "cannot", "unable to",
    "failed to", "failure to",
]


def is_known_false_positive(context, keyword):
    terms = FP_FILTERS.get(keyword)
    if not terms:
        return False
    return any(term in context for term in terms)


def normalise_text(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def find_term_positions(text, term):
    text = normalise_text(text)
    term = normalise_text(term)
    if not term:
        return []
    pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
    return [m.start() for m in re.finditer(pattern, text)]


def has_negation_near_keyword(text, keyword, max_distance=60):
    text = normalise_text(text)
    keyword = normalise_text(keyword)
    positions = find_term_positions(text, keyword)
    if not positions:
        return False
    for position in positions:
        before = text[max(0, position - max_distance):position]
        for negation in NEGATION_TERMS:
            if re.search(r"(?<!\w)" + re.escape(negation) + r"\s*$", before):
                return True
    return False


def score_relation(context, relation):
    context = normalise_text(context)
    strong_score = 0
    support_score = 0
    matched_strong = []
    matched_support = []
    credited_spans = []

    def keyword_spans(keyword):
        length = len(normalise_text(keyword))
        return [(p, p + length) for p in find_term_positions(context, keyword)]

    def overlaps_credited(spans):
        return any(
            start < c_end and end > c_start
            for start, end in spans
            for c_start, c_end in credited_spans
        )

    for keyword in relation_rules[relation]["strong"]:
        if keyword in context:
            if is_known_false_positive(context, keyword):
                continue
            if has_negation_near_keyword(context, keyword):
                continue
            strong_score += 3
            matched_strong.append(keyword)
            credited_spans.extend(keyword_spans(keyword))

    for keyword in relation_rules[relation]["support"]:
        if keyword in context:
            if is_known_false_positive(context, keyword):
                continue
            if has_negation_near_keyword(context, keyword):
                continue
            support_score += 1
            matched_support.append(keyword)
            credited_spans.extend(keyword_spans(keyword))

    if relation == "resistance":
        for keyword in relation_rules["infection"]["strong"]:
            if keyword in context and has_negation_near_keyword(context, keyword):
                spans = keyword_spans(keyword)
                if overlaps_credited(spans):
                    continue
                strong_score += 3
                matched_strong.append("not " + keyword)
                credited_spans.extend(spans)

    total = strong_score + support_score
    return {
        "score": total,
        "strong_score": strong_score,
        "support_score": support_score,
        "matched_strong": matched_strong,
        "matched_support": matched_support,
    }


def classify(context):
    scores = {r: score_relation(context, r) for r in relation_rules}
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1]["score"], -item[1]["strong_score"], -item[1]["support_score"]),
    )
    best_relation, best_data = ranked[0]
    if best_data["score"] == 0:
        return "unknown", []
    return best_relation, best_data["matched_strong"] + best_data["matched_support"]


def find_entity_position(text, entity):
    positions = find_term_positions(text, entity)
    return positions[0] if positions else None


def extract_pair_context(sentence, virus, host, context_window=100):
    text = normalise_text(sentence)
    virus_position = find_entity_position(text, virus)
    host_position = find_entity_position(text, host)
    if virus_position is None or host_position is None:
        return text
    pair_start = min(virus_position, host_position)
    pair_end = max(
        virus_position + len(normalise_text(virus)),
        host_position + len(normalise_text(host)),
    )
    start = max(0, pair_start - context_window)
    end = min(len(text), pair_end + context_window)
    return text[start:end]


def build_context(row):
    return extract_pair_context(row["evidence_sentence"], row["virus"], row["host"])


def require_gold_splits(paths: list[str]) -> None:
    problems = []
    for path in paths:
        if not os.path.exists(path):
            problems.append(f"  MISSING     {path}")
            continue
        if "expert_relation" not in pd.read_csv(path, nrows=0).columns:
            problems.append(f"  NO LABELS   {path} -- no 'expert_relation' column")
            continue
        labels = pd.read_csv(path, usecols=["expert_relation"])["expert_relation"]
        n_blank = int(labels.isna().sum())
        if n_blank:
            problems.append(
                f"  UNLABELLED  {path} -- {n_blank}/{len(labels)} rows have no expert_relation"
            )

    if not problems:
        return

    raise SystemExit(
        "\n".join([
            "",
            "Gold evaluation cannot run -- the hand-annotated evaluation set is unusable:",
            *problems,
            "",
            "These splits derive from outputs/tables/9_1_relation_expert_review.csv and are",
            "gitignored, so they cannot be recovered from git. Re-running 9_1 (or anything",
            "upstream of it) overwrites that file and destroys the expert_relation labels.",
            "",
            "Nothing was written. The committed results of the last complete run are still in",
            "outputs/tables/9_3_gold_transformer_evaluation.csv and",
            "outputs/tables/9_4_gold_rule_classifier_evaluation.csv. Nothing overwrote them,",
            "so read them directly. In a git working copy an accidental edit can be undone",
            "with: git checkout HEAD -- <path>",
        ])
    )


def evaluate(split_name):
    path = f"outputs/tables/gold_{split_name}_split.csv"
    df = pd.read_csv(path)
    df["context"] = df.apply(build_context, axis=1)
    results = df["context"].apply(classify)
    df["new_relation_type"] = results.apply(lambda x: x[0])
    df["new_matched_keywords"] = results.apply(lambda x: "; ".join(x[1]))

    y_true = df["expert_relation"]
    y_pred = df["new_relation_type"]
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=RELATIONS, zero_division=0)
    report = classification_report(y_true, y_pred, labels=RELATIONS, zero_division=0, output_dict=True)

    print(f"\n=== {split_name.upper()} (n={len(df)}) ===")
    print(f"Accuracy: {acc:.4f}  Macro-F1: {macro_f1:.4f}")
    print(classification_report(y_true, y_pred, labels=RELATIONS, zero_division=0))

    df.to_csv(f"outputs/tables/9_4_gold_{split_name}_predictions.csv", index=False)

    return {
        "split": split_name,
        "n": len(df),
        "accuracy": acc,
        "macro_f1": macro_f1,
        **{f"{label}_f1": report[label]["f1-score"] for label in RELATIONS},
        **{f"{label}_precision": report[label]["precision"] for label in RELATIONS},
        **{f"{label}_recall": report[label]["recall"] for label in RELATIONS},
    }


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    splits = ["dev", "test"] if which == "both" else [which]

    require_gold_splits([f"outputs/tables/gold_{s}_split.csv" for s in splits])

    rows = [evaluate(split) for split in splits]

    result_df = pd.DataFrame(rows)
    result_df.to_csv("outputs/tables/9_4_gold_rule_classifier_evaluation.csv", index=False)
    print(f"\nSaved: outputs/tables/9_4_gold_rule_classifier_evaluation.csv")


if __name__ == "__main__":
    main()
