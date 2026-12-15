import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

RELATIONS = ["infection", "resistance", "unknown"]

MAX_LENGTH = 256

CHECKPOINTS = {
    "biobert": "outputs/8_1_biobert_relation_model",
    "pubmedbert": "outputs/8_1_relation_model_pubmedbert",
    "biobert_resistance_boost": "outputs/8_1_relation_model_biobert_resistance_boost",
    "scibert": "outputs/8_1_relation_model_scibert",
}


def normalise_name(name):
    name = str(name).lower().strip()
    return re.sub(r"\s+", " ", name)


def make_virus_variants(name):
    name = normalise_name(name)
    variants = {name}
    if name.endswith(" virus"):
        variants.add(name[:-6].strip())
    variants.add(name.replace("-", " "))
    variants.add(name.replace(" ", "-"))
    return {v for v in variants if len(v) > 2}


HOST_ALIASES = {
    "homo sapiens": ["human", "humans", "human being", "human beings"],
    "bos taurus": ["cattle", "cow", "cows", "bovine"],
    "ovis aries": ["sheep", "ovine"],
    "capra hircus": ["goat", "goats", "caprine"],
    "gallus gallus": ["chicken", "chickens", "poultry"],
    "oryctolagus cuniculus": ["rabbit", "rabbits"],
    "equus caballus": ["horse", "horses", "equine"],
    "mus musculus": ["mouse", "mice"],
    "macaca fascicularis": ["cynomolgus monkey", "cynomolgus monkeys"],
    "macaca mulatta": ["rhesus monkey", "rhesus monkeys", "rhesus macaque", "rhesus macaques"],
    "felis catus": ["cat", "cats", "feline"],
    "sus scrofa": ["pig", "pigs", "swine"],
    "rattus norvegicus": ["rat", "rats"],
    "sciurus vulgaris": ["squirrel", "squirrels"],
    "procyon lotor": ["raccoon", "raccoons"],
}


def make_host_variants(name):
    name = normalise_name(name)
    variants = {name}
    if name in HOST_ALIASES:
        variants.update(HOST_ALIASES[name])
    return {v for v in variants if len(v) > 2}


def mask_variant_matches(text, variants):
    masked = text
    for variant in sorted(variants, key=len, reverse=True):
        pattern = r"(?<![a-z])" + re.escape(variant) + r"(?![a-z])"
        masked = re.sub(pattern, lambda m: "\0" * len(m.group()), masked, flags=re.IGNORECASE)
    return masked


def mark_entities(text, virus, host):
    text = str(text)
    virus_variants = make_virus_variants(virus)
    host_variants = make_host_variants(host)

    host_search_text = mask_variant_matches(text, virus_variants)
    host_marked = False
    for variant in sorted(host_variants, key=len, reverse=True):
        pattern = r"(?<![a-z])" + re.escape(variant) + r"(?![a-z])"
        match = re.search(pattern, host_search_text, flags=re.IGNORECASE)
        if match:
            text = text[:match.start()] + "[HOST] " + match.group() + " [/HOST]" + text[match.end():]
            host_marked = True
            break

    virus_marked = False
    for variant in sorted(virus_variants, key=len, reverse=True):
        pattern = r"(?<![a-z])" + re.escape(variant) + r"(?![a-z])"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            text = text[:match.start()] + "[VIRUS] " + match.group() + " [/VIRUS]" + text[match.end():]
            virus_marked = True
            break

    return text, virus_marked, host_marked


def build_context(row):
    evidence = str(row["evidence_sentence"]).strip()
    surrounding = str(row.get("surrounding_context", "")).strip()
    if surrounding and surrounding.lower() != "nan":
        surrounding = surrounding.replace(" / ", " ")
        return f"{evidence} {surrounding}"
    return evidence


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


def load_gold_split(path):
    df = pd.read_csv(path).copy()
    df["context"] = df.apply(build_context, axis=1)
    marked = df.apply(lambda r: mark_entities(r["context"], r["virus"], r["host"]), axis=1)
    df["text"] = marked.apply(lambda x: x[0])
    df["virus_marked"] = marked.apply(lambda x: x[1])
    df["host_marked"] = marked.apply(lambda x: x[2])
    return df


@torch.no_grad()
def predict(model, tokenizer, texts, device):
    model.eval()
    preds = []
    for i in range(0, len(texts), 16):
        batch = texts[i:i + 16]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
        logits = model(**enc).logits
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def evaluate_checkpoint(name, path, splits):
    if not os.path.isdir(path) or not os.path.exists(os.path.join(path, "config.json")):
        print(f"[{name}] SKIP -- no saved model at {path}")
        return []

    print(f"\n=== {name} ({path}) ===")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)

    id2label = model.config.id2label
    rows_out = []

    for split_name, df in splits.items():
        marked_mask = df["virus_marked"] & df["host_marked"]
        usable = df[marked_mask]
        skipped = len(df) - len(usable)
        if skipped:
            print(f"  [{split_name}] {skipped}/{len(df)} rows skipped -- entity not marked in reconstructed context")

        if len(usable) == 0:
            continue

        pred_ids = predict(model, tokenizer, usable["text"].tolist(), device)
        pred_labels = [id2label[i] for i in pred_ids]
        y_true = usable["expert_relation"].tolist()

        acc = accuracy_score(y_true, pred_labels)
        macro_f1 = f1_score(y_true, pred_labels, average="macro", labels=RELATIONS, zero_division=0)
        report = classification_report(y_true, pred_labels, labels=RELATIONS, zero_division=0, output_dict=True)

        print(f"  [{split_name}] n={len(usable)}  accuracy={acc:.4f}  macro_f1={macro_f1:.4f}")
        for label in RELATIONS:
            r = report[label]
            print(f"    {label:12s} P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1-score']:.2f} support={int(r['support'])}")

        rows_out.append({
            "model": name,
            "split": split_name,
            "n_scored": len(usable),
            "n_skipped": skipped,
            "accuracy": acc,
            "macro_f1": macro_f1,
            **{f"{label}_f1": report[label]["f1-score"] for label in RELATIONS},
            **{f"{label}_recall": report[label]["recall"] for label in RELATIONS},
            **{f"{label}_precision": report[label]["precision"] for label in RELATIONS},
        })

    return rows_out


def main():
    require_gold_splits([
        "outputs/tables/gold_dev_split.csv",
        "outputs/tables/gold_test_split.csv",
    ])

    splits = {
        "dev": load_gold_split("outputs/tables/gold_dev_split.csv"),
        "test": load_gold_split("outputs/tables/gold_test_split.csv"),
    }

    all_rows = []
    for name, path in CHECKPOINTS.items():
        all_rows.extend(evaluate_checkpoint(name, path, splits))

    if not all_rows:
        print("\nNo checkpoints were evaluated.")
        return

    result_df = pd.DataFrame(all_rows)
    out_path = "outputs/tables/9_3_gold_transformer_evaluation.csv"
    result_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(result_df[["model", "split", "n_scored", "accuracy", "macro_f1", "resistance_f1", "resistance_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
