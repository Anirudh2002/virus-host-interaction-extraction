import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

print("libraries loaded")


NER_REVIEW_PATH = "outputs/tables/9_1_ner_expert_review.csv"
RELATION_REVIEW_PATH = "outputs/tables/9_1_relation_expert_review.csv"

TABLES_DIR = "outputs/tables"
FIGURES_DIR = "outputs/figures"

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RELATION_ERROR_PATH = os.path.join(TABLES_DIR, "9_2_relation_error_analysis.csv")
NER_ERROR_PATH = os.path.join(TABLES_DIR, "9_2_ner_error_analysis.csv")
RELATION_CONFIDENCE_PATH = os.path.join(
    TABLES_DIR, "9_2_relation_confidence_analysis.csv"
)
RELATION_METRICS_PATH = os.path.join(
    TABLES_DIR, "9_2_relation_evaluation_metrics.csv"
)
NER_SUMMARY_PATH = os.path.join(TABLES_DIR, "9_2_ner_evaluation_summary.csv")
SUMMARY_TXT_PATH = os.path.join(TABLES_DIR, "9_2_evaluation_summary.txt")

CM_FIG_PATH = os.path.join(FIGURES_DIR, "9_2_relation_confusion_matrix.png")
CM_NORM_FIG_PATH = os.path.join(
    FIGURES_DIR, "9_2_relation_confusion_matrix_normalized.png"
)
F1_FIG_PATH = os.path.join(FIGURES_DIR, "9_2_relation_f1_by_class.png")
CONF_VS_CORRECT_FIG_PATH = os.path.join(
    FIGURES_DIR, "9_2_relation_confidence_vs_correctness.png"
)


RELATION_CLASSES = ["infection", "resistance", "unknown"]

# The rule classifier's score ladder tops out at 0.85, so a 0.90 threshold can never
# fire and reports 0 incorrect predictions regardless of performance. Use the ceiling.
HIGH_CONFIDENCE_THRESHOLD = 0.85


def is_filled(series):
    s = series.fillna("").astype(str).str.strip()
    return s.ne("")


def normalize_lower(series):
    return series.fillna("").astype(str).str.strip().str.lower()


def assess_ner_completion(ner_df):
    total = len(ner_df)

    virus_filled = is_filled(ner_df["expert_virus_correct"])
    host_filled = is_filled(ner_df["expert_host_correct"])

    reviewed_virus = int(virus_filled.sum())
    reviewed_host = int(host_filled.sum())

    return {
        "total": total,
        "reviewed_virus": reviewed_virus,
        "remaining_virus": total - reviewed_virus,
        "virus_value_counts": normalize_lower(
            ner_df.loc[virus_filled, "expert_virus_correct"]
        ).value_counts().to_dict(),
        "reviewed_host": reviewed_host,
        "remaining_host": total - reviewed_host,
        "host_value_counts": normalize_lower(
            ner_df.loc[host_filled, "expert_host_correct"]
        ).value_counts().to_dict(),
        "complete": bool(virus_filled.all() and host_filled.all()),
    }


def assess_relation_completion(rel_df):
    total = len(rel_df)
    relation_filled = is_filled(rel_df["expert_relation"])
    correct_filled = is_filled(rel_df["expert_correct"])

    return {
        "total": total,
        "reviewed_relation": int(relation_filled.sum()),
        "remaining_relation": total - int(relation_filled.sum()),
        "reviewed_correct": int(correct_filled.sum()),
        "remaining_correct": total - int(correct_filled.sum()),
        "complete": bool(relation_filled.all()),
    }


def print_status_report(ner_status, rel_status):
    print("\n" + "=" * 60)
    print("EXPERT REVIEW COMPLETION STATUS")
    print("=" * 60)

    print(f"\nNER review ({NER_REVIEW_PATH}):")
    print(f"  Total samples: {ner_status['total']}")
    print(
        f"  Reviewed (expert_virus_correct filled): "
        f"{ner_status['reviewed_virus']}"
    )
    print(
        f"  Remaining (expert_virus_correct): "
        f"{ner_status['remaining_virus']}"
    )

    if ner_status["virus_value_counts"]:
        print("  Virus judgement breakdown so far:")
        for value, count in ner_status["virus_value_counts"].items():
            print(f"    {value}: {count}")

    print(
        f"  Reviewed (expert_host_correct filled): "
        f"{ner_status['reviewed_host']}"
    )
    print(
        f"  Remaining (expert_host_correct): "
        f"{ner_status['remaining_host']}"
    )

    if ner_status["host_value_counts"]:
        print("  Host judgement breakdown so far:")
        for value, count in ner_status["host_value_counts"].items():
            print(f"    {value}: {count}")

    print(f"  Complete: {ner_status['complete']}")

    print(f"\nRelation review ({RELATION_REVIEW_PATH}):")
    print(f"  Total samples: {rel_status['total']}")
    print(
        f"  Reviewed (expert_relation filled): "
        f"{rel_status['reviewed_relation']}"
    )
    print(
        f"  Remaining (expert_relation): "
        f"{rel_status['remaining_relation']}"
    )
    print(
        f"  Reviewed (expert_correct filled): "
        f"{rel_status['reviewed_correct']}"
    )
    print(
        f"  Remaining (expert_correct): "
        f"{rel_status['remaining_correct']}"
    )
    print(f"  Complete: {rel_status['complete']}")


def evaluate_relations(rel_df):
    df = rel_df.copy()

    df["expert_relation_norm"] = normalize_lower(df["expert_relation"])
    df["relation_type_norm"] = normalize_lower(df["relation_type"])

    invalid_mask = ~df["expert_relation_norm"].isin(RELATION_CLASSES)
    n_invalid = int(invalid_mask.sum())

    if n_invalid:
        print(
            f"\nWARNING: {n_invalid} expert_relation values are not one of the six "
            f"defined classes {RELATION_CLASSES} and are excluded from metrics below "
            "(shown, not discarded silently):"
        )

        print(
            df.loc[
                invalid_mask,
                ["PMID", "sentence_number", "expert_relation"],
            ].to_string(index=False)
        )

    eval_df = df.loc[~invalid_mask].copy()

    y_true = eval_df["expert_relation_norm"]
    y_pred = eval_df["relation_type_norm"]

    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=RELATION_CLASSES,
            average="macro",
            zero_division=0,
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=RELATION_CLASSES,
            average="weighted",
            zero_division=0,
        )
    )

    precision_per, recall_per, f1_per, support_per = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=RELATION_CLASSES,
            average=None,
            zero_division=0,
        )
    )

    per_class = pd.DataFrame(
        {
            "relation_class": RELATION_CLASSES,
            "precision": precision_per,
            "recall": recall_per,
            "f1": f1_per,
            "support": support_per,
        }
    )

    cm = confusion_matrix(y_true, y_pred, labels=RELATION_CLASSES)
    cm_df = pd.DataFrame(
        cm,
        index=RELATION_CLASSES,
        columns=RELATION_CLASSES,
    )

    row_sums = cm.sum(axis=1, keepdims=True)

    cm_norm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    cm_norm_df = pd.DataFrame(
        cm_norm,
        index=RELATION_CLASSES,
        columns=RELATION_CLASSES,
    )

    correct_filled = is_filled(df["expert_correct"])
    expert_correct_norm = normalize_lower(df["expert_correct"])

    n_expert_correct_reviewed = int(correct_filled.sum())

    expert_correct_yes_rate = (
        float(
            (expert_correct_norm[correct_filled] == "yes").mean()
        )
        if n_expert_correct_reviewed
        else None
    )

    label_agreement_rate = (
        float((y_true == y_pred).mean())
        if len(y_true)
        else None
    )

    disagreement_rows = pd.DataFrame()

    if n_expert_correct_reviewed:
        cf = correct_filled & ~invalid_mask
        both = df.loc[cf].copy()

        both["label_match"] = (
            both["expert_relation_norm"]
            == both["relation_type_norm"]
        )
        both["expert_says_correct"] = (
            normalize_lower(both["expert_correct"]) == "yes"
        )

        disagreement_rows = both.loc[
            both["label_match"] != both["expert_says_correct"]
        ]

    print("\n" + "=" * 60)
    print("RELATION EVALUATION METRICS (expert_relation vs relation_type)")
    print("=" * 60)

    print(
        f"\nRows evaluated: {len(eval_df)} "
        f"(of {len(df)} reviewed; {n_invalid} excluded as out-of-scheme)"
    )
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"Macro   precision/recall/F1: "
        f"{precision_macro:.4f} / "
        f"{recall_macro:.4f} / "
        f"{f1_macro:.4f}"
    )
    print(
        f"Weighted precision/recall/F1: "
        f"{precision_weighted:.4f} / "
        f"{recall_weighted:.4f} / "
        f"{f1_weighted:.4f}"
    )

    print("\nPer-class:")
    print(per_class.to_string(index=False))

    print(
        "\nConfusion matrix "
        "(rows = expert_relation, cols = relation_type):"
    )
    print(cm_df)

    print("\nRow-normalized confusion matrix:")
    print(cm_norm_df.round(3))

    print("\n" + "-" * 60)
    print(
        "Diagnostic: expert_correct agreement "
        "(kept separate from label agreement)"
    )
    print("-" * 60)

    print(
        f"Rows with expert_correct filled: "
        f"{n_expert_correct_reviewed}"
    )

    if expert_correct_yes_rate is not None:
        print(
            f"Share of those marked expert_correct == yes: "
            f"{expert_correct_yes_rate:.4f}"
        )

    print(
        f"Label agreement rate "
        f"(expert_relation == relation_type): "
        f"{label_agreement_rate:.4f}"
    )

    if len(disagreement_rows):
        print(
            f"Rows where expert_correct and label-match disagree: "
            f"{len(disagreement_rows)} "
            "(needs human attention -- not auto-resolved here):"
        )

        print(
            disagreement_rows[
                [
                    "PMID",
                    "sentence_number",
                    "relation_type",
                    "expert_relation",
                    "expert_correct",
                ]
            ].to_string(index=False)
        )

    overall_rows = pd.DataFrame(
        [
            {
                "relation_class": "accuracy",
                "precision": None,
                "recall": None,
                "f1": accuracy,
                "support": len(eval_df),
            },
            {
                "relation_class": "macro_avg",
                "precision": precision_macro,
                "recall": recall_macro,
                "f1": f1_macro,
                "support": len(eval_df),
            },
            {
                "relation_class": "weighted_avg",
                "precision": precision_weighted,
                "recall": recall_weighted,
                "f1": f1_weighted,
                "support": len(eval_df),
            },
        ]
    )

    pd.concat(
        [per_class, overall_rows],
        ignore_index=True,
    ).to_csv(RELATION_METRICS_PATH, index=False)

    print(f"\nSaved: {RELATION_METRICS_PATH}")

    return {
        "df": df,
        "eval_df": eval_df,
        "accuracy": accuracy,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "per_class": per_class,
        "cm": cm_df,
        "cm_norm": cm_norm_df,
        "label_agreement_rate": label_agreement_rate,
        "expert_correct_yes_rate": expert_correct_yes_rate,
        "n_expert_correct_reviewed": n_expert_correct_reviewed,
    }


def run_relation_error_analysis(rel_df):
    df = rel_df.copy()

    df["expert_relation_norm"] = normalize_lower(df["expert_relation"])
    df["relation_type_norm"] = normalize_lower(df["relation_type"])
    df["expert_correct_norm"] = normalize_lower(df["expert_correct"])

    label_mismatch = (
        df["expert_relation_norm"]
        != df["relation_type_norm"]
    )

    marked_incorrect = (
        is_filled(df["expert_correct"])
        & (df["expert_correct_norm"] == "no")
    )

    error_mask = label_mismatch | marked_incorrect

    error_cols = [
        "PMID",
        "sentence_number",
        "relation_type",
        "expert_relation",
        "evidence_sentence",
        "surrounding_context",
        "virus",
        "host",
        "confidence",
        "matched_keywords",
        "reason",
        "expert_correct",
        "expert_comments",
    ]

    errors = df.loc[
        error_mask,
        error_cols,
    ].rename(
        columns={"relation_type": "model_prediction"}
    )

    errors.to_csv(RELATION_ERROR_PATH, index=False)

    print(
        f"\nRelation error analysis: {len(errors)} rows flagged "
        f"-> {RELATION_ERROR_PATH}"
    )

    return errors


def run_confidence_analysis(rel_df):
    df = rel_df.copy()

    df["expert_relation_norm"] = normalize_lower(
        df["expert_relation"]
    )
    df["relation_type_norm"] = normalize_lower(
        df["relation_type"]
    )

    df["is_correct"] = (
        df["expert_relation_norm"]
        == df["relation_type_norm"]
    )

    conf_correct = df.loc[
        df["is_correct"],
        "confidence",
    ]

    conf_incorrect = df.loc[
        ~df["is_correct"],
        "confidence",
    ]

    print("\n" + "-" * 60)
    print("CONFIDENCE vs CORRECTNESS")
    print("-" * 60)

    print(
        "Confidence where expert_relation == relation_type "
        "(correct):"
    )
    print(conf_correct.describe())

    print(
        "\nConfidence where expert_relation != relation_type "
        "(incorrect):"
    )
    print(conf_incorrect.describe())

    high_conf_wrong = df.loc[
        (~df["is_correct"])
        & (df["confidence"] >= HIGH_CONFIDENCE_THRESHOLD)
    ]

    print(
        f"\nIncorrect predictions with confidence >= "
        f"{HIGH_CONFIDENCE_THRESHOLD}: {len(high_conf_wrong)}"
    )

    if len(high_conf_wrong):
        print(
            high_conf_wrong[
                [
                    "PMID",
                    "sentence_number",
                    "relation_type",
                    "expert_relation",
                    "confidence",
                ]
            ].to_string(index=False)
        )

    print(
        "\nNote: relation_type/confidence come from the rule-based pattern classifier "
        "(5_3_1_improved_relation_classification.py). confidence there is a fixed heuristic "
        "score (0.85/0.70/0.55/0.40, minus penalties for competing categories or negation), "
        "not a calibrated probability. This analysis reports whether higher heuristic "
        "confidence tracks expert-judged correctness -- it is NOT a calibration analysis "
        "(no reliability diagram, Brier score, or ECE), and no calibration claim is made."
    )

    out_cols = [
        "PMID",
        "sentence_number",
        "relation_type",
        "expert_relation",
        "is_correct",
        "confidence",
        "matched_keywords",
        "reason",
        "expert_correct",
        "expert_comments",
    ]

    df[out_cols].sort_values(
        "confidence",
        ascending=False,
    ).to_csv(
        RELATION_CONFIDENCE_PATH,
        index=False,
    )

    print(f"\nSaved: {RELATION_CONFIDENCE_PATH}")

    return {
        "conf_correct": conf_correct,
        "conf_incorrect": conf_incorrect,
        "high_conf_wrong": high_conf_wrong,
    }


def make_relation_figures(relation_metrics):
    cm_df = relation_metrics["cm"]
    cm_norm_df = relation_metrics["cm_norm"]
    per_class = relation_metrics["per_class"]
    df = relation_metrics["df"]

    n = len(RELATION_CLASSES)

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(cm_df.values, cmap="Blues")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        RELATION_CLASSES,
        rotation=45,
        ha="right",
    )
    ax.set_yticklabels(RELATION_CLASSES)

    ax.set_xlabel("Rule-classifier prediction (relation_type)")
    ax.set_ylabel("Reviewed label (expert_relation)")
    ax.set_title(
        "Relation Extraction Confusion Matrix (178 reviewed rows)"
    )

    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                int(cm_df.values[i, j]),
                ha="center",
                va="center",
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(
        CM_FIG_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {CM_FIG_PATH}")

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(
        cm_norm_df.values,
        cmap="Blues",
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        RELATION_CLASSES,
        rotation=45,
        ha="right",
    )
    ax.set_yticklabels(RELATION_CLASSES)

    ax.set_xlabel("Rule-classifier prediction (relation_type)")
    ax.set_ylabel("Reviewed label (expert_relation)")
    ax.set_title(
        "Relation Extraction Confusion Matrix, Row-Normalized"
    )

    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{cm_norm_df.values[i, j]:.2f}",
                ha="center",
                va="center",
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(
        CM_NORM_FIG_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {CM_NORM_FIG_PATH}")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        per_class["relation_class"],
        per_class["f1"],
    )

    ax.set_xlabel("Relation class")
    ax.set_ylabel("F1 score")
    ax.set_title(
        "Relation Extraction F1 by Class (178 reviewed rows)"
    )
    ax.set_ylim(0, 1)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
    )

    fig.tight_layout()

    fig.savefig(
        F1_FIG_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {F1_FIG_PATH}")

    df_local = df.copy()
    df_local["is_correct"] = (
        df_local["expert_relation_norm"]
        == df_local["relation_type_norm"]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.boxplot(
        [
            df_local.loc[
                df_local["is_correct"],
                "confidence",
            ].dropna(),
            df_local.loc[
                ~df_local["is_correct"],
                "confidence",
            ].dropna(),
        ],
        tick_labels=["Correct", "Incorrect"],
    )

    ax.axhline(
        HIGH_CONFIDENCE_THRESHOLD,
        linestyle="--",
        linewidth=1,
        color="red",
    )

    ax.set_ylabel("Model confidence (heuristic score)")
    ax.set_title("Confidence vs Reviewed Correctness")

    fig.tight_layout()

    fig.savefig(
        CONF_VS_CORRECT_FIG_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


NER_JUDGEMENT_VALUES = [
    "yes",
    "no",
    "partial",
    "n_a",
]


def _summarize_ner_column(df, column, label):

    judgement = normalize_lower(df[column])

    total = len(df)

    n_correct = int((judgement == "yes").sum())
    n_partial = int((judgement == "partial").sum())
    n_incorrect = int((judgement == "no").sum())
    n_na = int((judgement == "n_a").sum())

    n_other = (
        total
        - n_correct
        - n_partial
        - n_incorrect
        - n_na
    )

    if n_other:
        print(
            f"\nWARNING: {n_other} {column} values are not one of "
            f"{NER_JUDGEMENT_VALUES} and are excluded from the proportions below:"
        )

        print(
            df.loc[
                ~judgement.isin(NER_JUDGEMENT_VALUES),
                ["PMID", "sentence_number", column],
            ].to_string(index=False)
        )

    denom = total - n_other - n_na

    prop_correct = (
        n_correct / denom
        if denom
        else None
    )

    prop_partial = (
        n_partial / denom
        if denom
        else None
    )

    prop_incorrect = (
        n_incorrect / denom
        if denom
        else None
    )

    print(
        f"\n{label}: scored {denom} "
        f"(of {total}; {n_na} marked n/a, {n_other} invalid)"
    )

    if denom:
        print(
            f"  Fully correct: {n_correct} "
            f"({prop_correct:.4f})"
        )
        print(
            f"  Partial:       {n_partial} "
            f"({prop_partial:.4f})"
        )
        print(
            f"  Incorrect:     {n_incorrect} "
            f"({prop_incorrect:.4f})"
        )

    return {
        "entity_type": label,
        "total_samples": total,
        "reviewed": total - n_other,
        "not_applicable": n_na,
        "excluded_invalid_value": n_other,
        "scored": denom,
        "fully_correct": n_correct,
        "partial": n_partial,
        "incorrect": n_incorrect,
        "proportion_fully_correct": prop_correct,
        "proportion_partial": prop_partial,
        "proportion_incorrect": prop_incorrect,
    }


def evaluate_ner(ner_df):
    print("\n" + "=" * 60)
    print(
        "NER SENTENCE-LEVEL EXPERT-REVIEW METRICS -- "
        "VIRUS vs HOST"
    )
    print("=" * 60)

    print(
        "\nThis is a sentence-level expert-agreement metric per entity type, not standard "
        "token/entity-level seqeval F1 -- expert_virus_correct / expert_host_correct each "
        "record one holistic yes/no/partial/n_a judgement per sentence, not per-entity gold "
        "spans, so this cannot report true precision/recall (recall specifically needs a blind "
        "annotation pass that does not exist yet -- see LIMITATIONS below)."
    )

    virus_summary = _summarize_ner_column(
        ner_df,
        "expert_virus_correct",
        "virus",
    )

    host_summary = _summarize_ner_column(
        ner_df,
        "expert_host_correct",
        "host",
    )

    summary = pd.DataFrame(
        [virus_summary, host_summary]
    )

    summary.to_csv(
        NER_SUMMARY_PATH,
        index=False,
    )

    print(f"\nSaved: {NER_SUMMARY_PATH}")

    return {
        "virus": virus_summary,
        "host": host_summary,
    }


def run_ner_error_analysis(ner_df):
    df = ner_df.copy()

    df["virus_judgement"] = normalize_lower(
        df["expert_virus_correct"]
    )
    df["host_judgement"] = normalize_lower(
        df["expert_host_correct"]
    )

    error_mask = (
        df["virus_judgement"].isin(["no", "partial"])
        | df["host_judgement"].isin(["no", "partial"])
    )

    error_cols = [
        "PMID",
        "sentence_number",
        "sentence",
        "detected_viruses",
        "detected_hosts",
        "expert_virus_correct",
        "expert_host_correct",
        "expert_missed_entities",
        "expert_comments",
    ]

    errors = df.loc[
        error_mask,
        error_cols,
    ]

    errors.to_csv(
        NER_ERROR_PATH,
        index=False,
    )

    print(
        f"\nNER error analysis: {len(errors)} rows flagged "
        f"-> {NER_ERROR_PATH}"
    )

    return errors


def write_summary_txt(
    ner_status,
    rel_status,
    relation_metrics,
    ner_summary,
    confidence_result,
):
    lines = []

    lines.append("EXPERT REVIEW EVALUATION SUMMARY")
    lines.append("=" * 60)

    lines.append(
        f"NER review complete: {ner_status['complete']} "
        f"(virus: {ner_status['reviewed_virus']}/{ner_status['total']}, "
        f"host: {ner_status['reviewed_host']}/{ner_status['total']} reviewed)"
    )

    lines.append(
        f"Relation review complete: {rel_status['complete']} "
        f"({rel_status['reviewed_relation']}/{rel_status['total']} "
        f"expert_relation filled, "
        f"{rel_status['reviewed_correct']}/{rel_status['total']} "
        f"expert_correct filled)"
    )

    lines.append("")

    if relation_metrics is not None:
        lines.append(
            "RELATION EXTRACTION METRICS (expert-reviewed)"
        )
        lines.append(
            f"  Accuracy: {relation_metrics['accuracy']:.4f}"
        )
        lines.append(
            f"  Macro F1: {relation_metrics['macro_f1']:.4f}"
        )
        lines.append(
            f"  Weighted F1: {relation_metrics['weighted_f1']:.4f}"
        )

        pc_supported = relation_metrics["per_class"][
            relation_metrics["per_class"]["support"] > 0
        ]

        pc_supported = pc_supported.sort_values(
            "f1",
            ascending=False,
        )

        if len(pc_supported):
            best = pc_supported.iloc[0]
            worst = pc_supported.iloc[-1]

            lines.append(
                f"  Best-performing class: "
                f"{best['relation_class']} "
                f"(F1={best['f1']:.4f}, "
                f"support={int(best['support'])})"
            )

            lines.append(
                f"  Worst-performing class: "
                f"{worst['relation_class']} "
                f"(F1={worst['f1']:.4f}, "
                f"support={int(worst['support'])})"
            )

        lines.append(
            f"  Label agreement rate "
            f"(expert_relation == relation_type): "
            f"{relation_metrics['label_agreement_rate']:.4f}"
        )

        if relation_metrics["expert_correct_yes_rate"] is not None:
            lines.append(
                f"  expert_correct == yes rate "
                f"(separate diagnostic, not the metric above): "
                f"{relation_metrics['expert_correct_yes_rate']:.4f}"
            )

        if confidence_result is not None:
            lines.append(
                f"  High-confidence "
                f"(>= {HIGH_CONFIDENCE_THRESHOLD}) "
                f"incorrect predictions: "
                f"{len(confidence_result['high_conf_wrong'])}"
            )

    else:
        lines.append(
            "RELATION EXTRACTION METRICS: NOT CALCULATED -- "
            f"{rel_status['remaining_relation']} of "
            f"{rel_status['total']} rows still need "
            f"expert_relation filled in "
            f"{RELATION_REVIEW_PATH}."
        )

    lines.append("")

    if ner_summary is not None:
        lines.append(
            "NER SENTENCE-LEVEL EXPERT-REVIEW RESULTS "
            "(virus vs host, separate)"
        )

        for entity_type in ("virus", "host"):
            s = ner_summary[entity_type]

            lines.append(
                f"  {entity_type.upper()}:"
            )

            lines.append(
                f"    Scored: {s['scored']}/"
                f"{s['total_samples']} "
                f"(n/a: {s['not_applicable']})"
            )

            if s["scored"]:
                lines.append(
                    f"    Fully correct: "
                    f"{s['fully_correct']} "
                    f"({s['proportion_fully_correct']:.4f})"
                )

                lines.append(
                    f"    Partial: {s['partial']} "
                    f"({s['proportion_partial']:.4f})"
                )

                lines.append(
                    f"    Incorrect: {s['incorrect']} "
                    f"({s['proportion_incorrect']:.4f})"
                )

    else:
        lines.append(
            "NER SENTENCE-LEVEL METRICS: NOT CALCULATED -- "
            f"{ner_status['remaining_virus']} of "
            f"{ner_status['total']} rows still need "
            f"expert_virus_correct, and "
            f"{ner_status['remaining_host']} still need "
            f"expert_host_correct, filled in "
            f"{NER_REVIEW_PATH}."
        )

    lines.append("")

    lines.append("LIMITATIONS")

    lines.append(
        "  - Three relation classes (infection, resistance, unknown), per PROJECT_BRIEF.md's "
        "original design. An interim six-class scheme was implemented and then collapsed "
        "back to three on 2026-08-17 per domain-expert guidance."
    )

    lines.append(
        "  - relation_type/confidence come from the rule-based pattern classifier "
        "(5_3_1_improved_relation_classification.py). confidence is a fixed heuristic score, "
        "not a calibrated probability -- no calibration claim is made here."
    )

    lines.append(
        "  - NER's expert_virus_correct / expert_host_correct are holistic per-sentence, "
        "per-entity-type yes/no/partial/n_a judgements, not entity-level precision/recall/F1 -- "
        "they report a correctness rate on what the model DID output, not recall of what it "
        "missed entirely. expert_missed_entities is free text and was not converted into gold "
        "spans. A true per-type entity-level score needs a blind annotation pass (mark all "
        "entities in a raw sentence with no model predictions shown) that does not exist yet."
    )

    lines.append(
        "  - The source spreadsheet's (poxviruses_papers.xlsx) virus/host columns are never "
        "treated as gold standard anywhere in this script -- expert_relation, "
        "expert_virus_correct, and expert_host_correct are the only reference labels used."
    )

    with open(SUMMARY_TXT_PATH, "w") as f:
        f.write(
            "\n".join(lines)
            + "\n"
        )

    print(f"\nSaved: {SUMMARY_TXT_PATH}")


def main():
    if not os.path.exists(NER_REVIEW_PATH):
        raise FileNotFoundError(
            f"NER expert review file not found: "
            f"{NER_REVIEW_PATH}"
        )

    if not os.path.exists(RELATION_REVIEW_PATH):
        raise FileNotFoundError(
            f"Relation expert review file not found: "
            f"{RELATION_REVIEW_PATH}"
        )

    ner_df = pd.read_csv(NER_REVIEW_PATH)
    rel_df = pd.read_csv(RELATION_REVIEW_PATH)

    ner_status = assess_ner_completion(ner_df)
    rel_status = assess_relation_completion(rel_df)

    print_status_report(
        ner_status,
        rel_status,
    )

    relation_metrics = None
    confidence_result = None
    ner_summary = None

    if rel_status["complete"]:
        relation_metrics = evaluate_relations(rel_df)

        run_relation_error_analysis(rel_df)

        confidence_result = run_confidence_analysis(rel_df)

        make_relation_figures(relation_metrics)

    else:
        print(
            f"\nRelation metrics NOT calculated: "
            f"expert_relation is incomplete "
            f"({rel_status['remaining_relation']} of "
            f"{rel_status['total']} rows still need review)."
        )

    if ner_status["complete"]:
        ner_summary = evaluate_ner(ner_df)
        run_ner_error_analysis(ner_df)

    else:
        print(
            "\nNER sentence-level metrics NOT calculated: "
            "expert_virus_correct/"
            f"expert_host_correct incomplete "
            f"({ner_status['remaining_virus']} virus, "
            f"{ner_status['remaining_host']} host rows of "
            f"{ner_status['total']} still need review)."
        )

    write_summary_txt(
        ner_status,
        rel_status,
        relation_metrics,
        ner_summary,
        confidence_result,
    )

    overall_complete = (
        ner_status["complete"]
        and rel_status["complete"]
    )

    print("\n" + "=" * 60)

    if not overall_complete:
        print("EXPERT REVIEW INCOMPLETE -- STOPPING HERE")
        print("=" * 60)

        if not rel_status["complete"]:
            print(
                f"Relation review: "
                f"{rel_status['remaining_relation']} of "
                f"{rel_status['total']} rows still need "
                f"expert_relation filled in "
                f"{RELATION_REVIEW_PATH}."
            )

        if not ner_status["complete"]:
            print(
                f"NER review: "
                f"{ner_status['remaining_virus']} of "
                f"{ner_status['total']} rows still need "
                f"expert_virus_correct, and "
                f"{ner_status['remaining_host']} still need "
                f"expert_host_correct, filled in "
                f"{NER_REVIEW_PATH}."
            )

        print(
            "\nNo misleading final metrics were calculated "
            "for the incomplete section(s) above."
        )

        sys.exit(0)

    else:
        print(
            "EXPERT REVIEW COMPLETE -- full metrics computed "
            "above and saved to outputs/."
        )
        print("=" * 60)


if __name__ == "__main__":
    main()
