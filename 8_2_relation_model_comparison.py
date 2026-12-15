import json
import os
import glob

import pandas as pd

print("libraries loaded")

RUNS_DIR = "runs"
TABLES_DIR = "outputs/tables"

os.makedirs(TABLES_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(
    TABLES_DIR,
    "8_2_relation_model_comparison.csv"
)

OUTPUT_TXT_PATH = os.path.join(
    TABLES_DIR,
    "8_2_relation_model_comparison.txt"
)

EXPECTED_MODELS = {
    "dmis-lab/biobert-base-cased-v1.2": "BioBERT",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBERT",
    "allenai/scibert_scivocab_uncased": "SciBERT",
}

EXPECTED_CONFIG_PATHS = {
    "dmis-lab/biobert-base-cased-v1.2":
        "configs/relation_extraction_biobert.yaml",

    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext":
        "configs/relation_extraction_pubmedbert.yaml",

    "allenai/scibert_scivocab_uncased":
        "configs/relation_extraction_scibert.yaml",
}

RELATION_CLASSES = [
    "infection",
    "resistance",
    "unknown"
]


def find_latest_run_per_model():

    latest = {}

    paths = sorted(
        glob.glob(
            os.path.join(
                RUNS_DIR,
                "*",
                "metrics.json"
            )
        )
    )

    for metrics_path in paths:

        run_dir = os.path.dirname(
            metrics_path
        )

        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        model_name = metrics.get(
            "model_name"
        )

        if model_name not in EXPECTED_MODELS:
            continue

        if (
            metrics.get("config_path")
            != EXPECTED_CONFIG_PATHS[model_name]
        ):
            continue

        latest[model_name] = (
            run_dir,
            metrics
        )

    return latest
def build_comparison_table(latest_by_model):

    rows = []

    for model_name, short_name in EXPECTED_MODELS.items():

        if model_name not in latest_by_model:

            rows.append({
                "model": short_name,
                "hf_model_name": model_name,
                "status": "NOT TRAINED",
                "run_dir": None,
                "accuracy": None,
                "macro_f1": None,
                "weighted_f1": None,
                "infection_f1": None,
                "resistance_f1": None,
                "resistance_recall": None,
                "unknown_f1": None,
                "dataset_size": None,
                "train_examples": None,
                "validation_examples": None,
                "seed": None,
            })

            continue

        run_dir, metrics = latest_by_model[
            model_name
        ]

        pcr = metrics[
            "per_class_report"
        ]

        rows.append({
            "model": short_name,
            "hf_model_name": model_name,
            "status": "trained",
            "run_dir": run_dir,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": pcr["weighted avg"]["f1-score"],
            "infection_f1": pcr["infection"]["f1-score"],
            "resistance_f1": pcr["resistance"]["f1-score"],
            "resistance_recall": pcr["resistance"]["recall"],
            "unknown_f1": pcr["unknown"]["f1-score"],
            "dataset_size": metrics["dataset_size"],
            "train_examples": metrics["train_examples"],
            "validation_examples": metrics["validation_examples"],
            "seed": metrics["seed"],
        })

    return pd.DataFrame(rows)


def write_summary_txt(df):

    lines = []

    lines.append(
        "RELATION EXTRACTION MODEL COMPARISON"
    )

    lines.append(
        "=" * 60
    )

    lines.append(
        "Same config, hyperparameters, seed and split were used "
        "for the model comparison."
    )

    lines.append("")

    trained = df[
        df["status"] == "trained"
    ]

    missing = df[
        df["status"] != "trained"
    ]

    for _, row in df.iterrows():

        lines.append(
            f"{row['model']} ({row['hf_model_name']})"
        )

        if row["status"] != "trained":

            lines.append(
                "  STATUS: NOT TRAINED -- no metrics available."
            )

        else:

            lines.append(
                f"  Run: {row['run_dir']}"
            )

            lines.append(
                f"  Accuracy: {row['accuracy']:.4f}"
            )

            lines.append(
                f"  Macro F1: {row['macro_f1']:.4f}"
            )

            lines.append(
                f"  Weighted F1: {row['weighted_f1']:.4f}"
            )

            lines.append(
                f"  Per-class F1 -- infection: "
                f"{row['infection_f1']:.4f}, "
                f"resistance: {row['resistance_f1']:.4f} "
                f"(recall={row['resistance_recall']:.4f}), "
                f"unknown: {row['unknown_f1']:.4f}"
            )

        lines.append("")

    if len(trained) >= 2:

        best_macro = trained.loc[
            trained["macro_f1"].idxmax()
        ]

        best_resistance = trained.loc[
            trained["resistance_f1"].idxmax()
        ]

        lines.append(
            f"Best macro-F1: {best_macro['model']} "
            f"({best_macro['macro_f1']:.4f})"
        )

        lines.append(
            f"Best resistance F1: "
            f"{best_resistance['model']} "
            f"({best_resistance['resistance_f1']:.4f})"
        )

        lines.append(
            "Caveat: resistance support is only 4 rows "
            "in the validation split, so differences for "
            "this class are not statistically reliable."
        )

        lines.append("")

        lines.append(
            "IMPORTANT: these numbers come from the weak-label "
            "validation split and should not be treated as the "
            "headline relation-extraction result."
        )

        lines.append(
            "The gold-set evaluation is handled separately."
        )

        lines.append("")

    if len(missing):

        lines.append(
            "NOT YET TRAINED: "
            + ", ".join(
                missing["model"].tolist()
            )
        )

        lines.append(
            "Run the missing model config to finish "
            "the 3-way comparison."
        )

    with open(
        OUTPUT_TXT_PATH,
        "w"
    ) as f:

        f.write(
            "\n".join(lines)
            + "\n"
        )

    print(
        "\n".join(lines)
    )

    print(
        f"\nSaved: {OUTPUT_TXT_PATH}"
    )

def main():

    latest_by_model = (
        find_latest_run_per_model()
    )

    df = build_comparison_table(
        latest_by_model
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"Saved: {OUTPUT_PATH}\n"
    )

    write_summary_txt(df)


if __name__ == "__main__":
    main()
