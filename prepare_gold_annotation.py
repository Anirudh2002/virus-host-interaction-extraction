
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import pandas as pd
import yaml

from src.annotation.constants import RESISTANCE_CLASS
from src.annotation.ids import make_sample_id
from src.annotation.ner_schema import (
    NER_PROVENANCE_COLUMNS,
    NER_WORKING_COLUMNS,
    build_ner_annotation_frame,
)
from src.annotation.provenance import attach_provenance_metadata, config_hash, utc_timestamp
from src.annotation.relation_schema import (
    RELATION_PROVENANCE_COLUMNS,
    RELATION_WORKING_COLUMNS,
    build_relation_annotation_frame,
)
from src.annotation.sampling import (
    assign_double_annotation_slots,
    drop_duplicate_examples,
    stratified_sample,
)

DEFAULT_CONFIG_PATH = "configs/gold_annotation_sampling.yaml"


def load_config(config_path: str) -> dict:
    """Load and return the annotation-sampling YAML config as a dict."""
    with open(config_path) as config_file:
        return yaml.safe_load(config_file)


def prepare_relation_export(config: dict, *, seed: int, run_hash: str, run_timestamp: str) -> pd.DataFrame:
    """Sample and build the relation-annotation working frame from
    `relation_source.input_path`. Returns the full working-column frame;
    caller writes working/provenance views."""
    src_cfg = config["relation_source"]
    sampling_cfg = config["sampling"]

    source = pd.read_csv(src_cfg["input_path"])
    deduped = drop_duplicate_examples(source, src_cfg["dedup_keys"])

    sampled = stratified_sample(
        deduped,
        label_column=src_cfg["label_column"],
        classes=src_cfg["classes"],
        seed=seed,
        total_target=sampling_cfg["total_target"],
        min_per_class=sampling_cfg["min_per_class"],
        class_oversample_multipliers={
            RESISTANCE_CLASS: sampling_cfg["resistance_oversample_multiplier"]
        },
    )

    sampled = sampled.copy()
    sampled["sample_id"] = sampled.apply(
        lambda r: make_sample_id(
            r[src_cfg["pmid_column"]],
            r[src_cfg["sentence_number_column"]],
            r[src_cfg["virus_column"]],
            r[src_cfg["host_column"]],
        ),
        axis=1,
    )
    sampled = assign_double_annotation_slots(
        sampled,
        fraction=config["annotation"]["double_annotation_fraction"],
        seed=seed,
        id_column="sample_id",
    )

    frame = build_relation_annotation_frame(
        sampled,
        pmid_column=src_cfg["pmid_column"],
        sentence_number_column=src_cfg["sentence_number_column"],
        virus_column=src_cfg["virus_column"],
        host_column=src_cfg["host_column"],
        sentence_text_column=src_cfg["sentence_text_column"],
        label_column=src_cfg["label_column"],
        confidence_column=src_cfg["confidence_column"],
    )
    return attach_provenance_metadata(
        frame,
        config_hash_value=run_hash,
        generated_at_utc=run_timestamp,
        seed=seed,
        source_file=os.path.basename(src_cfg["input_path"]),
    )


def prepare_ner_export(config: dict, *, seed: int, run_hash: str, run_timestamp: str) -> pd.DataFrame:
    """Sample and build the NER-annotation working frame from
    `ner_source.input_path`. Returns the full working-column frame; caller
    writes working/provenance views."""
    src_cfg = config["ner_source"]
    sampling_cfg = config["sampling"]

    source = pd.read_csv(src_cfg["input_path"])
    deduped = drop_duplicate_examples(source, src_cfg["dedup_keys"])

    sampled = stratified_sample(
        deduped,
        label_column=src_cfg["entity_type_column"],
        classes=src_cfg["classes"],
        seed=seed,
        total_target=sampling_cfg["total_target"],
        min_per_class=sampling_cfg["min_per_class"],
    )

    sampled = sampled.copy()
    sampled["sample_id"] = sampled.apply(
        lambda r: make_sample_id(
            r[src_cfg["pmid_column"]],
            r[src_cfg["sentence_number_column"]],
            r[src_cfg["entity_text_column"]],
            r[src_cfg["entity_type_column"]],
        ),
        axis=1,
    )
    sampled = assign_double_annotation_slots(
        sampled,
        fraction=config["annotation"]["double_annotation_fraction"],
        seed=seed,
        id_column="sample_id",
    )

    frame = build_ner_annotation_frame(
        sampled,
        pmid_column=src_cfg["pmid_column"],
        sentence_number_column=src_cfg["sentence_number_column"],
        entity_text_column=src_cfg["entity_text_column"],
        entity_type_column=src_cfg["entity_type_column"],
        sentence_text_column=src_cfg["sentence_text_column"],
    )
    return attach_provenance_metadata(
        frame,
        config_hash_value=run_hash,
        generated_at_utc=run_timestamp,
        seed=seed,
        source_file=os.path.basename(src_cfg["input_path"]),
    )


def main(config_path: str = DEFAULT_CONFIG_PATH) -> None:
    config = load_config(config_path)
    seed = config["seed"]
    run_hash = config_hash(config)
    run_timestamp = utc_timestamp()

    relation_frame = prepare_relation_export(
        config, seed=seed, run_hash=run_hash, run_timestamp=run_timestamp
    )
    ner_frame = prepare_ner_export(
        config, seed=seed, run_hash=run_hash, run_timestamp=run_timestamp
    )

    out_cfg = config["output"]
    os.makedirs(os.path.dirname(out_cfg["relation_working_path"]), exist_ok=True)

    relation_frame[RELATION_WORKING_COLUMNS].to_csv(out_cfg["relation_working_path"], index=False)
    relation_frame[RELATION_PROVENANCE_COLUMNS].to_csv(out_cfg["relation_provenance_path"], index=False)
    ner_frame[NER_WORKING_COLUMNS].to_csv(out_cfg["ner_working_path"], index=False)
    ner_frame[NER_PROVENANCE_COLUMNS].to_csv(out_cfg["ner_provenance_path"], index=False)

    run_dir = os.path.join(out_cfg["run_log_dir"], f"{run_timestamp.replace(':', '')}_gold_annotation_prep")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    summary = {
        "config_hash": run_hash,
        "generated_at_utc": run_timestamp,
        "seed": seed,
        "relation_rows": len(relation_frame),
        "relation_class_counts": relation_frame["predicted_relation"].value_counts().to_dict(),
        "ner_rows": len(ner_frame),
        "ner_class_counts": ner_frame["predicted_entity_type"].value_counts().to_dict(),
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Relation annotation export: {len(relation_frame)} rows")
    print(f"  working:    {out_cfg['relation_working_path']}")
    print(f"  provenance: {out_cfg['relation_provenance_path']}")
    print(f"NER annotation export: {len(ner_frame)} rows")
    print(f"  working:    {out_cfg['ner_working_path']}")
    print(f"  provenance: {out_cfg['ner_provenance_path']}")
    print(f"Run logged to: {run_dir}")
    print(
        "\nReminder: sampling.total_target and sampling.resistance_oversample_multiplier in "
        "this config are still PLACEHOLDER values, not approved annotation policy. "
        "double_annotation_fraction is resolved (0.1, per the domain expert, 2026-08-17). "
        "See README.md 'Open decisions before real annotation'."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to sampling config YAML (default: {DEFAULT_CONFIG_PATH})",
    )
    args = parser.parse_args()
    main(args.config)
