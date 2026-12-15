# Gold evaluation set

Empty. This is where the hand-annotated relation-classification evaluation set belongs, per
PROJECT_BRIEF.md's evaluation rule: **the relation classifier is scored only on data here.**

Build it by:
1. Stratified sampling from `outputs/tables/relation_expert_review.csv`, oversampling RESISTANCE
   candidates (they're the minority class and the dissertation's contribution -- random sampling
   would mostly yield UNKNOWN and teach nothing).
2. Independent double annotation on an overlap subset, with Cohen's κ reported.
3. Commit the result here as PMID + character offsets + label -- never raw abstract text (see
   PROJECT_BRIEF.md's data-handling rule).

Nothing in `outputs/tables/` today satisfies this. `relation_evaluation_set.csv` looks like an
attempt at it but was never filled in -- see README.md "Known limitations".

**Sampling/export tooling now exists**: `python3 prepare_gold_annotation.py` (see README.md
"Gold-standard annotation preparation") produces `outputs/tables/gold_relation_annotation_working.csv`
and `gold_ner_annotation_working.csv` for step 1 above (stratified, RESISTANCE-oversampled,
deduplicated candidates with an `annotator_slot` A/B split for step 2's double annotation). It
does not perform steps 2 or 3 -- no annotation happens automatically, and nothing is written here
in `data/gold/` yet. Its sampling parameters (gold-set size, oversampling ratio, double-annotation
fraction) are explicitly unapproved placeholders -- see that README section's "Open decisions"
before treating a generated export as the real request.
