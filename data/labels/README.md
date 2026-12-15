# Relation labels (no abstract text)

These files hold identifiers and labels only. No PubMed abstract or sentence text is included.
Each `PMID` is a MEDLINE/PubMed record (a database of the U.S. National Library of Medicine), so the
original abstracts can be looked up on PubMed. `sentence_number` is the sentence's position in the
abstract after sentence splitting in `4_5_final_organism_extraction.py`.

| File | Rows | What it is |
|---|---|---|
| `weak_relation_labels.csv` | 2,481 | Every candidate virus-host pair and the label the rule-based classifier gave it (1,584 infection, 862 unknown, 35 resistance). These are the weak labels used to train the transformers. |
| `reviewed_relation_labels.csv` | 178 | The evaluation set: the classifier's prediction and the reviewed label for each row (98 infection, 61 unknown, 19 resistance). |

## Columns

**weak_relation_labels.csv:** `PMID`, `sentence_number`, `virus`, `host` (normalised names), `relation_type`
(infection / resistance / unknown), `confidence` (heuristic rule score, not a calibrated probability),
`is_multi_entity_sentence`, `matched_keywords` (rule keywords that fired).

**reviewed_relation_labels.csv:** `PMID`, `sentence_number`, `predicted_relation`, `reviewed_relation`, `rule_confidence`.

## Caveats

- The reviewed labels were drafted with LLM assistance and verified by the author. Every resistance
  label and every disagreement with the classifier was checked by hand. They are not an independent
  expert-annotated gold standard.
- The reviewed file does not carry virus and host names. Some sentences mention several pairs, so a
  `PMID` + `sentence_number` key can appear more than once and cannot always be matched to a single
  pair in `weak_relation_labels.csv`.
