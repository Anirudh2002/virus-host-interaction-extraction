# A BioBERT-Based NLP Framework for Extracting Virus-Host Interactions and Resistance Signals from Biomedical Literature

**MSc Advanced Data Science and AI dissertation, University of Liverpool (COMP702)**
Anirudh Bharadwaj Ramesh · [LinkedIn](https://www.linkedin.com/in/anirudh-bharadwaj-ramesh/) · anirudhinuk@gmail.com

> This repository contains the full pipeline code, results, figures and the relation labels
> (identifiers only). The abstract text and trained model checkpoints are not included (see [Data](#data-and-models)).

---

## The problem

Thousands of papers describe which viruses infect which hosts, but that knowledge is locked in free text.
This project builds an NLP pipeline that reads poxvirus research abstracts, finds the virus and host
mentioned in each sentence, and classifies what the sentence says about them:

| Class | Meaning |
|---|---|
| **INFECTION** | the virus infects, replicates in or is transmitted to the host |
| **RESISTANCE** | the virus does *not* infect the host: the host is refractory, resistant or non-permissive |
| **UNKNOWN** | they co-occur, but no infection outcome is stated |

**RESISTANCE is the contribution.** Most prior work folds every non-positive statement into a single
negative bucket. Knowing which hosts a virus *cannot* infect matters for spillover risk and vaccine
vector safety, so the whole design favours making that class detectable and measurable.

## Pipeline

![Pipeline architecture](figures/pipeline_architecture.png)

1. **Ingestion and cleaning** of 3,043 abstract records (2,222 PubMed papers, 45 viruses, 152 hosts, 1936 to 2021)
2. **Corpus profiling:** publication trends, abstract and BioBERT token lengths
3. **Sentence-level NER** for viruses and hosts (dictionary and synonym matching, including NCBI Taxonomy common names) across 23,528 sentences
4. **Candidate generation:** 2,481 virus-host pairs, each tied to its PMID and evidence sentence
5. **Rule-based relation labelling** with negation handling, keyword scoring and false-positive filters
6. **Transformer fine-tuning:** BioBERT, PubMedBERT and SciBERT relation classifiers trained on the weak labels
7. **Virus-host interaction network** built with NetworkX
8. **Evaluation set:** 178 reviewed relation sentences and 150 NER sentences, split 124 dev / 54 test (stratified, seed 42)
9. **Scoring** with per-class precision, recall and F1, using macro-F1 as the headline metric

## Results

Macro-F1 is the headline metric. RESISTANCE is a small minority class, and accuracy alone would hide a
model that never predicts it.

### Relation classification (held-out test set)

| Model | Accuracy | Macro-F1 | RESISTANCE F1 |
|---|---|---|---|
| Majority class (always INFECTION) | 55.6% | 0.238 | 0.00 |
| **Rule-based classifier (final)** | **68.5%** | **0.697** | **0.75** |
| BioBERT (fine-tuned) | 62.9% | 0.422 | 0.00 |
| PubMedBERT (fine-tuned) | 68.6% | 0.473 | 0.00 |
| SciBERT (fine-tuned) | 65.7% | 0.457 | 0.00 |
| BioBERT + 4x RESISTANCE loss weight | 68.6% | 0.471 | 0.00 |

Dev set: rule-based 73.4% accuracy, 0.717 macro-F1, 0.714 RESISTANCE F1. Full tables are in [`results/`](results/).

### Named entity recognition (sentence-level review)

| Entity | Fully correct | Partly correct | Incorrect |
|---|---|---|---|
| Virus | 77.9% | 13.7% | 8.4% |
| Host | 80.2% | 15.8% | 4.0% |

![Per-class F1](figures/9_2_relation_f1_by_class.png)

## Key findings

- **A well-engineered rule-based classifier beat every fine-tuned transformer** on the class that matters, reaching 0.75 RESISTANCE F1 where all transformers reached 0.00.
- **The bottleneck is the data, not the encoder.** RESISTANCE is only 1.4% of the weak labels (35 of 2,481 pairs). After de-duplication and splitting, only 26 of 1,306 training examples were RESISTANCE for PubMedBERT, SciBERT and the re-weighted BioBERT (worked out from the saved run sizes). The count for the plain BioBERT model scored above was not saved. A later BioBERT run on the cleaned labels had 17, which is the run shown in the figure below. None of these runs learned the class.
- **Error analysis drove the gains.** Fixing keyword rules that fired on unrelated phrases (a bare "failed", MHC restriction, assay jargon) and adding missing infection vocabulary lifted RESISTANCE F1 from 0.48 to 0.71 on dev, with the test set touched only once at the end.

![RESISTANCE attrition](figures/resistance_attrition.png)

## More figures

| | |
|---|---|
| ![Confusion matrix](figures/9_2_relation_confusion_matrix_normalized.png) | ![Confidence vs correctness](figures/9_2_relation_confidence_vs_correctness.png) |
| ![Top 15 viruses](figures/top_15_viruses.png) | ![Top 15 hosts](figures/top_15_hosts.png) |
| ![Publication trend](figures/publication_trend.png) | ![BioBERT token lengths](figures/biobert_token_length_distribution.png) |

![Virus-host interaction network](figures/virus_host_network_final.png)

## Tech stack

Python · PyTorch · Hugging Face Transformers · BioBERT · PubMedBERT · SciBERT · scikit-learn · Pandas ·
NumPy · NetworkX · Matplotlib · Seaborn · Streamlit (interactive dashboard with live single-sentence prediction) · pytest · Google Colab

## Limitations

- The evaluation set was drafted with LLM assistance and then verified by the author. Every RESISTANCE label and every disagreement with the classifier was checked by hand. It is not an independent expert-annotated gold standard.
- The test set has only 6 RESISTANCE examples, so the 0.75 figure is indicative. The finding is the contrast with models that never predict the class.
- Transformers could only be scored on test rows where both entities appear literally in the sentence (35 of 54), so the rule-versus-transformer comparison is indicative rather than strictly like-for-like.
- NER is dictionary-based and scored per sentence, not with entity-level precision and recall.

## Repository layout

```
1_dataset_exploration.py ... 9_4_gold_rule_classifier_evaluation.py   numbered pipeline stages, run in order
app.py, live_predict.py      Streamlit dashboard with live single-sentence prediction
prepare_gold_annotation.py   stratified sampling for annotation exports
src/annotation/              importable annotation tooling (offsets, schemas, sampling, provenance)
src/evaluation/              metric helpers and a checker that verifies the result tables
configs/                     one YAML per experiment (BioBERT, PubMedBERT, SciBERT, resistance boost)
tests/                       pytest suite for the annotation tooling and the virus-name mask
data/labels/                 relation labels with PMIDs, no abstract text
figures/, results/           figures and summary metrics shown above
```

## Running it

```bash
pip install -e ".[dev]"            # Python 3.11+
python3 2_data_preprocessing.py     # then run the numbered scripts in order
streamlit run app.py                # dashboard
python3 -m pytest tests/
python3 -m src.evaluation.check_results   # recompute F1 and macro-F1 from results/ and confirm they match
```

The pipeline expects the source corpus `poxviruses_papers.xlsx` in the repo root.

## Data and models

[`data/labels/`](data/labels/) holds the relation labels: all 2,481 rule-labelled virus-host pairs and
the 178 reviewed evaluation labels, keyed by PubMed ID and sentence number, with no abstract text.

The corpus itself is PubMed abstract text, which may be under publisher copyright, so it is not
redistributed here. Neither are the processed datasets or the fine-tuned model checkpoints (several GB). Fine-tuned models can
be regenerated with `8_1_biobert_relation_extraction.py` and the matching config. Contact me if you'd
like a walkthrough.

## Licence

Code is released under the [MIT Licence](LICENSE). PubMed records referenced by PMID remain subject to their original publishers' terms.
