# Tests

`test_offsets.py`, `test_sampling.py`, `test_relation_schema.py`, `test_ner_schema.py` and
`test_ids_and_provenance.py` cover `src/annotation/` (the gold-annotation sampling/export tool -- see
README.md "Gold-standard annotation preparation"): deterministic sampling, RESISTANCE oversampling,
duplicate prevention, offset lookup/validation, invalid-label rejection, six-class preservation, and
sample IDs and provenance metadata.

`test_metrics.py`, `test_metrics_edge_cases.py` and `test_check_results.py` cover `src/evaluation/`:
the precision, recall, F1 and accuracy helpers and the checker that verifies the tables in
`results/` (also runnable as `python3 -m src.evaluation.check_results`). They only read the published
tables; tests that need a broken table work on a copy.

`test_virus_phrase_mask.py` is a regression test for the virus-name mask in `live_predict.py`. It
skips itself when the gitignored corpus CSV is absent.

Run with `python3 -m pytest tests/` from the repo root (`pyproject.toml`'s
`[tool.pytest.ini_options]` puts the repo root on `sys.path` so `src` imports without an editable
install).

The numbered scripts in the repo root are still untested and still can't be safely imported by
pytest -- they run top-level code on import (data loading, model calls) with no
`if __name__ == "__main__":` guard, so importing any one of them executes the whole script. That
part of this note still stands; `src/annotation/` is a new module written for the annotation-prep
tool, not an extraction of logic from those scripts. Testing the numbered scripts still means
first giving them `if __name__` guards and extracting their pure logic (sentence splitting, offset
arithmetic, negation-scope detection, BIO tag conversion) -- the same prerequisite as moving them
into `src/`, not done here.
