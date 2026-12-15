"""Regression tests for the generic "<name words> virus" mask.

The mask exists so that host words *inside* a virus name ("equine" in
"western equine encephalomyelitis virus") never reach host matching. Before
2026-08-20 its word run was ungated, so it swallowed up to six words of
arbitrary text before "virus" and silently ate the host whenever the host
preceded the virus. Host-before-virus is the characteristic word order of
RESISTANCE claims ("rabbits were refractory to myxoma virus"), so the bug
suppressed the dissertation's focal class hardest.

These tests pin both directions: hosts before the virus must survive, and
host words that are genuinely part of a virus name must stay masked.
"""

import os
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")

# Anchor to the repo root, not the cwd -- live_predict resolves its data paths
# relative to the working directory, so running pytest from anywhere other than
# the repo root would otherwise skip this whole module silently.
REPO = Path(__file__).resolve().parent.parent

# live_predict imports cleanly (it only reads the two corpus CSVs), unlike the
# numbered pipeline scripts, which run their whole pipeline on import.
if not (REPO / "data/processed/cleaned_virus_host_dataset.csv").exists():
    pytest.skip(
        "corpus CSV is gitignored; regenerate with 2_data_preprocessing.py",
        allow_module_level=True,
    )

os.chdir(REPO)
sys.path.insert(0, str(REPO))

import live_predict as lp  # noqa: E402


class TestHostBeforeVirusSurvives:
    """The regression the gate was added to fix."""

    @pytest.mark.parametrize(
        "sentence,expected_host",
        [
            ("Rabbits were refractory to myxoma virus infection.", "oryctolagus cuniculus"),
            ("The rabbit was resistant to myxoma virus.", "oryctolagus cuniculus"),
            ("Mice were not susceptible to vaccinia virus.", "mus musculus"),
            ("In cattle the virus failed to replicate.", "bos taurus"),
            ("Sheep were non-permissive for orf virus replication.", "ovis aries"),
        ],
    )
    def test_host_preceding_virus_is_detected(self, sentence, expected_host):
        assert expected_host in lp.find_host_mentions(sentence)


class TestVirusBeforeHostStillWorks:
    """The word order that already worked must not regress."""

    @pytest.mark.parametrize(
        "sentence,expected_host",
        [
            ("Myxoma virus did not replicate in rabbits.", "oryctolagus cuniculus"),
            ("Sheeppox virus failed to replicate in cattle.", "bos taurus"),
            ("Cowpox virus was isolated from mice.", "mus musculus"),
        ],
    )
    def test_host_following_virus_is_detected(self, sentence, expected_host):
        assert expected_host in lp.find_host_mentions(sentence)


class TestVirusNameInternalsStayMasked:
    """The leak the mask was written for in the first place."""

    @pytest.mark.parametrize(
        "sentence",
        [
            "Western equine encephalomyelitis virus was isolated.",
            "Rabbit fibroma virus was propagated in culture.",
            "Squirrel fibroma virus was characterised.",
            "Hare fibroma virus was described.",
            "Monkeypox virus was detected.",
            "Cowpox virus was isolated.",
            "Swinepox virus infection was reported.",
            # Names the generic mask never sees (they don't end in a separate
            # "virus" token) -- the known-name pass must still cover them.
            "Seal parapoxvirus was identified.",
            "Reindeer parapoxvirus was described.",
            "Parapoxvirus of red deer in New Zealand was isolated.",
        ],
    )
    def test_host_word_inside_a_virus_name_is_not_a_host(self, sentence):
        assert lp.find_host_mentions(sentence) == []


class TestStopwordGate:
    def test_gate_never_truncates_a_real_virus_name(self):
        """Every name the generic mask is meant to cover must be masked whole.

        Scoped to names ending in a separate "virus" token -- the only shape
        the generic pattern can match. Single-token forms ("monkeypox",
        "orfv") and the one name that ends elsewhere ("parapoxvirus of red
        deer in new zealand", which does contain stopwords) are covered by
        mask_virus_mentions' known-name pass instead, so the gate is
        irrelevant to them.
        """
        names = set(lp.VIRUS_DICTIONARY) | {
            n for syns in lp.VIRUS_SYNONYMS.values() for n in syns
        }
        covered = [n for n in names if len(n.split()) > 1 and n.split()[-1] == "virus"]
        assert covered, "expected multi-word virus names in the dictionary"
        unmasked = [n for n in covered if set(lp.mask_generic_virus_phrases(n)) != {"#"}]
        assert unmasked == []

    def test_mask_stops_at_a_stopword(self):
        masked = lp.mask_generic_virus_phrases("rabbits were refractory to myxoma virus")
        assert masked.startswith("rabbits were refractory to ")
        assert masked.endswith("#" * len("myxoma virus"))

    def test_mask_still_covers_a_multiword_name(self):
        masked = lp.mask_generic_virus_phrases("western equine encephalomyelitis virus")
        assert set(masked) == {"#"}


def test_pipeline_copy_is_identical():
    """live_predict.py duplicates this logic by hand -- guard against drift."""

    def extract(path: str) -> tuple[str, str]:
        src = (REPO / path).read_text()
        stopwords = re.search(r"MASK_STOPWORDS = \((.*?)\n\)", src, re.S).group(1)
        pattern = re.search(
            r"GENERIC_VIRUS_PHRASE_PATTERN = re\.compile\(\n(.*?)\n\)", src, re.S
        ).group(1)
        return re.sub(r"\s+", "", stopwords), re.sub(r"\s+", "", pattern)

    assert extract("live_predict.py") == extract("4_5_final_organism_extraction.py")
