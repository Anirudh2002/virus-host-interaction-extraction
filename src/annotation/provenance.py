"""Run-metadata helpers attached to every annotation export so a gold-set file
can later be traced back to the exact config and code state that produced it.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd


def config_hash(config: dict[str, Any]) -> str:
    """Short, stable hash of a config dict, independent of key insertion order.

    Two configs that are equal as dicts (regardless of how their keys were
    ordered when loaded from YAML) hash identically.
    """
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def utc_timestamp() -> str:
    """Current UTC time as an ISO-8601 string, second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def attach_provenance_metadata(
    df: pd.DataFrame,
    *,
    config_hash_value: str,
    generated_at_utc: str,
    seed: int,
    source_file: str,
) -> pd.DataFrame:
    """Return a copy of `df` with four constant metadata columns appended:
    `config_hash`, `generated_at_utc`, `seed`, `source_file`.

    Every row gets the same values -- this describes the run that produced
    the whole export, not anything per-row.
    """
    result = df.copy()
    result["config_hash"] = config_hash_value
    result["generated_at_utc"] = generated_at_utc
    result["seed"] = seed
    result["source_file"] = source_file
    return result
