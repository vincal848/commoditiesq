"""Per-user download cache, modeled on scikit-learn's data_home and scipy.datasets.

Only final data is written (see Fetcher.is_final), so a cached result is never
stale. Delete it any time with clear_data_home().
"""

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import platformdirs
import polars as pl

from .datasets import Query

ENV_VAR = "COMMODITIESQ_DATA"


def get_data_home(data_home: str | os.PathLike[str] | None = None) -> Path:
    """`data_home` if given, else $COMMODITIESQ_DATA, else the OS user cache directory."""
    path = data_home or os.environ.get(ENV_VAR) or platformdirs.user_cache_dir("commoditiesq")
    return Path(path)


def clear_data_home(vendor: str | None = None, data_home: str | os.PathLike[str] | None = None) -> None:
    """Delete the whole cache, or one vendor's part of it."""
    root = get_data_home(data_home)
    shutil.rmtree(root / vendor if vendor else root, ignore_errors=True)


def cache_path(root: Path, vendor: str, dataset: str, query: Query) -> Path:
    key = json.dumps({"type": type(query).__name__, **asdict(query)}, default=str, sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    return root / vendor / dataset / f"{digest}.parquet"


def write(frame: pl.DataFrame, path: Path) -> None:
    """Write atomically: a crash mid-write never leaves a truncated cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    frame.write_parquet(tmp)
    tmp.replace(path)
