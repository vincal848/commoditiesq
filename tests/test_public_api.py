"""The public API is what the snapshot says it is, and deprecations warn as the policy says.

Goals:
- removing or renaming a public name fails here (deprecate first: docs/stability.md); adding
  one fails until the snapshot is regenerated, so additions are reviewed too;
- every exported name resolves;
- a deprecated function or class keeps working and warns with FutureWarning naming the
  replacement.
"""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from api_snapshot import OUT, public_api  # type: ignore[import-not-found]

from commoditiesq.core.deprecation import deprecated

FIX = "run `python scripts/api_snapshot.py` and commit tests/api_snapshot.txt if this change is intended"


def test_api_matches_the_snapshot() -> None:
    recorded = set(OUT.read_text().split())
    live = set(public_api())
    removed, added = sorted(recorded - live), sorted(live - recorded)
    assert not removed, (
        f"public names removed (deprecate them first; see docs/stability.md): {removed}; {FIX}"
    )
    assert not added, f"public names added: {added}; {FIX}"


def test_every_exported_name_resolves() -> None:
    for line in public_api():
        module, name = line.rsplit(".", 1)
        assert hasattr(importlib.import_module(module), name), line


def test_deprecated_functions_and_classes_warn_and_work() -> None:
    @deprecated(since="0.2", removed_in="0.4", use="new_add")
    def old_add(a: int, b: int) -> int:
        return a + b

    with pytest.warns(
        FutureWarning, match=r"old_add is deprecated since 0.2 and will be removed in 0.4; use new_add"
    ):
        assert old_add(1, 2) == 3

    @deprecated(since="0.2", removed_in="0.4")
    class Old:
        def __init__(self, x: int) -> None:
            self.x = x

    with pytest.warns(FutureWarning, match="Old is deprecated"):
        assert Old(5).x == 5
