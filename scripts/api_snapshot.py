"""Write the public API snapshot (tests/api_snapshot.txt): every name exported by the package
and its subpackages through __all__, one "module.name" per line, sorted.

The test suite compares the live API against this file. Run this after an intended change and
commit the file with it, so every addition and removal is reviewed:

    python scripts/api_snapshot.py
"""

import importlib
import pkgutil
import sys
from pathlib import Path

import commoditiesq

OUT = Path(__file__).parents[1] / "tests" / "api_snapshot.txt"


def public_api() -> list[str]:
    names = []
    modules = ["commoditiesq"] + [
        m.name for m in pkgutil.iter_modules(commoditiesq.__path__, "commoditiesq.") if m.ispkg
    ]
    for module in modules:
        mod = importlib.import_module(module)
        names += [f"{module}.{n}" for n in getattr(mod, "__all__", [])]
    return sorted(set(names))


if __name__ == "__main__":
    OUT.write_text("\n".join(public_api()) + "\n")
    print(f"wrote {len(public_api())} names to {OUT}", file=sys.stderr)
