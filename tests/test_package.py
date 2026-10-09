from importlib.metadata import metadata

import commoditiesq


def test_release_metadata() -> None:
    meta = metadata("commoditiesq")
    assert commoditiesq.__version__ == meta["Version"] == "0.1.0"
    assert meta["License-Expression"] == "MIT"
    # PyPI rejects uploads carrying this classifier: the repo stays private until the user says otherwise.
    assert "Private :: Do Not Upload" in meta.get_all("Classifier", [])
