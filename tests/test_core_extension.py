"""The compiled extension loads and moves NumPy arrays both ways."""

import numpy as np
import pytest

from commoditiesq import _core


def test_axpy_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(1001), rng.standard_normal(1001)
    out = _core.axpy(2.5, x, y)
    assert out.dtype == np.float64
    assert np.array_equal(out, 2.5 * x + y)


def test_axpy_output_outlives_inputs() -> None:
    out = _core.axpy(1.0, np.ones(3), np.ones(3))
    assert out.tolist() == [2.0, 2.0, 2.0]


def test_axpy_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        _core.axpy(1.0, np.ones(3), np.ones(4))
