"""Preserve errors raised by argument conversion in the C extensions."""

import numpy as np
import pytest

import bottleneck as bn


@pytest.mark.parametrize(
    ("func", "args", "kwargs"),
    [
        (bn.move_mean, (10**100,), {}),
        (bn.move_mean, (2,), {"min_count": 10**100}),
        (bn.move_mean, (2,), {"axis": 10**100}),
        (bn.move_std, (2,), {"ddof": 10**100}),
        (bn.nansum, (), {"axis": 10**100}),
        (bn.nanstd, (), {"ddof": 10**100}),
        (bn.rankdata, (), {"axis": 10**100}),
        (bn.partition, (10**100,), {}),
        (bn.replace, (10**1000, 0.0), {}),
        (bn.replace, (0.0, 10**1000), {}),
    ],
)
def test_conversion_overflow_is_not_replaced(func, args, kwargs):
    a = np.arange(4, dtype=np.float64)
    with pytest.raises(OverflowError):
        func(a, *args, **kwargs)
    np.testing.assert_array_equal(a, np.arange(4, dtype=np.float64))


def test_index_conversion_error_is_preserved():
    class BadIndex:
        def __index__(self):
            raise RuntimeError("custom index failure")

    with pytest.raises(RuntimeError, match="custom index failure"):
        bn.move_mean(np.arange(4), BadIndex())


def test_float_conversion_error_is_preserved():
    class BadFloat:
        def __float__(self):
            raise ValueError("custom float failure")

    with pytest.raises(ValueError, match="custom float failure"):
        bn.replace(np.arange(4, dtype=np.float64), BadFloat(), 0.0)
