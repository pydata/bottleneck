"""Regression tests for preserving exceptions during argument conversion (gh-531)."""

import sys

import numpy as np
import pytest

import bottleneck as bn


class _BadIndex:
    def __index__(self):
        raise ValueError("custom index error")


class _BadFloat:
    def __float__(self):
        raise ValueError("custom float error")


@pytest.mark.parametrize("func", bn.get_functions("reduce"), ids=lambda x: x.__name__)
def test_reduce_preserves_conversion_exceptions(func):
    a = np.array([1.0, 2.0, 3.0])
    huge = 2**100

    with pytest.raises(OverflowError):
        func(a, axis=huge)
    with pytest.raises(OverflowError):
        func(a, axis=-huge)
    with pytest.raises(ValueError, match="custom index error"):
        func(a, axis=_BadIndex())
    with pytest.raises(TypeError, match="`axis` must be an integer or None"):
        func(a, axis="0")

    if func.__name__ in ("nanstd", "nanvar"):
        with pytest.raises(OverflowError):
            func(a, ddof=huge)
        with pytest.raises(ValueError, match="custom index error"):
            func(a, ddof=_BadIndex())
        with pytest.raises(TypeError, match="`ddof` must be an integer"):
            func(a, ddof="0")


@pytest.mark.parametrize("func", bn.get_functions("move"), ids=lambda x: x.__name__)
def test_move_preserves_conversion_exceptions(func):
    a = np.array([1.0, 2.0, 3.0])
    huge = 2**100

    with pytest.raises(OverflowError):
        func(a, window=huge)
    with pytest.raises(OverflowError):
        func(a, window=2, min_count=huge)
    with pytest.raises(OverflowError):
        func(a, window=2, axis=huge)
    if func.__name__ in ("move_std", "move_var"):
        with pytest.raises(OverflowError):
            func(a, window=2, ddof=huge)

    with pytest.raises(ValueError, match="custom index error"):
        func(a, window=_BadIndex())
    with pytest.raises(ValueError, match="custom index error"):
        func(a, window=2, min_count=_BadIndex())
    with pytest.raises(ValueError, match="custom index error"):
        func(a, window=2, axis=_BadIndex())
    if func.__name__ in ("move_std", "move_var"):
        with pytest.raises(ValueError, match="custom index error"):
            func(a, window=2, ddof=_BadIndex())

    with pytest.raises(TypeError, match="`window` must be an integer"):
        func(a, window="2")
    with pytest.raises(TypeError, match="`min_count` must be an integer or None"):
        func(a, window=2, min_count="1")
    with pytest.raises(TypeError, match="`axis` must be an integer"):
        func(a, window=2, axis="0")
    if func.__name__ in ("move_std", "move_var"):
        with pytest.raises(TypeError, match="`ddof` must be an integer"):
            func(a, window=2, ddof="0")


@pytest.mark.parametrize(
    "func", bn.get_functions("nonreduce_axis"), ids=lambda x: x.__name__
)
def test_nonreduce_axis_preserves_conversion_exceptions(func):
    a = np.array([1.0, 2.0, 3.0])
    huge = 2**100

    if func.__name__ in ("partition", "argpartition"):
        with pytest.raises(OverflowError):
            func(a, kth=huge)
        with pytest.raises(OverflowError):
            func(a, kth=1, axis=huge)
        with pytest.raises(ValueError, match="custom index error"):
            func(a, kth=_BadIndex())
        with pytest.raises(ValueError, match="custom index error"):
            func(a, kth=1, axis=_BadIndex())
        with pytest.raises(TypeError, match="`n` must be an integer"):
            func(a, kth="1")
        with pytest.raises(TypeError, match="`axis` must be an integer"):
            func(a, kth=1, axis="0")
    elif func.__name__ == "push":
        with pytest.raises(OverflowError):
            func(a, n=huge)
        with pytest.raises(OverflowError):
            func(a, axis=huge)
        with pytest.raises(ValueError, match="custom index error"):
            func(a, n=_BadIndex())
        with pytest.raises(ValueError, match="custom index error"):
            func(a, axis=_BadIndex())
        with pytest.raises(TypeError, match="`n` must be an integer"):
            func(a, n="1")
        with pytest.raises(TypeError, match="`axis` must be an integer"):
            func(a, axis="0")
    else:
        with pytest.raises(OverflowError):
            func(a, axis=huge)
        with pytest.raises(ValueError, match="custom index error"):
            func(a, axis=_BadIndex())
        with pytest.raises(TypeError, match="`axis` must be an integer"):
            func(a, axis="0")


def test_replace_preserves_conversion_exceptions():
    a = np.array([1.0, 2.0, 3.0])
    huge = 10**400

    with pytest.raises(OverflowError):
        bn.replace(a, huge, 0.0)
    with pytest.raises(OverflowError):
        bn.replace(a, 0.0, huge)
    with pytest.raises(ValueError, match="custom float error"):
        bn.replace(a, _BadFloat(), 0.0)
    with pytest.raises(ValueError, match="custom float error"):
        bn.replace(a, 0.0, _BadFloat())


def test_conversion_exception_no_refcount_leak():
    a = np.array([1.0, 2.0, 3.0])
    rc_before = sys.getrefcount(a)
    for _ in range(100):
        with pytest.raises(OverflowError):
            bn.nansum(a, axis=2**100)
        with pytest.raises(OverflowError):
            bn.move_sum(a, window=2**100)
        with pytest.raises(OverflowError):
            bn.partition(a, kth=2**100)
        with pytest.raises(OverflowError):
            bn.replace(a, 10**400, 0.0)
    assert sys.getrefcount(a) == rc_before
