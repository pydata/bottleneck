import numpy as np
import pytest
from numpy.testing import assert_array_equal

import bottleneck as bn


@pytest.mark.parametrize("scalar", [int, np.int64])
@pytest.mark.parametrize("sign", [1, -1])
def test_replace_matches_exact_large_integer_in_strided_view(scalar, sign):
    first = sign * 2**53
    old = sign * (2**53 + 1)
    new = sign * (2**53 + 3)
    backing = np.array([first, 2, old, 4, first], dtype=np.int64)
    view = backing[::2]

    assert bn.replace(view, scalar(old), scalar(new)) is view
    assert_array_equal(backing, [first, 2, new, 4, first])


def test_replace_retains_exact_integer_when_search_value_is_integral_float():
    array = np.array([1, 2, 1], dtype=np.int64)
    new = np.int64(2**53 + 1)
    assert bn.replace(array, 1.0, new) is array
    assert_array_equal(array, [new, 2, new])


def test_replace_matches_exact_integer_when_replacement_is_integral_float():
    first = 2**53
    old = first + 1
    array = np.array([first, old, first], dtype=np.int64)
    assert bn.replace(array, old, 42.0) is array
    assert_array_equal(array, [first, 42, first])
