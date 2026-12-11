"""Deterministic integer-oracle regressions; no fixture images or accelerator required."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hands


def test_resize_half_pixel_signed_round_even():
    # Exact edge clamping, 1:3/3:1 interpolation, and negative halfway-to-even rounding.
    x = np.array([[[-2, 2], [0, 4]]], dtype=np.int8)
    got = hands.resize2_q(x)
    expected = np.array([[[-2, -1, 1, 2], [-2, 0, 2, 2], [0, 0, 2, 4], [0, 1, 3, 4]]])
    np.testing.assert_array_equal(got, expected)


def test_constant_weight_channels_keep_nonzero_bias():
    weights = np.zeros((2, 1, 3, 3), np.float64)
    bias = np.array([2., -3.])
    sx, sy = 1 / 255, 6 / 2047
    wq, bq, unit = hands.quantize_weights(weights, bias, sx, sy, 12)
    shift, (mult,) = hands.fixed([unit / sy])
    actual = hands.O.round_shift(bq * mult, shift) * sy
    np.testing.assert_array_equal(wq, 0)
    np.testing.assert_allclose(actual, bias, atol=sy, rtol=0)
