"""Unit tests for ``binny.utils.pairwise_metrics``."""

import numpy as np
import pytest

from binny.utils.pairwise_metrics import (
    apply_unit,
    fill_symmetric,
    overlap,
    pair_cosine,
    pair_hellinger,
    pair_js,
    pair_min,
    pair_tv,
)


def _simple_curves():
    z = np.array([0.0, 1.0, 2.0])
    p = {
        0: np.array([0.0, 1.0, 0.0]),
        1: np.array([0.0, 1.0, 0.0]),
        2: np.array([1.0, 0.0, 0.0]),
    }
    return z, p


def test_pair_min_returns_expected_overlap():
    """Tests that pair_min returns the trapezoid integral of pointwise minimum."""
    z, p = _simple_curves()
    f = pair_min(z, p)
    assert np.isclose(f(0, 1), 1.0)
    assert np.isclose(f(0, 2), 0.0)


def test_pair_cosine_returns_one_for_identical_curves():
    """Tests that pair_cosine returns 1 for identical nonzero curves."""
    z, p = _simple_curves()
    f = pair_cosine(z, p)
    assert np.isclose(f(0, 1), 1.0)


def test_pair_cosine_returns_zero_for_zero_norm_curve():
    """Tests that pair_cosine returns 0 when one curve has zero trapezoid L2 norm."""
    z = np.array([0.0, 1.0, 2.0])
    p = {0: np.zeros_like(z), 1: np.array([0.0, 1.0, 0.0])}
    f = pair_cosine(z, p)
    assert f(0, 1) == 0.0
    assert f(1, 0) == 0.0


def test_pair_js_zero_for_identical_probs():
    """Tests that pair_js returns 0 for identical probability vectors."""
    masses = {0: np.array([0.2, 0.8]), 1: np.array([0.2, 0.8])}
    f = pair_js(masses)
    assert np.isclose(f(0, 1), 0.0)


def test_pair_js_positive_for_different_probs():
    """Tests that pair_js returns a positive distance for different vectors."""
    masses = {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0])}
    f = pair_js(masses)
    v = f(0, 1)
    assert 0.0 <= v <= 1.0
    assert v > 0.0


def test_pair_js_raises_for_non_probability_vector():
    """Tests that pair_js raises for inputs that are not probability vectors."""
    masses = {0: np.array([0.2, 0.2]), 1: np.array([0.5, 0.5])}
    f = pair_js(masses)
    with pytest.raises(ValueError, match=r"masses\[0\] must sum to 1"):
        f(0, 1)


def test_pair_js_raises_for_shape_mismatch():
    """Tests that pair_js raises when vectors have different shapes."""
    masses = {0: np.array([0.5, 0.5]), 1: np.array([1.0, 0.0, 0.0])}
    f = pair_js(masses)
    with pytest.raises(ValueError, match=r"must have the same shape"):
        f(0, 1)


def test_pair_hellinger_zero_for_identical_probs():
    """Tests that pair_hellinger returns 0 for identical probability vectors."""
    masses = {0: np.array([0.1, 0.9]), 1: np.array([0.1, 0.9])}
    f = pair_hellinger(masses)
    assert np.isclose(f(0, 1), 0.0)


def test_pair_tv_expected_value():
    """Tests that pair_tv returns half the L1 distance between probabilities."""
    masses = {0: np.array([0.0, 1.0]), 1: np.array([1.0, 0.0])}
    f = pair_tv(masses)
    assert np.isclose(f(0, 1), 1.0)


def test_fill_symmetric_fills_diagonal_and_mirrors():
    """Tests that fill_symmetric mirrors upper triangle to lower triangle."""

    def pv(i, j):
        return float(i + j)

    out = fill_symmetric([0, 1, 2], pv)
    assert out[0][0] == 0.0
    assert out[0][2] == out[2][0]
    assert out[1][2] == out[2][1]


def test_apply_unit_fraction_returns_same_object():
    """Tests that apply_unit returns input unchanged when unit is fraction."""
    mat = {0: {0: 0.5, 1: 0.1}, 1: {0: 0.1, 1: 0.2}}
    out = apply_unit(mat, unit="fraction")
    assert out is mat


def test_apply_unit_percent_scales_values():
    """Tests that apply_unit converts values to percent when unit is percent."""
    mat = {0: {0: 0.5, 1: 0.1}}
    out = apply_unit(mat, unit="percent")
    assert np.isclose(out[0][0], 50.0)
    assert np.isclose(out[0][1], 10.0)


def test_apply_unit_rejects_unknown_unit():
    """Tests that apply_unit rejects unknown unit strings."""
    with pytest.raises(ValueError, match=r'unit must be "fraction" or "percent"'):
        apply_unit({0: {0: 1.0}}, unit="nope")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("normalization", "expected"),
    [
        ("pdf", 0.875),
        ("min_area", 1.0),
        ("none", 2.0),
    ],
)
def test_overlap_normalizations(normalization, expected):
    """Test distinct overlap normalization conventions."""
    z = np.linspace(0.0, 1.0, 101)
    a = np.full_like(z, 2.0)
    b = 2.0 + 4.0 * z

    assert overlap(z, a, b, normalization=normalization) == pytest.approx(expected)


def test_overlap_default_normalization():
    """The default compares probability density functions."""
    z = np.linspace(0.0, 1.0, 101)
    a = np.ones_like(z)

    assert overlap(z, a, 3.0 * a) == pytest.approx(1.0)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_overlap_arbitrary_order(order):
    """Support arbitrary numbers of distributions."""
    z = np.linspace(0.0, 1.0, 101)
    curves = [(i + 1) * np.ones_like(z) for i in range(order)]

    assert overlap(z, *curves) == pytest.approx(1.0)


@pytest.mark.parametrize("normalization", ["pdf", "min_area", "none"])
def test_overlap_zero_distribution(normalization):
    """Empty distributions have zero common overlap."""
    z = np.linspace(0.0, 1.0, 101)

    assert (
        overlap(
            z,
            np.ones_like(z),
            np.zeros_like(z),
            normalization=normalization,
        )
        == 0.0
    )


def test_overlap_invalid_normalization():
    """Reject unknown normalization prescriptions."""
    z = np.linspace(0.0, 1.0, 101)

    with pytest.raises(ValueError):
        overlap(z, np.ones_like(z), normalization="unknown")


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_overlap_invalid_distribution(value):
    """Reject negative and nonfinite distributions."""
    z = np.linspace(0.0, 1.0, 101)

    with pytest.raises(ValueError):
        overlap(z, np.full_like(z, value))


def test_overlap_invalid_grid():
    """Reject nonmonotonic grids."""
    z = np.array([0.0, 1.0, 0.5])

    with pytest.raises(ValueError):
        overlap(z, np.ones_like(z))


def test_overlap_missing_distributions():
    """Require at least one distribution."""
    z = np.linspace(0.0, 1.0, 101)

    with pytest.raises(ValueError):
        overlap(z)


def test_overlap_incompatible_shapes():
    """Require distributions evaluated on the supplied grid."""
    z = np.linspace(0.0, 1.0, 101)

    with pytest.raises(ValueError):
        overlap(z, np.ones(10))


def _tri(z, center, width):
    """Return a nonnegative triangular distribution."""
    return np.maximum(0.0, 1.0 - np.abs(z - center) / width)


def test_overlap_partial_distributions():
    """Test partially overlapping distributions with known overlap."""
    z = np.linspace(0.0, 1.0, 501)
    a = _tri(z, 0.4, 0.2)
    b = _tri(z, 0.5, 0.2)

    assert overlap(z, a, b) == pytest.approx(0.5625)


def test_overlap_independent_rescaling():
    """PDF overlap is invariant under independent rescaling."""
    z = np.linspace(0.0, 1.0, 501)
    a = _tri(z, 0.4, 0.2)
    b = _tri(z, 0.5, 0.2)

    assert overlap(z, 7.0 * a, 0.3 * b) == pytest.approx(overlap(z, a, b))


def test_overlap_disjoint_distributions():
    """Disjoint distributions have zero overlap."""
    z = np.linspace(0.0, 1.0, 501)
    a = _tri(z, 0.2, 0.1)
    b = _tri(z, 0.8, 0.1)

    assert overlap(z, a, b) == pytest.approx(0.0)


@pytest.mark.parametrize("normalization", ["pdf", "min_area", "none"])
def test_overlap_permutation_invariance(normalization):
    """Overlap is independent of distribution ordering."""
    z = np.linspace(0.0, 1.0, 501)
    a = _tri(z, 0.4, 0.2)
    b = _tri(z, 0.5, 0.3)
    c = _tri(z, 0.6, 0.2)

    assert overlap(z, a, b, c, normalization=normalization) == pytest.approx(
        overlap(z, c, a, b, normalization=normalization)
    )
