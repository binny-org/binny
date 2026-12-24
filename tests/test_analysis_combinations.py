"""Tests for functional tomography bin-combination filtering."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from binny.analysis.combinations import (
    bin_combinations,
    bin_pairs,
)
from binny.tomography.core import Tomography, build_tomography


@pytest.fixture
def z() -> np.ndarray:
    """Return a shared redshift grid."""
    return np.linspace(0.0, 3.0, 301)


@pytest.fixture
def nz(z: np.ndarray) -> np.ndarray:
    """Return a smooth parent redshift distribution."""
    return z**2 * np.exp(-2.0 * z)


@pytest.fixture
def edges() -> np.ndarray:
    """Return three tomographic bins."""
    return np.array([0.0, 1.0, 2.0, 3.0])


@pytest.fixture
def tomo(
    z: np.ndarray,
    nz: np.ndarray,
    edges: np.ndarray,
) -> Tomography:
    """Build deterministic tomography."""
    return build_tomography(
        z,
        nz,
        edges,
        method="deterministic",
        normalize_bins=False,
    )


@pytest.fixture
def other_tomo() -> Tomography:
    """Build another tomography on a different redshift grid."""
    z = np.linspace(0.0, 3.0, 151)
    nz = z**2 * np.exp(-1.5 * z)

    return build_tomography(
        z,
        nz,
        np.array([0.0, 1.5, 3.0]),
        method="deterministic",
        normalize_bins=False,
    )


def test_filter_does_not_modify_input_bins(
    tomo: Tomography,
    other_tomo: Tomography,
) -> None:
    """Tests that filter operations leave input bin curves unchanged."""
    original_a = {k: v.copy() for k, v in tomo.bins.items()}
    original_b = {k: v.copy() for k, v in other_tomo.bins.items()}

    bin_pairs(tomo, other_tomo, where="overlap() >= 0")

    for key in original_a:
        assert_array_equal(tomo.bins[key], original_a[key])

    for key in original_b:
        assert_array_equal(other_tomo.bins[key], original_b[key])


@pytest.mark.parametrize(
    ("topology", "predicate"),
    [
        ("cartesian", lambda i, j: True),
        ("diagonal", lambda i, j: i == j),
        ("off_diagonal", lambda i, j: i != j),
        ("upper", lambda i, j: i <= j),
        ("lower", lambda i, j: i >= j),
        ("strict_upper", lambda i, j: i < j),
        ("strict_lower", lambda i, j: i > j),
        ("nondecreasing", lambda i, j: i <= j),
    ],
)
def test_bin_pairs_topologies(tomo, topology, predicate):
    """Test mathematical pair selections."""
    expected = [(i, j) for i in tomo.bin_indices for j in tomo.bin_indices if predicate(i, j)]
    assert bin_pairs(tomo, topology=topology) == expected


def test_bin_pairs_default(tomo):
    """Test that the default imposes no symmetry."""
    assert len(bin_pairs(tomo)) == tomo.n_bins**2


def test_bin_pairs_mixed_samples(tomo, other_tomo):
    """Test independent index domains."""
    expected = [(i, j) for i in tomo.bin_indices for j in other_tomo.bin_indices]
    assert bin_pairs(tomo, other_tomo) == expected


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_bin_combinations_cartesian(tomo, order):
    """Test arbitrary-order Cartesian combinations."""
    from itertools import product

    expected = list(product(tomo.bin_indices, repeat=order))
    assert bin_combinations(tomo, order=order) == expected


@pytest.mark.parametrize("order", [2, 3, 4])
def test_bin_combinations_nondecreasing(tomo, order):
    """Test arbitrary-order symmetric combinations."""
    from itertools import combinations_with_replacement

    expected = list(combinations_with_replacement(tomo.bin_indices, order))
    assert bin_combinations(tomo, order=order, topology="nondecreasing") == expected


@pytest.mark.parametrize("order", [2, 3, 4])
def test_bin_combinations_diagonal(tomo, order):
    """Test arbitrary-order diagonal combinations."""
    expected = [(i,) * order for i in tomo.bin_indices]
    assert bin_combinations(tomo, order=order, topology="diagonal") == expected


def test_bin_combinations_mixed_samples(tomo, other_tomo):
    """Test higher-order combinations of distinct samples."""
    from itertools import product

    expected = list(
        product(
            tomo.bin_indices,
            other_tomo.bin_indices,
            other_tomo.bin_indices,
        )
    )
    assert bin_combinations(tomo, other_tomo, other_tomo) == expected


@pytest.mark.parametrize("order", [0, -1, 2.5, True])
def test_bin_combinations_invalid_order(tomo, order):
    """Reject invalid combination orders."""
    with pytest.raises(ValueError):
        bin_combinations(tomo, order=order)


def test_bin_combinations_inconsistent_order(tomo, other_tomo):
    """Reject inconsistent sample counts and orders."""
    with pytest.raises(ValueError):
        bin_combinations(tomo, other_tomo, order=3)


def test_bin_combinations_invalid_topology(tomo):
    """Reject unknown topologies."""
    with pytest.raises(ValueError):
        bin_combinations(tomo, topology="unknown")


def test_bin_combinations_incompatible_domains(tomo, other_tomo):
    """Reject restricted topologies on different index domains."""
    with pytest.raises(ValueError):
        bin_pairs(tomo, other_tomo, topology="upper")


def test_bin_combinations_pair_only_topology(tomo):
    """Reject pair-specific topologies for higher-order tuples."""
    with pytest.raises(ValueError):
        bin_combinations(tomo, order=3, topology="upper")


def test_where_indices(tomo):
    """Select combinations using mathematical index relations."""
    assert bin_pairs(tomo, where="indices[0] < indices[1]") == bin_pairs(
        tomo, topology="strict_upper"
    )


def test_where_mean_redshift(tomo):
    """Select bins ordered by mean redshift."""
    assert bin_pairs(tomo, where="mean_z[0] < mean_z[1]") == bin_pairs(
        tomo, topology="strict_upper"
    )


def test_where_median_redshift(tomo):
    """Select bins ordered by median redshift."""
    assert bin_pairs(tomo, where="median_z[0] < median_z[1]") == bin_pairs(
        tomo, topology="strict_upper"
    )


def test_where_overlap(tomo):
    """Select identical distributions by their overlap."""
    assert bin_pairs(tomo, where="overlap() > 0.99") == bin_pairs(tomo, topology="diagonal")


@pytest.mark.parametrize("normalization", ["pdf", "min_area"])
def test_where_overlap_normalization(tomo, normalization):
    """Support explicit overlap normalization."""
    assert bin_pairs(
        tomo,
        where=f"overlap(normalization='{normalization}') > 0.99",
    ) == bin_pairs(tomo, topology="diagonal")


def test_where_boolean_conditions(tomo):
    """Combine mathematical selection conditions."""
    assert bin_pairs(
        tomo,
        where="mean_z[0] < mean_z[1] and overlap() < 0.1",
    ) == bin_pairs(tomo, topology="strict_upper")


def test_where_arithmetic(tomo):
    """Support arithmetic and absolute differences."""
    assert bin_pairs(
        tomo,
        where="abs(indices[1] - indices[0]) == 1",
    ) == [(i, j) for i in tomo.bin_indices for j in tomo.bin_indices if abs(j - i) == 1]


def test_where_higher_order(tomo):
    """Apply expressions to arbitrary-order combinations."""
    assert bin_combinations(
        tomo,
        order=3,
        where="indices[0] <= indices[1] <= indices[2]",
    ) == bin_combinations(tomo, order=3, topology="nondecreasing")


def test_where_custom_metric(tomo):
    """Evaluate a user-defined metric."""

    def distance(z, a, b):
        return np.trapezoid(np.abs(a - b), z)

    assert bin_pairs(
        tomo,
        where="distance() == 0",
        metrics={"distance": distance},
    ) == bin_pairs(tomo, topology="diagonal")


def test_where_custom_metric_mixed_grids(tomo, other_tomo):
    """Pass aligned distributions to custom metrics."""
    expected_z = np.union1d(tomo.z, other_tomo.z)

    def metric(z, a, b):
        np.testing.assert_array_equal(z, expected_z)
        assert a.shape == b.shape == z.shape
        return 1.0

    assert bin_pairs(
        tomo,
        other_tomo,
        where="metric() == 1",
        metrics={"metric": metric},
    ) == bin_pairs(tomo, other_tomo)


@pytest.mark.parametrize(
    "where",
    [
        "unknown() > 0",
        "mean_z[2] > 0",
        "mean_z[-1] > 0",
        "overlap(normalization='unknown') > 0",
        "overlap(foo='pdf') > 0",
        "__import__('os')",
        "indices.__class__",
        "1 + 2",
        "mean_z[0]",
        "mean_z[0] <",
    ],
)
def test_where_invalid_expression(tomo, where):
    """Reject unsupported or invalid mathematical expressions."""
    with pytest.raises(ValueError):
        bin_pairs(tomo, where=where)


def test_where_reserved_metric_name(tomo):
    """Prevent custom metrics from replacing built-in operations."""
    with pytest.raises(ValueError):
        bin_pairs(
            tomo,
            where="overlap() > 0",
            metrics={"overlap": lambda z, *curves: 1.0},
        )


def test_where_nonfinite_metric(tomo):
    """Reject combinations with undefined metric comparisons."""
    assert (
        bin_pairs(
            tomo,
            where="metric() != 0",
            metrics={"metric": lambda z, *curves: np.nan},
        )
        == []
    )


@pytest.mark.parametrize(
    "where",
    [
        "not (metric() > 0)",
        "metric() != 0",
        "metric() == metric()",
        "metric() < 0 or metric() >= 0",
    ],
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_where_undefined_comparisons(tomo, where, value):
    """Undefined metrics must not satisfy selection conditions."""
    assert (
        bin_pairs(
            tomo,
            where=where,
            metrics={"metric": lambda z, *curves: value},
        )
        == []
    )


@pytest.mark.parametrize(
    "where",
    [
        "not mean_z[0]",
        "mean_z[0] and indices[1] > 0",
        "indices[0] == 0 or 1",
        "-mean_z[0]",
        "+indices[0]",
    ],
)
def test_where_invalid_boolean_operands(tomo, where):
    """Reject numerical values used as Boolean conditions."""
    with pytest.raises(ValueError):
        bin_pairs(tomo, where=where)


def test_where_division_by_zero(tomo):
    """Reject combinations with undefined arithmetic."""
    assert bin_pairs(
        tomo,
        where="1 / (indices[0] - indices[1]) > 0",
    ) == bin_pairs(tomo, topology="strict_lower")


def test_where_negation(tomo):
    """Support negation of valid mathematical conditions."""
    assert bin_pairs(
        tomo,
        where="not (indices[0] == indices[1])",
    ) == bin_pairs(tomo, topology="off_diagonal")
