"""Unit tests for spectroscopic-redshift binning and response models."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from binny.binning import (
    apply_response_matrix,
    build_specz_response_matrix,
    specz_assignment,
    specz_gaussian_response_matrix,
    specz_probability_density,
    specz_selection_in_bin,
)


def _toy_z_nz(nz_kind: str = "smooth"):
    """Tests that helper returns a valid (z, nz) pair for parametrized inputs."""
    z = np.linspace(0.0, 2.0, 501)
    if nz_kind == "smooth":
        nz = z**2 * np.exp(-z)
    elif nz_kind == "flat":
        nz = np.ones_like(z)
    else:
        raise ValueError("unknown nz_kind")
    return z, nz


def _edges_4bins():
    """Tests that helper returns strictly increasing 4-bin edges spanning [0, 2]."""
    return np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=float)


def _assert_col_stochastic(matrix: np.ndarray, *, rtol: float = 1e-6, atol: float = 1e-10):
    """Tests that helper asserts a matrix is finite, non-negative, and column-stochastic."""
    assert matrix.ndim == 2
    assert matrix.shape[0] == matrix.shape[1]
    assert np.all(np.isfinite(matrix))
    assert np.all(matrix >= -1e-15)
    col_sums = matrix.sum(axis=0)
    assert np.allclose(col_sums, 1.0, rtol=rtol, atol=atol)


def test_specz_selection_basic_left_inclusive_right_exclusive():
    """Tests that selection includes left edge and excludes right edge by default."""
    z = np.array([0.0, 0.49, 0.5, 0.5001, 1.0])
    sel = specz_selection_in_bin(z, 0.5, 1.0, completeness=1.0, inclusive_right=False)
    assert np.allclose(sel, [0, 0, 1, 1, 0], atol=0, rtol=0)


def test_specz_selection_inclusive_right():
    """Tests that inclusive_right includes the right edge of the interval."""
    z = np.array([0.5, 1.0, 1.0001])
    sel = specz_selection_in_bin(z, 0.5, 1.0, completeness=1.0, inclusive_right=True)
    assert np.allclose(sel, [1, 1, 0], atol=0, rtol=0)


def test_specz_selection_completeness_range():
    """Tests that completeness outside [0, 1] raises a ValueError."""
    z = np.linspace(0, 1, 5)
    with pytest.raises(ValueError, match=r"completeness must be in \[0, 1\]"):
        specz_selection_in_bin(z, 0.0, 1.0, completeness=-0.1)
    with pytest.raises(ValueError, match=r"completeness must be in \[0, 1\]"):
        specz_selection_in_bin(z, 0.0, 1.0, completeness=1.1)


def test_response_identity_when_all_zero_catastrophic():
    """Tests that zero catastrophic fraction returns the identity response."""
    matrix = build_specz_response_matrix(4, catastrophic_frac=0.0)
    assert np.allclose(matrix, np.eye(4))
    _assert_col_stochastic(matrix)


def test_response_explicit_matrix_valid():
    """Tests that a valid explicit response matrix is accepted unchanged."""
    matrix0 = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=float)
    matrix = build_specz_response_matrix(2, response_matrix=matrix0)
    assert matrix.dtype == np.float64
    assert np.allclose(matrix, matrix0)
    _assert_col_stochastic(matrix)


def test_response_explicit_matrix_invalid_shape():
    """Tests that an explicit response matrix with wrong shape raises ValueError."""
    matrix0 = np.eye(3)
    with pytest.raises(ValueError):
        build_specz_response_matrix(2, response_matrix=matrix0)


def test_response_explicit_matrix_invalid_column_sums():
    """Tests that an explicit response matrix with invalid column sums
    raises."""
    matrix0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError):
        build_specz_response_matrix(2, response_matrix=matrix0)


def test_response_catastrophic_frac_bounds():
    """Tests that catastrophic_frac outside [0, 1] raises a ValueError."""
    with pytest.raises(ValueError, match=r"catastrophic_frac must be in \[0, 1\]"):
        build_specz_response_matrix(3, catastrophic_frac=-0.1)
    with pytest.raises(ValueError, match=r"catastrophic_frac must be in \[0, 1\]"):
        build_specz_response_matrix(3, catastrophic_frac=1.1)


def test_response_uniform_model_properties():
    """Tests that uniform leakage distributes catastrophes equally to all
    bins."""
    matrix = build_specz_response_matrix(4, catastrophic_frac=0.2, leakage_model="uniform")
    _assert_col_stochastic(matrix)
    assert np.allclose(np.diag(matrix), 0.8)
    off = 0.2 / 3
    for j in range(4):
        for i in range(4):
            if i != j:
                assert np.isclose(matrix[i, j], off)


def test_response_neighbor_model_properties_middle_column():
    """Tests that neighbor leakage splits catastrophes across adjacent bins
    in the interior."""
    matrix = build_specz_response_matrix(4, catastrophic_frac=0.2, leakage_model="neighbor")
    _assert_col_stochastic(matrix)
    assert np.isclose(matrix[1, 1], 0.8)
    assert np.isclose(matrix[0, 1], 0.1)
    assert np.isclose(matrix[2, 1], 0.1)
    assert np.isclose(matrix[3, 1], 0.0)


def test_response_neighbor_model_edge_column():
    """Tests that neighbor leakage sends catastrophes to the single adjacent
    bin at edges."""
    matrix = build_specz_response_matrix(4, catastrophic_frac=0.2, leakage_model="neighbor")
    _assert_col_stochastic(matrix)
    assert np.isclose(matrix[0, 0], 0.8)
    assert np.isclose(matrix[1, 0], 0.2)
    assert np.isclose(matrix[2, 0], 0.0)
    assert np.isclose(matrix[3, 0], 0.0)


def test_response_gaussian_requires_positive_sigma():
    """Tests that gaussian leakage rejects non-positive leakage_sigma."""
    with pytest.raises(ValueError, match=r"leakage_sigma must be > 0"):
        build_specz_response_matrix(
            3,
            catastrophic_frac=0.2,
            leakage_model="gaussian",
            leakage_sigma=0.0,
        )


def test_response_gaussian_is_col_stochastic_and_nonnegative():
    """Tests that gaussian leakage produces a non-negative column-stochastic response."""
    matrix = build_specz_response_matrix(
        4,
        catastrophic_frac=[0.0, 0.1, 0.2, 0.3],
        leakage_model="gaussian",
        leakage_sigma=1.2,
    )
    _assert_col_stochastic(matrix)
    assert np.all(matrix >= -1e-15)


def test_response_n_bins_1():
    """Tests that the n_bins=1 case returns the 1x1 identity matrix."""
    matrix = build_specz_response_matrix(1, catastrophic_frac=0.5, leakage_model="uniform")
    assert matrix.shape == (1, 1)
    assert np.allclose(matrix, [[1.0]])
    _assert_col_stochastic(matrix)


def test_apply_response_matrix_identity_no_change():
    """Tests that applying the identity response matrix leaves bins unchanged."""
    z, nz = _toy_z_nz()
    edges = _edges_4bins()
    true_bins: dict[int, np.ndarray] = {}
    for j in range(4):
        sel = specz_selection_in_bin(z, edges[j], edges[j + 1], completeness=1.0)
        true_bins[j] = nz * sel

    matrix = np.eye(4)
    obs = apply_response_matrix(true_bins, matrix)
    for j in range(4):
        assert np.allclose(obs[j], true_bins[j])


def test_apply_response_matrix_requires_contiguous_keys():
    """Tests that bins must contain exactly keys 0..n_bins-1."""
    z, nz = _toy_z_nz()
    bins = {0: nz, 2: nz}
    matrix = np.eye(2)
    with pytest.raises(ValueError, match=r"bins must contain exactly keys 0\.\.1"):
        apply_response_matrix(bins, matrix)


def test_apply_response_matrix_shape_mismatch_errors():
    """Tests that a matrix shape mismatch raises a ValueError."""
    z, nz = _toy_z_nz()
    bins = {0: nz, 1: nz}
    matrix = np.eye(3)
    with pytest.raises(ValueError):
        apply_response_matrix(bins, matrix)


def test_gaussian_scatter_identity_when_sigma0_sigma1_zero():
    """Tests that sigma0=sigma1=0 returns identity for sigma0_plus_sigma1_1pz."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()
    matrix = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=None,
        model="sigma0_plus_sigma1_1pz",
        sigma0=0.0,
        sigma1=0.0,
    )
    assert np.allclose(matrix, np.eye(4))
    _assert_col_stochastic(matrix)


def test_gaussian_scatter_requires_sigma0_plus_sigma1_when_none():
    """Tests that unsupported scatter parameterizations are rejected."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    with pytest.raises(ValueError, match="model must be"):
        specz_gaussian_response_matrix(
            z_arr=z,
            bin_edges=edges,
            specz_scatter=None,
            model="const",
            sigma0=1e-4,
            sigma1=0.0,
        )


def test_gaussian_scatter_returns_col_stochastic_matrix():
    """Tests that gaussian measurement scatter returns a finite
    column-stochastic matrix."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()
    matrix = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=[5e-4, 5e-4, 8e-4, 1e-3],
        model="const",
    )
    assert matrix.shape == (4, 4)
    _assert_col_stochastic(matrix)
    assert np.all(matrix >= -1e-15)


def test_gaussian_scatter_independent_of_missing_grid_support():
    """Tests that missing grid support does not alter the scatter response."""
    z_full = np.linspace(0.0, 2.0, 2001)
    z_missing = np.concatenate(
        [
            np.linspace(0.0, 0.99, 200),
            np.linspace(1.5, 2.0, 200),
        ]
    )
    edges = _edges_4bins()

    matrix_full = specz_gaussian_response_matrix(
        z_arr=z_full,
        bin_edges=edges,
        specz_scatter=5e-4,
    )

    matrix_missing = specz_gaussian_response_matrix(
        z_arr=z_missing,
        bin_edges=edges,
        specz_scatter=5e-4,
    )

    np.testing.assert_allclose(
        matrix_missing,
        matrix_full,
        rtol=0.0,
        atol=0.0,
    )

    assert matrix_missing[1, 2] > 0.0
    assert matrix_missing[3, 2] > 0.0
    _assert_col_stochastic(matrix_missing)


def test_apply_response_matrix_requires_same_bin_shapes():
    """Tests that all bins must have identical array shapes."""
    z, nz = _toy_z_nz()
    bins = {0: nz, 1: nz[:-1]}
    matrix = np.eye(2)
    with pytest.raises(ValueError, match=r"All bin arrays must have the same shape"):
        apply_response_matrix(bins, matrix)


def test_response_rejects_unknown_leakage_model() -> None:
    """Tests that build_specz_response_matrix rejects unknown leakage_model."""
    with pytest.raises(ValueError, match=r"leakage_model must be"):
        build_specz_response_matrix(3, catastrophic_frac=0.2, leakage_model="nope")  # type: ignore[arg-type]


def test_gaussian_leakage_sigma_allows_fallback_when_weights_underflow() -> None:
    """Tests that gaussian leakage can fall back to neighbor-like behavior."""
    matrix = build_specz_response_matrix(
        4,
        catastrophic_frac=0.3,
        leakage_model="gaussian",
        leakage_sigma=1e-300,
    )
    _assert_col_stochastic(matrix)
    # For interior column j=1, fallback should split to neighbors (0,2)
    assert matrix[0, 1] > 0.0
    assert matrix[2, 1] > 0.0


def test_gaussian_scatter_rejects_nonpositive_specz_scatter() -> None:
    """Tests that negative specz_scatter is rejected (zero is allowed)."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    m0 = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=[1e-3, 0.0, 1e-3, 1e-3],
        model="const",
    )
    assert m0.shape == (4, 4)
    _assert_col_stochastic(m0)

    with pytest.raises(ValueError, match=r"specz_scatter must be >= 0"):
        specz_gaussian_response_matrix(
            z_arr=z,
            bin_edges=edges,
            specz_scatter=[1e-3, -1e-6, 1e-3, 1e-3],
            model="const",
        )


def test_gaussian_scatter_rejects_negative_sigma0_sigma1() -> None:
    """Tests that specz_gaussian_response_matrix rejects negative sigma0/sigma1."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()
    with pytest.raises(ValueError, match=r"sigma0 and sigma1 must be >="):
        specz_gaussian_response_matrix(
            z_arr=z,
            bin_edges=edges,
            specz_scatter=None,
            model="sigma0_plus_sigma1_1pz",
            sigma0=-1e-4,
            sigma1=0.0,
        )


def test_response_warns_when_zero_catastrophic_frac_and_nondefault_leakage_params() -> None:
    """Tests that zero catastrophic_frac warns when leakage parameters are also provided."""
    with pytest.warns(
        RuntimeWarning,
        match=r"catastrophic_frac is zero for all bins, so catastrophic leakage parameters",
    ):
        matrix = build_specz_response_matrix(
            4,
            catastrophic_frac=0.0,
            leakage_model="gaussian",
            leakage_sigma=2.5,
        )

    assert np.allclose(matrix, np.eye(4))
    _assert_col_stochastic(matrix)


def test_response_does_not_warn_when_zero_catastrophic_frac_and_default_leakage_params() -> None:
    """Tests that zero catastrophic_frac does not warn for default leakage settings."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        matrix = build_specz_response_matrix(
            4,
            catastrophic_frac=0.0,
            leakage_model="neighbor",
            leakage_sigma=1.0,
        )

    assert len(record) == 0
    assert np.allclose(matrix, np.eye(4))
    _assert_col_stochastic(matrix)


def test_response_warns_when_zero_catastrophic_frac_and_per_bin_nondefault_leakage_sigma() -> None:
    """Tests that zero catastrophic_frac warns when per-bin leakage_sigma is non-default."""
    with pytest.warns(
        RuntimeWarning,
        match=r"catastrophic_frac is zero for all bins, so catastrophic leakage parameters",
    ):
        matrix = build_specz_response_matrix(
            4,
            catastrophic_frac=[0.0, 0.0, 0.0, 0.0],
            leakage_model="neighbor",
            leakage_sigma=[1.0, 1.0, 2.0, 1.0],
        )

    assert np.allclose(matrix, np.eye(4))
    _assert_col_stochastic(matrix)


def test_specz_assignment_deterministic():
    """Tests that spec-z assignment reproduces deterministic bin selection."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    actual = specz_assignment(z, edges)

    expected = np.stack(
        [
            specz_selection_in_bin(
                z,
                edges[i],
                edges[i + 1],
                inclusive_right=(i == len(edges) - 2),
            )
            for i in range(len(edges) - 1)
        ]
    )

    assert actual.shape == (4, len(z))
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("completeness", [0.8, [1.0, 0.8, 0.6, 0.9]])
def test_specz_assignment_completeness(completeness):
    """Tests that scalar and per-bin completeness scale selections correctly."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    actual = specz_assignment(z, edges, completeness=completeness)

    values = np.broadcast_to(np.asarray(completeness, dtype=float), 4)
    expected = np.stack(
        [
            specz_selection_in_bin(
                z,
                edges[i],
                edges[i + 1],
                completeness=float(values[i]),
                inclusive_right=(i == len(edges) - 2),
            )
            for i in range(4)
        ]
    )

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("leakage_model", ["uniform", "neighbor", "gaussian"])
def test_specz_assignment_catastrophic_response(leakage_model):
    """Tests that spec-z assignment applies catastrophic reassignment correctly."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()
    fractions = [0.0, 0.1, 0.2, 0.3]

    actual = specz_assignment(
        z,
        edges,
        catastrophic_frac=fractions,
        leakage_model=leakage_model,
        leakage_sigma=1.2,
    )

    true_selection = specz_assignment(z, edges)
    matrix = build_specz_response_matrix(
        4,
        catastrophic_frac=fractions,
        leakage_model=leakage_model,
        leakage_sigma=1.2,
    )

    np.testing.assert_allclose(actual, matrix @ true_selection)


@pytest.mark.parametrize(
    ("scatter_kwargs"),
    [
        {"specz_scatter": 0.03},
        {"specz_scatter": [0.01, 0.02, 0.03, 0.04]},
        {"sigma0": 0.01, "sigma1": 0.02},
    ],
)
def test_specz_assignment_gaussian_scatter(scatter_kwargs):
    """Tests that spec-z assignment applies Gaussian measurement scatter."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    actual = specz_assignment(z, edges, **scatter_kwargs)

    matrix = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=scatter_kwargs.get("specz_scatter"),
        sigma0=scatter_kwargs.get("sigma0", 0.0),
        sigma1=scatter_kwargs.get("sigma1", 0.0),
    )

    expected = matrix @ specz_assignment(z, edges)
    np.testing.assert_allclose(actual, expected)


def test_specz_assignment_combined_response_order():
    """Tests that scatter is applied after catastrophic reassignment."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    actual = specz_assignment(
        z,
        edges,
        completeness=[1.0, 0.8, 0.6, 0.9],
        catastrophic_frac=[0.1, 0.2, 0.3, 0.1],
        specz_scatter=0.04,
    )

    true_selection = specz_assignment(
        z,
        edges,
        completeness=[1.0, 0.8, 0.6, 0.9],
    )

    matrix_cat = build_specz_response_matrix(
        4,
        catastrophic_frac=[0.1, 0.2, 0.3, 0.1],
    )
    matrix_scatter = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=0.04,
    )

    expected = matrix_scatter @ (matrix_cat @ true_selection)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_specz_assignment_explicit_response_matrix():
    """Tests that explicit response matrices override catastrophic parameters."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    matrix = np.array(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.1, 0.8, 0.1, 0.0],
            [0.0, 0.1, 0.8, 0.1],
            [0.0, 0.0, 0.1, 0.9],
        ]
    )

    actual = specz_assignment(
        z,
        edges,
        response_matrix=matrix,
        catastrophic_frac=0.5,
    )

    expected = matrix @ specz_assignment(z, edges)
    np.testing.assert_allclose(actual, expected)


def test_specz_assignment_conserves_selection_probability():
    """Tests that response mixing preserves total selection probability."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()
    completeness = [1.0, 0.8, 0.6, 0.9]

    true_selection = specz_assignment(
        z,
        edges,
        completeness=completeness,
    )
    observed_selection = specz_assignment(
        z,
        edges,
        completeness=completeness,
        catastrophic_frac=0.2,
        specz_scatter=0.03,
    )

    np.testing.assert_allclose(
        observed_selection.sum(axis=0),
        true_selection.sum(axis=0),
        rtol=1e-12,
        atol=1e-14,
    )

    assert np.all(observed_selection >= 0.0)
    assert np.all(observed_selection <= 1.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"completeness": -0.1}, "completeness"),
        ({"completeness": 1.1}, "completeness"),
        ({"catastrophic_frac": -0.1}, "catastrophic_frac"),
        ({"specz_scatter": -0.01}, "specz_scatter"),
        (
            {"specz_scatter": 0.03, "sigma0": 0.01},
            "either specz_scatter",
        ),
    ],
)
def test_specz_assignment_rejects_invalid_parameters(kwargs, message):
    """Tests that spec-z assignment rejects invalid model parameters."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    with pytest.raises(ValueError, match=message):
        specz_assignment(z, edges, **kwargs)


@pytest.mark.parametrize(
    "scatter_kwargs",
    [
        {"specz_scatter": 1e-4},
        {"specz_scatter": 0.03},
        {"specz_scatter": [0.0, 1e-4, 0.01, 0.03]},
        {"sigma0": 1e-4, "sigma1": 2e-4},
        {"sigma0": 0.01, "sigma1": 0.02},
    ],
)
def test_gaussian_scatter_grid_invariance(scatter_kwargs):
    """Tests that Gaussian responses are independent of grid sampling."""
    edges = _edges_4bins()

    grids = [
        np.linspace(0.0, 2.0, 11),
        np.linspace(0.0, 2.0, 10001),
        2.0 * np.linspace(0.0, 1.0, 1001) ** 3,
    ]

    matrices = [
        specz_gaussian_response_matrix(
            z_arr=z,
            bin_edges=edges,
            specz_scatter=scatter_kwargs.get("specz_scatter"),
            sigma0=scatter_kwargs.get("sigma0", 0.0),
            sigma1=scatter_kwargs.get("sigma1", 0.0),
        )
        for z in grids
    ]

    for matrix in matrices:
        _assert_col_stochastic(matrix)
        np.testing.assert_array_equal(matrix, matrices[0])


@pytest.mark.parametrize("sigma", [1e-6, 1e-4, 1e-3])
def test_gaussian_scatter_small_scatter_analytic_limit(sigma):
    """Tests that narrow Gaussian scatter reproduces the analytic leakage limit."""
    z = np.linspace(0.0, 2.0, 11)
    edges = _edges_4bins()

    matrix = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=sigma,
    )

    j = 1
    width = edges[j + 1] - edges[j]
    leakage = sigma / (width * np.sqrt(2.0 * np.pi))

    np.testing.assert_allclose(
        matrix[:, j],
        [leakage, 1.0 - 2.0 * leakage, leakage, 0.0],
        rtol=1e-7,
        atol=1e-14,
    )


def test_gaussian_scatter_zero_per_bin_is_exact_identity():
    """Tests that bins with exactly zero scatter retain identity columns."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    matrix = specz_gaussian_response_matrix(
        z_arr=z,
        bin_edges=edges,
        specz_scatter=[0.01, 0.0, 0.03, 0.0],
    )

    np.testing.assert_array_equal(matrix[:, 1], np.eye(4)[:, 1])
    np.testing.assert_array_equal(matrix[:, 3], np.eye(4)[:, 3])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma0": -0.01},
        {"sigma1": -0.01},
        {"sigma0": np.nan},
        {"sigma1": np.inf},
        {"specz_scatter": np.nan},
        {"specz_scatter": np.inf},
        {"specz_scatter_model": "invalid"},
    ],
)
def test_specz_assignment_rejects_invalid_scatter_settings(kwargs):
    """Tests that invalid scatter settings cannot bypass validation."""
    z, _ = _toy_z_nz()
    edges = _edges_4bins()

    with pytest.raises(ValueError):
        specz_assignment(z, edges, **kwargs)


@pytest.mark.parametrize(
    "scatter_kwargs",
    [
        {"specz_scatter": 0.005},
        {"sigma0": 0.001, "sigma1": 0.002},
    ],
)
def test_specz_density_matches_gaussian(scatter_kwargs):
    """Tests that the spec-z density matches the analytical Gaussian."""
    z = np.array([0.2, 0.5, 1.0])
    z_sp = np.array([0.201, 0.498, 1.003])

    if "specz_scatter" in scatter_kwargs:
        sigma = scatter_kwargs["specz_scatter"]
    else:
        sigma = scatter_kwargs["sigma0"] + scatter_kwargs["sigma1"] * (1.0 + z)

    expected = np.exp(-0.5 * ((z_sp - z) / sigma) ** 2)
    expected /= np.sqrt(2.0 * np.pi) * sigma

    actual = specz_probability_density(z, z_sp, **scatter_kwargs)

    np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "scatter_kwargs",
    [
        {"specz_scatter": 0.005},
        {"sigma0": 0.001, "sigma1": 0.002},
    ],
)
def test_specz_density_normalization(scatter_kwargs):
    """Tests that the conditional spec-z density integrates to unity."""
    z = np.linspace(0.0, 2.0, 21)
    z_sp = np.linspace(-0.5, 2.5, 10001)

    density = specz_probability_density(
        z[:, None],
        z_sp[None, :],
        **scatter_kwargs,
    )

    np.testing.assert_allclose(
        np.trapezoid(density, z_sp, axis=1),
        1.0,
        rtol=0.0,
        atol=1e-12,
    )


def test_specz_density_broadcasting():
    """Tests that true and spectroscopic redshifts broadcast correctly."""
    z = np.linspace(0.0, 1.0, 21)
    z_sp = np.linspace(0.0, 1.0, 51)

    actual = specz_probability_density(
        z[:, None],
        z_sp[None, :],
        specz_scatter=0.02,
    )

    expected = np.stack(
        [
            specz_probability_density(
                zi,
                z_sp,
                specz_scatter=0.02,
            )
            for zi in z
        ]
    )

    assert actual.shape == (21, 51)
    np.testing.assert_allclose(actual, expected)


def test_specz_density_accepts_lists():
    """Tests that list inputs produce the same density as array inputs."""
    z = [0.2, 0.5, 1.0]
    z_sp = [0.201, 0.498, 1.003]

    actual = specz_probability_density(z, z_sp, specz_scatter=0.005)

    expected = specz_probability_density(
        np.asarray(z),
        np.asarray(z_sp),
        specz_scatter=0.005,
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"specz_scatter": -0.01},
        {"specz_scatter": np.nan},
        {"specz_scatter": np.inf},
        {"sigma0": -0.01},
        {"sigma1": -0.01},
        {"sigma0": np.nan},
        {"sigma1": np.inf},
        {"specz_scatter": 0.01, "sigma0": 0.01},
        {"specz_scatter": 0.01, "sigma1": 0.01},
        {"model": "invalid"},
    ],
)
def test_specz_density_rejects_invalid_parameters(kwargs):
    """Tests that invalid spec-z density parameters are rejected."""
    with pytest.raises(ValueError):
        specz_probability_density(0.5, 0.5, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"specz_scatter": 0.0},
        {"sigma0": 0.0, "sigma1": 0.0},
    ],
)
def test_specz_density_rejects_zero_scatter(kwargs):
    """Tests that deterministic scatter cannot be evaluated as a density."""
    with pytest.raises(ValueError, match="Dirac delta"):
        specz_probability_density(0.5, 0.5, **kwargs)


@pytest.mark.parametrize(
    "scatter_kwargs",
    [
        {"specz_scatter": 0.03},
        {"sigma0": 0.01, "sigma1": 0.02},
    ],
)
def test_specz_density_matches_response_matrix(scatter_kwargs):
    """Tests that integrating the density reproduces the Gaussian response."""
    edges = np.array([0.0, 0.3, 0.7, 1.0])
    n_bins = len(edges) - 1

    expected = specz_gaussian_response_matrix(
        z_arr=np.linspace(0.0, 1.0, 101),
        bin_edges=edges,
        specz_scatter=scatter_kwargs.get("specz_scatter"),
        sigma0=scatter_kwargs.get("sigma0", 0.0),
        sigma1=scatter_kwargs.get("sigma1", 0.0),
    )

    actual = np.zeros((n_bins, n_bins))

    for j in range(n_bins):
        z = np.linspace(edges[j], edges[j + 1], 1001)

        for i in range(n_bins):
            z_sp = np.linspace(edges[i], edges[i + 1], 1001)

            density = specz_probability_density(
                z[:, None],
                z_sp[None, :],
                **scatter_kwargs,
            )

            probability = np.trapezoid(density, z_sp, axis=1)

            actual[i, j] = np.trapezoid(probability, z)
            actual[i, j] /= edges[j + 1] - edges[j]

    actual /= actual.sum(axis=0, keepdims=True)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=5e-5,
        atol=1e-8,
    )
