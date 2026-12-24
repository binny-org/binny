"""Tests for numerical redshift-distribution extents."""

import numpy as np
import pytest
from scipy.integrate import quad

from binny.nz import nz_grid, nz_model, nz_upper_bound


@pytest.mark.parametrize(
    ("model", "params"),
    [
        ("smail", {"z0": 0.5, "alpha": 2.0, "beta": 1.5}),
        (
            "shifted_smail",
            {
                "z0": 0.5,
                "alpha": 2.0,
                "beta": 1.5,
                "z_shift": 0.2,
            },
        ),
        ("schechter", {"z0": 0.5, "alpha": 2.0}),
        ("gamma", {"k": 2.0, "theta": 0.5}),
        ("gaussian", {"mu": 0.5, "sigma": 0.3}),
        ("gaussian", {"mu": -0.5, "sigma": 0.3}),
        (
            "gaussian_mixture",
            {
                "mus": [0.5, 2.0],
                "sigmas": [0.1, 0.5],
                "weights": [0.8, 0.2],
            },
        ),
        ("lognormal", {"mu_ln": -0.5, "sigma_ln": 0.5}),
        ("skew_normal", {"xi": 0.5, "omega": 0.3, "alpha": 2.0}),
        ("student_t", {"mu": 0.5, "sigma": 0.3, "nu": 3.0}),
    ],
)
@pytest.mark.parametrize("tolerance", [1e-2, 1e-4, 1e-6])
def test_analytical_upper_bound(model, params, tolerance):
    """Tests that analytical bounds retain the requested population."""
    upper = nz_upper_bound(
        model,
        tail_tolerance=tolerance,
        **params,
    )

    def integrand(z):
        return float(nz_model(model, z, **params))

    total = quad(integrand, 0.0, np.inf, epsabs=1e-12)[0]
    tail = quad(integrand, upper, np.inf, epsabs=1e-12)[0]

    np.testing.assert_allclose(
        tail / total,
        tolerance,
        rtol=1e-5,
        atol=1e-10,
    )


def test_tophat_upper_bound():
    """Tests that a tophat bound retains its full support."""
    assert nz_upper_bound("tophat", zmin=0.5, zmax=2.0) == 2.0


def test_tabulated_upper_bound():
    """Tests that a tabulated bound retains its full support."""
    upper = nz_upper_bound(
        "tabulated",
        z_input=[0.0, 0.5, 1.0, 2.0],
        nz_input=[0.0, 1.0, 0.5, 0.0],
    )

    assert upper == 2.0


@pytest.mark.parametrize("max_step", [0.01, 0.002, 0.001])
def test_nz_grid_spacing(max_step):
    """Tests that grid spacing does not exceed the requested maximum."""
    params = {"z0": 0.5, "alpha": 2.0, "beta": 1.5}

    z = nz_grid("smail", max_step=max_step, **params)

    assert z[0] == 0.0
    assert z[-1] == nz_upper_bound("smail", **params)
    assert np.all(np.diff(z) > 0.0)
    assert np.max(np.diff(z)) <= max_step + 1e-12


@pytest.mark.parametrize("tolerance", [-1.0, 0.0, 1.0, np.nan])
def test_invalid_tail_tolerance(tolerance):
    """Tests that invalid tail tolerances are rejected."""
    with pytest.raises(ValueError, match="tail_tolerance"):
        nz_upper_bound(
            "smail",
            z0=0.5,
            alpha=2.0,
            beta=1.5,
            tail_tolerance=tolerance,
        )


@pytest.mark.parametrize("max_step", [0.0, -1.0, np.inf, np.nan])
def test_invalid_grid_spacing(max_step):
    """Tests that invalid maximum grid spacings are rejected."""
    with pytest.raises(ValueError, match="max_step"):
        nz_grid(
            "smail",
            z0=0.5,
            alpha=2.0,
            beta=1.5,
            max_step=max_step,
        )


@pytest.mark.parametrize(
    "model",
    ["lumfunc", "lf_nz", "luminosity_function"],
)
def test_luminosity_function_upper_bound(model):
    """Tests that luminosity-function bounds use the reference domain."""

    def lf(magnitude):
        return np.ones_like(magnitude)

    def distance(z):
        return 1000.0 * z

    def volume(z):
        return z**2

    tolerance = 1e-4
    reference = 3.0

    upper = nz_upper_bound(
        model,
        lf=lf,
        luminosity_distance_mpc_fn=distance,
        volume_weight_fn=volume,
        reference_z_max=reference,
        tail_tolerance=tolerance,
    )

    expected = reference * (1.0 - tolerance) ** (1.0 / 3.0)

    np.testing.assert_allclose(upper, expected, rtol=1e-7)


def test_luminosity_function_requires_reference_domain():
    """Tests that luminosity-function bounds require a reference domain."""
    with pytest.raises(ValueError, match="reference_z_max"):
        nz_upper_bound("lumfunc")


def test_nz_grid_rejects_excessive_allocation():
    """Tests that excessively large redshift grids are rejected."""
    with pytest.raises(ValueError, match="too large"):
        nz_grid(
            "student_t",
            mu=0.5,
            sigma=0.3,
            nu=1.0,
            tail_tolerance=1e-8,
        )


def test_reference_grid_rejects_excessive_allocation():
    """Tests that excessively large reference grids are rejected."""
    with pytest.raises(ValueError, match="too large"):
        nz_upper_bound(
            "lumfunc",
            reference_z_max=3.0,
            n_reference=10_000_000,
        )


@pytest.mark.parametrize(
    ("model", "params"),
    [
        ("smail", {"z0": 0.5, "alpha": -0.5, "beta": 1.5}),
        ("schechter", {"z0": 0.5, "alpha": -0.5}),
        ("gamma", {"k": 0.5, "theta": 0.5}),
        (
            "shifted_smail",
            {
                "z0": 0.5,
                "alpha": 2.0,
                "beta": 1.5,
                "z_shift": -0.3,
            },
        ),
        (
            "gaussian_mixture",
            {
                "mus": [-0.5, 1.0],
                "sigmas": [0.3, 0.5],
                "weights": [2.0, 3.0],
            },
        ),
    ],
)
def test_upper_bound_special_distributions(model, params):
    """Tests that upper bounds handle nontrivial distribution domains."""
    tolerance = 1e-4
    upper = nz_upper_bound(model, tail_tolerance=tolerance, **params)

    def integrand(z):
        return float(nz_model(model, z, **params))

    total = quad(integrand, 0.0, np.inf, epsabs=1e-12)[0]
    tail = quad(integrand, upper, np.inf, epsabs=1e-12)[0]

    np.testing.assert_allclose(tail / total, tolerance, rtol=1e-5)


@pytest.mark.parametrize("interpolation", ["linear", "cubic", "log_cubic", "step"])
def test_comoving_density_upper_bound(interpolation):
    density = [1.0, 2.0] if interpolation == "step" else [1.0, 2.0, 3.0]

    result = nz_upper_bound(
        "comoving_density",
        z_input=[0.0, 1.0, 2.0],
        density_input=density,
        interpolation=interpolation,
    )

    assert result == pytest.approx(2.0)


@pytest.mark.parametrize(
    "model,density_key",
    [
        ("tabulated", "nz_input"),
        ("comoving_density", "density_input"),
    ],
)
def test_extrapolated_upper_bound(model, density_key):
    result = nz_upper_bound(
        model,
        z_input=[1.0, 2.0],
        interpolation="log_cubic",
        extrapolation="linear",
        z_range=(0.0, 4.0),
        **{density_key: [1.0, 2.0]},
    )

    assert result == pytest.approx(4.0)
