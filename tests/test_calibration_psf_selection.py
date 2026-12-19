"""Tests for PSF-dependent source-selection calibration utilities."""

from __future__ import annotations

import numpy as np
import pytest

from binny.calibration.psf_selection import (
    calibrate_psf_depth_from_mock,
    resolution_factor,
    selected_number_density_from_mock,
    shear_selection_weight,
    weighted_nz_from_mock,
)


def test_resolution_factor_matches_expected_values() -> None:
    """Tests that the resolution factor follows the expected size scaling."""
    r_gal = np.array([0.0, 1.0, 2.0])

    result = resolution_factor(r_gal, r_psf=1.0)

    expected = np.array([0.0, 0.5, 0.8])
    np.testing.assert_allclose(result, expected)


def test_resolution_factor_rejects_negative_psf_size() -> None:
    """Tests that negative PSF sizes are rejected."""
    with pytest.raises(ValueError, match="r_psf must be >= 0"):
        resolution_factor(np.array([1.0]), r_psf=-0.1)


def test_shear_selection_weight_hard_threshold() -> None:
    """Tests that hard selection returns binary weights."""
    r_gal = np.array([0.5, 1.0, 2.0])

    weights = shear_selection_weight(
        r_gal,
        r_psf=1.0,
        r_min=0.5,
        kind="hard",
    )

    expected = np.array([0.0, 1.0, 1.0])
    np.testing.assert_allclose(weights, expected)


def test_shear_selection_weight_sigmoid_is_smooth_and_bounded() -> None:
    """Tests that sigmoid selection returns smooth bounded weights."""
    r_gal = np.array([0.3, 1.0, 3.0])

    weights = shear_selection_weight(
        r_gal,
        r_psf=1.0,
        r_min=0.5,
        kind="sigmoid",
        width=0.1,
    )

    assert np.all(weights > 0.0)
    assert np.all(weights < 1.0)
    assert np.all(np.diff(weights) > 0.0)


def test_shear_selection_weight_rejects_invalid_threshold() -> None:
    """Tests that invalid resolution thresholds are rejected."""
    with pytest.raises(ValueError, match="r_min must be between 0 and 1"):
        shear_selection_weight(np.array([1.0]), r_psf=1.0, r_min=1.5)


def test_shear_selection_weight_rejects_invalid_kind() -> None:
    """Tests that unsupported selection kinds are rejected."""
    with pytest.raises(ValueError, match="kind must be 'hard' or 'sigmoid'"):
        shear_selection_weight(np.array([1.0]), r_psf=1.0, kind="bad")  # type: ignore[arg-type]


def test_shear_selection_weight_rejects_nonpositive_sigmoid_width() -> None:
    """Tests that sigmoid selection requires a positive width."""
    with pytest.raises(ValueError, match="width must be > 0"):
        shear_selection_weight(
            np.array([1.0]),
            r_psf=1.0,
            kind="sigmoid",
            width=0.0,
        )


def test_weighted_nz_from_mock_returns_normalized_distribution() -> None:
    """Tests that weighted redshift distributions can be normalized."""
    z_true = np.array([0.2, 0.4, 0.8, 1.2])
    mag = np.array([24.0, 24.5, 25.0, 26.0])
    r_gal = np.array([2.0, 2.0, 2.0, 2.0])
    z_edges = np.array([0.0, 0.5, 1.0, 1.5])

    z, z_mid, nz, weights = weighted_nz_from_mock(
        z_true,
        mag,
        r_gal,
        maglim=25.5,
        r_psf=0.1,
        z_edges=z_edges,
        selection_kind="hard",
        normalize=True,
    )

    np.testing.assert_allclose(z, np.array([0.2, 0.4, 0.8]))
    np.testing.assert_allclose(weights, np.ones(3))
    assert z_mid.shape == nz.shape
    np.testing.assert_allclose(z_mid, np.array([0.25, 0.75, 1.25]))
    np.testing.assert_allclose(np.sum(nz * np.diff(z_edges)), 1.0)
    np.testing.assert_allclose(nz, np.array([4.0 / 3.0, 2.0 / 3.0, 0.0]))


def test_weighted_nz_from_mock_returns_selected_redshifts_and_weights() -> None:
    """Tests that weighted redshift distributions return selected redshifts and weights."""
    z_true = np.array([0.2, 0.4, 0.8, 1.2])
    mag = np.array([24.0, 26.0, 24.5, 26.5])
    r_gal = np.array([2.0, 2.0, 2.0, 2.0])
    z_edges = np.array([0.0, 0.5, 1.0, 1.5])

    z, z_mid, nz, weights = weighted_nz_from_mock(
        z_true,
        mag,
        r_gal,
        maglim=25.0,
        r_psf=0.1,
        z_edges=z_edges,
        selection_kind="hard",
        normalize=False,
    )

    np.testing.assert_allclose(z, np.array([0.2, 0.8]))
    np.testing.assert_allclose(z_mid, np.array([0.25, 0.75, 1.25]))
    np.testing.assert_allclose(nz, np.array([1.0, 1.0, 0.0]))
    np.testing.assert_allclose(weights, np.ones(2))


def test_weighted_nz_from_mock_respects_magnitude_limit() -> None:
    """Tests that weighted redshift distributions apply the magnitude limit."""
    z_true = np.array([0.2, 0.4, 0.8, 1.2])
    mag = np.array([24.0, 24.5, 25.0, 26.0])
    r_gal = np.array([2.0, 2.0, 2.0, 2.0])
    z_edges = np.array([0.0, 0.5, 1.0, 1.5])

    z, _, nz, weights = weighted_nz_from_mock(
        z_true,
        mag,
        r_gal,
        maglim=24.25,
        r_psf=0.1,
        z_edges=z_edges,
        selection_kind="hard",
        normalize=False,
    )

    np.testing.assert_allclose(z, np.array([0.2]))
    np.testing.assert_allclose(weights, np.ones(1))
    np.testing.assert_allclose(nz, np.array([1.0, 0.0, 0.0]))


def test_weighted_nz_from_mock_rejects_shape_mismatch() -> None:
    """Tests that weighted redshift distributions require matching catalog shapes."""
    with pytest.raises(ValueError, match="z_true, mag, and r_gal must have matching shapes"):
        weighted_nz_from_mock(
            np.array([0.1, 0.2]),
            np.array([24.0]),
            np.array([1.0, 1.0]),
            maglim=25.0,
            r_psf=0.7,
            z_edges=np.array([0.0, 1.0]),
        )


def test_weighted_nz_from_mock_rejects_invalid_z_edges() -> None:
    """Tests that weighted redshift distributions require valid redshift edges."""
    with pytest.raises(ValueError, match="z_edges must be"):
        weighted_nz_from_mock(
            np.array([0.1]),
            np.array([24.0]),
            np.array([1.0]),
            maglim=25.0,
            r_psf=0.7,
            z_edges=np.array([0.0]),
        )


def test_selected_number_density_from_mock_matches_weighted_count() -> None:
    """Tests that effective density equals weighted counts per arcmin squared."""
    mag = np.array([24.0, 25.0, 26.0])
    r_gal = np.array([2.0, 2.0, 2.0])

    neff = selected_number_density_from_mock(
        mag,
        r_gal,
        maglim=25.5,
        r_psf=0.1,
        area_deg2=1.0,
        selection_kind="hard",
    )

    np.testing.assert_allclose(neff, 2.0 / 3600.0)


def test_selected_number_density_from_mock_rejects_shape_mismatch() -> None:
    """Tests that effective density requires matching catalog shapes."""
    with pytest.raises(ValueError, match="mag and r_gal must have matching shapes"):
        selected_number_density_from_mock(
            np.array([24.0, 25.0]),
            np.array([1.0]),
            maglim=25.5,
            r_psf=0.7,
            area_deg2=1.0,
        )


def test_selected_number_density_from_mock_rejects_nonpositive_area() -> None:
    """Tests that effective density requires positive survey area."""
    with pytest.raises(ValueError, match="area_deg2 must be > 0"):
        selected_number_density_from_mock(
            np.array([24.0]),
            np.array([1.0]),
            maglim=25.5,
            r_psf=0.7,
            area_deg2=0.0,
        )


def test_calibrate_psf_depth_from_mock_returns_full_grid() -> None:
    """Tests that PSF-depth calibration evaluates every grid point."""
    z_true = np.array([0.2, 0.4, 0.8, 1.2])
    mag = np.array([24.0, 24.5, 25.0, 26.0])
    r_gal = np.array([2.0, 1.5, 1.0, 0.5])

    cal = calibrate_psf_depth_from_mock(
        z_true,
        mag,
        r_gal,
        maglims=np.array([24.5, 25.5]),
        r_psf_values=np.array([0.5, 1.0]),
        area_deg2=1.0,
        z_edges=np.array([0.0, 0.5, 1.0, 1.5]),
        selection_kind="hard",
    )

    assert cal["ok"]
    assert cal["model"] == "psf_depth_selection_from_mock"
    assert len(cal["results"]) == 4

    for result in cal["results"]:
        assert set(result) == {
            "maglim",
            "r_psf",
            "z",
            "z_mid",
            "nz",
            "weights",
            "n_selected_arcmin2",
        }
        assert result["z_mid"].shape == result["nz"].shape
        assert result["z"].shape == result["weights"].shape
        assert result["n_selected_arcmin2"] >= 0.0


def test_calibrate_psf_depth_from_mock_returns_selected_redshifts() -> None:
    """Tests that PSF-depth calibration returns selected redshifts."""
    z_true = np.array([0.2, 0.4, 0.8, 1.2])
    mag = np.array([24.0, 26.0, 24.5, 26.5])
    r_gal = np.array([2.0, 2.0, 2.0, 2.0])

    cal = calibrate_psf_depth_from_mock(
        z_true,
        mag,
        r_gal,
        maglims=np.array([25.0]),
        r_psf_values=np.array([0.1]),
        area_deg2=1.0,
        z_edges=np.array([0.0, 0.5, 1.0, 1.5]),
        selection_kind="hard",
        normalize_nz=False,
    )

    result = cal["results"][0]

    np.testing.assert_allclose(result["z"], np.array([0.2, 0.8]))
    np.testing.assert_allclose(result["z_mid"], np.array([0.25, 0.75, 1.25]))
    np.testing.assert_allclose(result["nz"], np.array([1.0, 1.0, 0.0]))
    np.testing.assert_allclose(result["weights"], np.ones(2))


def test_calibrate_psf_depth_from_mock_neff_decreases_with_larger_psf() -> None:
    """Tests that PSF-depth calibration reduces density for larger PSF sizes."""
    z_true = np.array([0.2, 0.4, 0.8, 1.2])
    mag = np.array([24.0, 24.5, 25.0, 25.5])
    r_gal = np.array([0.8, 0.8, 0.8, 0.8])

    cal = calibrate_psf_depth_from_mock(
        z_true,
        mag,
        r_gal,
        maglims=np.array([26.0]),
        r_psf_values=np.array([0.3, 1.2]),
        area_deg2=1.0,
        z_edges=np.array([0.0, 0.5, 1.0, 1.5]),
        selection_kind="sigmoid",
    )

    neff_small_psf = cal["results"][0]["n_selected_arcmin2"]
    neff_large_psf = cal["results"][1]["n_selected_arcmin2"]

    assert neff_large_psf < neff_small_psf


def test_resolution_factor_with_zero_psf_returns_one_for_positive_sizes() -> None:
    """Tests that zero PSF gives unit resolution for positive galaxy sizes."""
    r_gal = np.array([1.0, 2.0, 3.0])

    result = resolution_factor(r_gal, r_psf=0.0)

    np.testing.assert_allclose(result, np.ones_like(r_gal))


def test_weighted_nz_from_mock_ignores_invalid_catalog_entries() -> None:
    """Tests that weighted redshift distributions ignore invalid catalog entries."""
    z_true = np.array([0.2, -0.1, np.nan, 0.8])
    mag = np.array([24.0, 24.0, 24.0, np.inf])
    r_gal = np.array([2.0, 2.0, 2.0, 2.0])
    z_edges = np.array([0.0, 0.5, 1.0])

    z, _, nz, weights = weighted_nz_from_mock(
        z_true,
        mag,
        r_gal,
        maglim=25.0,
        r_psf=0.1,
        z_edges=z_edges,
        selection_kind="hard",
        normalize=False,
    )

    np.testing.assert_allclose(z, np.array([0.2]))
    np.testing.assert_allclose(weights, np.ones(1))
    np.testing.assert_allclose(nz, np.array([1.0, 0.0]))


def test_weighted_nz_from_mock_leaves_empty_distribution_unnormalized() -> None:
    """Tests that empty redshift distributions remain zero when normalized."""
    z_true = np.array([0.2, 0.4])
    mag = np.array([26.0, 27.0])
    r_gal = np.array([2.0, 2.0])
    z_edges = np.array([0.0, 0.5, 1.0])

    z, _, nz, weights = weighted_nz_from_mock(
        z_true,
        mag,
        r_gal,
        maglim=25.0,
        r_psf=0.1,
        z_edges=z_edges,
        selection_kind="hard",
        normalize=True,
    )

    assert z.size == 0
    assert weights.size == 0
    np.testing.assert_allclose(nz, np.zeros(2))


def test_selected_number_density_increases_with_fainter_depth() -> None:
    """Tests that effective density increases for a fainter magnitude limit."""
    mag = np.array([24.0, 25.0, 26.0])
    r_gal = np.array([2.0, 2.0, 2.0])

    neff_bright = selected_number_density_from_mock(
        mag,
        r_gal,
        maglim=24.5,
        r_psf=0.1,
        area_deg2=1.0,
        selection_kind="hard",
    )
    neff_faint = selected_number_density_from_mock(
        mag,
        r_gal,
        maglim=26.5,
        r_psf=0.1,
        area_deg2=1.0,
        selection_kind="hard",
    )

    assert neff_faint > neff_bright


def test_calibrate_psf_depth_from_mock_returns_selection_metadata() -> None:
    """Tests that PSF-depth calibration records selection metadata."""
    z_true = np.array([0.2])
    mag = np.array([24.0])
    r_gal = np.array([1.0])
    z_edges = np.array([0.0, 0.5])

    cal = calibrate_psf_depth_from_mock(
        z_true,
        mag,
        r_gal,
        maglims=np.array([25.0]),
        r_psf_values=np.array([0.7]),
        area_deg2=1.0,
        z_edges=z_edges,
        r_min=0.4,
        selection_kind="sigmoid",
        width=0.2,
    )

    assert cal["selection"] == {"kind": "sigmoid", "r_min": 0.4, "width": 0.2}
    np.testing.assert_allclose(cal["z_edges"], z_edges)
    np.testing.assert_allclose(cal["maglims"], np.array([25.0]))
    np.testing.assert_allclose(cal["r_psf_values"], np.array([0.7]))


def test_resolution_factor_elliptical_gaussian() -> None:
    """Tests that elliptical Gaussian resolution matches second moments."""
    a = np.array([1.0, 1.0, 1.0])
    e = np.array([0.0, 1.0 / 3.0, 0.6])

    expected = np.array([0.5, 5.0 / 13.0, 17.0 / 49.0])

    np.testing.assert_allclose(
        resolution_factor(a, 1.0, ellipticity=e),
        expected,
        rtol=1e-14,
    )


def test_resolution_factor_circular_backward_compatibility() -> None:
    """Tests that circular galaxies recover the original resolution model."""
    r_gal = np.geomspace(0.01, 10.0, 1000)
    r_psf = 0.35

    expected = r_gal**2 / (r_gal**2 + r_psf**2)

    np.testing.assert_allclose(
        resolution_factor(r_gal, r_psf),
        expected,
        rtol=1e-14,
    )


def test_resolution_factor_psf_size_conventions() -> None:
    """Tests that Gaussian PSF HLR and FWHM give identical resolution."""
    r_gal = np.geomspace(0.01, 10.0, 100)
    e = np.linspace(0.0, 0.9, 100)

    hlr = resolution_factor(r_gal, 0.35, ellipticity=e, psf_size_kind="hlr")
    fwhm = resolution_factor(r_gal, 0.7, ellipticity=e, psf_size_kind="fwhm")

    np.testing.assert_array_equal(hlr, fwhm)


def test_resolution_factor_decreases_with_ellipticity() -> None:
    """Tests that resolution decreases with ellipticity at fixed semi-major HLR."""
    e = np.linspace(0.0, 0.99, 1000)
    r_gal = np.full_like(e, 0.5)

    result = resolution_factor(r_gal, 0.35, ellipticity=e)

    assert np.all(np.diff(result) < 0)
    assert np.all((result > 0) & (result < 1))


def test_resolution_factor_increases_with_galaxy_size() -> None:
    """Tests that larger galaxies have higher resolution at fixed ellipticity."""
    r_gal = np.geomspace(0.01, 10.0, 1000)

    result = resolution_factor(r_gal, 0.35, ellipticity=0.5)

    assert np.all(np.diff(result) > 0)


def test_resolution_factor_decreases_with_psf_size() -> None:
    """Tests that resolution decreases as the PSF becomes larger."""
    result = np.array(
        [resolution_factor(0.5, r_psf, ellipticity=0.5) for r_psf in np.geomspace(0.01, 10.0, 100)]
    )

    assert np.all(np.diff(result) < 0)


@pytest.mark.parametrize("scale", [1e-200, 1e-6, 1.0, 1e6, 1e200])
def test_resolution_factor_scale_invariance(scale: float) -> None:
    """Tests that resolution is invariant under a common size rescaling."""
    r_gal = np.array([0.1, 0.5, 1.0])
    e = np.array([0.0, 0.3, 0.8])

    expected = resolution_factor(r_gal, 0.35, ellipticity=e)

    actual = resolution_factor(
        scale * r_gal,
        scale * 0.35,
        ellipticity=e,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_resolution_factor_scalar_ellipticity() -> None:
    """Tests that scalar ellipticity applies to every galaxy."""
    r_gal = np.array([0.1, 0.5, 1.0])

    np.testing.assert_array_equal(
        resolution_factor(r_gal, 0.35, ellipticity=0.4),
        resolution_factor(r_gal, 0.35, ellipticity=np.full_like(r_gal, 0.4)),
    )


def test_resolution_factor_preserves_shape() -> None:
    """Tests that resolution preserves scalar and multidimensional shapes."""
    assert resolution_factor(0.5, 0.35).shape == ()
    assert resolution_factor(np.ones((3, 4)), 0.35).shape == (3, 4)


def test_resolution_factor_empty_catalog() -> None:
    """Tests that resolution supports empty galaxy catalogs."""
    assert resolution_factor(np.array([]), 0.35).size == 0


@pytest.mark.parametrize("size", [-1.0, np.nan, np.inf, -np.inf])
def test_resolution_factor_invalid_galaxy_size(size: float) -> None:
    """Tests that invalid intrinsic galaxy sizes are rejected."""
    with pytest.raises(ValueError, match="r_gal"):
        resolution_factor(size, 0.35)


@pytest.mark.parametrize("size", [np.nan, np.inf, -np.inf])
def test_resolution_factor_nonfinite_psf(size: float) -> None:
    """Tests that nonfinite PSF sizes are rejected."""
    with pytest.raises(ValueError, match="r_psf"):
        resolution_factor(0.5, size)


@pytest.mark.parametrize("e", [-0.1, 1.0, 1.1, np.nan, np.inf])
def test_resolution_factor_invalid_ellipticity(e: float) -> None:
    """Tests that unphysical galaxy ellipticities are rejected."""
    with pytest.raises(ValueError, match="ellipticity"):
        resolution_factor(0.5, 0.35, ellipticity=e)


def test_resolution_factor_ellipticity_shape_mismatch() -> None:
    """Tests that misaligned galaxy ellipticities are rejected."""
    with pytest.raises(ValueError, match="match r_gal shape"):
        resolution_factor(
            np.ones(3),
            0.35,
            ellipticity=np.ones(4) * 0.3,
        )


def test_resolution_factor_invalid_psf_size_kind() -> None:
    """Tests that unsupported PSF size conventions are rejected."""
    with pytest.raises(ValueError, match="psf_size_kind"):
        resolution_factor(
            0.5,
            0.35,
            psf_size_kind="invalid",  # type: ignore[arg-type]
        )


def test_resolution_factor_both_sizes_zero() -> None:
    """Tests that undefined resolution for two zero sizes is rejected."""
    with pytest.raises(ValueError, match="cannot both be zero"):
        resolution_factor(0.0, 0.0)


def test_resolution_factor_elliptical_zero_psf() -> None:
    """Tests that elliptical galaxies are fully resolved without a PSF."""
    result = resolution_factor(
        np.array([0.1, 0.5, 1.0]),
        0.0,
        ellipticity=np.array([0.1, 0.5, 0.9]),
    )

    np.testing.assert_array_equal(result, np.ones(3))


def test_resolution_factor_zero_galaxy_size() -> None:
    """Tests that zero-size galaxies have zero resolution for positive PSF size."""
    result = resolution_factor(0.0, 0.35, ellipticity=0.5)

    assert result == 0.0


def test_shear_selection_weight_elliptical_hard_selection() -> None:
    """Tests that ellipticity affects hard shear selection."""
    weights = shear_selection_weight(
        np.ones(3),
        r_psf=1.0,
        ellipticity=np.array([0.0, 0.3, 0.8]),
        r_min=0.45,
        kind="hard",
    )

    np.testing.assert_array_equal(weights, [1.0, 0.0, 0.0])


def test_shear_selection_weight_psf_size_conventions() -> None:
    """Tests that shear weights are independent of Gaussian PSF size convention."""
    r_gal = np.array([0.1, 0.5, 1.0])
    e = np.array([0.1, 0.3, 0.5])

    hlr = shear_selection_weight(
        r_gal,
        r_psf=0.35,
        ellipticity=e,
        psf_size_kind="hlr",
    )
    fwhm = shear_selection_weight(
        r_gal,
        r_psf=0.7,
        ellipticity=e,
        psf_size_kind="fwhm",
    )

    np.testing.assert_array_equal(hlr, fwhm)


def test_shear_selection_weight_narrow_sigmoid() -> None:
    """Tests that narrow sigmoid transitions remain numerically stable."""
    with np.errstate(over="raise", invalid="raise"):
        weights = shear_selection_weight(
            np.array([0.0, 1.0, 10.0]),
            r_psf=1.0,
            r_min=0.5,
            width=1e-300,
        )

    np.testing.assert_array_equal(weights, [0.0, 0.5, 1.0])


@pytest.mark.parametrize("width", [np.nan, np.inf, -np.inf])
def test_shear_selection_weight_nonfinite_width(width: float) -> None:
    """Tests that nonfinite sigmoid widths are rejected."""
    with pytest.raises(ValueError, match="width must be"):
        shear_selection_weight(0.5, r_psf=0.35, width=width)


def test_weighted_nz_ellipticity_alignment() -> None:
    """Tests that ellipticities remain aligned after magnitude selection."""
    z = np.array([0.2, 0.4, 0.6, 0.8])
    mag = np.array([24.0, 27.0, 24.0, 24.0])
    r_gal = np.ones(4)
    e = np.array([0.0, 0.9, 0.3, 0.8])

    selected_z, _, nz, weights = weighted_nz_from_mock(
        z,
        mag,
        r_gal,
        maglim=25.0,
        r_psf=1.0,
        z_edges=np.array([0.0, 0.3, 0.7, 1.0]),
        ellipticity=e,
        r_min=0.45,
        selection_kind="hard",
        normalize=False,
    )

    np.testing.assert_array_equal(selected_z, [0.2, 0.6, 0.8])
    np.testing.assert_array_equal(weights, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(nz, [1.0, 0.0, 0.0])


def test_weighted_nz_invalid_geometry() -> None:
    """Tests that invalid object-level galaxy geometry is filtered."""
    z = np.arange(1, 9) / 10.0
    mag = np.full(8, 24.0)
    r_gal = np.array([1.0, -1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 0.5])
    e = np.array([0.0, 0.0, 0.0, np.nan, -0.1, 1.0, np.inf, 0.4])

    selected_z, _, _, weights = weighted_nz_from_mock(
        z,
        mag,
        r_gal,
        maglim=25.0,
        r_psf=0.35,
        z_edges=np.linspace(0.0, 1.0, 11),
        ellipticity=e,
    )

    np.testing.assert_array_equal(selected_z, z[[0, 7]])

    expected = shear_selection_weight(
        r_gal[[0, 7]],
        r_psf=0.35,
        ellipticity=e[[0, 7]],
    )

    np.testing.assert_array_equal(weights, expected)


def test_weighted_nz_psf_size_conventions() -> None:
    """Tests that weighted redshift distributions agree for HLR and FWHM."""
    kwargs = {
        "z_true": np.array([0.2, 0.4, 0.6, 0.8]),
        "mag": np.full(4, 24.0),
        "r_gal": np.array([0.1, 0.3, 0.5, 0.8]),
        "ellipticity": np.array([0.0, 0.2, 0.4, 0.6]),
        "maglim": 25.0,
        "z_edges": np.linspace(0.0, 1.0, 6),
    }

    hlr = weighted_nz_from_mock(**kwargs, r_psf=0.35, psf_size_kind="hlr")
    fwhm = weighted_nz_from_mock(**kwargs, r_psf=0.7, psf_size_kind="fwhm")

    for a, b in zip(hlr, fwhm, strict=True):
        np.testing.assert_array_equal(a, b)


def test_selected_density_ellipticity_dependence() -> None:
    """Tests that ellipticity propagates into selection-weighted density."""
    mag = np.full(3, 24.0)
    r_gal = np.ones(3)

    circular = selected_number_density_from_mock(
        mag,
        r_gal,
        maglim=25.0,
        r_psf=1.0,
        area_deg2=1.0,
        r_min=0.45,
    )

    elliptical = selected_number_density_from_mock(
        mag,
        r_gal,
        maglim=25.0,
        r_psf=1.0,
        area_deg2=1.0,
        r_min=0.45,
        ellipticity=np.array([0.0, 0.3, 0.8]),
    )

    np.testing.assert_allclose(circular, 3.0 / 3600.0)
    np.testing.assert_allclose(elliptical, 1.0 / 3600.0)


def test_selected_density_psf_size_conventions() -> None:
    """Tests that selected densities agree for Gaussian HLR and FWHM."""
    kwargs = {
        "mag": np.full(4, 24.0),
        "r_gal": np.array([0.1, 0.3, 0.5, 0.8]),
        "ellipticity": np.array([0.0, 0.2, 0.4, 0.6]),
        "maglim": 25.0,
        "area_deg2": 1.0,
        "selection_kind": "sigmoid",
    }

    hlr = selected_number_density_from_mock(**kwargs, r_psf=0.35, psf_size_kind="hlr")
    fwhm = selected_number_density_from_mock(**kwargs, r_psf=0.7, psf_size_kind="fwhm")

    assert hlr == fwhm


def test_calibration_psf_size_conventions() -> None:
    """Tests that the complete calibration grid agrees for HLR and FWHM."""
    kwargs = {
        "z_true": np.array([0.2, 0.4, 0.6, 0.8]),
        "mag": np.array([24.0, 24.5, 25.0, 25.5]),
        "r_gal": np.array([0.1, 0.3, 0.5, 0.8]),
        "ellipticity": np.array([0.0, 0.2, 0.4, 0.6]),
        "maglims": np.array([24.5, 25.5]),
        "area_deg2": 1.0,
        "z_edges": np.linspace(0.0, 1.0, 6),
    }

    hlr = calibrate_psf_depth_from_mock(
        **kwargs,
        r_psf_values=np.array([0.15, 0.35, 0.5]),
        psf_size_kind="hlr",
    )

    fwhm = calibrate_psf_depth_from_mock(
        **kwargs,
        r_psf_values=np.array([0.3, 0.7, 1.0]),
        psf_size_kind="fwhm",
    )

    assert hlr["psf_size_kind"] == "hlr"
    assert fwhm["psf_size_kind"] == "fwhm"

    for a, b in zip(hlr["results"], fwhm["results"], strict=True):
        for key in ("z", "z_mid", "nz", "weights", "n_selected_arcmin2"):
            np.testing.assert_array_equal(a[key], b[key])

        assert b["r_psf"] == 2.0 * a["r_psf"]


def test_calibration_ellipticity_propagation() -> None:
    """Tests that calibration propagates object-level ellipticities."""
    cal = calibrate_psf_depth_from_mock(
        np.array([0.2, 0.4, 0.6]),
        np.full(3, 24.0),
        np.ones(3),
        ellipticity=np.array([0.0, 0.3, 0.8]),
        maglims=np.array([25.0]),
        r_psf_values=np.array([1.0]),
        area_deg2=1.0,
        z_edges=np.array([0.0, 0.3, 0.5, 1.0]),
        r_min=0.45,
        selection_kind="hard",
        normalize_nz=False,
    )

    result = cal["results"][0]

    np.testing.assert_array_equal(result["weights"], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(result["nz"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(result["n_selected_arcmin2"], 1.0 / 3600.0)


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.array([[24.0, 25.0]]),
        np.array([np.nan]),
        np.array([np.inf]),
    ],
)
def test_calibration_invalid_maglims(values: np.ndarray) -> None:
    """Tests that invalid limiting-magnitude grids are rejected."""
    with pytest.raises(ValueError, match="maglims"):
        calibrate_psf_depth_from_mock(
            np.array([0.5]),
            np.array([24.0]),
            np.array([0.5]),
            maglims=values,
            r_psf_values=np.array([0.35]),
            area_deg2=1.0,
            z_edges=np.array([0.0, 1.0]),
        )


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.array([[0.3, 0.5]]),
        np.array([-0.1]),
        np.array([np.nan]),
        np.array([np.inf]),
    ],
)
def test_calibration_invalid_psf_grid(values: np.ndarray) -> None:
    """Tests that invalid PSF-size grids are rejected."""
    with pytest.raises(ValueError, match="r_psf_values"):
        calibrate_psf_depth_from_mock(
            np.array([0.5]),
            np.array([24.0]),
            np.array([0.5]),
            maglims=np.array([25.0]),
            r_psf_values=values,
            area_deg2=1.0,
            z_edges=np.array([0.0, 1.0]),
        )


def test_weighted_nz_nonuniform_bin_normalization() -> None:
    """Tests that nonuniform histogram bins preserve probability mass."""
    z_edges = np.array([0.0, 0.2, 0.8, 1.8])

    _, _, nz, weights = weighted_nz_from_mock(
        np.array([0.1, 0.5, 1.3]),
        np.full(3, 23.0),
        np.full(3, 0.5),
        maglim=25.0,
        r_psf=0.35,
        z_edges=z_edges,
        selection_kind="hard",
    )

    expected = 1.0 / (3.0 * np.diff(z_edges))

    np.testing.assert_allclose(weights, np.ones(3))
    np.testing.assert_allclose(nz, expected)
    np.testing.assert_allclose(nz * np.diff(z_edges), np.full(3, 1.0 / 3.0))
    np.testing.assert_allclose(np.sum(nz * np.diff(z_edges)), 1.0)


def test_weighted_nz_single_bin_normalization() -> None:
    """Tests that a single redshift bin has unit integrated probability."""
    _, _, nz, weights = weighted_nz_from_mock(
        np.array([0.1, 0.5, 1.3]),
        np.full(3, 23.0),
        np.full(3, 0.5),
        maglim=25.0,
        r_psf=0.35,
        z_edges=np.array([0.0, 2.0]),
        selection_kind="hard",
    )

    np.testing.assert_allclose(weights, np.ones(3))
    np.testing.assert_allclose(nz, np.array([0.5]))


def test_weighted_nz_respects_redshift_support() -> None:
    """Tests that returned galaxies lie within the histogram support."""
    z = np.array([-0.1, 0.1, 0.2, 0.5, 1.0, 1.1, np.nan])
    edges = np.array([0.2, 0.5, 1.0])

    selected_z, _, nz, weights = weighted_nz_from_mock(
        z,
        np.full(z.size, 23.0),
        np.full(z.size, 0.5),
        maglim=25.0,
        r_psf=0.35,
        z_edges=edges,
        selection_kind="hard",
        normalize=False,
    )

    np.testing.assert_array_equal(selected_z, np.array([0.2, 0.5, 1.0]))
    np.testing.assert_allclose(weights, np.ones(3))
    np.testing.assert_allclose(nz, np.array([1.0, 2.0]))
    np.testing.assert_allclose(nz.sum(), weights.sum())


def test_weighted_nz_zero_selection_weights() -> None:
    """Tests that zero total selection weight produces a zero distribution."""
    with np.errstate(divide="raise", invalid="raise"):
        _, _, nz, weights = weighted_nz_from_mock(
            np.array([0.2, 0.8]),
            np.full(2, 23.0),
            np.zeros(2),
            maglim=25.0,
            r_psf=0.35,
            z_edges=np.array([0.0, 0.5, 1.0]),
            selection_kind="hard",
        )

    np.testing.assert_array_equal(weights, np.zeros(2))
    np.testing.assert_array_equal(nz, np.zeros(2))


@pytest.mark.parametrize("normalize_nz", [True, False])
@pytest.mark.parametrize("selection_kind", ["hard", "sigmoid"])
def test_psf_calibration_population_consistency(
    normalize_nz: bool,
    selection_kind: str,
) -> None:
    """Tests that calibrated densities and redshift distributions share a population."""
    z = np.array([-0.1, 0.1, 0.2, 0.5, 1.0, 1.1, np.nan])
    mag = np.full(z.size, 23.0)
    r_gal = np.linspace(0.2, 0.8, z.size)
    ellipticity = np.linspace(0.0, 0.8, z.size)
    edges = np.array([0.2, 0.5, 1.0])
    area = 2.0

    result = calibrate_psf_depth_from_mock(
        z,
        mag,
        r_gal,
        maglims=np.array([25.0]),
        r_psf_values=np.array([0.35]),
        area_deg2=area,
        z_edges=edges,
        ellipticity=ellipticity,
        selection_kind=selection_kind,
        normalize_nz=normalize_nz,
    )

    row = result["results"][0]

    np.testing.assert_array_equal(row["z"], np.array([0.2, 0.5, 1.0]))

    expected_weights = shear_selection_weight(
        r_gal[2:5],
        r_psf=0.35,
        ellipticity=ellipticity[2:5],
        kind=selection_kind,
    )

    expected_counts = np.array(
        [
            expected_weights[0],
            expected_weights[1:].sum(),
        ]
    )

    np.testing.assert_allclose(row["weights"], expected_weights)
    np.testing.assert_allclose(
        row["n_selected_arcmin2"],
        expected_weights.sum() / (3600.0 * area),
    )

    if normalize_nz:
        expected_nz = expected_counts / expected_counts.sum() / np.diff(edges)
        np.testing.assert_allclose(row["nz"], expected_nz)
        np.testing.assert_allclose(np.sum(row["nz"] * np.diff(edges)), 1.0)
    else:
        np.testing.assert_allclose(row["nz"], expected_counts)
        np.testing.assert_allclose(row["nz"].sum(), row["weights"].sum())


@pytest.mark.parametrize(
    "z_edges",
    [
        np.array([0.0, np.nan, 1.0]),
        np.array([0.0, np.inf]),
        np.array([0.0, 0.5, 0.5, 1.0]),
        np.array([0.0, 1.0, 0.5]),
    ],
)
def test_weighted_nz_rejects_invalid_edge_values(z_edges: np.ndarray) -> None:
    """Tests that histogram edges must be finite and strictly increasing."""
    with pytest.raises(ValueError, match="z_edges must be"):
        weighted_nz_from_mock(
            np.array([0.5]),
            np.array([23.0]),
            np.array([0.5]),
            maglim=25.0,
            r_psf=0.35,
            z_edges=z_edges,
        )


@pytest.mark.parametrize("area_deg2", [np.nan, np.inf, -np.inf])
def test_psf_density_rejects_nonfinite_area(area_deg2: float) -> None:
    """Tests that selected number densities require a finite survey area."""
    with pytest.raises(ValueError, match="area_deg2 must be"):
        selected_number_density_from_mock(
            np.array([23.0]),
            np.array([0.5]),
            maglim=25.0,
            r_psf=0.35,
            area_deg2=area_deg2,
        )


@pytest.mark.parametrize("area_deg2", [np.nan, np.inf, -np.inf])
def test_psf_calibration_rejects_nonfinite_area(area_deg2: float) -> None:
    """Tests that joint PSF calibration requires a finite survey area."""
    with pytest.raises(ValueError, match="area_deg2 must be"):
        calibrate_psf_depth_from_mock(
            np.array([0.5]),
            np.array([23.0]),
            np.array([0.5]),
            maglims=np.array([25.0]),
            r_psf_values=np.array([0.35]),
            area_deg2=area_deg2,
            z_edges=np.array([0.0, 1.0]),
        )


@pytest.mark.parametrize("maglim", [np.nan, np.inf, -np.inf])
def test_weighted_nz_rejects_nonfinite_maglim(maglim: float) -> None:
    """Tests that redshift calibration requires a finite magnitude limit."""
    with pytest.raises(ValueError, match="maglim must be finite"):
        weighted_nz_from_mock(
            np.array([0.5]),
            np.array([23.0]),
            np.array([0.5]),
            maglim=maglim,
            r_psf=0.35,
            z_edges=np.array([0.0, 1.0]),
        )


@pytest.mark.parametrize("maglim", [np.nan, np.inf, -np.inf])
def test_psf_density_rejects_nonfinite_maglim(maglim: float) -> None:
    """Tests that selected number densities require a finite magnitude limit."""
    with pytest.raises(ValueError, match="maglim must be finite"):
        selected_number_density_from_mock(
            np.array([23.0]),
            np.array([0.5]),
            maglim=maglim,
            r_psf=0.35,
            area_deg2=1.0,
        )
