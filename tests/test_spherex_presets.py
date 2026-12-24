"""Tests for SPHEREx forecast survey presets."""

import numpy as np
import pytest
from scipy.special import erf

from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
    survey_population_stats,
)

PRESETS = [
    ("v28", "sample_1", 11, 0.003),
    ("v28", "sample_2", 11, 0.01),
    ("v28", "sample_3", 11, 0.03),
    ("v28", "sample_4", 11, 0.1),
    ("v28", "sample_5", 11, 0.2),
    ("khek24", "sample_1", 11, 0.003),
    ("powerfull26", "sample_1", 279, 0.003),
    ("powerfull26", "sample_2", 84, 0.01),
    ("powerfull26", "sample_3", 28, 0.03),
    ("powerfull26", "sample_4", 9, 0.1),
    ("powerfull26", "sample_5", 5, 0.2),
]


def test_spherex_config():
    cfg = load_survey_config("spherex")

    actual = {(entry["scenario"], entry["sample"]) for entry in cfg["tomography"]}

    expected = {(scenario, sample) for scenario, sample, _, _ in PRESETS}

    assert len(cfg["tomography"]) == len(PRESETS)
    assert actual == expected


@pytest.fixture(scope="module", params=PRESETS)
def spherex_tomography(request):
    pytest.importorskip("pyccl")

    scenario, sample, n_bins, sigma0 = request.param

    tomo = build_survey_tomography(
        "spherex",
        role="lens",
        scenario=scenario,
        sample=sample,
        include_tomo_metadata=True,
    )

    return tomo, scenario, n_bins, sigma0


def test_spherex_tomography(spherex_tomography):
    tomo, _, n_bins, _ = spherex_tomography

    assert tomo.n_bins == n_bins
    assert np.all(np.isfinite(tomo.nz))
    assert np.all(tomo.nz >= 0.0)

    np.testing.assert_allclose(np.trapezoid(tomo.nz, tomo.z), 1.0)

    for nz in tomo.bins.values():
        assert np.all(np.isfinite(nz))
        assert np.all(nz >= 0.0)

        np.testing.assert_allclose(np.trapezoid(nz, tomo.z), 1.0)


def test_spherex_bin_edges(spherex_tomography):
    tomo, scenario, n_bins, sigma0 = spherex_tomography

    edges = np.asarray(tomo.metadata["bins"]["bin_edges"])

    assert edges.size == n_bins + 1
    assert np.all(np.diff(edges) > 0.0)

    if scenario == "powerfull26":
        np.testing.assert_allclose(edges[[0, -1]], [0.05, 4.6])

        widths = np.diff(np.log1p(edges))

        np.testing.assert_allclose(widths, widths.mean())

        assert widths.max() <= 2.0 * sigma0 + 1e-12

        assert n_bins == int(
            np.ceil(np.log1p(edges[-1]) / (2.0 * sigma0) - np.log1p(edges[0]) / (2.0 * sigma0))
        )

    else:
        np.testing.assert_allclose(
            edges,
            [
                0.0,
                0.2,
                0.4,
                0.6,
                0.8,
                1.0,
                1.6,
                2.2,
                2.8,
                3.4,
                4.0,
                4.6,
            ],
        )


def test_spherex_population_conservation(spherex_tomography):
    tomo, _, _, sigma0 = spherex_tomography

    stats = survey_population_stats(tomo)

    density = tomo.spec["sample_properties"]["number_density"]

    assert density["fraction_mode"] == "parent"

    parent_density = density["n_gal_arcmin2"]

    assert np.isfinite(parent_density)
    assert parent_density > 0.0

    edges = np.asarray(tomo.metadata["bins"]["bin_edges"])

    sigma = sigma0 * (1.0 + tomo.z)
    scale = np.sqrt(2.0) * sigma

    capture = 0.5 * (erf((edges[-1] - tomo.z) / scale) - erf((edges[0] - tomo.z) / scale))

    expected_density = (
        parent_density * np.trapezoid(tomo.nz * capture, tomo.z) / np.trapezoid(tomo.nz, tomo.z)
    )

    selected_density = sum(stats["angular_density_per_bin"].values())

    assert 0.0 < selected_density <= parent_density

    np.testing.assert_allclose(
        selected_density,
        expected_density,
        rtol=1e-10,
        atol=0.0,
    )


def test_spherex_gaussian_assignment(spherex_tomography):
    tomo, _, _, sigma0 = spherex_tomography

    stats = survey_population_stats(tomo)

    parent_density = tomo.spec["sample_properties"]["number_density"]["n_gal_arcmin2"]

    edges = np.asarray(tomo.metadata["bins"]["bin_edges"])

    scale = np.sqrt(2.0) * sigma0 * (1.0 + tomo.z)

    for i, nz in tomo.bins.items():
        probability = 0.5 * (
            erf((edges[i + 1] - tomo.z) / scale) - erf((edges[i] - tomo.z) / scale)
        )

        raw_nz = tomo.nz * probability
        norm = np.trapezoid(raw_nz, tomo.z)

        assert norm > 0.0

        np.testing.assert_allclose(
            nz,
            raw_nz / norm,
            rtol=1e-8,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            stats["angular_density_per_bin"][i],
            parent_density * norm,
            rtol=1e-10,
            atol=0.0,
        )
