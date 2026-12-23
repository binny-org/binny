"""Tests for optional descriptive survey analysis metadata."""

from copy import deepcopy

import numpy as np
import pytest
import yaml

from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
)


def assert_same_tomography(original, result):
    """Assert that descriptive metadata does not change tomography."""
    np.testing.assert_array_equal(original.z, result.z)
    np.testing.assert_array_equal(original.nz, result.nz)

    assert original.bins.keys() == result.bins.keys()

    for index in original.bins:
        np.testing.assert_array_equal(
            original.bins[index],
            result.bins[index],
        )


@pytest.mark.parametrize(
    "survey,year,role",
    [
        ("des", "y6", "source"),
        ("euclid", "nominal", "source"),
        ("kids", "legacy", "source"),
    ],
)
def test_optional_analysis_metadata(survey, year, role):
    """Tests that arbitrary analysis metadata survives preset construction."""
    cfg = load_survey_config(survey)
    modified = deepcopy(cfg)

    survey_analysis = {
        "example": {
            "observables": ["cosmic_shear"],
            "multipole_ranges": {
                "cosmic_shear": {"min": 20, "max": 2000},
            },
            "angular_scale_cuts": {
                "cosmic_shear": {
                    "unit": "arcmin",
                    "min": 5.0,
                    "max": 250.0,
                },
            },
            "custom_field": {"enabled": True, "values": [1, 2, 3]},
        },
    }

    sample_analysis = {
        "example": {
            "bin_numbering": "zero_based",
            "excluded_bins": [1],
        },
    }

    modified.setdefault("survey_meta", {})["analysis"] = survey_analysis

    entry = next(
        item for item in modified["tomography"] if item["year"] == year and item["role"] == role
    )

    entry.setdefault("sample_properties", {})["analysis"] = sample_analysis

    modified = yaml.safe_load(yaml.safe_dump(modified))

    kwargs = {
        "year": year,
        "role": role,
        "include_survey_metadata": True,
        "include_tomo_metadata": True,
    }

    original = build_survey_tomography(cfg=cfg, **kwargs)
    result = build_survey_tomography(cfg=modified, **kwargs)

    assert result.survey_metadata["survey_meta"]["analysis"] == survey_analysis

    assert result.spec["sample_properties"]["analysis"] == sample_analysis

    assert_same_tomography(original, result)


def test_analysis_metadata_override():
    """Tests that users can supply sample analysis metadata through overrides."""
    kwargs = {
        "role": "source",
        "year": "nominal",
    }

    analysis = {
        "custom_analysis": {
            "excluded_bins": [0],
            "custom_parameter": 42,
        },
    }

    original = build_survey_tomography("euclid", **kwargs)

    result = build_survey_tomography(
        "euclid",
        overrides={
            "sample_properties": {
                "analysis": analysis,
            },
        },
        **kwargs,
    )

    assert result.spec["sample_properties"]["analysis"] == analysis

    assert_same_tomography(original, result)


@pytest.mark.parametrize(
    "config_file,year,role,expected",
    [
        (
            "example_full_photoz.yaml",
            "1",
            "source",
            [(0, 0), (0, 2), (0, 3), (2, 2), (2, 3), (3, 3)],
        ),
        (
            "example_full_specz.yaml",
            "3",
            "lens",
            [(0, 0), (2, 2), (3, 3)],
        ),
    ],
)
def test_analysis_metadata_correlation_selection(config_file, year, role, expected):
    """Tests explicit correlation selection using YAML analysis metadata."""
    from binny.analysis import make_bin_combo_filter

    result = build_survey_tomography(
        config_file=config_file,
        year=year,
        role=role,
        include_survey_metadata=True,
    )

    analysis = result.spec["sample_properties"]["analysis"]["example"]
    original_bins = {index: curve.copy() for index, curve in result.bins.items()}

    assert analysis["bin_numbering"] == "zero_based"

    included = set(analysis.get("included_bins", result.bins))
    excluded = set(analysis.get("excluded_bins", []))

    keys = [index for index in result.bins if index in included and index not in excluded]

    selection = deepcopy(analysis["correlation_selection"])
    selection["topology"]["keys"] = keys

    pairs = make_bin_combo_filter(result).select(selection).values()

    assert pairs == expected
    assert result.bins.keys() == original_bins.keys()

    for index, curve in original_bins.items():
        np.testing.assert_array_equal(result.bins[index], curve)
