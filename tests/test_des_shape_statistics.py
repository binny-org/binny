"""Tests for published DES tomographic shape statistics."""

from pathlib import Path

import numpy as np
import pytest
import yaml


@pytest.mark.parametrize("release", ["y1", "y3", "y6"])
def test_des_tomographic_shape_statistics(release):
    """Tests that DES source presets contain valid tomographic shape statistics."""
    path = Path(__file__).resolve().parents[1] / "src/binny/surveys/configs/des_survey_specs.yaml"
    config = yaml.safe_load(path.read_text())

    entry = next(
        item
        for item in config["tomography"]
        if item["year"] == release and item["role"] == "source"
    )

    statistics = entry["sample_properties"]["published_tomographic_statistics"]
    density = statistics["number_density"]
    shape_noise = statistics["ellipticity_dispersion"]
    n_bins = entry["bins"]["n_bins"]

    assert density["unit"] == "arcmin^-2"
    assert density["definition"] == "effective"
    assert shape_noise["convention"] == "per_component"
    assert statistics["reference"]

    keys = ("heymans2012", "chang2013") if release == "y1" else ("per_bin",)

    for key in keys:
        for values in (density[key], shape_noise[key]):
            assert len(values) == n_bins
            assert np.all(np.isfinite(values))
            assert np.all(np.asarray(values) > 0)
