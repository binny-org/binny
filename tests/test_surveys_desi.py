"""Tests for DESI redshift-distribution downloads."""

import hashlib
from importlib.resources import files
from io import BytesIO
from urllib.error import URLError

import pytest

from binny.surveys import desi, download_desi_nz

CATALOGUE = ("dr1", "v1.5")
FILENAMES = tuple(desi._CHECKSUMS[CATALOGUE])


def _reference(filename):
    """Return the packaged DESI reference bytes."""
    return files("binny.surveys.data").joinpath("desi", "dr1", "v1.5", filename).read_bytes()


@pytest.mark.parametrize("filename", FILENAMES)
def test_packaged_checksum(filename):
    """Tests that packaged DESI tables match their registered checksums."""
    actual = hashlib.sha256(_reference(filename)).hexdigest()

    assert actual == desi._CHECKSUMS[CATALOGUE][filename]


@pytest.mark.parametrize("filename", FILENAMES)
def test_download_desi_nz(filename, tmp_path, monkeypatch):
    """Tests that each supported DESI table is downloaded correctly."""
    tracer, region = filename.removesuffix("_nz.txt").rsplit("_", 1)
    content = _reference(filename)

    def mock_urlopen(url, timeout):
        assert url == (
            "https://data.desi.lbl.gov/public/dr1/"
            "survey/catalogs/dr1/LSS/iron/LSScats/v1.5/"
            f"{filename}"
        )
        assert timeout == 60.0
        return BytesIO(content)

    monkeypatch.setattr(desi, "urlopen", mock_urlopen)

    path = download_desi_nz(tracer, region, output_dir=tmp_path)

    assert path == tmp_path / "dr1" / "v1.5" / filename
    assert path.read_bytes() == content


def test_cached_download(tmp_path, monkeypatch):
    """Tests that valid existing files are reused without network access."""
    path = tmp_path / "dr1" / "v1.5" / "LRG_SGC_nz.txt"
    path.parent.mkdir(parents=True)
    path.write_bytes(_reference(path.name))

    def fail_urlopen(*args, **kwargs):
        pytest.fail("Unexpected network request.")

    monkeypatch.setattr(desi, "urlopen", fail_urlopen)

    assert download_desi_nz("LRG", "SGC", output_dir=tmp_path) == path


def test_case_insensitive_download(tmp_path, monkeypatch):
    """Tests that tracer, region, and release names are case insensitive."""
    filename = "ELG_LOPnotqso_NGC_nz.txt"

    monkeypatch.setattr(
        desi,
        "urlopen",
        lambda *args, **kwargs: BytesIO(_reference(filename)),
    )

    path = download_desi_nz(
        "elg_lopnotqso",
        "ngc",
        release="DR1",
        version="V1.5",
        output_dir=tmp_path,
    )

    assert path.name == filename


def test_corrupted_existing_file(tmp_path):
    """Tests that corrupted existing files are rejected."""
    path = tmp_path / "dr1" / "v1.5" / "LRG_SGC_nz.txt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupted")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_desi_nz("LRG", "SGC", output_dir=tmp_path)

    assert path.read_bytes() == b"corrupted"


def test_overwrite_download(tmp_path, monkeypatch):
    """Tests that explicit overwrite replaces a corrupted file."""
    path = tmp_path / "dr1" / "v1.5" / "LRG_SGC_nz.txt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupted")

    content = _reference(path.name)

    monkeypatch.setattr(
        desi,
        "urlopen",
        lambda *args, **kwargs: BytesIO(content),
    )

    result = download_desi_nz("LRG", "SGC", output_dir=tmp_path, overwrite=True)

    assert result == path
    assert path.read_bytes() == content


def test_corrupted_download(tmp_path, monkeypatch):
    """Tests that invalid downloaded content is not written to disk."""
    monkeypatch.setattr(
        desi,
        "urlopen",
        lambda *args, **kwargs: BytesIO(b"corrupted"),
    )

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_desi_nz("LRG", "SGC", output_dir=tmp_path)

    assert not list(tmp_path.rglob("*.txt"))


def test_failed_overwrite_preserves_file(tmp_path, monkeypatch):
    """Tests that invalid replacement content preserves an existing file."""
    path = tmp_path / "dr1" / "v1.5" / "LRG_SGC_nz.txt"
    path.parent.mkdir(parents=True)

    content = _reference(path.name)
    path.write_bytes(content)

    monkeypatch.setattr(
        desi,
        "urlopen",
        lambda *args, **kwargs: BytesIO(b"corrupted"),
    )

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_desi_nz("LRG", "SGC", output_dir=tmp_path, overwrite=True)

    assert path.read_bytes() == content


def test_network_failure(tmp_path, monkeypatch):
    """Tests that network failures do not leave incomplete files."""

    def fail_urlopen(*args, **kwargs):
        raise URLError("Network unavailable")

    monkeypatch.setattr(desi, "urlopen", fail_urlopen)

    with pytest.raises(URLError):
        download_desi_nz("LRG", "SGC", output_dir=tmp_path)

    assert not list(tmp_path.rglob("*.txt"))


@pytest.mark.parametrize(
    "tracer,region,release,version",
    [
        ("unknown", "SGC", "dr1", "v1.5"),
        ("LRG", "unknown", "dr1", "v1.5"),
        ("LRG", "SGC", "dr2", "v1.5"),
        ("LRG", "SGC", "dr1", "unknown"),
        ("../LRG", "SGC", "dr1", "v1.5"),
    ],
)
def test_invalid_download_arguments(tracer, region, release, version, tmp_path):
    """Tests that unsupported catalogue selections are rejected."""
    with pytest.raises(ValueError):
        download_desi_nz(
            tracer,
            region,
            release=release,
            version=version,
            output_dir=tmp_path,
        )


@pytest.mark.parametrize("filename", FILENAMES)
def test_desi_preset_metadata(filename):
    """Tests that DESI presets preserve official footprint and population data."""
    from io import StringIO

    import numpy as np

    from binny.surveys import (
        build_survey_tomography,
        load_survey_config,
        survey_population_stats,
    )

    cfg = load_survey_config("desi")

    entries = [
        entry
        for entry in cfg["tomography"]
        if entry["nz"]["source"]["path"].endswith("/" + filename)
    ]

    assert len(entries) == 1

    tomo = build_survey_tomography(
        "desi",
        sample=entries[0]["sample"],
        include_survey_metadata=True,
        include_tomo_metadata=True,
    )

    text = _reference(filename).decode()
    lines = text.splitlines()
    table = np.loadtxt(StringIO(text))

    area = float(lines[0].removeprefix("#area is").split("square")[0])
    effective_area = float(lines[1].removeprefix("#effective area is").split("square")[0])

    count = np.sum(table[:, 4])
    volume = np.sum(table[:, 5])
    full_sky = 4.0 * np.pi * (180.0 / np.pi) ** 2

    properties = tomo.spec["sample_properties"]
    stats = survey_population_stats(tomo)

    assert properties["survey_area_deg2"] == area
    assert properties["effective_area_deg2"] == effective_area
    assert properties["f_sky"] == pytest.approx(area / full_sky)
    assert properties["f_sky_effective"] == pytest.approx(effective_area / full_sky)

    assert properties["total_weighted_count"] == pytest.approx(count)
    assert properties["total_volume_mpc3_hminus3"] == pytest.approx(volume)
    assert properties["mean_comoving_density_h3_mpc3"] == pytest.approx(count / volume)

    assert properties["weighted_angular_density_deg2"] == pytest.approx(count / area)
    assert properties["weighted_angular_density_arcmin2"] == pytest.approx(count / (area * 3600.0))

    assert sum(stats["total_count_per_bin"].values()) == pytest.approx(count)
    assert sum(stats["volume_per_bin"].values()) == pytest.approx(volume)

    assert tomo.n_bins == 1
    assert np.all(np.isfinite(tomo.nz))
    assert np.all(tomo.nz >= 0)
    assert np.trapezoid(tomo.nz, x=tomo.z) == pytest.approx(1.0)

    assert "shot_noise" not in properties


def test_desi_preset_inventory():
    """Tests that every official DESI table has exactly one survey preset."""
    from binny.surveys import load_survey_config

    entries = load_survey_config("desi")["tomography"]

    filenames = [entry["nz"]["source"]["path"].rsplit("/", 1)[-1] for entry in entries]

    assert len(entries) == len(FILENAMES)
    assert set(filenames) == set(FILENAMES)
    assert len({entry["sample"] for entry in entries}) == len(entries)
