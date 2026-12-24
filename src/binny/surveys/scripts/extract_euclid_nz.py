"""Extract published Euclid simulation redshift distributions."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
import yaml


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _extract_dr3_like(data_dir):
    filename = data_dir / "cloe/nzTabSPV3.dat"
    nuisance_file = data_dir / "cloe/nuiTabSPV3.dat"

    data = np.loadtxt(filename, ndmin=2)
    nuisance = np.loadtxt(nuisance_file, ndmin=2)

    n_bins = data.shape[1] - 1

    if nuisance.shape != (n_bins, 6):
        raise ValueError("Unexpected CLOE nuisance parameter shape.")

    if not np.isfinite(nuisance).all():
        raise ValueError("Invalid CLOE nuisance parameters.")

    names = ["z_mid", *[f"bin{i}" for i in range(1, n_bins + 1)]]

    metadata = {
        "source_file": filename.name,
        "source_file_sha256": _sha256(filename),
        "doi": "10.5281/zenodo.10212464",
        "redshift_coordinate": "released_redshift_grid",
        "native_normalization": "approximately_unit_integral",
        "nuisance_source_file": nuisance_file.name,
        "nuisance_source_file_sha256": _sha256(nuisance_file),
        "published_nuisance_parameters": {
            "columns": [
                "bin_centre",
                "number_density_arcmin2",
                "galaxy_bias",
                "luminosity_function_logarithmic_slope",
                "bin_centre_shift",
                "redshift_relation_variance",
            ],
            "values": nuisance.tolist(),
        },
        "number_density_arcmin2": nuisance[:, 1].tolist(),
    }

    return data, names, metadata


def _extract_dr1_like(data_dir):
    from astropy.io import fits

    archive = data_dir / "benchmarks/time_profiling_data_v1.tar.gz"
    member = "nz/nz_example.fits"

    with tarfile.open(archive, mode="r:gz") as stream:
        handle = stream.extractfile(member)

        if handle is None:
            raise ValueError(f"Missing archive member: {member}")

        with handle:
            content = handle.read()

    checksum = hashlib.sha256(content).hexdigest()

    expected_checksum = "a37dc3e63d4fd66ff33c3cdb1925462b048dbb0c2e240bb40753f662bc8c6591"

    if checksum != expected_checksum:
        raise ValueError("Checksum mismatch for Euclid DR1-like FITS data.")

    with fits.open(BytesIO(content)) as hdul:
        table = hdul["BIN_INFO"].data

        order = np.argsort(table["BIN_ID"])
        ids = np.asarray(table["BIN_ID"][order], dtype=int)
        curves = np.asarray(table["N_Z"][order], dtype=float)
        means = np.asarray(table["MEAN_REDSHIFT"][order], dtype=float)

    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate Euclid tomographic bin identifiers.")

    if not np.isfinite(curves).all() or np.any(curves < 0):
        raise ValueError("Invalid Euclid histogram values.")

    masses = curves.sum(axis=1)

    if np.any(masses <= 0):
        raise ValueError("Empty Euclid tomographic distribution.")

    dz = 0.002
    z_low = np.arange(curves.shape[1]) * dz
    z_mid = z_low + dz / 2
    z_high = z_low + dz

    calculated_means = curves @ z_mid / masses

    np.testing.assert_allclose(
        calculated_means,
        means,
        rtol=0,
        atol=2e-5,
    )

    data = np.column_stack((z_low, z_mid, z_high, curves.T))
    names = ["z_low", "z_mid", "z_high", *[f"bin{i}" for i in ids]]

    metadata = {
        "source_file": Path(member).name,
        "source_file_sha256": checksum,
        "archive_file": archive.name,
        "archive_file_sha256": _sha256(archive),
        "archive_member": member,
        "doi": "10.5281/zenodo.23480065",
        "extension": "BIN_INFO",
        "redshift_coordinate": "histogram_edges_and_centres",
        "redshift_step": dz,
        "redshift_grid_convention": (
            "Uniform histogram over z=0 to z=6, with centres "
            "validated against the stored MEAN_REDSHIFT values."
        ),
        "native_normalization": "non_unit_normalized_histogram",
        "released_bin_ids": ids.tolist(),
        "released_mean_redshifts": means.tolist(),
        "histogram_mean_redshifts": calculated_means.tolist(),
        "stored_bin_sums": masses.tolist(),
    }

    return data, names, metadata


def extract_euclid_nz(data_dir, output_dir, *, release):
    """Extract a published Euclid simulation redshift distribution."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    if release == "dr1_like":
        data, names, metadata = _extract_dr1_like(data_dir)
    elif release == "dr3_like":
        data, names, metadata = _extract_dr3_like(data_dir)
    else:
        raise ValueError(f"Unsupported Euclid release: {release}")

    z = data[:, names.index("z_mid")]
    n_bins = sum(name.startswith("bin") for name in names)
    nz = data[:, -n_bins:]

    if not np.isfinite(data).all():
        raise ValueError("Non-finite Euclid redshift distribution.")

    if len(z) < 2 or np.any(np.diff(z) <= 0):
        raise ValueError("Expected a strictly increasing redshift grid.")

    if np.any(nz < 0) or np.any(nz.sum(axis=0) <= 0):
        raise ValueError("Invalid Euclid redshift distributions.")

    metadata.update(
        {
            "release": release,
            "data_kind": "simulation_benchmark",
            "role": "source",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "n_bins": n_bins,
            "n_redshift_samples": len(z),
            "columns": names,
            "normalization": "original_released_values",
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    table_path = output_dir / "nz_source.txt"
    metadata_path = output_dir / "nz_source.yaml"

    np.savetxt(
        table_path,
        data,
        header=" ".join(names),
        comments="",
        fmt="%.17e",
    )

    np.testing.assert_array_equal(
        np.loadtxt(table_path, skiprows=1),
        data,
    )

    metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False),
        encoding="utf-8",
    )

    return table_path, metadata_path


def main():
    """Run the Euclid extraction command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--release",
        choices=["dr1_like", "dr3_like", "all"],
        default="all",
    )
    args = parser.parse_args()

    releases = ("dr1_like", "dr3_like") if args.release == "all" else (args.release,)

    for release in releases:
        paths = extract_euclid_nz(
            args.data_dir,
            args.output_dir / release,
            release=release,
        )

        for path in paths:
            print(f"{path}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
