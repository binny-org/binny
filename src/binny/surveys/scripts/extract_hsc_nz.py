"""Extract released HSC tomographic redshift distributions."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import yaml


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _extract_ascii(filename):
    data = np.loadtxt(filename)

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("Unexpected HSC Y1 distribution format.")

    n_bins = data.shape[1] - 1
    names = ["z_mid", *[f"bin{i}" for i in range(1, n_bins + 1)]]

    metadata = {
        "redshift_coordinate": "released_redshift_centres",
        "n_bins": n_bins,
        "n_redshift_samples": len(data),
        "native_normalization": "unit_integral",
    }

    return data, names, metadata


def _extract_fits(filename, role):
    from astropy.io import fits

    with fits.open(filename) as hdul:
        hdu = hdul[f"NZ_{role.upper()}"]

        bins = sorted(
            (name for name in hdu.columns.names if re.fullmatch(r"BIN\d+", name)),
            key=lambda name: int(name[3:]),
        )

        if not bins:
            raise ValueError("No tomographic columns found.")

        names = ["Z_LOW", "Z_MID", "Z_HIGH", *bins]

        data = np.column_stack([np.asarray(hdu.data[name], dtype=float) for name in names])

        metadata = {
            "extension": hdu.name,
            "redshift_coordinate": "histogram_edges_and_centres",
            "n_bins": len(bins),
            "n_redshift_samples": len(data),
            "native_normalization": ("galaxy_counts" if role == "lens" else "unit_sum"),
        }

        for key in ("NGAL", "SIG_E"):
            keys = [f"{key}_{i}" for i in range(1, len(bins) + 1)]

            if all(k in hdu.header for k in keys):
                metadata[key] = [float(hdu.header[k]) for k in keys]

    return data, [name.lower() for name in names], metadata


def extract_hsc_nz(filename, output_dir, *, release, role):
    """Extract a released HSC redshift distribution and its metadata."""
    filename = Path(filename)
    output_dir = Path(output_dir)

    if release not in {"y1", "y3"}:
        raise ValueError(f"Unsupported HSC release: {release}")

    if role not in {"source", "lens"}:
        raise ValueError(f"Unsupported HSC sample role: {role}")

    if release == "y1":
        if role != "source":
            raise ValueError("HSC Y1 provides only a source sample.")

        data, names, metadata = _extract_ascii(filename)
    else:
        data, names, metadata = _extract_fits(filename, role)

    if not np.all(np.isfinite(data)):
        raise ValueError("Non-finite values in released distribution.")

    z = data[:, names.index("z_mid")]
    nz = data[:, -metadata["n_bins"] :]

    if len(z) < 2 or np.any(np.diff(z) <= 0):
        raise ValueError("Expected a strictly increasing redshift grid.")

    if np.any(nz < 0) or np.any(np.sum(nz, axis=0) <= 0):
        raise ValueError("Invalid released redshift distributions.")

    metadata.update(
        {
            "release": release,
            "role": role,
            "source_file": filename.name,
            "source_file_sha256": _sha256(filename),
            "columns": names,
            "normalization": "original_released_values",
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    table_path = output_dir / f"nz_{role}.txt"
    metadata_path = output_dir / f"nz_{role}.yaml"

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
    """Run the HSC extraction command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", type=Path)
    parser.add_argument("--release", required=True, choices=["y1", "y3"])
    parser.add_argument("--role", required=True, choices=["source", "lens"])
    parser.add_argument("--output-dir", required=True, type=Path)

    args = parser.parse_args()

    paths = extract_hsc_nz(
        args.filename,
        args.output_dir,
        release=args.release,
        role=args.role,
    )

    for path in paths:
        print(f"{path}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
