"""Extract released KiDS tomographic redshift distributions."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import tarfile
from pathlib import Path

import numpy as np
import yaml


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _members(archive):
    return [
        member
        for member in archive.getmembers()
        if member.isfile()
        and not any(part.startswith("._") or part == "__MACOSX" for part in Path(member.name).parts)
    ]


def _extract_ascii(archive, members):
    selected = []

    for member in members:
        path = Path(member.name)

        if path.parent.name != "Nz_DIR_Mean":
            continue

        match = re.fullmatch(
            r"Nz_DIR_z(\d+\.\d+)t(\d+\.\d+)\.asc",
            path.name,
        )

        if match:
            selected.append((float(match[1]), float(match[2]), member))

    selected.sort(key=lambda item: item[0])

    if not selected:
        raise ValueError("No fiducial DIR distributions found.")

    tables = [
        np.loadtxt(io.BytesIO(archive.extractfile(member).read())) for _, _, member in selected
    ]

    z = tables[0][:, 0]

    for table in tables:
        if table.shape[1] not in (2, 3):
            raise ValueError("Unexpected DIR table format.")

        np.testing.assert_array_equal(table[:, 0], z)

    dz = np.diff(z)

    if np.any(dz <= 0) or not np.allclose(dz, dz[0]):
        raise ValueError("Expected a uniform increasing redshift grid.")

    columns = [z, z + dz[0] / 2, z + dz[0]]
    names = ["z_low", "z_mid", "z_high"]

    for i, table in enumerate(tables, start=1):
        columns.append(table[:, 1])
        names.append(f"bin{i}")

    for i, table in enumerate(tables, start=1):
        if table.shape[1] == 3:
            columns.append(table[:, 2])
            names.append(f"err_bin{i}")

    metadata = {
        "calibration": "DIR",
        "source_members": [member.name for _, _, member in selected],
        "selection_edges": [
            selected[0][0],
            *[upper for _, upper, _ in selected],
        ],
        "redshift_coordinate": "lower_histogram_edge",
        "histogram_width": float(dz[0]),
        "n_bins": len(tables),
        "n_redshift_samples": len(z),
    }

    return np.column_stack(columns), names, metadata


def _extract_fits(archive, members, release):
    from astropy.io import fits

    def matches(member):
        name = Path(member.name).name.lower()

        if release == "1000":
            return name.startswith("cosebis_") and name.endswith("_som_fid.fits")

        if release == "1000_vdb22":
            return name.startswith("fid_cosebis_") and name.endswith(".fits")

        return name == "kids_legacy_cosebis.fits"

    selected = [member for member in members if matches(member)]

    if len(selected) != 1:
        raise ValueError(
            f"Expected one fiducial FITS product for {release}, found {len(selected)}."
        )

    member = selected[0]
    raw = archive.extractfile(member).read()

    with fits.open(io.BytesIO(raw)) as hdul:
        hdu = hdul["NZ_SOURCE"]

        bins = sorted(
            (name for name in hdu.columns.names if re.fullmatch(r"BIN\d+", name)),
            key=lambda name: int(name[3:]),
        )

        if not bins:
            raise ValueError("No tomographic columns found.")

        names = ["Z_LOW", "Z_MID", "Z_HIGH", *bins]

        data = np.column_stack([np.asarray(hdu.data[name], dtype=float) for name in names])

        metadata = {
            "calibration": "SOM",
            "source_members": [member.name],
            "source_member_sha256": hashlib.sha256(raw).hexdigest(),
            "extension": hdu.name,
            "redshift_coordinate": "histogram_edges_and_centres",
            "n_bins": len(bins),
            "n_redshift_samples": len(data),
        }

        for key in ("NGAL", "SIG_E"):
            keys = [f"{key}_{i}" for i in range(1, len(bins) + 1)]

            if all(k in hdu.header for k in keys):
                metadata[key] = [float(hdu.header[k]) for k in keys]

    return data, [name.lower() for name in names], metadata


def extract_kids_nz(filename, output_dir, *, release):
    """Extract a fiducial KiDS redshift distribution and metadata."""
    filename = Path(filename)
    output_dir = Path(output_dir)

    if release not in {"450", "kv450", "1000", "1000_vdb22", "legacy"}:
        raise ValueError(f"Unsupported KiDS release: {release}")

    with tarfile.open(filename, "r:*") as archive:
        members = _members(archive)

        if release in {"450", "kv450"}:
            data, names, metadata = _extract_ascii(archive, members)
        else:
            data, names, metadata = _extract_fits(archive, members, release)

    if not np.all(np.isfinite(data)):
        raise ValueError("Non-finite values in released distribution.")

    metadata.update(
        {
            "release": release,
            "source_archive": filename.name,
            "source_archive_sha256": _sha256(filename),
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
    """Run the KiDS extraction command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--release",
        required=True,
        choices=["450", "kv450", "1000", "1000_vdb22", "legacy"],
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    paths = extract_kids_nz(
        args.archive,
        args.output_dir,
        release=args.release,
    )

    for path in paths:
        print(f"{path}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
