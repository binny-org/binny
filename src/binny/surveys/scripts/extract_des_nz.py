"""Extract nominal DES redshift distributions and metadata from FITS files."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml


def extract_des_nz(filename: Path, output_dir: Path) -> list[Path]:
    """Extract nominal DES redshift tables without modifying their values."""
    from astropy.io import fits

    filename = Path(filename)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checksum = hashlib.sha256(filename.read_bytes()).hexdigest()
    outputs = []

    with fits.open(filename, memmap=True) as hdul:
        for hdu in hdul:
            name = hdu.name.strip().lower()

            if name not in {"nz_source", "nz_lens"}:
                continue

            data = hdu.data
            bins = [
                col for col in data.names if col.upper().startswith("BIN") and col[3:].isdigit()
            ]
            bins.sort(key=lambda col: int(col[3:]))

            columns = ["Z_LOW", "Z_MID", "Z_HIGH", *bins]
            values = np.column_stack([data[col] for col in columns])

            output = output_dir / f"{filename.stem}_{name}.txt"

            np.savetxt(
                output,
                values,
                header=" ".join(col.lower() for col in columns),
                comments="",
                fmt="%.17e",
            )

            metadata = {
                "source_file": filename.name,
                "source_sha256": checksum,
                "extension": hdu.name,
                "n_bins": len(bins),
                "n_redshift_samples": len(data),
            }

            for prefix, key in (
                ("NGAL", "number_density_per_bin"),
                ("SIG_E", "sigma_e_per_bin"),
            ):
                keys = [f"{prefix}_{int(col[3:])}" for col in bins]

                if all(key in hdu.header for key in keys):
                    metadata[key] = [hdu.header[key] for key in keys]

            metadata_path = output.with_suffix(".yaml")
            metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False))

            recovered = np.loadtxt(output, skiprows=1)
            np.testing.assert_array_equal(recovered, values)

            outputs.extend([output, metadata_path])

    if not outputs:
        raise ValueError(f"No nominal DES redshift extensions in {filename}")

    return outputs


def main():
    """Run the DES redshift extraction command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    for filename in args.files:
        for output in extract_des_nz(filename, args.output_dir):
            print(f"{output} ({output.stat().st_size / 1024:.2f} KiB)")


if __name__ == "__main__":
    main()
