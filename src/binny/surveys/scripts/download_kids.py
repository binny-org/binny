"""Download published KiDS cosmic shear data products."""

import argparse
from pathlib import Path

from binny.surveys.kids import download_kids_data


def main():
    """Run the KiDS data download command."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--release",
        choices=["450", "kv450", "1000", "1000_vdb22", "legacy", "all"],
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    releases = (
        ("450", "kv450", "1000", "1000_vdb22", "legacy")
        if args.release == "all"
        else (args.release,)
    )

    for release in releases:
        path = download_kids_data(
            release,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        print(path)


if __name__ == "__main__":
    main()
