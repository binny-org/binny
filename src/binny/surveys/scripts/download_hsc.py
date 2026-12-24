"""Download published HSC cosmology data products."""

import argparse
from pathlib import Path

from binny.surveys.hsc import download_hsc_data


def main():
    """Run the HSC data download command."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--release",
        choices=["y1", "y3", "all"],
        default="all",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    releases = ("y1", "y3") if args.release == "all" else (args.release,)

    for release in releases:
        path = download_hsc_data(
            release,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        print(path)


if __name__ == "__main__":
    main()
