"""Download published DES data vectors."""

import argparse
from pathlib import Path

from binny.surveys.des import download_des_data


def main():
    """Run the DES data download command."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--release",
        choices=["y1", "y3", "y6", "all"],
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    releases = ("y1", "y3", "y6") if args.release == "all" else (args.release,)

    for release in releases:
        path = download_des_data(
            release,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        print(path)


if __name__ == "__main__":
    main()
