"""Download published Euclid simulation benchmark data."""

import argparse
from pathlib import Path

from binny.surveys.euclid import download_euclid_data


def main():
    """Run the Euclid data download command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        choices=["dr1_like", "dr3_like", "all"],
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    releases = ("dr1_like", "dr3_like") if args.release == "all" else (args.release,)

    for release in releases:
        paths = download_euclid_data(
            release,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )

        for path in paths:
            print(path)


if __name__ == "__main__":
    main()
