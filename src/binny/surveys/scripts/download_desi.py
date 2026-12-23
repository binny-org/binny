"""Download individual DESI tables or an entire supported catalogue."""

import argparse

from binny.surveys.desi import _CHECKSUMS, download_desi_nz


def main() -> None:
    """Run the DESI redshift-distribution downloader."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--release", default="dr1")
    parser.add_argument("--version", default="v1.5")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--tracer")
    parser.add_argument("--region", choices=["NGC", "SGC"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    catalogue = (args.release.lower(), args.version.lower())

    if catalogue not in _CHECKSUMS:
        parser.error(f"Unsupported catalogue: {catalogue}")

    if args.all:
        if args.tracer or args.region:
            parser.error("--all cannot be combined with --tracer or --region.")

        samples = [
            filename.removesuffix("_nz.txt").rsplit("_", 1) for filename in _CHECKSUMS[catalogue]
        ]
    else:
        if not args.tracer or not args.region:
            parser.error("Specify --tracer and --region, or use --all.")

        samples = [(args.tracer, args.region)]

    for tracer, region in samples:
        path = download_desi_nz(
            tracer=tracer,
            region=region,
            release=args.release,
            version=args.version,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        print(path)


if __name__ == "__main__":
    main()
