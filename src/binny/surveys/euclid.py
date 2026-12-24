"""Download published Euclid simulation benchmark data."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

__all__ = ["download_euclid_data"]

_PRODUCTS = {
    "dr1_like": (
        23480065,
        "benchmarks",
        {
            "time_profiling_data_v1.tar.gz": (
                "6d28e66f3827093e2a511d061b6b18295ed193b88b5ee0d25576968dfa916f4c"
            ),
        },
    ),
    "dr3_like": (
        10212464,
        "cloe",
        {
            "nzTabSPV3.dat": ("89c8ce6386f0f03af3c0f9f9778b8c951e8b4dc33d4201c6b72e5aa164324674"),
            "nuiTabSPV3.dat": ("5c178472a3349205dd6e3d95f62cd8961d96e9c6b5e13feabbd6fde1ab61860c"),
        },
    ),
}


def _sha256(path: Path) -> str:
    """Compute the SHA-256 checksum of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_euclid_data(
    release: str,
    *,
    output_dir: str | Path = ".",
    overwrite: bool = False,
    timeout: float = 60.0,
) -> tuple[Path, ...]:
    """Download and verify published Euclid simulation benchmark data.

    Args:
        release: Benchmark configuration (dr1_like or dr3_like).
        output_dir: Directory containing the downloaded data products.
        overwrite: Whether to replace existing downloaded files.
        timeout: Network timeout in seconds.

    Returns:
        Paths to the verified data products.

    Raises:
        ValueError: If the release is unsupported or a checksum differs.
        OSError: If a download or file operation fails.

    Notes:
        These are simulation-based CLOE benchmark products, not
        observational Euclid data releases. Both datasets are
        distributed under the CC BY 4.0 license.
    """
    release = release.strip().lower()

    if release not in _PRODUCTS:
        raise ValueError(
            f"Unsupported Euclid release {release!r}. Available releases: {', '.join(_PRODUCTS)}."
        )

    record, directory, products = _PRODUCTS[release]
    paths = []

    for filename, checksum in products.items():
        destination = Path(output_dir) / directory / filename
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists() and not overwrite:
            if _sha256(destination) != checksum:
                raise ValueError(
                    f"Checksum mismatch for {destination}. "
                    "Use overwrite=True to download a replacement."
                )

            paths.append(destination)
            continue

        url = f"https://zenodo.org/records/{record}/files/{filename}?download=1"

        temporary = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)

                with urlopen(url, timeout=timeout) as response:
                    shutil.copyfileobj(response, stream)

            if _sha256(temporary) != checksum:
                raise ValueError(f"Checksum mismatch for downloaded Euclid {filename}.")

            temporary.replace(destination)

        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        paths.append(destination)

    return tuple(paths)
