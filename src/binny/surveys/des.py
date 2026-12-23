"""Download published Dark Energy Survey data vectors."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

__all__ = ["download_des_data"]

_BASE_URL = "https://desdr-server.ncsa.illinois.edu/despublic"

_Y6_BASE_URL = (
    "https://raw.githubusercontent.com/joezuntz/cosmosis-standard-library/"
    "a51c641cbd028f6d71629bd4072d2d0f6c6901c7/"
    "likelihood/des-y6/3x2pt"
)

_PRODUCTS = {
    "y1": (
        f"{_BASE_URL}/y1a1_files/chains/2pt_NG_mcal_1110.fits",
        "114035179b5a8e41090751e9a6478536d185128581d37b5a510eff5722f417ca",
    ),
    "y3": (
        f"{_BASE_URL}/y3a2_files/datavectors/"
        "2pt_NG_final_2ptunblind_02_26_21_wnz_maglim_covupdate.fits",
        "83efa43f6609ff07248b9c4e411b9ab386ec569cba402364fb21edff456e8b76",
    ),
    "y6": (
        f"{_Y6_BASE_URL}/3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits",
        "af563b28b5dc8a490e4ee0d9ebdebbe36fef06387f29ae27692205da6f6610e3",
    ),
}


def _sha256(path: Path) -> str:
    """Compute the SHA-256 checksum of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_des_data(
    release: str,
    *,
    output_dir: str | Path = ".",
    overwrite: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download a published DES data vector and verify its integrity.

    Args:
        release: DES release, either "y1", "y3", or "y6".
        output_dir: Directory containing release-specific subdirectories.
        overwrite: Whether to replace an existing downloaded file.
        timeout: Network timeout in seconds.

    Returns:
        Path to the verified FITS file.

    Raises:
        ValueError: If the release is unsupported or a checksum differs.
        OSError: If the download or file operation fails.

    Notes:
        Y1 and Y3 are downloaded from the DES public data server.
        Y6 is downloaded from a pinned CosmoSIS Standard Library commit.
        Existing verified files are reused without network access.
    """
    release = release.strip().lower()

    if release not in _PRODUCTS:
        raise ValueError(
            f"Unsupported DES release {release!r}. Available releases: {', '.join(_PRODUCTS)}."
        )

    url, checksum = _PRODUCTS[release]
    destination = Path(output_dir) / release / url.rsplit("/", 1)[-1]
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not overwrite:
        if _sha256(destination) != checksum:
            raise ValueError(
                f"Checksum mismatch for {destination}. "
                "Use overwrite=True to download a replacement."
            )
        return destination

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
            raise ValueError(f"Checksum mismatch for downloaded DES {release} data.")

        temporary.replace(destination)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return destination
