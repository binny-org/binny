"""Download published HSC cosmology data products."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

__all__ = ["download_hsc_data"]

_PRODUCTS = {
    "y1": (
        "https://sci.nao.ac.jp/MEMBER/hamana/HSC16aCSTPCFbugfix/hsc16a_cstpcf_h2020_bugfix.pz",
        "cf237f3c1635f60e987ac90bf056f37618e66ad89eb42f1a56dac4c7b0e37c0f",
    ),
    "y3": (
        "https://raw.githubusercontent.com/ztq1996/hscy3-data-sharing/"
        "885d5ccaf7444704c4463ce9f2f9c74e9be64048/"
        "3x2pt/hscy3_3x2_b0.fits",
        "7c542a9ed8871f456e9216689bde8888bab76c703639138a434a080371842c07",
    ),
}


def _sha256(path: Path) -> str:
    """Compute the SHA-256 checksum of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_hsc_data(
    release: str,
    *,
    output_dir: str | Path = ".",
    overwrite: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download a published HSC data product and verify its integrity.

    Args:
        release: HSC release (y1 or y3).
        output_dir: Directory containing release-specific subdirectories.
        overwrite: Whether to replace an existing downloaded file.
        timeout: Network timeout in seconds.

    Returns:
        Path to the verified data product.

    Raises:
        ValueError: If the release is unsupported or a checksum differs.
        OSError: If the download or file operation fails.

    Notes:
        Y1 uses the corrected cosmic shear redshift distributions.
        Y3 uses the published tomographic 3x2pt data product.
        Existing verified files are reused without network access.
        Redistribution permissions are not established by this function.
    """
    release = release.strip().lower()

    if release not in _PRODUCTS:
        raise ValueError(
            f"Unsupported HSC release {release!r}. Available releases: {', '.join(_PRODUCTS)}."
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
            raise ValueError(f"Checksum mismatch for downloaded HSC {release} data.")

        temporary.replace(destination)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return destination
