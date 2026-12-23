"""Download published KiDS cosmic shear data products."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

__all__ = ["download_kids_data"]

_PRODUCTS = {
    "450": (
        "https://kids.strw.leidenuniv.nl/cs2016/KiDS-450_COSMIC_SHEAR_DATA_RELEASE.tar.gz",
        "631491d05ea5406d5a58a2553437f052e90bb6fb2c1c9552049f4eb5592aca62",
    ),
    "kv450": (
        "https://kids.strw.leidenuniv.nl/cs2018/KV450_COSMIC_SHEAR_DATA_RELEASE.tar.gz",
        "eb65faf860eb159571561f6a924242daf9560ef580aae05aeaf2929e83f16c10",
    ),
    "1000": (
        "https://kids.strw.leidenuniv.nl/DR4/data_files/KiDS1000_cosmic_shear_data_release.tgz",
        "97729199aeb23238767921f58f36341317aa5251beab99e2575eb35fe78c7bb3",
    ),
    "1000_vdb22": (
        "https://kids.strw.leidenuniv.nl/sci_data/KiDS1000_vdB22_cosmic_shear_data_release.tar.gz",
        "675b5a8ae65d46cd9f3227c3e31c71f1aadf168a4f93b0171658ae617cc7eaf5",
    ),
    "legacy": (
        "https://kids.strw.leidenuniv.nl/sci_data/KiDS_Legacy_cosmic_shear_data_release.tar.gz",
        "7fdf214cbb54e51d5ca385d79a4590750d3c5dc9fe6803460bab8ed841c57f77",
    ),
}


def _sha256(path: Path) -> str:
    """Compute the SHA-256 checksum of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_kids_data(
    release: str,
    *,
    output_dir: str | Path = ".",
    overwrite: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download a published KiDS data archive and verify its integrity.

    Args:
        release: KiDS release (450, kv450, 1000, 1000_vdb22, or legacy).
        output_dir: Directory containing release-specific subdirectories.
        overwrite: Whether to replace an existing downloaded file.
        timeout: Network timeout in seconds.

    Returns:
        Path to the verified data archive.

    Raises:
        ValueError: If the release is unsupported or a checksum differs.
        OSError: If the download or file operation fails.

    Notes:
        Archives are downloaded from the official KiDS data server.
        Existing verified files are reused without network access.
    """
    release = release.strip().lower()

    if release not in _PRODUCTS:
        raise ValueError(
            f"Unsupported KiDS release {release!r}. Available releases: {', '.join(_PRODUCTS)}."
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
            raise ValueError(f"Checksum mismatch for downloaded KiDS {release} data.")

        temporary.replace(destination)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return destination
