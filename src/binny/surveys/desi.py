"""Download public DESI redshift-distribution tables."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

__all__ = ["download_desi_nz"]

_BASE_URL = "https://data.desi.lbl.gov/public"

_CATALOGUES = {
    ("dr1", "v1.5"): "survey/catalogs/dr1/LSS/iron/LSScats/v1.5",
}

_CHECKSUMS = {
    ("dr1", "v1.5"): {
        "BGS_ANY_NGC_nz.txt": "1654453f2b481a979095e2c952272ecce3861042f895416781d4504511df0141",
        "BGS_ANY_SGC_nz.txt": "e6c04a240c973e9184653850c4c826c39629db6e2a09fb1c8091e993818d1690",
        "BGS_BRIGHT-21.5_NGC_nz.txt": (
            "bae3d1571be58e3ba476ee7afd3b48d09219679b17ccc3a973058b1a9f4eb4b0"
        ),
        "BGS_BRIGHT-21.5_SGC_nz.txt": (
            "e3be13fa2234fb181fee1e17c9061239b9c5c413febad4e4cf5b10c3c09c5d3b"
        ),
        "BGS_BRIGHT_NGC_nz.txt": "28de65876c5a08ace1ffbf4c983b26508039e5e43c1e4fc50f9e20e3bb330d14",
        "BGS_BRIGHT_SGC_nz.txt": "37be3cf39f5bcd5850e4553f85550eccb9b0ba3a3588d3644c96302c57978087",
        "ELG_LOPnotqso_NGC_nz.txt": (
            "fc4efcca3ead9176a37786d095ff88f03303a764b01b23b7304477a2f8d6f9c7"
        ),
        "ELG_LOPnotqso_SGC_nz.txt": (
            "bd854d93b26629f32a0a1a794517af62ec2d26c69ad36d02d703f25c32d6fa2e"
        ),
        "LRG_NGC_nz.txt": "0f9ab616e5e136adc6ddad448ba2067e407adbfac9ecb51f4fa315fb94d24677",
        "LRG_SGC_nz.txt": "529a1db9ef43bd68790c0a84450f014f08e5af4a049ddabca8aa26f5efca7a3f",
        "QSO_NGC_nz.txt": "853fa9c56bbfdd659373d216bc1c9fc2ce4365fa9babddd3850ee4135c529505",
        "QSO_SGC_nz.txt": "80608da63516ac0afbf704a1e073611c2c5bb75232785ea13f67d369a0e3b357",
    },
}


def download_desi_nz(
    tracer: str,
    region: str,
    *,
    release: str = "dr1",
    version: str = "v1.5",
    output_dir: str | Path = ".",
    overwrite: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download an official DESI redshift-distribution table.

    Parameters
    ----------
    tracer : str
        DESI tracer name.
    region : str
        Galactic cap, either NGC or SGC.
    release : str, optional
        DESI data release.
    version : str, optional
        Large-scale structure catalogue version.
    output_dir : str or Path, optional
        Root directory for downloaded tables.
    overwrite : bool, optional
        Download again even if a valid local file exists.
    timeout : float, optional
        Network timeout in seconds.

    Returns
    -------
    Path
        Local path to the verified, unmodified DESI table.

    Notes
    -----
    DESI DR1 data are licensed under CC BY 4.0.
    Files are stored under release- and version-specific directories.
    Downloads are verified against SHA-256 checksums.

    See https://data.desi.lbl.gov/doc/acknowledgments/
    for citation and acknowledgment requirements.
    """
    release = release.lower()
    version = version.lower()
    catalogue = (release, version)

    if catalogue not in _CATALOGUES:
        raise ValueError(
            f"Unsupported DESI catalogue: {release}/{version}. "
            f"Available catalogues: {list(_CATALOGUES)}."
        )

    region = region.upper()
    if region not in {"NGC", "SGC"}:
        raise ValueError("region must be NGC or SGC.")

    checksums = _CHECKSUMS[catalogue]
    filenames = {name.lower(): name for name in checksums}
    requested = f"{tracer}_{region}_nz.txt".lower()

    if requested not in filenames:
        tracers = sorted({name.rsplit("_", 2)[0] for name in checksums})
        raise ValueError(f"Unsupported DESI tracer: {tracer!r}. Available tracers: {tracers}.")

    filename = filenames[requested]
    expected = checksums[filename]

    destination = Path(output_dir) / release / version / filename

    if destination.exists() and not overwrite:
        actual = hashlib.sha256(destination.read_bytes()).hexdigest()
        if actual == expected:
            return destination

        raise ValueError(
            f"Checksum mismatch for existing file: {destination}. "
            "Use overwrite=True to download it again."
        )

    url = f"{_BASE_URL}/{release}/{_CATALOGUES[catalogue]}/{filename}"

    with urlopen(url, timeout=timeout) as response:
        content = response.read()

    actual = hashlib.sha256(content).hexdigest()

    if actual != expected:
        raise ValueError(f"Checksum mismatch for downloaded file: {filename}.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = None

    try:
        with NamedTemporaryFile(
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)

        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return destination
