"""Public Binny API."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pybinny")
except PackageNotFoundError:
    __version__ = "0+unknown"

from binny import (
    analysis,
    binning,
    calibration,
    nz,
    style,
    surveys,
    tomography,
)

__all__ = [
    "__version__",
    "analysis",
    "binning",
    "calibration",
    "nz",
    "style",
    "surveys",
    "tomography",
]
