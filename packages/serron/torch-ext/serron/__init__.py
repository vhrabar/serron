"""
Serron: differentiable mathematical morphology for PyTorch on CUDA, ROCm and CPU.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from . import functional, structuring_element
from ._autotune import autotune, calibrate
from .enums import BorderMode, Operation
from .functional import (
    black_hat,
    closing,
    dilation,
    erosion,
    gradient,
    opening,
    reconstruction_by_dilation,
    reconstruction_by_erosion,
    top_hat,
)
from .modules import Closing2d, Dilation2d, Erosion2d, Opening2d

try:
    __version__ = _version("serron")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "BorderMode",
    "Closing2d",
    "Dilation2d",
    "Erosion2d",
    "Opening2d",
    "Operation",
    "__version__",
    "autotune",
    "black_hat",
    "calibrate",
    "closing",
    "dilation",
    "erosion",
    "functional",
    "gradient",
    "opening",
    "reconstruction_by_dilation",
    "reconstruction_by_erosion",
    "structuring_element",
    "top_hat",
]
