"""
Learnable morphology layers (``torch.nn.Module``).
"""

from __future__ import annotations

from typing import override

import torch
from torch import nn

from . import functional as F
from .enums import BorderMode


class _MorphologyNd(nn.Module):
    """Shared base: owns the learnable structuring element."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        border: BorderMode = BorderMode.REPLICATE,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        """
        The parameter ``weight`` has shape ``(channels, kernel_size, kernel_size)`` and starts at zero, a flat square
        structuring element. Inputs are ``(N, channels, H, W)`` and outputs have the same shape.

        :param channels: number of input channels ``C``; each channel learns its own structuring element.
        :param kernel_size: side length of the square structuring element.
        :param border: how taps that fall outside the image are read; see :class:`~serron.enums.BorderMode`.
        :param dtype: floating element type of the parameter.
        :param device: device to create the parameter on.
        """
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.border = border
        self.weight = nn.Parameter(torch.empty(channels, kernel_size, kernel_size, dtype=dtype, device=device))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset ``weight`` to zero, a flat square structuring element."""
        with torch.no_grad():
            self.weight.zero_()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Erosion2d(_MorphologyNd):
    """Learnable 2-D erosion: :func:`serron.erosion` by a trained per-channel structuring element."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Erosion of ``x``, shape ``(N, channels, H, W)``, by ``weight``."""
        return F.erosion(x, self.weight, border=self.border)


class Dilation2d(_MorphologyNd):
    """Learnable 2-D dilation: :func:`serron.dilation` by a trained per-channel structuring element."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dilation of ``x``, shape ``(N, channels, H, W)``, by ``weight``."""
        return F.dilation(x, self.weight, border=self.border)


class Opening2d(_MorphologyNd):
    """Learnable 2-D opening: :func:`serron.opening` by a trained per-channel structuring element."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Opening of ``x``, shape ``(N, channels, H, W)``, by ``weight``."""
        return F.opening(x, self.weight, border=self.border)


class Closing2d(_MorphologyNd):
    """Learnable 2-D closing: :func:`serron.closing` by a trained per-channel structuring element."""

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Closing of ``x``, shape ``(N, channels, H, W)``, by ``weight``."""
        return F.closing(x, self.weight, border=self.border)
