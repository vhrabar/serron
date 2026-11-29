"""
Structuring-element builders.

Each returns an additive structuring element: the value at a tap is subtracted from the input under it by an
erosion and added by a dilation. A flat element is ``0`` on its shape and ``-inf`` off it.
"""

from __future__ import annotations

import torch

from . import _flatness

_OFF = float("-inf")


def _checked_dtype(dtype: torch.dtype) -> torch.dtype:
    """
    Reject a dtype the morphology kernels cannot dispatch on.

    :param dtype: requested element type.
    :return: ``dtype`` unchanged.
    :raises ValueError: if ``dtype`` is not a floating type.
    """
    if not dtype.is_floating_point:
        raise ValueError(f"structuring elements must use a floating dtype, got {dtype}")
    return dtype


def _flat(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Turn a boolean membership ``mask`` into a flat additive SE (0 / -inf).

    :param mask: ``True`` for the taps inside the element.
    :param dtype: element type of the result.
    :return: flat additive SE, same shape as ``mask``.
    """
    # Marked not-flat without inspecting the mask: a shape that happens to fill its whole
    # box is still correct on the 2-D path, only slower.
    return _flatness.mark(torch.where(mask, 0.0, _OFF).to(dtype), False)


def _centered_coords(size: int, device: torch.device | str | None) -> torch.Tensor:
    """
    1-D coordinate axis centred on 0.

    :param size: length of the axis.
    :param device: device to create the axis on.
    :return: integer axis of length ``size``, centred on 0 (the extra tap of an even size goes to the positive side).
    """
    return torch.arange(size, device=device) - (size - 1) // 2


def square(size: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
    """
    Full square structuring element of shape ``(size, size)``.

    Every tap is ``0`` (inside) or ``-inf`` (outside), so the element is flat.

    :param size: side length, ``>= 1``.
    :param dtype: floating element type; match the input's to keep an operation in that precision.
    :param device: device to create the SE on, the default device when ``None``.
    :return: the structuring element, all zeros.
    :raises ValueError: if ``size`` is out of range or ``dtype`` is not floating.
    """
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    return _flatness.mark(torch.zeros(size, size, dtype=_checked_dtype(dtype), device=device), True)


def cross(size: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
    """
    Plus-shaped structuring element of shape ``(size, size)``: the centre row and column.

    Every tap is ``0`` (inside) or ``-inf`` (outside), so the element is flat. An even ``size`` gives a cross that is off-centre by one tap.

    :param size: side length, ``>= 1``; odd for a symmetric cross.
    :param dtype: floating element type; match the input's to keep an operation in that precision.
    :param device: device to create the SE on, the default device when ``None``.
    :return: the structuring element.
    :raises ValueError: if ``size`` is out of range or ``dtype`` is not floating.
    """
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    coords = _centered_coords(size, device)
    dy, dx = torch.meshgrid(coords, coords, indexing="ij")
    return _flat((dy == 0) | (dx == 0), _checked_dtype(dtype))


def disk(radius: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
    """
    Disk-shaped structuring element of shape ``(2 * radius + 1, 2 * radius + 1)``.

    Holds the taps within Euclidean distance ``radius`` of the centre. Every tap is ``0`` (inside) or ``-inf`` (outside), so the element is flat.

    :param radius: disk radius, ``>= 0``; ``0`` gives a single tap.
    :param dtype: floating element type; match the input's to keep an operation in that precision.
    :param device: device to create the SE on, the default device when ``None``.
    :return: the structuring element.
    :raises ValueError: if ``radius`` is out of range or ``dtype`` is not floating.
    """
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    coords = _centered_coords(2 * radius + 1, device)
    dy, dx = torch.meshgrid(coords, coords, indexing="ij")
    return _flat(dx * dx + dy * dy <= radius * radius, _checked_dtype(dtype))


def diamond(radius: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None) -> torch.Tensor:
    """
    Diamond-shaped structuring element of shape ``(2 * radius + 1, 2 * radius + 1)``.

    Holds the taps within Manhattan distance ``radius`` of the centre. Every tap is ``0`` (inside) or ``-inf`` (outside), so the element is flat.

    :param radius: diamond radius, ``>= 0``; ``0`` gives a single tap.
    :param dtype: floating element type; match the input's to keep an operation in that precision.
    :param device: device to create the SE on, the default device when ``None``.
    :return: the structuring element.
    :raises ValueError: if ``radius`` is out of range or ``dtype`` is not floating.
    """
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    coords = _centered_coords(2 * radius + 1, device)
    dy, dx = torch.meshgrid(coords, coords, indexing="ij")
    return _flat(dx.abs() + dy.abs() <= radius, _checked_dtype(dtype))


def from_tensor(weights: torch.Tensor, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Use an arbitrary 2-D tensor as a grayscale (non-flat) structuring element.

    Each value is subtracted from the input under it by an erosion and added by a dilation; ``-inf`` leaves a tap out.
    The result stays on the device of ``weights``.

    :param weights: ``(kH, kW)`` tensor of tap values.
    :param dtype: floating element type to cast to; match the input's to keep an operation in that precision.
    :return: ``weights`` cast to ``dtype``.
    :raises ValueError: if ``weights`` is not 2-D or ``dtype`` is not floating.
    """
    if weights.dim() != 2:
        raise ValueError(f"expected a 2-D (kh, kw) tensor, got shape {tuple(weights.shape)}")
    return weights.to(_checked_dtype(dtype))
