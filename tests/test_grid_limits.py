"""
Inputs with more planes or lines than a launch grid allows along y or z
"""

from __future__ import annotations

import pytest
import torch

from serron._algorithms import feasible_algorithms
from serron.autograd import _ErodeFunction
from serron.enums import Algorithm
from tests.conftest import flat_se, make_image, make_se, requires_cpu_kernels, requires_cuda

_LIMIT = 65535
_BORDER = 0

# (N, C, H, W). The planes (N*C) go on grid z in every tiled and separable kernel, the lines of a separable pass (H for
# the row pass, W for the column pass) on grid y, and the tiled kernels' rows of tiles (ceil(H / 8)) on grid y.
_SHAPES = {
    "planes-at-limit": (1, _LIMIT, 4, 4),
    "planes-one-over": (1, _LIMIT + 1, 4, 4),
    "planes-70000": (2, 35_000, 4, 4),
    "rows-70000": (1, 1, 70_000, 8),
    "columns-70000": (1, 1, 8, 70_000),
    "tile-rows-over": (1, 1, 8 * (_LIMIT + 1) + 3, 5),
}


def _erode(x: torch.Tensor, kernel: torch.Tensor, algo: Algorithm) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The output and both gradients of ``erode(x, kernel).sum()``."""
    xi = x.clone().requires_grad_()
    ki = kernel.clone().requires_grad_()
    output = _ErodeFunction.apply(xi, ki, _BORDER, int(algo))
    output.sum().backward()
    assert xi.grad is not None
    assert ki.grad is not None
    return output.detach(), xi.grad, ki.grad


@requires_cpu_kernels
@requires_cuda
@pytest.mark.parametrize("flat", [True, False], ids=["flat", "non-flat"])
@pytest.mark.parametrize("shape", list(_SHAPES.values()), ids=list(_SHAPES))
def test_every_algorithm_matches_the_cpu_past_the_grid_limit(
    shape: tuple[int, int, int, int], flat: bool, rng: torch.Generator
) -> None:
    # One structuring element per channel, so a plane paired with the wrong channel shows in both gradients.
    x = make_image(rng, shape, device="cpu")
    kernel = flat_se(shape[1], 3, device="cpu") if flat else make_se(rng, shape[1], 3, device="cpu")
    expected = _erode(x, kernel, Algorithm.AUTO)

    x_gpu = x.cuda()
    kernel_gpu = kernel.cuda()
    algos = feasible_algorithms(x_gpu, kernel_gpu, backward=True)
    assert Algorithm.TILED in algos
    assert (Algorithm.SEPARABLE in algos) == flat
    for algo in algos:
        # Min and max are exact, and every gradient sums ones, so the GPU gives the CPU's bits.
        names = ("output", "grad input", "grad kernel")
        for name, got, want in zip(names, _erode(x_gpu, kernel_gpu, algo), expected, strict=True):
            assert torch.equal(got.cpu(), want), f"{algo.name}: {name}"
