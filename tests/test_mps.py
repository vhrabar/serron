"""
Serron has no MPS backend: an MPS tensor gets a clear error rather than the dispatcher's generic one.
"""

from __future__ import annotations

import pytest
import torch

from serron import _cmake_ops


@pytest.mark.parametrize("op", _cmake_ops._OPS)
def test_every_op_has_an_mps_kernel(op: str) -> None:
    assert torch._C._dispatch_has_kernel_for_dispatch_key(_cmake_ops.add_op_namespace_prefix(op), "MPS"), op


def test_ops_list_covers_the_schema() -> None:
    defined = {
        name.split("::", 1)[1] for name in torch._C._dispatch_get_all_op_names() if name.startswith(f"{_cmake_ops._namespace}::")
    }
    assert defined == set(_cmake_ops._OPS)


def test_mps_kernel_names_the_cpu_fallback() -> None:
    with pytest.raises(NotImplementedError, match=r"no MPS .*\.cpu\(\)"):
        _cmake_ops._no_mps_backend()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_erosion_on_mps_raises() -> None:
    import serron

    x = torch.rand(1, 1, 8, 8, device="mps")
    k = torch.zeros(1, 3, 3, device="mps")
    with pytest.raises(NotImplementedError, match="no MPS"):
        serron.erosion(x, k)
