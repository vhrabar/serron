#include "ops.h"
#include "registration.h"

#include <torch/csrc/stable/library.h>

// Operator schemas, registered under the serron:: namespace.
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
    ops.def("erode(Tensor input, Tensor kernel, int border, bool? flat=None, int algo=0) -> Tensor");
    ops.def("dilate(Tensor input, Tensor kernel, int border, bool? flat=None, int algo=0) -> Tensor");
    ops.def("erode_backward(Tensor grad_output, Tensor input, Tensor kernel, int border, bool? flat=None, "
            "bool need_kernel_grad=True, int algo=0) -> (Tensor, Tensor)");
    ops.def("dilate_backward(Tensor grad_output, Tensor input, Tensor kernel, int border, bool? flat=None, "
            "bool need_kernel_grad=True, int algo=0) -> (Tensor, Tensor)");

    // Algorithm selection, for the autotuner. CUDA only.
    ops.def("feasible_algos(Tensor input, Tensor kernel, bool? flat=None, bool backward=False) -> int");
    ops.def("heuristic_algo(Tensor input, Tensor kernel, bool? flat=None, bool backward=False) -> int");
    ops.def("set_separable_min_k(Tensor like, bool backward, int min_k) -> int");
    ops.def("get_separable_min_k(Tensor like, bool backward) -> int");

    // The kernel image the ROCm backend loads on like's GPU. ROCm only.
    ops.def("selected_image_target(Tensor like, bool backward=False) -> str");
}

// CPU implementation
TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CPU, ops) {
    ops.impl("erode", TORCH_BOX(&serron::erode_cpu));
    ops.impl("dilate", TORCH_BOX(&serron::dilate_cpu));
    ops.impl("erode_backward", TORCH_BOX(&serron::erode_backward_cpu));
    ops.impl("dilate_backward", TORCH_BOX(&serron::dilate_backward_cpu));
}

// CUDA implementations are registered by the separate _C_cuda library (gpu/bindings.cpp), so this
// library links only what the stable shim needs and loads on CPU-only torch builds.

// Autocast is registered from Python, in torch-ext/serron/_cmake_ops.py: the stable ABI has no equivalent of
// at::autocast, so torch.library.register_autocast stands in for the Autocast / AutocastCPU kernels that used to
// live here.

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
