#include "torch_binding.h"

#include "registration.h"

#include <torch/csrc/stable/library.h>

// Operator schemas. TORCH_EXTENSION_NAME carries the namespace: kernel-builder suffixes it with a per-build hash
STABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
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

#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
    ops.impl("erode", TORCH_BOX(&serron::erode));
    ops.impl("dilate", TORCH_BOX(&serron::dilate));
    ops.impl("erode_backward", TORCH_BOX(&serron::erode_backward));
    ops.impl("dilate_backward", TORCH_BOX(&serron::dilate_backward));
    ops.impl("feasible_algos", TORCH_BOX(&serron::feasible_algos));
    ops.impl("heuristic_algo", TORCH_BOX(&serron::heuristic_algo));
    ops.impl("set_separable_min_k", TORCH_BOX(&serron::set_separable_min_k_op));
    ops.impl("get_separable_min_k", TORCH_BOX(&serron::get_separable_min_k_op));
#if defined(ROCM_KERNEL)
    ops.impl("selected_image_target", TORCH_BOX(&serron::selected_image_target_op));
#endif
}

#else

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CPU, ops) {
    ops.impl("erode", TORCH_BOX(&serron::erode_cpu));
    ops.impl("dilate", TORCH_BOX(&serron::dilate_cpu));
    ops.impl("erode_backward", TORCH_BOX(&serron::erode_backward_cpu));
    ops.impl("dilate_backward", TORCH_BOX(&serron::dilate_backward_cpu));
}

#endif

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
