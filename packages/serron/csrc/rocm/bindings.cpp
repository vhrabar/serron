// Ops only the ROCm backend has.

#include <rocm/utils/images.h>

#include <compat/check.h>
#include <ops.h>
#include <torch/csrc/stable/tensor.h>

#include <string>

namespace serron {

std::string selected_image_target_op(const Tensor& like, const bool backward) {
    SERRON_CHECK(like.is_cuda(), "serron::selected_image_target: like must be a CUDA tensor");
    return rocm::selected_image_target(backward ? KernelFile::kBackward : KernelFile::kForward,
                                       like.get_device_index());
}

} // namespace serron

// kernel-builder builds register it in torch-ext/torch_binding.cpp, the only sources it gives the op namespace to. The
// CMake build registers it here, in _C_rocm next to the GPU ops of gpu/bindings.cpp.
#if !defined(ROCM_KERNEL)

#include "registration.h"

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
    ops.impl("selected_image_target", TORCH_BOX(&serron::selected_image_target_op));
}

#endif
