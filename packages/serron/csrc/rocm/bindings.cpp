// Ops only the ROCm backend has, built into _C_rocm next to the GPU ops of gpu/bindings.cpp.

#include "registration.h"

#include <rocm/utils/images.h>

#include <compat/check.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <string>

namespace serron::rocm {

namespace {

/// Target of the image the forward or backward kernels load on @p like's GPU; see @ref selected_image_target.
std::string selected_image_target_op(const torch::stable::Tensor& like, const bool backward) {
    SERRON_CHECK(like.is_cuda(), "serron::selected_image_target: like must be a CUDA tensor");
    return selected_image_target(backward ? KernelFile::kBackward : KernelFile::kForward, like.get_device_index());
}

} // namespace

} // namespace serron::rocm

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
    ops.impl("selected_image_target", TORCH_BOX(&serron::rocm::selected_image_target_op));
}
