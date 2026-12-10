#ifndef SERRON_ROCM_IMAGES_H
#define SERRON_ROCM_IMAGES_H

#include <gpu/utils/backend.h>

#include <cstddef>
#include <span>

namespace serron::rocm {

/// One kernel image embedded in the library: a clang offload bundle for @c hipModuleLoadData.
struct EmbeddedImage {
    const char* target;
    const unsigned char* begin;
    const unsigned char* end;

    const void* data() const {
        return begin;
    }
    size_t size() const {
        return static_cast<size_t>(end - begin);
    }
};

/**
 * Every image built for @p file:
 * one per architecture in SERRON_ROCM_ARCHS,
 * one per family target in SERRON_ROCM_GENERIC_ARCHS,
 * the portable one (SPIR-V).
 *
 */
std::span<const EmbeddedImage> embedded_images(KernelFile file);

/**
 * The target of the image the kernels of @p file load from on device @p device:
 * the GPU's architecture,
 * its family's generic target,
 * "amdgcnspirv" for the portable image.
 * Each device gets its own. It loads nothing, and answers the same for a device for the life of the process.
 *
 * @throws std::runtime_error  if @p device is not a GPU or no image fits it.
 */
const char* selected_image_target(KernelFile file, int device);

} // namespace serron::rocm

#endif // SERRON_ROCM_IMAGES_H
