// The tables of embedded kernel images, which kernel_images.S builds.

#include <rocm/utils/images.h>

#include <cstddef>
#include <type_traits>

// kernel_images.S writes each row as three 8-byte addresses.
static_assert(std::is_standard_layout_v<serron::rocm::EmbeddedImage>);
static_assert(sizeof(serron::rocm::EmbeddedImage) == 24 && alignof(serron::rocm::EmbeddedImage) == 8);
static_assert(offsetof(serron::rocm::EmbeddedImage, target) == 0);
static_assert(offsetof(serron::rocm::EmbeddedImage, begin) == 8);
static_assert(offsetof(serron::rocm::EmbeddedImage, end) == 16);

extern "C" {
[[gnu::visibility("hidden")]] extern const serron::rocm::EmbeddedImage serron_forward_images[];
[[gnu::visibility("hidden")]] extern const std::size_t serron_forward_image_count;
[[gnu::visibility("hidden")]] extern const serron::rocm::EmbeddedImage serron_backward_images[];
[[gnu::visibility("hidden")]] extern const std::size_t serron_backward_image_count;
}

namespace serron::rocm {

std::span<const EmbeddedImage> embedded_images(const KernelFile file) {
    switch (file) {
    case KernelFile::kForward:
        return {serron_forward_images, serron_forward_image_count};
    case KernelFile::kBackward:
        return {serron_backward_images, serron_backward_image_count};
    }
    return {};
}

} // namespace serron::rocm
