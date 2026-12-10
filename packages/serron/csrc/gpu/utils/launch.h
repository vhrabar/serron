#ifndef SERRON_GPU_LAUNCH_H
#define SERRON_GPU_LAUNCH_H

#include <gpu/utils/backend.h>

#include <compat/check.h>
#include <torch/csrc/stable/accelerator.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace serron {

/**
 * Handle of a kernel looked up in an embedded image, tagged with the entry point's function type so a launch is checked
 * against its parameters at compile time.
 *
 * @tparam Fn  Function type of the entry point, one of the aliases in entry_points.h.
 */
template <typename Fn>
struct Kernel {
    KernelHandle handle = nullptr;
};

/**
 * Looks up the entry point @p name in @p library.
 *
 * @tparam Fn  Function type the entry point is declared with in entry_points.h.
 * @throws std::runtime_error  if the library has no kernel by that name.
 */
template <typename Fn>
Kernel<Fn> get_kernel(const Library library, const char* name) {
    return Kernel<Fn>{find_kernel(library, name)};
}

/**
 * Launches @p kernel on @p stream and throws if the launch is rejected.
 *
 * Each argument is converted to the kernel's own parameter type before its address goes into the argument array, so the
 * launch copies exactly the bytes the kernel reads. Launch failures are reported asynchronously, so this only catches
 * configuration errors (bad grid or block size, too much shared memory); a fault inside the kernel surfaces at the next
 * synchronisation.
 *
 * @tparam Params  Parameter types of @p kernel.
 * @param kernel   Entry point to launch.
 * @param grid     Grid dimensions.
 * @param block    Block dimensions.
 * @param smem     Dynamic shared memory per block, in bytes.
 * @param stream   Stream to launch on.
 * @param args     Kernel arguments, one per entry in @p Params.
 */
template <typename... Params>
void launch_kernel(const Kernel<void(Params...)> kernel, const Dim3 grid, const Dim3 block, const size_t smem,
                   const Stream stream, std::type_identity_t<Params>... args) {
    void* arg_ptrs[] = {static_cast<void*>(&args)...};
    launch_kernel_raw(kernel.handle, grid, block, smem, stream, arg_ptrs);
}

/**
 * Launches @p kernel on @p stream over @p x by @p y by @p z blocks, in as many launches as the device's limits along y
 * and z need.
 *
 * Each launch passes the grid index of its first block along z and along y as the kernel's last two arguments, and a
 * block adds them to its own @c blockIdx.z and @c blockIdx.y. A grid within the limits is one launch with both at 0, so
 * the kernels have no loop to run and the common case costs them two additions.
 *
 * @tparam Params  Parameter types of @p kernel, the last two the first block's z and y index as @c unsigned @c int.
 * @param args     The kernel's other arguments, one per entry in @p Params before those two.
 * @throws std::runtime_error  if @p x is over the device's limit, or @p y or @p z over what 32 bits hold.
 */
template <typename... Params, typename... Args>
void launch_kernel_split(const Kernel<void(Params...)> kernel, const int64_t x, const int64_t y, const int64_t z,
                         const Dim3 block, const size_t smem, const Stream stream, const Args... args) {
    static_assert(sizeof...(Args) + 2 == sizeof...(Params), "the kernel takes the first block's z and y index last");
    const Dim3 limit = max_grid();
    SERRON_CHECK(x <= static_cast<int64_t>(limit.x), "serron: the launch needs ", x,
                 " blocks along x, more than the device allows (", limit.x, ")");
    constexpr auto kMaxIndex = static_cast<int64_t>(std::numeric_limits<unsigned int>::max());
    SERRON_CHECK(y <= kMaxIndex && z <= kMaxIndex, "serron: the launch needs ", y, " by ", z,
                 " blocks along y and z, more than a 32-bit block index reaches");
    for (int64_t z0 = 0; z0 < z; z0 += limit.z) {
        for (int64_t y0 = 0; y0 < y; y0 += limit.y) {
            const Dim3 grid(static_cast<unsigned int>(x), static_cast<unsigned int>(std::min<int64_t>(y - y0, limit.y)),
                            static_cast<unsigned int>(std::min<int64_t>(z - z0, limit.z)));
            launch_kernel(kernel, grid, block, smem, stream, args..., static_cast<unsigned int>(z0),
                          static_cast<unsigned int>(y0));
        }
    }
}

/// The stream torch is currently using on @p device_index.
inline Stream current_stream(const int device_index) {
    return static_cast<Stream>(torch::stable::accelerator::getCurrentStream(device_index).nativeHandle());
}

} // namespace serron

#endif // SERRON_GPU_LAUNCH_H
