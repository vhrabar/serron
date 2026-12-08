#ifndef SERRON_GPU_GRID_CUH
#define SERRON_GPU_GRID_CUH

#include <gpu/utils/device_runtime.h>

#include <cstdint>

namespace serron {

/**
 * Calls @p body(z, y) for every (z, y) in [0, @p z_count) x [0, @p y_count) that this block covers.
 *
 * The host caps @c gridDim.y and @c gridDim.z at the device's limit (@ref fit_grid), so a block takes its own
 * @c blockIdx and then every @c gridDim further along each of the two axes. On a grid that was not capped, that is one
 * call.
 *
 * Every thread of the block reaches a barrier between two calls, so @p body may stage shared memory without the next
 * call overwriting what the last one still reads, and threads may return from @p body early once its own last barrier
 * is behind them. Every thread of the block must call this with the same arguments.
 *
 * @param z_count  Extent of the work along z
 * @param y_count  Extent of the work along y
 * @param body     Called as @c body(z, y) with both indices as @c int64_t.
 */
template <typename Body>
__device__ __forceinline__ void grid_stride_yz(const int64_t z_count, const int64_t y_count, Body&& body) {
    for (int64_t z = blockIdx.z; z < z_count; z += gridDim.z) {
        for (int64_t y = blockIdx.y; y < y_count; y += gridDim.y) {
            body(z, y);
            __syncthreads();
        }
    }
}

} // namespace serron

#endif // SERRON_GPU_GRID_CUH
