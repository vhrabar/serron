// SPDX-License-Identifier: BSD-3-Clause
// Portions derived from PyTorch (torch/headeronly/cuda/Atomic.h)
// Copyright (c) PyTorch contributors
// see THIRD_PARTY_NOTICES for full copyright and license text.
#ifndef SERRON_COMPAT_ATOMIC_CUH
#define SERRON_COMPAT_ATOMIC_CUH

#include <gpu/utils/device_runtime.h>

namespace serron {

/**
 * Atomic @c *address += val for the accumulators the backward kernels scatter into.
 *
 * Stands in for @c gpuAtomicAdd from torch/headeronly/cuda/Atomic.h, which first ships with torch 2.14; the
 * extension builds against 2.13. The gradient buffers hold @c acc_type of the element type, so only float and double
 * are scattered into: Half and BFloat16 accumulate in float and are converted once at the end. There is no 16-bit
 * overload.
 *
 * On AMD, @c atomicAdd has to work on fine-grained memory too, so where the hardware add does not (e.g. gfx90a,
 * gfx1100) it compiles to a compare-and-swap loop. @c unsafeAtomicAdd only has to work on coarse-grained memory, which
 * is what torch allocates, so it uses the hardware add wherever there is one, and that add may flush denormals. Where
 * there is none (double on gfx11 and gfx12, both types on gfx103x) it is still the loop.
 */
__device__ __forceinline__ void atomic_add(float* address, const float val) {
#if defined(__HIP__)
    unsafeAtomicAdd(address, val);
#else
    atomicAdd(address, val);
#endif
}

__device__ __forceinline__ void atomic_add(double* address, const double val) {
#if defined(__HIP__)
    unsafeAtomicAdd(address, val);
#else
    atomicAdd(address, val);
#endif
}

} // namespace serron

#endif // SERRON_COMPAT_ATOMIC_CUH
