// The CUDA side of the kernel-builder build, whose kernels are compiled into the extension.

#include <gpu/utils/backend.h>
#include <gpu/utils/linked_kernels.h>

#include <cuda_runtime_api.h>

#include <compat/check.h>

namespace serron {

KernelHandle find_kernel(const Library library, const char* name) {
    cudaKernel_t kernel = nullptr;
    const cudaError_t result = cudaGetKernel(&kernel, linked_kernel(library, name));
    SERRON_CHECK(result == cudaSuccess, "serron: ", name, " (cudaGetKernel): ", cudaGetErrorString(result));
    return kernel;
}

} // namespace serron
