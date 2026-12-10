#include <gpu/morphology/entry_points.h>
#include <gpu/utils/backend.h>

#include <cuda_runtime_api.h>

#include <compat/check.h>

#include <cstring>
#include <span>

namespace serron {

#define SERRON_DECLARE_ENTRY_POINT(member, name, Fn, scalar_t) extern "C" Fn<scalar_t> name;
#define SERRON_DECLARE_ENTRY_POINTS(Op, op, scalar_t, suffix)                                                          \
    SERRON_FORWARD_KERNELS(SERRON_DECLARE_ENTRY_POINT, op, scalar_t, suffix)                                           \
    SERRON_BACKWARD_KERNELS(SERRON_DECLARE_ENTRY_POINT, op, scalar_t, suffix)
#define SERRON_DECLARE_ENTRY_POINTS_FOR_DTYPE(scalar_t, suffix)                                                        \
    SERRON_FOR_EACH_OP(SERRON_DECLARE_ENTRY_POINTS, scalar_t, suffix)
SERRON_FOR_EACH_DTYPE(SERRON_DECLARE_ENTRY_POINTS_FOR_DTYPE)

namespace {

struct EntryPoint {
    const char* name;
    const void* stub;
};

#define SERRON_ENTRY_POINT_ROW(member, name, Fn, scalar_t) EntryPoint{#name, reinterpret_cast<const void*>(&name)},
#define SERRON_FORWARD_ROWS(Op, op, scalar_t, suffix)                                                                  \
    SERRON_FORWARD_KERNELS(SERRON_ENTRY_POINT_ROW, op, scalar_t, suffix)
#define SERRON_FORWARD_ROWS_FOR_DTYPE(scalar_t, suffix) SERRON_FOR_EACH_OP(SERRON_FORWARD_ROWS, scalar_t, suffix)
#define SERRON_BACKWARD_ROWS(Op, op, scalar_t, suffix)                                                                 \
    SERRON_BACKWARD_KERNELS(SERRON_ENTRY_POINT_ROW, op, scalar_t, suffix)
#define SERRON_BACKWARD_ROWS_FOR_DTYPE(scalar_t, suffix) SERRON_FOR_EACH_OP(SERRON_BACKWARD_ROWS, scalar_t, suffix)

const EntryPoint kForward[] = {SERRON_FOR_EACH_DTYPE(SERRON_FORWARD_ROWS_FOR_DTYPE)};
const EntryPoint kBackward[] = {SERRON_FOR_EACH_DTYPE(SERRON_BACKWARD_ROWS_FOR_DTYPE)};

std::span<const EntryPoint> forward_entries{kForward};
std::span<const EntryPoint> backward_entries{kBackward};

} // namespace

Library kernel_library(const KernelFile file) {
    switch (file) {
    case KernelFile::kForward:
        return &forward_entries;
    case KernelFile::kBackward:
        return &backward_entries;
    }
    SERRON_CHECK(false, "serron: unknown kernel file ", static_cast<int>(file));
    return nullptr;
}

KernelHandle find_kernel(const Library library, const char* name) {
    for (const EntryPoint& entry : *static_cast<const std::span<const EntryPoint>*>(library)) {
        if (std::strcmp(entry.name, name) == 0) {
            cudaKernel_t kernel = nullptr;
            const cudaError_t result = cudaGetKernel(&kernel, entry.stub);
            SERRON_CHECK(result == cudaSuccess, "serron: ", name, " (cudaGetKernel): ", cudaGetErrorString(result));
            return kernel;
        }
    }
    SERRON_CHECK(false, "serron: no kernel named ", name);
    return nullptr;
}

} // namespace serron
