// The HIP runtime's side of gpu/utils/backend.h that does not depend on how the kernels are built in.

#include <gpu/utils/backend.h>
#include <rocm/utils/runtime.hip.h>

#include <array>
#include <cstdint>
#include <mutex>

namespace serron {

ContextGuard::ContextGuard(const int device_index) {
    rocm::check_device(device_index);
    // HIP keeps a current device per thread and no separate context, so this only has to make the right device current.
    const rocm::Runtime& hip = rocm::runtime();
    int current = 0;
    rocm::check_hip(hip.hipGetDevice(&current), "hipGetDevice");
    previous_ = reinterpret_cast<void*>(static_cast<std::intptr_t>(current));
    if (current != device_index) {
        rocm::check_hip(hip.hipSetDevice(device_index), "hipSetDevice");
        restore_ = true;
    }
}

ContextGuard::~ContextGuard() {
    if (restore_) {
        static_cast<void>(rocm::runtime().hipSetDevice(static_cast<int>(reinterpret_cast<std::intptr_t>(previous_))));
    }
}

size_t smem_budget() {
    const rocm::Runtime& hip = rocm::runtime();
    int device = 0;
    rocm::check_hip(hip.hipGetDevice(&device), "hipGetDevice");
    static size_t cached[rocm::kMaxDevices] = {};
    rocm::check_device(device);
    if (cached[device] == 0) {
        int bytes = 0;
        rocm::check_hip(hip.hipDeviceGetAttribute(&bytes, hipDeviceAttributeMaxSharedMemoryPerBlock, device),
                        "shared-memory attribute query");
        cached[device] = static_cast<size_t>(bytes);
    }
    return cached[device];
}

Dim3 max_grid() {
    const rocm::Runtime& hip = rocm::runtime();
    const int device = rocm::current_device();
    // Read once per device. Another thread sees the three limits only once all are stored; if a query throws, the next
    // call tries again.
    static std::array<std::once_flag, rocm::kMaxDevices> once;
    static std::array<Dim3, rocm::kMaxDevices> cached;
    std::call_once(once[device], [&hip, device] {
        constexpr std::array<hipDeviceAttribute_t, 3> attributes = {
            hipDeviceAttributeMaxGridDimX, hipDeviceAttributeMaxGridDimY, hipDeviceAttributeMaxGridDimZ};
        std::array<unsigned int, 3> limit{};
        for (size_t axis = 0; axis < attributes.size(); ++axis) {
            int value = 0;
            rocm::check_hip(hip.hipDeviceGetAttribute(&value, attributes[axis], device), "grid-size attribute query");
            limit[axis] = static_cast<unsigned int>(value);
        }
        cached[device] = {limit[0], limit[1], limit[2]};
    });
    return cached[device];
}

bool set_max_dynamic_smem(KernelHandle /*kernel*/, const size_t bytes) {
    // A launch can ask for dynamic shared memory up to the device limit with nothing to opt in to.
    return bytes <= smem_budget();
}

void copy_to_host_async(void* host, const void* device, const size_t bytes, const Stream stream, const char* what) {
    rocm::check_hip(
        rocm::runtime().hipMemcpyDtoHAsync(host, const_cast<void*>(device), bytes, static_cast<hipStream_t>(stream)),
        what);
}

void synchronize(const Stream stream, const char* what) {
    rocm::check_hip(rocm::runtime().hipStreamSynchronize(static_cast<hipStream_t>(stream)), what);
}

} // namespace serron
