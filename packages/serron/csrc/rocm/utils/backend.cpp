// The HIP runtime's side of gpu/utils/backend.h.

#include <gpu/utils/backend.h>
#include <rocm/utils/images.h>
#include <rocm/utils/runtime.hip.h>

#include <compat/check.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace serron {

namespace {

constexpr int kMaxDevices = 64;

constexpr std::string_view kPortableTarget = "amdgcnspirv";

/// LLVM's generic targets and the architectures each runs on
struct Family {
    std::string_view target;
    std::string_view members;
};

constexpr Family kFamilies[] = {
    {.target = "gfx9-generic", .members = "gfx900 gfx902 gfx904 gfx906 gfx909 gfx90c"},
    {.target = "gfx9-4-generic", .members = "gfx942 gfx950"},
    {.target = "gfx10-1-generic", .members = "gfx1010 gfx1011 gfx1012 gfx1013"},
    {.target = "gfx10-3-generic", .members = "gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036"},
    {.target = "gfx11-generic", .members = "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1154"},
    {.target = "gfx11-7-generic", .members = "gfx1170 gfx1171 gfx1172"},
    {.target = "gfx12-generic", .members = "gfx1200 gfx1201"},
    {.target = "gfx12-5-generic", .members = "gfx1250 gfx1251"},
    {.target = "gfx13-generic", .members = "gfx1310"},
};

/// The generic target whose code object runs on @p architecture, or empty if LLVM has none for it.
std::string_view family_target(const std::string_view architecture) {
    for (const auto& [target, members] : kFamilies) {
        for (const auto member : std::views::split(members, ' ')) {
            if (std::string_view(member.begin(), member.end()) == architecture) {
                return target;
            }
        }
    }
    return {};
}

/// The architecture of device @p index without its feature flags
std::string device_architecture(const rocm::Runtime& hip, const int index) {
    hipDeviceProp_tR0600 properties{};
    rocm::check_hip(hip.hipGetDevicePropertiesR0600(&properties, index), "hipGetDeviceProperties");
    const std::string architecture(properties.gcnArchName);
    return architecture.substr(0, architecture.find(':'));
}

bool force_portable() {
    const char* value = std::getenv("SERRON_ROCM_FORCE_SPIRV");
    return value != nullptr && *value != '\0' && std::string_view(value) != "0";
}

/// "7.15.26333" for the runtime's version number, which is major * 10000000 + minor * 100000 + patch.
std::string runtime_version(const rocm::Runtime& hip) {
    int version = 0;
    if (hip.hipRuntimeGetVersion(&version) != hipSuccess) {
        return "unknown";
    }
    return std::to_string(version / 10000000) + "." + std::to_string(version / 100000 % 100) + "." +
           std::to_string(version % 100000);
}

void check_device(const int device) {
    SERRON_CHECK(device >= 0 && device < kMaxDevices, "serron: device index ", device, " out of range");
}

/// The device current on this thread. The ops make theirs current with ContextGuard before they look up or launch.
int current_device() {
    int device = 0;
    rocm::check_hip(rocm::runtime().hipGetDevice(&device), "hipGetDevice");
    check_device(device);
    return device;
}

/// The image of @p file for a GPU of @p architecture: its own code object, then its family's, then the portable image.
const rocm::EmbeddedImage* choose_image(const KernelFile file, const std::string& architecture) {
    const bool portable_only = force_portable();
    const std::span<const rocm::EmbeddedImage> images = rocm::embedded_images(file);
    for (const std::string_view target :
         {std::string_view(architecture), family_target(architecture), kPortableTarget}) {
        if (target.empty() || (portable_only && target != kPortableTarget)) {
            continue;
        }
        const auto image = std::ranges::find(
            images, target, [](const rocm::EmbeddedImage& each) { return std::string_view(each.target); });
        if (image != images.end()) {
            return &*image;
        }
    }
    SERRON_CHECK(false, "serron: this build has no ROCm kernel image for ", architecture);
    return nullptr;
}

/// Loads @p image of @p file on @p device; the error names the device, its architecture and the runtime.
hipModule_t load_on(const KernelFile file, const rocm::EmbeddedImage& image, const int device) {
    const std::string what =
        std::string(file == KernelFile::kForward ? "forward" : "backward") + " (" + image.target + " image)";
    // hipModuleLoadData loads onto the current device.
    const ContextGuard guard(device);
    try {
        return static_cast<hipModule_t>(rocm::load_module(image.data(), what.c_str()));
    } catch (const std::exception& error) {
        const rocm::Runtime& hip = rocm::runtime();
        SERRON_CHECK(false, error.what(), "; device ", device, ", GPU architecture ", device_architecture(hip, device),
                     ", HIP runtime ", runtime_version(hip),
                     ". SERRON_ROCM_FORCE_SPIRV=1 loads the portable image instead.");
        throw;
    }
}

struct DeviceKernel;

/**
 * The kernels of one file on every device.
 *
 * A HIP module and the functions found in it belong to the device that was current when it was loaded, so each device
 * gets its own, loaded from the image chosen for that device's architecture the first time the file is used there. The
 * shared code keeps a pointer to this as its Library and one DeviceKernel per name as its KernelHandle, so its kernel
 * tables serve every device.
 */
class DeviceModules {
  public:
    explicit DeviceModules(const KernelFile file) : file_(file) {}

    /// The image for @p device, chosen on first use and kept.
    const rocm::EmbeddedImage& image(const int device) {
        if (const rocm::EmbeddedImage* chosen = images_[device].load(std::memory_order_acquire)) {
            return *chosen;
        }
        const std::lock_guard<std::mutex> lock(mutex_);
        const rocm::EmbeddedImage* chosen = images_[device].load(std::memory_order_relaxed);
        if (chosen == nullptr) {
            chosen = choose_image(file_, device_architecture(rocm::runtime(), device));
            images_[device].store(chosen, std::memory_order_release);
        }
        return *chosen;
    }

    /// The module for @p device, loaded on first use and kept for the life of the process.
    hipModule_t module(const int device) {
        if (const hipModule_t loaded = modules_[device].load(std::memory_order_acquire)) {
            return loaded;
        }
        const rocm::EmbeddedImage& chosen = image(device);
        const std::lock_guard<std::mutex> lock(mutex_);
        hipModule_t loaded = modules_[device].load(std::memory_order_relaxed);
        if (loaded == nullptr) {
            loaded = load_on(file_, chosen, device);
            modules_[device].store(loaded, std::memory_order_release);
        }
        return loaded;
    }

    /// The kernel called @p name: one object per name for the life of the process.
    DeviceKernel& kernel(const char* name);

  private:
    KernelFile file_;
    /// Held only while choosing an image, loading a module or adding a kernel; finding one already there takes no lock.
    std::mutex mutex_;
    std::array<std::atomic<const rocm::EmbeddedImage*>, kMaxDevices> images_{};
    std::array<std::atomic<hipModule_t>, kMaxDevices> modules_{};
    std::unordered_map<std::string, std::unique_ptr<DeviceKernel>> kernels_;
};

/// One kernel, with its function on each device it has been looked up on.
struct DeviceKernel {
    DeviceKernel(DeviceModules& modules_, std::string name_) : modules(modules_), name(std::move(name_)) {}

    /// The function on @p device, looked up in that device's module on first use. Two threads may both look it up the
    /// first time; they find the same function.
    hipFunction_t on(const int device) {
        hipFunction_t function = functions[device].load(std::memory_order_acquire);
        if (function == nullptr) {
            rocm::check_hip(rocm::runtime().hipModuleGetFunction(&function, modules.module(device), name.c_str()),
                            name.c_str());
            functions[device].store(function, std::memory_order_release);
        }
        return function;
    }

    DeviceModules& modules;
    std::string name;
    std::array<std::atomic<hipFunction_t>, kMaxDevices> functions{};
};

DeviceKernel& DeviceModules::kernel(const char* name) {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<DeviceKernel>& slot = kernels_[name];
    if (slot == nullptr) {
        slot = std::make_unique<DeviceKernel>(*this, name);
    }
    return *slot;
}

/// The modules of @p file. Never destroyed, so a thread still launching while the process exits finds them intact.
DeviceModules& device_modules(const KernelFile file) {
    static DeviceModules& forward = *new DeviceModules(KernelFile::kForward);
    static DeviceModules& backward = *new DeviceModules(KernelFile::kBackward);
    switch (file) {
    case KernelFile::kForward:
        return forward;
    case KernelFile::kBackward:
        return backward;
    }
    SERRON_CHECK(false, "serron: unknown kernel file ", static_cast<int>(file));
    return forward;
}

} // namespace

ContextGuard::ContextGuard(const int device_index) {
    check_device(device_index);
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

Library kernel_library(const KernelFile file) {
    DeviceModules& modules = device_modules(file);
    // Loaded on the current device now, so an image the runtime rejects fails here; other devices load theirs when a
    // kernel of the file first runs there.
    static_cast<void>(modules.module(current_device()));
    return &modules;
}

KernelHandle find_kernel(const Library library, const char* name) {
    DeviceKernel& kernel = static_cast<DeviceModules*>(library)->kernel(name);
    // Looked up on the current device now, so a name the image lacks fails here rather than at the first launch.
    static_cast<void>(kernel.on(current_device()));
    return &kernel;
}

void launch_kernel_raw(const KernelHandle kernel, const Dim3 grid, const Dim3 block, const size_t smem,
                       const Stream stream, void** args) {
    const hipFunction_t function = static_cast<DeviceKernel*>(kernel)->on(current_device());
    rocm::check_hip(rocm::runtime().hipModuleLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                                          static_cast<unsigned int>(smem),
                                                          static_cast<hipStream_t>(stream), args, nullptr),
                    "HIP kernel launch");
}

size_t smem_budget() {
    const rocm::Runtime& hip = rocm::runtime();
    int device = 0;
    rocm::check_hip(hip.hipGetDevice(&device), "hipGetDevice");
    static size_t cached[kMaxDevices] = {};
    check_device(device);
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
    const int device = current_device();
    // Read once per device. Another thread sees the three limits only once all are stored; if a query throws, the next
    // call tries again.
    static std::array<std::once_flag, kMaxDevices> once;
    static std::array<Dim3, kMaxDevices> cached;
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

namespace rocm {

const char* selected_image_target(const KernelFile file, const int device) {
    check_device(device);
    return device_modules(file).image(device).target;
}

} // namespace rocm

} // namespace serron
