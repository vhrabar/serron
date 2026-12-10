#ifndef SERRON_GPU_LINKED_KERNELS_H
#define SERRON_GPU_LINKED_KERNELS_H

#include <gpu/utils/backend.h>

namespace serron {

/**
 * The host-side handle of the kernel called @p name in @p library, for builds that compile the kernels into the
 * extension (kernel-builder) instead of embedding images.
 *
 * In those builds @ref kernel_library returns a table of every entry point of the file, and the backend turns the
 * handle found here into what it launches.
 *
 * @throws std::runtime_error  if the table has no such kernel.
 */
const void* linked_kernel(Library library, const char* name);

} // namespace serron

#endif // SERRON_GPU_LINKED_KERNELS_H
