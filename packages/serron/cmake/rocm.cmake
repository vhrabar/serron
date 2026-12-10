# The ROCm backend: _C_rocm with its hipcc-built kernel images embedded.

if(NOT SERRON_HIPCC)
    message(FATAL_ERROR "serron: SERRON_ROCM is ON but hipcc was not found.")
endif()
# ROCm kernels are built for common archs + portable AMD GCN SPIR-V
set(SERRON_ROCM_ARCHS "gfx90a;gfx942;gfx950;gfx1100;gfx1201" CACHE STRING
        "GPU architectures to build native ROCm kernel images for; the portable image covers the rest")
# One code object per GPU family, for the architectures that have no native image
set(SERRON_ROCM_GENERIC_ARCHS "gfx10-3-generic;gfx11-generic;gfx12-generic" CACHE STRING
        "Generic family targets to build ROCm kernel images for, between the native and the portable image")
get_filename_component(_serron_hipcc_real "${SERRON_HIPCC}" REALPATH)
get_filename_component(_serron_hipcc_bin "${_serron_hipcc_real}" DIRECTORY)
get_filename_component(_serron_hipcc_prefix "${_serron_hipcc_bin}" DIRECTORY)
find_path(SERRON_HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS "${_serron_hipcc_prefix}" PATH_SUFFIXES include
        NO_DEFAULT_PATH)
if(NOT SERRON_HIP_INCLUDE_DIR)
    message(FATAL_ERROR "serron: SERRON_ROCM is ON but hip/hip_runtime_api.h was not found next to ${SERRON_HIPCC}!")
endif()
message(STATUS "serron: building the ROCm backend (HIP headers in ${SERRON_HIP_INCLUDE_DIR})")
set(SERRON_HIPCC_ROOT "${_serron_hipcc_prefix}")
execute_process(COMMAND "${SERRON_HIPCC}" "--rocm-path=${SERRON_HIPCC_ROOT}" --version
        OUTPUT_VARIABLE _serron_hipcc_version OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
string(REGEX MATCH "[^\n]*clang version[^\n]*" _serron_hipcc_version "${_serron_hipcc_version}")

find_path(SERRON_ROCM_DEVICE_LIBS ocml.bc HINTS "${SERRON_HIPCC_ROOT}" NO_DEFAULT_PATH
        PATH_SUFFIXES amdgcn/bitcode lib/amdgcn/bitcode lib/llvm/amdgcn/bitcode)
set(SERRON_HIPCC_FLAGS "--rocm-path=${SERRON_HIPCC_ROOT}")
if(SERRON_ROCM_DEVICE_LIBS)
    list(APPEND SERRON_HIPCC_FLAGS "--rocm-device-lib-path=${SERRON_ROCM_DEVICE_LIBS}")
endif()
set(_serron_image_summary ${SERRON_ROCM_ARCHS} ${SERRON_ROCM_GENERIC_ARCHS} "AMD GCN SPIR-V")
list(JOIN _serron_image_summary ", " _serron_image_summary)
message(STATUS "serron: ROCm kernel images built by ${SERRON_HIPCC} (${_serron_hipcc_version}) for ${_serron_image_summary}")

add_library(_C_rocm SHARED
        csrc/gpu/bindings.cpp
        csrc/gpu/morphology/operators.cpp
        csrc/gpu/morphology/backward.cpp
        csrc/gpu/morphology/dispatch_info.cpp
        csrc/rocm/bindings.cpp
        csrc/rocm/utils/backend.cpp
        csrc/rocm/utils/modules.cpp
        csrc/rocm/utils/runtime.cpp
)
target_include_directories(_C_rocm PRIVATE "${SERRON_HIP_INCLUDE_DIR}")
serron_compile_settings(_C_rocm)
target_link_libraries(_C_rocm PRIVATE "${SERRON_TORCH_CPU_LIBRARY}" ${CMAKE_DL_LIBS})

# Per kernel file: one code object per architecture, one per GPU family and one portable image
set(_serron_image_targets ${SERRON_ROCM_ARCHS} ${SERRON_ROCM_GENERIC_ARCHS} amdgcnspirv)
set(_serron_image_dir "${CMAKE_CURRENT_BINARY_DIR}/rocm_images")
set(_serron_image_includes "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc" "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc/compat")
foreach(_dir IN LISTS TORCH_INCLUDE_DIRS)
    list(APPEND _serron_image_includes "-I${_dir}")
endforeach()
set(_serron_rocm_images)
foreach(_kernels IN ITEMS forward backward)
    set(_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/gpu/morphology/${_kernels}_kernels.cu")
    foreach(_target IN LISTS _serron_image_targets)
        set(_image "${_serron_image_dir}/${_kernels}_${_target}.img")
        add_custom_command(
                OUTPUT "${_image}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${_serron_image_dir}"
                COMMAND "${SERRON_HIPCC}" ${SERRON_HIPCC_FLAGS} -x hip -std=c++20 "--offload-arch=${_target}"
                        -DTORCH_STABLE_ONLY -DTORCH_TARGET_VERSION=${SERRON_TORCH_TARGET_HEX}ULL
                        ${_serron_image_includes} -M -MT "${_image}" -MF "${_image}.d" "${_source}"
                COMMAND "${SERRON_HIPCC}" ${SERRON_HIPCC_FLAGS} -x hip -O3 -std=c++20
                        "--offload-arch=${_target}" --offload-device-only -c
                        -DTORCH_STABLE_ONLY -DTORCH_TARGET_VERSION=${SERRON_TORCH_TARGET_HEX}ULL
                        ${_serron_image_includes} -o "${_image}" "${_source}"
                DEPFILE "${_image}.d"
                DEPENDS "${_source}"
                COMMENT "Building the ${_kernels} kernels for ${_target}"
                VERBATIM
        )
        list(APPEND _serron_rocm_images "${_image}")
    endforeach()
endforeach()
add_custom_target(_serron_rocm_images ALL DEPENDS ${_serron_rocm_images})

# Pull every image into the library with .incbin, so it ships as one file
enable_language(ASM)
string(REPLACE ";" "," _serron_image_target_list "${_serron_image_targets}")
target_sources(_C_rocm PRIVATE csrc/rocm/utils/images.cpp csrc/rocm/utils/kernel_images.S)
set_source_files_properties(csrc/rocm/utils/kernel_images.S PROPERTIES
        COMPILE_DEFINITIONS "SERRON_IMAGE_TARGETS=${_serron_image_target_list}"
        INCLUDE_DIRECTORIES "${_serron_image_dir}"
        # The images are read at assembly time, so a rebuilt image has to reassemble this file too.
        OBJECT_DEPENDS "${_serron_rocm_images}")
add_dependencies(_C_rocm _serron_rocm_images)

set(_serron_rocm_headers
        ${_serron_gpu_headers}
        csrc/rocm/utils/device_runtime.hip.h
        csrc/rocm/utils/images.h
        csrc/rocm/utils/runtime.hip.h
        csrc/rocm/utils/shuffle.hip.h
)
set_source_files_properties(${_serron_rocm_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(_C_rocm PRIVATE ${_serron_rocm_headers})

list(APPEND _serron_targets _C_rocm)
