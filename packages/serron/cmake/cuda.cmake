# The CUDA backend: _C_cuda with its kernels embedded as fatbins.

if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
    set(_serron_cuda_archs 89-real 100-real 120-real 120-virtual)
else()
    set(_serron_cuda_archs 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES ${_serron_cuda_archs})
endif()

enable_language(CUDA)
# device: 20
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
set(SERRON_CUDA_NVCC_THREADS 1 CACHE STRING "nvcc --threads (per-.cu arch parallelism)")
# -lineinfo on Debug; full device debug (-G) only when explicitly sanitizing.
option(CUDA_SANITIZE "Build device code with -G for compute-sanitizer" OFF)
message(STATUS "serron: building with CUDA backend (arch ${CMAKE_CUDA_ARCHITECTURES})")

find_package(CUDAToolkit REQUIRED)
find_program(SERRON_BIN2C bin2c HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
set(_serron_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

set(_serron_fatbin_headers)
foreach(_kernels IN ITEMS forward backward)
    set(_fatbin_target _serron_${_kernels}_fatbin)
    add_library(${_fatbin_target} OBJECT csrc/gpu/morphology/${_kernels}_kernels.cu)
    set_target_properties(${_fatbin_target} PROPERTIES CUDA_FATBIN_COMPILATION ON)
    if(WIN32)
        target_compile_definitions(${_fatbin_target} PRIVATE C10_USING_CUSTOM_GENERATED_MACROS)
    endif()
    serron_compile_settings(${_fatbin_target})

    set(_header "${_serron_generated_dir}/${_kernels}_fatbin.h")
    add_custom_command(
            OUTPUT "${_header}"
            COMMAND "${CMAKE_COMMAND}"
                    -DBIN2C=${SERRON_BIN2C}
                    -DINPUT=$<TARGET_OBJECTS:${_fatbin_target}>
                    -DOUTPUT=${_header}
                    -DNAME=serron_${_kernels}_fatbin
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_fatbin.cmake"
            DEPENDS ${_fatbin_target} $<TARGET_OBJECTS:${_fatbin_target}>
                    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_fatbin.cmake"
            COMMENT "Embedding the ${_kernels} kernels fatbin"
            VERBATIM
    )
    list(APPEND _serron_fatbin_headers "${_header}")
endforeach()

add_library(_C_cuda SHARED
        csrc/gpu/bindings.cpp
        csrc/gpu/morphology/operators.cpp
        csrc/gpu/morphology/backward.cpp
        csrc/gpu/morphology/dispatch_info.cpp
        csrc/cuda/utils/backend.cpp
        csrc/cuda/utils/driver.cpp
        csrc/cuda/utils/images.cpp
        ${_serron_fatbin_headers}
)
target_include_directories(_C_cuda PRIVATE "${_serron_generated_dir}")
serron_compile_settings(_C_cuda)
target_include_directories(_C_cuda PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(_C_cuda PRIVATE "${SERRON_TORCH_CPU_LIBRARY}" ${CMAKE_DL_LIBS})

set(_serron_cuda_headers
        ${_serron_gpu_headers}
        csrc/cuda/utils/device_runtime.h
        csrc/cuda/utils/driver.h
        csrc/cuda/utils/shuffle.cuh
)
set_source_files_properties(${_serron_cuda_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(_C_cuda PRIVATE ${_serron_cuda_headers})

list(APPEND _serron_targets _C_cuda)
