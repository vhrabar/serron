cmake_minimum_required(VERSION 3.27)

# The oldest macOS torch ships Aarch64 wheels for
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")

if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDA_HOME})
        set(CMAKE_CUDA_COMPILER "$ENV{CUDA_HOME}/bin/nvcc" CACHE FILEPATH "" FORCE)
    else()
        find_program(_NVCC nvcc)
        if(_NVCC)
            set(CMAKE_CUDA_COMPILER "${_NVCC}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
endif()

# CXX is always enabled; CUDA only when the backend is requested.
project(serron LANGUAGES CXX)

# host: 23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(Python_FIND_VIRTUALENV FIRST)

# Interpreter only. csrc/ includes no Python.h and defines no PyInit_, so the libraries are plain
# shared objects that torch.ops.load_library dlopens; nothing needs the CPython headers or ABI.
find_package(Python REQUIRED COMPONENTS Interpreter)

# The GPU backends, each on by default when its compiler is found; cmake/cuda.cmake and cmake/rocm.cmake build them
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    set(_serron_cuda_default ON)
else()
    set(_serron_cuda_default OFF)
endif()
option(SERRON_CUDA "Build the CUDA backend (requires nvcc)" ${_serron_cuda_default})

set(SERRON_ROCM_ROOT "" CACHE PATH "ROCm install path; else ROCM_PATH, HIP_PATH or /opt/rocm")
# The compiler decides release: its install root also supplies the headers and device libraries.
if(SERRON_ROCM_ROOT)
    find_program(SERRON_HIPCC hipcc HINTS "${SERRON_ROCM_ROOT}/bin" NO_DEFAULT_PATH)
else()
    find_program(SERRON_HIPCC hipcc HINTS ENV ROCM_PATH ENV HIP_PATH PATHS /opt/rocm PATH_SUFFIXES bin)
endif()
if(SERRON_HIPCC AND UNIX)
    set(_serron_rocm_default ON)
else()
    set(_serron_rocm_default OFF)
endif()
option(SERRON_ROCM "Build the ROCm backend (requires hipcc)" ${_serron_rocm_default})

execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent.as_posix())"
        OUTPUT_VARIABLE TORCH_INSTALL_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(TORCH_LIB_DIR "${TORCH_INSTALL_PREFIX}/lib")
if(NOT EXISTS "${TORCH_LIB_DIR}")
    message(FATAL_ERROR "Could not locate torch lib dir at: ${TORCH_LIB_DIR}")
endif()

set(TORCH_INCLUDE_DIRS "${TORCH_INSTALL_PREFIX}/include")
find_library(SERRON_TORCH_CPU_LIBRARY torch_cpu PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.__version__.split('+')[0])"
        OUTPUT_VARIABLE SERRON_TORCH_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

# The extension uses only the torch stable ABI, so it loads on this torch release and every later one
set(SERRON_TORCH_TARGET "2.13" CACHE STRING "Minimum torch version to target, major.minor")

# TORCH_TARGET_VERSION is (major << 56) | (minor << 48);
string(REPLACE "." ";" _serron_target_parts "${SERRON_TORCH_TARGET}")
list(LENGTH _serron_target_parts _serron_target_len)
if(_serron_target_len LESS 2)
    message(FATAL_ERROR "SERRON_TORCH_TARGET must be major.minor, got '${SERRON_TORCH_TARGET}'")
endif()
list(GET _serron_target_parts 0 _serron_target_major)
list(GET _serron_target_parts 1 _serron_target_minor)
math(EXPR SERRON_TORCH_TARGET_HEX
        "(${_serron_target_major} << 56) | (${_serron_target_minor} << 48)" OUTPUT_FORMAT HEXADECIMAL)
message(STATUS "serron: stable ABI only, targeting torch ${SERRON_TORCH_TARGET} "
        "(TORCH_TARGET_VERSION=${SERRON_TORCH_TARGET_HEX}ULL)")

# What every compiled target shares; called right after a target is made, so these include directories come after
# the target's own.
function(serron_compile_settings target)
    # The nvcc flags torch's CMake config used to add to CMAKE_CUDA_FLAGS; the torch headers need relaxed constexpr.
    target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:SHELL:-Xcudafe --diag_suppress=cc_clobber_ignored,--diag_suppress=field_without_dll_interface,--diag_suppress=base_class_has_different_dll_interface,--diag_suppress=dll_interface_conflict_none_assumed,--diag_suppress=dll_interface_conflict_dllexport_assumed,--diag_suppress=bad_friend_decl>"
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-extended-lambda>
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--threads=${SERRON_CUDA_NVCC_THREADS}>
            $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Debug>>:-lineinfo>
            $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Debug>,$<BOOL:${CUDA_SANITIZE}>>:-G>
    )

    target_compile_definitions(${target} PRIVATE
            TORCH_STABLE_ONLY
            TORCH_TARGET_VERSION=${SERRON_TORCH_TARGET_HEX}ULL
    )

    if(MSVC)
        target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        )
    endif()

    target_include_directories(${target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc/compat
            ${TORCH_INCLUDE_DIRS}
    )
endfunction()

# _C holds the op schemas and the CPU kernels and links only torch_cpu/c10, so it loads on CPU-only torch.
# _C_cuda and _C_rocm hold the GPU kernels and are loaded on top of it only when torch has that backend.
add_library(_C SHARED
        torch-ext/torch_binding.cpp
        csrc/cpu/morphology/operators.cpp
        csrc/cpu/morphology/backward.cpp
)
serron_compile_settings(_C)
target_link_libraries(_C PRIVATE "${SERRON_TORCH_CPU_LIBRARY}")
set(_serron_targets _C)

# Headers are listed only so IDEs index them; they are not compiled on their own.
set(_serron_headers
        csrc/ops.h
        torch-ext/torch_binding.h
        csrc/morph_algorithm.h
        csrc/compat/acc_type.h
        csrc/compat/check.h
        csrc/compat/flatness.h
        csrc/compat/grain_size.h
        csrc/compat/registration.h
        csrc/cpu/utils/boundaries.h
        csrc/cpu/morphology/enums.h
        csrc/cpu/morphology/ops_policy.h
        csrc/cpu/morphology/separable.h
)
set_source_files_properties(${_serron_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(_C PRIVATE ${_serron_headers})

# The headers both GPU backends build; each backend adds its own runtime layer
set(_serron_gpu_headers
        csrc/compat/atomic.cuh
        csrc/gpu/utils/backend.h
        csrc/gpu/utils/border_mode.h
        csrc/gpu/utils/boundaries.cuh
        csrc/gpu/utils/declarations.h
        csrc/gpu/utils/device_runtime.h
        csrc/gpu/utils/launch.h
        csrc/gpu/utils/shuffle.cuh
        csrc/gpu/utils/smem.h
        csrc/gpu/morphology/algorithm.h
        csrc/gpu/morphology/arg_tap.h
        csrc/gpu/morphology/entry_points.h
        csrc/gpu/morphology/enums.h
        csrc/gpu/morphology/kernel_tables.h
        csrc/gpu/morphology/ops_policy.cuh
        csrc/gpu/morphology/scan.cuh
        csrc/gpu/morphology/separable.h
        csrc/gpu/morphology/thresholds.h
)

if(SERRON_CUDA)
    include(cmake/cuda.cmake)
else()
    message(STATUS "serron: building C++ only (no CUDA backend)")
endif()
if(SERRON_ROCM)
    include(cmake/rocm.cmake)
endif()

if(SERRON_CUDA)
    set(SERRON_WITH_CUDA_PY True)
else()
    set(SERRON_WITH_CUDA_PY False)
endif()
if(SERRON_ROCM)
    set(SERRON_WITH_ROCM_PY True)
else()
    set(SERRON_WITH_ROCM_PY False)
endif()
configure_file(cmake/_build_info.py.in "${CMAKE_CURRENT_BINARY_DIR}/_build_info.py" @ONLY)

foreach(_target IN LISTS _serron_targets)
    set_target_properties(${_target} PROPERTIES PREFIX "")

    if(APPLE)
        set_target_properties(${_target} PROPERTIES
                SUFFIX        ".so"
                BUILD_RPATH   "${TORCH_LIB_DIR}"
                INSTALL_RPATH "@loader_path/../torch/lib"
        )
    elseif(NOT WIN32)
        set_target_properties(${_target} PROPERTIES
                BUILD_RPATH   "${TORCH_LIB_DIR}"
                INSTALL_RPATH "$ORIGIN/../torch/lib"
        )
    endif()
endforeach()

# On Windows the .dll is a RUNTIME artifact, which would otherwise land in bin/ outside the package.
install(TARGETS ${_serron_targets} LIBRARY DESTINATION serron RUNTIME DESTINATION serron)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_info.py" DESTINATION serron)
