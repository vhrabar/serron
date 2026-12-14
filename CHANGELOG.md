# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.3] - 2026-12-14

### Added

- Wheels for macOS on Apple Silicon (macOS 14 or newer), with the CPU kernels. The CPU tests run on macOS in CI (#119).
- An op on an MPS tensor raises `NotImplementedError` saying Serron has no MPS backend and to move the tensors to the CPU, instead of the dispatcher's generic "could not run" error (#119).

## [0.6.2] - 2026-12-10

### Added

- AMD GPUs without a native kernel image load their family's generic image (`gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`) instead of compiling the portable SPIR-V one. Radeon RX 6000, 7000 and 9000 cards and Ryzen APU graphics outside the five native architectures skip the SPIR-V compile, which takes about a second per kernel file the first time on a machine. `SERRON_ROCM_GENERIC_ARCHS` sets the family targets; the default adds about 170 KiB to the wheel (#104).
- The `selected_image_target` op (`serron._algorithms.selected_image_target`) reports which kernel image the ROCm backend loads on a GPU (#104).
- Builds as nix-kernel, made with kernel-builder from `packages/serron/build.toml`: a CPU variant, CUDA 12.6, 13.0 and 13.2 variants and ROCm 7.1 to 10.2 variants, all against the torch 2.13 stable ABI. Each variant links its kernels into the extension instead of loading embedded images, registers only its own backend's kernels, and ships `LICENSE.txt` and `THIRD_PARTY_NOTICES.txt`. (#49).
- The install guide and READMEs document a driver bug on gfx1036 iGPUs (Ryzen 7000 and 9000 desktop graphics) that can lose a kernel's results, and that `AMD_OPT_FLUSH=0` avoids it ([ROCm/rocm-systems#13469](https://github.com/ROCm/rocm-systems/issues/13469)).

### Changed

- The CMake build is split in three: `CMakeLists.txt` finds the compilers and holds the `SERRON_CUDA` and `SERRON_ROCM` switches, and `cmake/cuda.cmake` and `cmake/rocm.cmake` build each backend. The build commands and the CPU and CUDA libraries are unchanged.
- The ROCm kernel images and the tables that list them are built by an assembly file, `csrc/rocm/utils/kernel_images.S`, instead of a C++ file that CMake generated. The embedded images are unchanged.
- Each AMD GPU loads the kernel image for its own architecture, and its own copy of the kernels, the first time an op runs on it. A machine with different AMD GPUs used to load the portable SPIR-V image on all of them (#107).
- The ROCm backward pass uses the hardware float atomic add (`unsafeAtomicAdd`) wherever the GPU has one, instead of the compare-and-swap loop `atomicAdd` compiles to on gfx90a and gfx1100. It is correct on the coarse-grained memory torch allocates, and may flush denormal gradients to zero; double on gfx11 and gfx12 and both types on gfx103x still use the loop (#99).
- The ROCm backend loads the HIP runtime once, without taking a lock on every call (#107).
- The op bindings moved to `torch-ext/torch_binding.cpp`, shared by the CMake and kernel-builder builds, and the Python package takes its op namespace from the kernel-builder `_ops` module when there is one (#49).

### Removed

- The `SERRON_STABLE_ABI` CMake option. serron is only built against the torch stable ABI, as the wheels already were, so `-DSERRON_STABLE_ABI=OFF` no longer builds against the full torch C++ API; CMake ignores it with an unused-variable warning.

### Fixed

- Inputs with more than 65535 images (`N*C`), or with images more than 65535 pixels high or wide, run with every algorithm. The tiled and separable kernels put the images, and the rows or columns of an image, on the launch grid's y and z, which CUDA caps at 65535, so on NVIDIA GPUs the launch failed with `invalid argument`. A grid over the device's limit is now split into launches the device accepts; inputs under the limit launch one grid, as before (#106).

## [0.6.1] - 2026-11-29

### Added

- Documentation on Read the Docs at https://serron.readthedocs.io/: install, usage, tuning, implementation and
    building guides, and an API reference generated from the docstrings.(#90).

### Fixed

- The docstrings of the morphology operators, the structuring-element builders, `BorderMode` and the learnable layers
    give shapes, the kernel layout, the anchor tap, gradient behaviour and the errors raised. `opening`, `closing` and
    `gradient` no longer say they return a top-hat tensor, and the layers document their constructor parameters (#90).
- The README described `BorderMode.CONSTANT` as padding with a constant. Out-of-image taps are left out of the window,
    as if the image were padded with `+inf` for an erosion and `-inf` for a dilation; the behaviour is unchanged (#90).
- Building from source on Windows ARM64 no longer fails in `uv sync`: the lock had leaked resolved PyPI packages such as
    `numpy` and `markupsafe` from AMD's ROCm index, which has no Windows ARM64 wheels. That index is now declared
    explicit, so only packages pinned to it resolve from it.

## [0.6.0] - 2026-11-20

### Added

- ROCm backend for AMD GPUs on Linux x86_64 (#67). The wheel carries a second library, `_C_rocm`, which serron loads
    instead of `_C_cuda` when the installed torch is a ROCm 10 build. The kernels are built
    when the wheel is built, not on the user's machine: one native image per architecture (`gfx90a`, `gfx942`,
    `gfx950`, `gfx1100`, `gfx1201`) and one portable SPIR-V image for every other GPU (#72). The library links no HIP
    runtime and uses the one torch already loaded (#73, #74).
- `SERRON_ROCM_FORCE_SPIRV=1` makes the ROCm backend use the portable image where a native one exists (#72).
- Calibration fingerprints and shipped seeds accept AMD architectures (`gfx942`, ...) next to CUDA compute
    capabilities, so the two cannot share a cache entry. CUDA fingerprints are unchanged (#74).
- Building from source builds the ROCm library whenever `hipcc` is found (`SERRON_ROCM_ROOT`, `ROCM_PATH`,
    `HIP_PATH` or `PATH`), the way the CUDA one needs `nvcc`. Use ROCm 10.0's compiler, which must not be newer than
    the runtime that loads the portable image. `-DSERRON_ROCM=OFF` skips it, `SERRON_ROCM_ARCHS` sets the native
    architecture list (#73).
- `rocm-gfx90a`, `rocm-gfx942`, `rocm-gfx950`, `rocm-gfx1036`, `rocm-gfx1100` and `rocm-gfx1201` dependency groups pull
    torch's ROCm 10.0 wheels.
- CI builds the ROCm library and checks its linkage and embedded kernel images on every change, and the release
    workflow builds it into the Linux x86_64 wheel (#73, #75).

### Changed

- The separable scans no longer assume a warp of 32 lanes, so they also run on wave64 GPUs (checked on an MI300X).
- The kernel sources moved to `csrc/gpu`, shared by the CUDA and ROCm builds, and the host launch code sits behind a
    common driver layer (#69, #71). The CUDA behaviour is unchanged.

## [0.5.2] - 2026-11-13

### Added

- `serron.calibrate()` measures, per GPU, dtype and pass (forward or backward), the window length from which the
    separable path beats the 2-D kernels, applies it and saves it under `$SERRON_CACHE_DIR` (default
    `~/.cache/serron`). Saved results load on the first CUDA op of a later process; `SERRON_AUTOTUNE=0` skips that
    and `SERRON_SEPARABLE_MIN_K` still overrides everything (#66).
- Measured separable thresholds ship with the library, keyed by compute capability, so a GPU someone has already
    calibrated starts out with the right algorithm instead of the one-size default. Compute capability 12.0 (RTX 50
    series) is included. A calibration saved on the machine overrides them key by key, `SERRON_SEPARABLE_MIN_K`
    overrides both, and `SERRON_AUTOTUNE=0` ignores them. `python -m benchmarks.make_seed_table` records another
    architecture, and `--check` tells whether the shipped values still hold (#66).
- `serron.autotune(shapes=[...])` times every feasible algorithm on given input shapes and remembers the winner per
    problem, used only where it beats the built-in choice by 5%. `SERRON_AUTOTUNE=1` does the same lazily, the first
    time a problem is seen; it is off by default. Nothing is tuned during CUDA graph capture or for inputs of up to 65536
    elements (#66).
- The compiled ops take an `algo` argument to force the element-wise, tiled or separable kernels, and raise when the
    forced one cannot run on the problem (#66).

### Fixed

- The float16 and bfloat16 backward of `erode` / `dilate` accumulates gradients in float and rounds once at the end,
     instead of using half atomics, which made it 8-60x slower than float32 (#77).

## [0.5.1] - 2026-10-19

### Added

- Windows on ARM (`win_arm64`) wheels, built with CUDA 13.4 against NVIDIA's `+cu134` torch from
    `https://pypi.nvidia.com/nvtorch_oot/`. Builds on Windows on ARM default to the
    `89-real;100-real;120-real;120-virtual` arch list.

### Changed

- The build no longer calls `find_package(Torch)`. It only needs torch's headers and `torch_cpu`, and torch's
    CMake config runs the legacy FindCUDA, which looks for `cudart` under `lib/x64` only and so fails against an
    arm64 CUDA toolkit.

## [0.5.0] - 2026-10-11

### Fixed

- A wheel no longer fails to import on a torch minor other than the one it was built against. Installing serron
    built for torch 2.13 next to torch 2.14 raised
    `undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb`, because the torch C++ ABI is not
    stable across minor releases and the metadata could only paper over it with an upper bound (#47).
- The CUDA extension builds against torch 2.13, the declared floor. It included
    `torch/headeronly/cuda/Atomic.h`, which first ships with torch 2.14; `csrc/compat/atomic.cuh` now provides the
    atomic add for the four dtypes (#48).
- Windows builds link torch's import library (`torch_cpu.lib`) instead of trying to link `torch_cpu.dll` (#48).

### Changed

- The CUDA kernels no longer pin a CUDA major: one wheel loads next to a torch built against CUDA 12 or CUDA 13.
    `_C_cuda` links neither `libcudart` nor `libcuda`; the kernels are embedded as fatbins, looked up by name and
    launched through the CUDA driver API, which is opened at runtime. The requirement moves from a CUDA 13 torch
    to an NVIDIA driver supporting CUDA 12.0 or newer (R525 / 525.60.13 on Linux, 528.33 on Windows), and the
    release wheels are built with CUDA 12.9 (#48).
- The compiled extensions are built against PyTorch's stable C++ ABI (`torch/csrc/stable`, `torch/headeronly`)
    rather than `at::` / `c10::` / `TORCH_LIBRARY`, so one wheel loads on torch 2.13 and every later release.
    The requirement is now `torch>=2.13` with no upper bound, where it was `torch>=2.14,<2.15`. Neither library
    has an undefined `c10::`, `at::` or `torch::` symbol any more, and `_C_cuda` no longer links `libc10_cuda`
    or `libtorch_cuda` at all. 2.13 is the floor because `Stream::nativeHandle()`, the only way to reach a
    `cudaStream_t` through the stable accelerator API, is gated there; the CPU library alone would compile
    against 2.10 (#47).
- Operator registration moved to `STABLE_TORCH_LIBRARY` / `STABLE_TORCH_LIBRARY_IMPL` with `TORCH_BOX`, which
    `TORCH_LIBRARY_IMPL` cannot express once the operators take a `torch::stable::Tensor`. Tensor handling,
    dtype dispatch (`THO_DISPATCH_V2`), `parallel_for`, the device guard, the stream handle and the atomics moved
    with it; `acc_type`, the parallel grain size, the kernel launch check and the structuring-element flatness
    scan have no stable equivalent and are now carried in `csrc/compat/` (#47).
- Autocast is registered from Python with `torch.library.register_autocast` instead of by C++ `Autocast` /
    `AutocastCPU` kernels, because the stable ABI has no equivalent of `at::autocast`. It casts to a dtype fixed
    at registration where the C++ kernels derived one per call with `at::autocast::promote_type`, so float32
    inputs now run in the lower-precision dtype — float16 on CUDA, bfloat16 on CPU — where before they stayed in
    float32, and the dtype is the registered one rather than the one the enclosing `torch.autocast` asks for.
    float64 is still left alone, and nothing changes outside `torch.autocast` (#47).
- One wheel per platform replaces one per CPython version: the compiled libraries use no CPython API, so the
    wheels are tagged `py3-none-<platform>` and the release builds a single interpreter per OS and architecture
    (#47).
- Building the CUDA backend from source no longer needs a CUDA-enabled torch, only nvcc and the CUDA toolkit:
    `_C_cuda` reaches torch through the stable shim, whose entry points all live in `libtorch_cpu` (#47).

## [0.4.0] - 2026-10-01

### Added

- Geodesic reconstruction: `reconstruction_by_dilation` and `reconstruction_by_erosion` iterate
    `min(dilation(y), mask)` (resp. `max(erosion(y), mask)`) from a marker to its fixed point. The iteration is a
    Python loop over the compiled `erode`/`dilate` ops, so it runs on both backends, and it defaults to
    `BorderMode.CONSTANT`, which reads out-of-image taps as the neutral element. Convergence is tested once every
    `check_every` steps instead of every step: the iteration is monotone and bounded by the mask, so a block that
    leaves the image unchanged has reached the fixed point, and the device-to-host reads stay rare. The marker is
    clipped into the mask rather than checked against it, which costs no sync and lands on the same fixed point.
    There is no backward pass yet, so an input that wants a gradient is rejected instead of silently detached (#35).
- Separable van Herk–Gil–Werman path for `erode`/`dilate` on CUDA and CPU, forward and backward, so a flat,
    axis-separable structuring element costs O(1) per output in the window length instead of O(kH × kW). A flat SE
    splits into a `1 × kW` row pass and a `kH × 1` column pass; each line is then scanned forward and backward in
    chunks of `k`, so every output window straddles exactly one chunk boundary and resolves in a single combine. (#34).
- Backward support on the separable path: its scans carry a `(value, offset)` pair rather than a bare value, since the
    gradient needs the winning sample's position and not only its value. Ties keep the lowest offset, the same rule the
    direct kernel gets from its strict-improvement loop, so both paths route the gradient to the same tap (#34).
- Tiled backward kernel for the non-separable case, staging its halo tile and the structuring element in shared memory
    so an input sample is read once per block rather than once per window it falls in. The element-wise kernel remains
    the fallback when the tile does not fit (#34).

### Changed

- Structuring-element flatness is now cached instead of measured on every call, which removes a per-call device-to-host
    sync from the path selection and makes `erosion` and `dilation` capturable in a CUDA graph.  (#34).
- CUDA kernels now opt into the device's full dynamic shared-memory limit rather than using the default one,
    so the tiled and separable paths reach further before handing off. (#34).

### Fixed

- `import serron` no longer fails on a CPU-only torch with `libc10_cuda.so: cannot open shared object file`. The
    extension is now split in two: `_C` holds the op schemas and the CPU kernels and links only `torch_cpu`/`c10`,
    while the CUDA kernels live in `_C_cuda`, which is loaded only when the installed torch was built with CUDA (#41).
- The torch requirement is pinned to the minor release the wheels are built against (`torch>=2.14,<2.15`), since the
    torch C++ ABI is not stable across minor releases; a newer torch is now a resolver error instead of an
    `undefined symbol` at import. The release workflow reads this pin from `pyproject.toml` when installing the torch
    it compiles against (#41).
- A torch/extension mismatch at import now raises an `ImportError` naming the torch version the extension was built
    against and the installed one, instead of the raw loader error (#41).

## [0.3.1] - 2026-08-31

### Fixed

- Release-wheel builds no longer fail on a `scikit-build-core` version mismatch: the CI
    workflow installs the exact pin from `packages/serron/pyproject.toml`
    (`[build-system].requires`) instead of a stale hardcoded one. As a result, 0.3.0 shipped
    no prebuilt wheels.
- The `ghcr.io/vhrabar/serron` container image builds again: the `ubuntu:26.04` CUDA base
    ships a UID-1000 user, which aborted `useradd --uid 1000 app` during the 0.3.0 image build.

## [0.3.0] - 2026-08-31

### Added

- CPU backward kernels for `erode`/`dilate`, registered on the `CPU` dispatch key, so `.backward()` now works for CPU
    tensors: gradients flow into both the input and the structuring element through `erosion`, `dilation`, the composite
    ops (`opening`, `closing`, `gradient`, `top_hat`, `black_hat`) and the learnable layers, matching the CUDA path (#28).
- Autocast support for `erode`/`dilate` through dedicated `Autocast` and `AutocastCPU` dispatch implementations, so
    `erosion`, `dilation`, the composite ops and the learnable layers run correctly inside `torch.autocast` regions: the
    image and the structuring element are cast to the autocast execution dtype before the kernel runs.
- Published container image `ghcr.io/vhrabar/serron`, built and pushed to GHCR on every release tag, bundling both the testing and benchmarking
    suites for easier reproducibility.

### Changed

- Renamed the dilation operator from `dilatation` to `dilation`, matching the spelling used across the ecosystem. This
    affects `serron.dilation`, `serron.functional.dilation` and the internal call sites of `Dilation2d`, `opening`,
    `closing` and `gradient`. **Breaking:** the old `dilatation` / `serron.functional.dilatation` name is no longer
    exported.
- `erosion` and `dilation` (and the `_ErodeFunction`/`_DilateFunction` autograd bindings) now promote a mismatched
    image/structuring-element dtype to their common type via `torch.promote_types` instead of raising; the raw
    `torch.ops.serron.*` operators still require both tensors to share a dtype.

## [0.2.0] - 2026-08-26

### Added

- CUDA backward kernels for `erode`/`dilate`, wired through new `_ErodeFunction`/`_DilateFunction` autograd bindings,
    so gradients now flow through `erosion`, `dilation`, and the composite ops (`opening`, `closing`, `gradient`, `top_hat`,
    `black_hat`) into both the input and the structuring element, including the learnable layers (`Erosion2d`, `Dilation2d`,
    `Opening2d`, `Closing2d`), which can now be optimized E2E (#13, #15). CUDA only for now; CPU tensors still raise on `.backward()`.

## [0.1.1] - 2026-07-25

### Added

- CPU backend for `erode` and `dilate`, registered on the `CPU` dispatch key so CPU tensors no longer require a CUDA build (#17).
- CPU-only and CUDA 13.x build paths in the installation instructions (#17).

## [0.1.0] - 2026-07-18

### Added

- CUDA grayscale erosion and dilation kernels, including the shared-memory tiled fast path (#4, #8).
- Boundary handling shared by both kernels: `REFLECT`, `REPLICATE` and `CONSTANT` (#4).
- Structuring-element builders (#6).
- Python API: `erosion`, `dilation`, `opening`, `closing`, `gradient`, `top_hat` and `black_hat` (#8).
- Dynamic search directories when loading the compiled `_C` extension.

### Changed

- Development status raised to Pre-Alpha.

### Fixed

- Formatting and typing inconsistencies reported by ruff and mypy.

## [0.0.1] - 2026-07-10

### Added

- Initial scaffolding: build system, operator registration and stubs for the planned alpha feature set (#1, #2).

[Unreleased]: https://github.com/vhrabar/serron/compare/v0.6.3...HEAD
[0.6.3]: https://github.com/vhrabar/serron/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/vhrabar/serron/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/vhrabar/serron/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/vhrabar/serron/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/vhrabar/serron/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/vhrabar/serron/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/vhrabar/serron/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/vhrabar/serron/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/vhrabar/serron/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/vhrabar/serron/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/vhrabar/serron/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/vhrabar/serron/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/vhrabar/serron/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/vhrabar/serron/releases/tag/v0.0.1
