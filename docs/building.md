# Building from source

## Clone repo
```bash
git clone git@github.com:vhrabar/serron.git
cd serron
```

## Choosing a torch build

`torch` is pulled from a specific wheel index via mutually-exclusive dependency groups,
one per backend and end of the supported range: `cu132` / `cpu` at the oldest torch the
kernels target, `cu132-newest` / `cpu-newest` at the current release. Only `dev` is enabled
by default, so a torch group is always chosen explicitly. `cu134` (x86_64 and AMD64) and the
`rocm-<arch>` groups (Linux x86_64, one per GPU architecture) follow the same rule.
`--no-default-groups` keeps the command independent of whatever is enabled by default:

```bash
uv sync --no-default-groups --group dev --group cu132-newest # CUDA, newest torch
uv sync --no-default-groups --group dev --group cpu-newest # CPU-only, newest torch
uv sync --no-default-groups --group dev --group cu132      # CUDA, oldest supported torch
uv sync --no-default-groups --group dev --group cpu        # CPU-only, oldest supported torch
```

On Windows on ARM, the `cu134-win-arm64` group pulls NVIDIA's `+cu134` torch wheels from
`https://pypi.nvidia.com/nvtorch_oot/`.

```bash
uv sync --no-default-groups --group dev --group cu134-win-arm64 # Windows on ARM, CUDA 13.4
```

On Linux x86_64, AMD GPUs use `rocm-<arch code>` groups: `rocm-gfx90a`, `rocm-gfx942`, `rocm-gfx950`,
`rocm-gfx1036`, `rocm-gfx1100`, `rocm-gfx1201`.

On macOS (Apple Silicon), use the `cpu` or `cpu-newest` group. The build needs Xcode's command line tools with C++23 support (CI uses the ones on GitHub's `macos-15` image) and targets macOS 14, as torch's arm64 wheels do; `-DCMAKE_OSX_DEPLOYMENT_TARGET` or the `MACOSX_DEPLOYMENT_TARGET` environment variable changes it.

## Building the wheel

Building the CUDA extension from source needs a CUDA toolkit (`nvcc` and `cuda.h`), 12.8 or newer for the
default architecture list. The toolkit only matters at build time: the result runs next to a CUDA 12 or
CUDA 13 torch either way, but it sets the minimum driver (any 12.x toolkit: R525; a 13.x toolkit: R580).
The release wheels are built with CUDA 12.9:

```bash
uv sync --no-install-workspace
uv build --package serron --wheel --no-build-isolation
```

The ROCm library is built next to it whenever `hipcc` is found, the same way the CUDA one needs `nvcc`: from `SERRON_ROCM_ROOT`, `ROCM_PATH` or `HIP_PATH`, else on `PATH`. Pass `-DSERRON_ROCM=OFF` to skip it. No GPU is needed to build. Use ROCm 10.0's `hipcc` (the `rocm-sdk-core==10.0.*` pip package works): the compiler must not be newer than the ROCm runtime that loads the portable image, because SPIR-V from a newer compiler crashes an older runtime as it loads, and torch's ROCm 10 wheels bring 10.0.

`SERRON_ROCM_ARCHS` sets the native architecture list and `SERRON_ROCM_GENERIC_ARCHS` the family targets (default `gfx10-3-generic;gfx11-generic;gfx12-generic`). The default family images add about 170 KiB to the wheel and 1.4 MiB to `_C_rocm.so`; an empty `SERRON_ROCM_GENERIC_ARCHS` leaves them out. Pass the targets you expect to `check_rocm_linkage.sh` to check that each one is embedded:

```bash
CMAKE_ARGS="-DSERRON_ROCM_ARCHS=gfx942;gfx1100 -DSERRON_ROCM_GENERIC_ARCHS=gfx11-generic" uv build --package serron --wheel --no-build-isolation
scripts/check_rocm_linkage.sh dist/serron-*.whl gfx942,gfx1100,gfx11-generic
```

On a GPU-less machine, sync the CPU torch build instead; the extension then builds
C++ only (no `nvcc` or `hipcc` required):

```bash
uv sync --no-install-workspace --no-default-groups --group dev --group cpu-newest
uv build --package serron --wheel --no-build-isolation
```
