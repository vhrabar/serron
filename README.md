# Serron

![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.13-ee4c2c?style=for-the-badge&logo=pytorch)
![CUDA](https://img.shields.io/badge/cuda-12%20%7C%2013-76b900?style=for-the-badge&logo=nvidia)
![ROCm](https://img.shields.io/badge/rocm-10-ed1c24?style=for-the-badge&logo=amd)
![PyPI Version](https://img.shields.io/pypi/v/serron?style=for-the-badge&logo=pypi&logoColor=orange)
![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge&logo=opensourceinitiative)


Mathematical Morphology module for PyTorch (CUDA and ROCm), providing differentiable operators and learnable network layers.

## Layout

This is an [uv](https://docs.astral.sh/uv/) workspace:

- `packages/serron` - the published kernel package ([README](packages/serron/README.md)).
- `benchmarks` - throughput and cross-library benchmarks ([results](benchmarks/README.md)).

## Install

One prebuilt wheel per platform covers every supported interpreter, on Linux (x86_64, aarch64), Windows (x86_64, ARM64) and macOS (Apple Silicon, macOS 14 or newer).

```bash
pip install serron
```

The kernels are built against PyTorch's stable C++ ABI, so a wheel loads on torch 2.13 and
every later release (`torch>=2.13`) rather than only the minor it was compiled against. The
wheel carries no CPython tag either, because the compiled libraries use no CPython API.

Wheels load on both CUDA and CPU-only torch builds; the CUDA kernels are only loaded when
the installed torch has CUDA. The CUDA kernels work with a torch built against CUDA 12 or
CUDA 13: they bind to the NVIDIA driver at runtime rather than linking a CUDA runtime, so the
only requirement is a driver supporting CUDA 12.0 or newer (R525 / 525.60.13 on Linux,
528.33 on Windows).

On AMD GPUs (Linux x86_64), the wheel also carries a ROCm library, used when the installed torch is a ROCm 10 build. It loads one kernel image per GPU: the GPU's own architecture where one is embedded (`gfx90a`, `gfx942`, `gfx950`, `gfx1100`, `gfx1201`), else its family's generic image (`gfx10-3-generic` for gfx1030–gfx1036, `gfx11-generic` for gfx1100–gfx1103 and gfx1150–gfx1154, `gfx12-generic` for gfx1200 and gfx1201), else a portable SPIR-V image that the runtime compiles for the GPU. The library links no HIP runtime; it uses the one torch already loaded. Set `SERRON_ROCM_FORCE_SPIRV=1` to use the portable image even where a native or family image exists.

Each kernel file (forward, backward) loads on its first call in a process. On a gfx1036 iGPU with ROCm 10.0, its family image loads in 2–3 ms. The SPIR-V image takes about a second per file the first time it is compiled on a machine (0.9 s forward, 1.2 s backward), then 5–6 ms once the runtime has cached the compiled code in `~/.cache/comgr` (`AMD_COMGR_CACHE_DIR` moves it).

On gfx1036 iGPUs (the graphics in Ryzen 7000 and 9000 desktop CPUs), a bug in AMD's driver can lose a kernel's results when the GPU idles for a fraction of a millisecond before the next operation ([ROCm/rocm-systems#13469](https://github.com/ROCm/rocm-systems/issues/13469)). Setting `AMD_OPT_FLUSH=0` avoids it.

| Backend | Platforms                          | Torch build                  | Kernels                                                         |
|---------|------------------------------------|------------------------------|-----------------------------------------------------------------|
| CUDA    | Linux (x86_64, aarch64), Windows (x86_64) | CUDA 12 or 13 | native for compute capability 7.5 to 12.0, PTX for 12.0 and up |
| CUDA    | Windows (ARM64)                    | CUDA 13 (NVIDIA's `+cu134` torch) | native for compute capability 8.9, 10.0 and 12.0, PTX for 12.0 and up |
| ROCm    | Linux (x86_64)                     | ROCm 10| native for `gfx90a`, `gfx942`, `gfx950`, `gfx1100`, `gfx1201`; family images for the rest of gfx103x, gfx11 and gfx12; portable SPIR-V for the rest |
| CPU     | Linux, Windows, macOS (ARM64)      | any                          | C++                                                             |

On macOS the kernels run on the CPU. Serron has no MPS (Apple GPU) backend: an op on an `mps` tensor raises `NotImplementedError`, so move the tensors to the CPU first.

## Usage

Serron works on standard PyTorch tensors laid out as `(N, C, H, W)` and living on a CUDA,
ROCm or CPU device (ROCm devices are also addressed as `"cuda"` in torch).

### Functional operators

Stateless operators live in `serron.functional` and are re-exported at the top level.
Each takes an input tensor, a structuring element, and an optional `border` mode:

```python
import torch
import serron
from serron import BorderMode
from serron import structuring_element as se

x = torch.rand(1, 1, 256, 256, device="cuda")
kernel = se.disk(3, device="cuda")

eroded = serron.erosion(x, kernel)
dilated = serron.dilation(x, kernel)
opened = serron.opening(x, kernel)
closed = serron.closing(x, kernel)

# Derived operators
grad = serron.gradient(x, kernel)  # dilate(x) - erode(x)
white = serron.top_hat(x, kernel)  # x - open(x)
black = serron.black_hat(x, kernel)  # close(x) - x

# Control border handling
eroded_reflect = serron.erosion(x, kernel, border=BorderMode.REFLECT)
```

Available operators: `erosion`, `dilation`, `opening`, `closing`, `gradient`,
`top_hat`, `black_hat`, `reconstruction_by_dilation`, `reconstruction_by_erosion`.

### Geodesic reconstruction

`reconstruction_by_dilation` floods a marker outwards until it settles, held down by a
mask at every step; `reconstruction_by_erosion` is its dual. Both iterate the compiled
`erode` / `dilate` ops to a fixed point and default to `BorderMode.CONSTANT`, which is the
geodesic reading of the image boundary.

```python
marker = torch.zeros_like(x)
marker[..., 128, 128] = x[..., 128, 128]

with torch.no_grad():  # no backward pass yet
    flooded = serron.reconstruction_by_dilation(marker, x, se.cross(3, device="cuda"))
```

The loop runs on the device, but its convergence test reads one flag back to the host every
`check_every` steps (16 by default). Raise it to trade a few wasted steps for fewer syncs.

### Structuring elements

`serron.structuring_element` builds common SE shapes on the requested device:

```python
from serron import structuring_element as se

se.square(5, device="cuda")  # (5, 5) full square
se.cross(5, device="cuda")  # (5, 5) plus shape
se.disk(3, device="cuda")  # (7, 7) disk, radius 3
se.diamond(3, device="cuda")  # (7, 7) diamond, radius 3
se.from_tensor(my_weights)  # wrap an arbitrary 2-D tensor as a grayscale SE
```

### Border modes

`BorderMode` controls how out-of-bounds neighbors are handled:

| Mode                   | Behavior                        |
|------------------------|---------------------------------|
| `BorderMode.REPLICATE` | Repeat the edge value (default) |
| `BorderMode.REFLECT`   | Mirror across the edge, without repeating the edge pixel |
| `BorderMode.CONSTANT`  | Leave out-of-image taps out of the window (`+inf` padding for erosion, `-inf` for dilation) |

### Learnable layers

`serron` also exposes `torch.nn.Module` layers with a learnable structuring element,
so morphology can be trained end-to-end inside a network. Each layer takes the number
of `channels` and a `kernel_size`:

```python
import torch
from serron import Erosion2d, Dilation2d, Opening2d, Closing2d
from serron import BorderMode

layer = Erosion2d(channels=3, kernel_size=5, border=BorderMode.REPLICATE).cuda()

x = torch.rand(8, 3, 64, 64, device="cuda")
y = layer(x)  # forward pass; layer.weight is a trainable (C, k, k) SE
y.sum().backward()  # gradients flow into layer.weight
```

Available layers: `Erosion2d`, `Dilation2d`, `Opening2d`, `Closing2d`.


## Implementation

Every operator picks one of a few kernels at call time. The structuring element and the
device's shared memory decide which one.

### Which path runs



| Path                          | Runs when                                                     | Cost per output           |
|-------------------------------|---------------------------------------------------------------|---------------------------|
| Separable van Herk–Gil–Werman | Flat SE and `max(kH, kW) >= SERRON_SEPARABLE_MIN_K`           | O(1) in the window length |
| Tiled 2-D                     | Otherwise, when the halo tile and the SE fit in shared memory | O(kH × kW)                |
| Element-wise                  | Otherwise; reads through global memory (CUDA only)            | O(kH × kW)                |

`SERRON_SEPARABLE_MIN_K` is the window length where the separable path takes over. It
accepts any positive integer. The default differs per backend because it marks where the
separable path starts beating the 2-D one, and that point is not the same on both: `11` on
CUDA, `5` on CPU, where there is no tiled 2-D kernel to soften the `kH × kW` window.

### Calibrating for your GPU

The default window length is a compromise: where the separable path starts winning differs per GPU, dtype and
between the forward and the backward pass. serron ships measured values for the architectures someone has
calibrated (compute capability 12.0 so far), so those start out right. For any other GPU, or to measure your own,
`serron.calibrate()` times it on the GPU in front of you:

```python
import serron

serron.calibrate()  # a few seconds, once per GPU
```

The result applies to the running process and is saved under `$SERRON_CACHE_DIR` (default `~/.cache/serron`),
keyed by GPU, CUDA version and serron version. Later processes load it on their first CUDA op, so `calibrate()`
only has to run once. Pass `force=True` to measure again, or `dtypes=[...]` to choose the element types.
What applies, in order: `SERRON_SEPARABLE_MIN_K`, then what `calibrate()` saved on this machine, then the shipped
values for the GPU's compute capability, then the built-in default of 11 (5 on CPU).

### Tuning for shapes

`calibrate()` moves one threshold. To time every algorithm on the problems you actually run, warm them up ahead of
time:

```python
serron.autotune(shapes=[(8, 3, 512, 512), (16, 3, 1024, 1024)], ks=[7, 15, 31])
```

Each combination of shape, window length, dtype and structuring-element kind is timed forward and backward on
scratch tensors, so none of your tensors are touched. A winner replaces the built-in choice only where it is at least
5% faster. A tuning also serves shapes within a factor of two in `N*C*H*W`, and inputs of up to 65536 elements (`1x1x256x256`) are left
to the built-in choice because they are bound by launch latency. Results are saved with the calibration and loaded on
the first CUDA op of a later process. Nothing is ever tuned while a CUDA graph is being captured.

`SERRON_AUTOTUNE` controls this:

| Value          | Effect                                                                                          |
|----------------|-------------------------------------------------------------------------------------------------|
| unset          | Load saved results; never tune on its own                                                       |
| `1`            | Also tune a problem the first time it is seen. That one call pays for it (about 0.2–0.6 s)      |
| `0`            | Ignore saved and shipped results and use the built-in choice                                    |

### The separable path

Splitting a flat `kH × kW` window into a `1 × kW` row pass and a `kH × 1` column pass
already drops the per-pixel work from `kH × kW` to `kH + kW`, and the Van Herk–Gil–Werman algorithm
drops it further to a constant three operations per ouput, no matter the sequence length.

On CUDA both scans sit in shared memory. A chunk at least a warp wide gets a warp to
itself and the lanes cooperate through shuffles; anything shorter gets a single thread.
On CPU the lines go through `at::parallel_for`.

### Backward

Backward needs to know *where* the winning sample was, not just what it was, so its scans
carry a `(value, offset)` pair rather than a bare value. Combining two of those keeps the
lower offset on a tie, which is the rule the direct kernel gets from its strict-improvement
loop — reproducing it exactly is what makes the two paths agree on which tap receives the
gradient. The window is one pair-combine as before, so the search is O(1) in the window
length on both the row and the column pass.

It splits on the same condition: a separable row and column argreduce for a flat SE at or
above the threshold, and a direct recompute of the winning tap otherwise. The direct
recompute stages its window in shared memory the same way the forward's tiled path does.


## Benchmarks

Per-operator throughput and the cross-library comparison live in
[`benchmarks/README.md`](https://github.com/vhrabar/serron/blob/main/benchmarks/README.md).

Erosion with a flat SE, `8x3x512x512` float32 on an H100 PCIe (with Intel Xeon Platinum 8480+), in milliseconds:

|   k |   serron | PyTorch | Kornia | CuPy | SciPy (CPU) |
|----:|---------:|--------:|-------:|-----:|------------:|
|   7 |     0.30 |    0.42 |   2.80 | 0.20 |         159 |
|  31 | **0.23** |    5.46 |  41.87 | 0.58 |         151 |
|  63 | **0.31** |   21.48 |    OOM | 1.05 |         144 |
| 127 | **0.25** |   81.03 |    OOM | 2.00 |         142 |


## Building from source

### Clone repo
```bash
git clone git@github.com:vhrabar/serron.git
cd serron
```

### Choosing a torch build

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

### Building the wheel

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

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

Copyright © 2026 Vedran Hrabar
