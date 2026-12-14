# Installation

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
