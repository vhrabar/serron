# Installation

One prebuilt wheel per platform covers every supported interpreter, on Linux (x86_64,
aarch64) and Windows (x86_64, ARM64).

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

On AMD GPUs (Linux x86_64), the wheel also carries a ROCm library, used when the installed torch is a
ROCm 10 build. Kernel images are embedded for `gfx90a`, `gfx942`, `gfx950`, `gfx1100` and `gfx1201`,
plus a portable SPIR-V image that other architectures compile when the kernels load.
The library links no HIP runtime; it uses the one torch already loaded. Set
`SERRON_ROCM_FORCE_SPIRV=1` to use the portable image even where a native one exists.

| Backend | Platforms                          | Torch build                  | Kernels                                                         |
|---------|------------------------------------|------------------------------|-----------------------------------------------------------------|
| CUDA    | Linux (x86_64, aarch64), Windows (x86_64) | CUDA 12 or 13 | native for compute capability 7.5 to 12.0, PTX for 12.0 and up |
| CUDA    | Windows (ARM64)                    | CUDA 13 (NVIDIA's `+cu134` torch) | native for compute capability 8.9, 10.0 and 12.0, PTX for 12.0 and up |
| ROCm    | Linux (x86_64)                     | ROCm 10| native for `gfx90a`, `gfx942`, `gfx950`, `gfx1100`, `gfx1201`; portable SPIR-V for the rest |
| CPU     | Linux, Windows                     | any                          | C++                                                             |
