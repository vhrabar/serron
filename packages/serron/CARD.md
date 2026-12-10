---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}tags:
- kernels
- morphology
- image-processing
---

# Serron

Mathematical morphology for PyTorch: differentiable erosion, dilation and the operators built from them, plus `nn.Module` layers with a learnable structuring element. It works on `(N, C, H, W)` tensors in float32, float16, bfloat16 and float64, on CUDA, ROCm and CPU.

This repository holds the builds for the [`kernels` library](https://github.com/huggingface/kernels). The same package is on PyPI as `serron`, and its source is at [github.com/vhrabar/serron](https://github.com/vhrabar/serron).

## How to use

```python
# make sure `kernels` is installed: `pip install -U kernels`
import torch
from kernels import get_kernel

serron = get_kernel("{{ repo_id }}", version={{version}})
se = serron.structuring_element

x = torch.rand(8, 3, 256, 256, device="cuda")
kernel = se.disk(3, device="cuda")

eroded = serron.erosion(x, kernel)
opened = serron.opening(x, kernel, border=serron.BorderMode.REFLECT)
edges = serron.gradient(x, kernel)  # dilation(x) - erosion(x)

# A layer with a learnable (C, k, k) structuring element
layer = serron.Erosion2d(channels=3, kernel_size=5).cuda()
layer(x).sum().backward()  # gradients reach layer.weight
```

ROCm devices are addressed as `"cuda"` in torch, so the same code runs on AMD GPUs.

## Operators

- `erosion`, `dilation`, `opening`, `closing`
- `gradient`, `top_hat`, `black_hat`
- `reconstruction_by_dilation`, `reconstruction_by_erosion` (geodesic reconstruction to a fixed point)
- Layers: `Erosion2d`, `Dilation2d`, `Opening2d`, `Closing2d`
- Structuring elements in `structuring_element`: `square`, `cross`, `disk`, `diamond`, `from_tensor`
- Border handling with `BorderMode`: `REPLICATE` (default), `REFLECT`, `CONSTANT`

Every operator picks its kernel at call time: a separable van Herk–Gil–Werman pass for flat structuring elements past a window length, which costs the same per output whatever the window size, otherwise a tiled 2-D kernel in shared memory. `calibrate()` measures where the separable path starts winning on your GPU, and `autotune(shapes=..., ks=...)` times every algorithm for the shapes you use; both save their results for later processes.

## Builds

The kernels are built against PyTorch's stable C++ ABI, so one build loads on torch 2.13 and every later release.

| Backend | Builds                    | Kernels                                                                  |
|---------|---------------------------|--------------------------------------------------------------------------|
| CUDA    | CUDA 12.6                 | native for compute capability 7.0 to 9.0, PTX for 9.0 and up             |
| CUDA    | CUDA 13.0, 13.2           | native for compute capability 7.5 to 12.1, PTX for 12.1 and up           |
| ROCm    | ROCm 7.1, 7.14, 7.2, 10.0, 10.1, 10.2 | native for kernel-builder's ROCm architectures (gfx906 to gfx1201) |
| CPU     | x86_64 Linux              | C++                                                                      |

Each build carries only its own backend's kernels: the CUDA and ROCm builds run on GPU tensors only, the CPU build on CPU tensors only. The PyPI wheel carries all of them in one install, and its ROCm library also covers the rest of gfx103x, gfx11 and gfx12 through family and portable SPIR-V images.

On gfx1036 iGPUs (the graphics in Ryzen 7000 and 9000 desktop CPUs), a bug in AMD's driver can lose a kernel's results when the GPU idles for a fraction of a millisecond before the next operation ([ROCm/rocm-systems#13469](https://github.com/ROCm/rocm-systems/issues/13469)). Setting `AMD_OPT_FLUSH=0` avoids it.

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% else %}

Function list not available.
{% endif %}
{% if layers %}

## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}

## Benchmarks
{% if has_benchmark %}

Benchmarking script is available for this kernel. Run `kernels benchmark {{ repo_id }} --version {{ version }}`.
{% else %}

No benchmark available yet.
{% endif %}
{% if upstream %}

## Upstream

The original source code for this kernel comes from {{ upstream }}.
{% endif %}
{% if source %}

## Source

The kernel-builder formatted source for this kernel is available at {{ source }}.
{% endif %}

## License

MIT. Parts of the CUDA backend are derived from PyTorch (BSD-3-Clause); every build ships `LICENSE.txt` and `THIRD_PARTY_NOTICES.txt` next to its library.
