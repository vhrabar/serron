# serron

Mathematical morphology for PyTorch on CUDA, ROCm and CPU, with differentiable operators
and learnable network layers.

```python
import torch
import serron
from serron import structuring_element as se

x = torch.rand(1, 1, 256, 256, device="cuda")
eroded = serron.erosion(x, se.disk(3, device="cuda"))
```

```{toctree}
:maxdepth: 2

install
usage
tuning
implementation
api
building
```

```{toctree}
:caption: Project
:maxdepth: 1

changelog
Benchmarks <https://github.com/vhrabar/serron/blob/main/benchmarks/README.md>
GitHub repository <https://github.com/vhrabar/serron>
Issues <https://github.com/vhrabar/serron/issues>
PyPI <https://pypi.org/project/serron/>
```
