---
license: mit
tags:
  - kernel
---

```
   _________ ___  _____   ____  ____  _________ ___
  / ___/ __ `__ \/ ___/  / __ \/ __ \/ ___/ __ `__ \
 / /  / / / / / (__  )  / / / / /_/ / /  / / / / / /
/_/  /_/ /_/ /_/____/  /_/ /_/\____/_/  /_/ /_/ /_/
            Fused Residual-Add + RMSNorm
```

`fused-add-rms-norm` is an RMSNorm kernel for transformer pre-norm, including the
fused residual-add variant used every decoder layer (`out = rms_norm(x +
residual)`, returning the summed residual too). It uses vectorized 128-bit loads
and plugs into vLLM through its own `CustomOp` registry.

### Design goals
- fused: residual-add and RMSNorm in a single pass
- speed: vectorized 128-bit loads, one block-wide reduction per row
- drop-in: registers via vLLM's `CustomOp` out-of-tree mechanism — no
  monkeypatching, CUDA graphs intact
- portability: builds for sm_89 through sm_120

### Kernel Hub

You can find the kernel on [Kernel Hub](https://huggingface.co/drbh/fused-add-rms-norm) and install it via the [kernels](https://github.com/huggingface/kernels) library.

```python
from kernels import get_kernel
fused_add_rms_norm = get_kernel("drbh/fused-add-rms-norm", revision="v1")
```

See [`example.py`](example.py) for loading it into vLLM via `CustomOp.register_oot`.
