from __future__ import annotations

import torch

from ._ops import add_op_namespace_prefix, ops


@torch.library.register_fake(add_op_namespace_prefix("rms_norm"))
def _rms_norm_fake(x, weight, eps):
    return torch.empty_like(x)


@torch.library.register_fake(add_op_namespace_prefix("fused_add_rms_norm"))
def _fused_add_rms_norm_fake(x, residual, weight, eps):
    return torch.empty_like(x), torch.empty_like(residual)


def rms_norm(x, weight, eps):
    return ops.rms_norm(x, weight, eps)


def fused_add_rms_norm(x, residual, weight, eps):
    return ops.fused_add_rms_norm(x, residual, weight, eps)
