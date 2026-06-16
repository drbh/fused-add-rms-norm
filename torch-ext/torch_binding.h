#pragma once

#include <torch/torch.h>

// out = x * rsqrt(mean(x^2) + eps) * weight
torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps);

// Fused residual-add + RMSNorm. Returns (rms_norm(x + residual), x + residual).
std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps);
