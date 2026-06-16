#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/torch.h>

torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps);
std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps);

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float s[kThreads / 32];
  __shared__ float total;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_down_sync(0xffffffff, v, o);
  if (lane == 0)
    s[wid] = v;
  __syncthreads();
  const int nw = (blockDim.x + 31) / 32;
  v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.0f;
  if (wid == 0) {
    for (int o = 16; o > 0; o >>= 1)
      v += __shfl_down_sync(0xffffffff, v, o);
    if (lane == 0)
      total = v;
  }
  __syncthreads();
  return total;
}

// 8 elements = 16 bytes for fp16/bf16: one 128-bit coalesced load/store.
template <typename scalar_t> struct alignas(16) Pack {
  scalar_t v[8];
};

template <typename scalar_t>
__global__ void rms_norm_kernel(scalar_t *__restrict__ out,
                                const scalar_t *__restrict__ x,
                                const scalar_t *__restrict__ w, float eps,
                                int hidden) {
  const int64_t base = (int64_t)blockIdx.x * hidden;
  float ss = 0.0f;

  if ((hidden & 7) == 0) {
    const int vec = hidden >> 3;
    const auto *xp = reinterpret_cast<const Pack<scalar_t> *>(x + base);
    for (int g = threadIdx.x; g < vec; g += blockDim.x) {
      Pack<scalar_t> p = xp[g];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float v = static_cast<float>(p.v[t]);
        ss += v * v;
      }
    }
    const float rms = rsqrtf(block_reduce_sum(ss) / hidden + eps);
    auto *op = reinterpret_cast<Pack<scalar_t> *>(out + base);
    const auto *wp = reinterpret_cast<const Pack<scalar_t> *>(w);
    for (int g = threadIdx.x; g < vec; g += blockDim.x) {
      Pack<scalar_t> p = xp[g], pw = wp[g], po;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        po.v[t] = static_cast<scalar_t>(static_cast<float>(p.v[t]) * rms *
                                        static_cast<float>(pw.v[t]));
      op[g] = po;
    }
    return;
  }

  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    float v = static_cast<float>(x[base + j]);
    ss += v * v;
  }
  const float rms = rsqrtf(block_reduce_sum(ss) / hidden + eps);
  for (int j = threadIdx.x; j < hidden; j += blockDim.x)
    out[base + j] = static_cast<scalar_t>(static_cast<float>(x[base + j]) *
                                          rms * static_cast<float>(w[j]));
}

// out = rms_norm(x + residual); residual overwritten in place with (x + residual).
template <typename scalar_t>
__global__ void fused_add_rms_norm_kernel(scalar_t *__restrict__ out,
                                          scalar_t *__restrict__ residual,
                                          const scalar_t *__restrict__ x,
                                          const scalar_t *__restrict__ w,
                                          float eps, int hidden) {
  const int64_t base = (int64_t)blockIdx.x * hidden;
  float ss = 0.0f;

  if ((hidden & 7) == 0) {
    const int vec = hidden >> 3;
    const auto *xp = reinterpret_cast<const Pack<scalar_t> *>(x + base);
    auto *rp = reinterpret_cast<Pack<scalar_t> *>(residual + base);
    for (int g = threadIdx.x; g < vec; g += blockDim.x) {
      Pack<scalar_t> px = xp[g], pr = rp[g];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float s = static_cast<float>(px.v[t]) + static_cast<float>(pr.v[t]);
        pr.v[t] = static_cast<scalar_t>(s);
        ss += s * s;
      }
      rp[g] = pr;
    }
    const float rms = rsqrtf(block_reduce_sum(ss) / hidden + eps);
    auto *op = reinterpret_cast<Pack<scalar_t> *>(out + base);
    const auto *wp = reinterpret_cast<const Pack<scalar_t> *>(w);
    for (int g = threadIdx.x; g < vec; g += blockDim.x) {
      Pack<scalar_t> pr = rp[g], pw = wp[g], po;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        po.v[t] = static_cast<scalar_t>(static_cast<float>(pr.v[t]) * rms *
                                        static_cast<float>(pw.v[t]));
      op[g] = po;
    }
    return;
  }

  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    float s = static_cast<float>(x[base + j]) +
              static_cast<float>(residual[base + j]);
    residual[base + j] = static_cast<scalar_t>(s);
    ss += s * s;
  }
  const float rms = rsqrtf(block_reduce_sum(ss) / hidden + eps);
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    float s = static_cast<float>(residual[base + j]);
    out[base + j] = static_cast<scalar_t>(s * rms * static_cast<float>(w[j]));
  }
}

inline void check_inputs(const torch::Tensor &x, const torch::Tensor &w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "inputs must be on CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kHalf ||
                  x.scalar_type() == torch::kBFloat16,
              "x must be fp16 or bf16");
  TORCH_CHECK(w.scalar_type() == x.scalar_type(), "weight dtype must match x");
  TORCH_CHECK(w.numel() == x.size(-1), "weight must have hidden_size entries");
}

} // namespace

torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps) {
  check_inputs(x, weight);
  auto xc = x.contiguous();
  auto wc = weight.contiguous();
  const int hidden = (int)xc.size(-1);
  const int64_t rows = xc.numel() / hidden;
  auto out = torch::empty_like(xc);
  if (rows == 0)
    return out;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  AT_DISPATCH_SWITCH(
      xc.scalar_type(), "rms_norm",
      AT_DISPATCH_CASE(torch::kHalf,
                       [&] {
                         rms_norm_kernel<scalar_t><<<rows, kThreads, 0, stream>>>(
                             out.data_ptr<scalar_t>(), xc.data_ptr<scalar_t>(),
                             wc.data_ptr<scalar_t>(), (float)eps, hidden);
                       })
          AT_DISPATCH_CASE(torch::kBFloat16, [&] {
            rms_norm_kernel<scalar_t><<<rows, kThreads, 0, stream>>>(
                out.data_ptr<scalar_t>(), xc.data_ptr<scalar_t>(),
                wc.data_ptr<scalar_t>(), (float)eps, hidden);
          }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
  check_inputs(x, weight);
  TORCH_CHECK(residual.scalar_type() == x.scalar_type(), "residual dtype must match x");
  auto xc = x.contiguous();
  auto rc = residual.contiguous();
  auto wc = weight.contiguous();
  const int hidden = (int)xc.size(-1);
  const int64_t rows = xc.numel() / hidden;
  auto out = torch::empty_like(xc);
  if (rows == 0)
    return {out, rc};
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  AT_DISPATCH_SWITCH(
      xc.scalar_type(), "fused_add_rms_norm",
      AT_DISPATCH_CASE(torch::kHalf,
                       [&] {
                         fused_add_rms_norm_kernel<scalar_t>
                             <<<rows, kThreads, 0, stream>>>(
                                 out.data_ptr<scalar_t>(),
                                 rc.data_ptr<scalar_t>(),
                                 xc.data_ptr<scalar_t>(),
                                 wc.data_ptr<scalar_t>(), (float)eps, hidden);
                       })
          AT_DISPATCH_CASE(torch::kBFloat16, [&] {
            fused_add_rms_norm_kernel<scalar_t><<<rows, kThreads, 0, stream>>>(
                out.data_ptr<scalar_t>(), rc.data_ptr<scalar_t>(),
                xc.data_ptr<scalar_t>(), wc.data_ptr<scalar_t>(), (float)eps,
                hidden);
          }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, rc};
}
