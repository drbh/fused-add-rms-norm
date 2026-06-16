# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "vllm",
#   "torch==2.11.0",
#   "torchvision==0.26.0",
#   "torchaudio==2.11.0",
#   "kernels==0.14.0",
#   "ninja",
# ]
#
# [tool.uv.sources]
# vllm = { url = "https://github.com/vllm-project/vllm/releases/download/v0.22.1/vllm-0.22.1+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" }
# torch = { index = "pytorch-cu128" }
# torchvision = { index = "pytorch-cu128" }
# torchaudio = { index = "pytorch-cu128" }
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "VLLM_ENABLE_V1_MULTIPROCESSING", "0"
)  # registration is in-process
os.environ["PATH"] = (
    os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
)

from kernels import get_local_kernel
from vllm import LLM, SamplingParams
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.layernorm import RMSNorm

kernel = get_local_kernel(Path(__file__).parent / "result")


@CustomOp.register_oot(name="RMSNorm")
class KernelRMSNorm(RMSNorm):
    def forward_cuda(self, x, residual=None):
        if self.variance_size_override is not None:
            return self.forward_native(x, residual)
        if residual is None:
            return kernel.rms_norm(x, self.weight.data, self.variance_epsilon)
        return kernel.fused_add_rms_norm(
            x, residual, self.weight.data, self.variance_epsilon
        )


# Enable the rms_norm custom op so vLLM dispatches to forward_cuda (off by
# default under Inductor, which would otherwise use the compiled native path).
llm = LLM(
    "Qwen/Qwen2.5-1.5B-Instruct",
    compilation_config={"custom_ops": ["+rms_norm"]},
    gpu_memory_utilization=0.5,
    max_model_len=4096,
)
out = llm.chat(
    [[{"role": "user", "content": "What is a GPU kernel?"}]],
    SamplingParams(temperature=0.0, max_tokens=64),
)
print(out[0].outputs[0].text)
