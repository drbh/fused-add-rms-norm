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
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

MODEL = os.environ.get("VKS_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_TOKENS = int(os.environ.get("VKS_MAX_TOKENS", "128"))
NUM_PROMPTS = int(os.environ.get("VKS_NUM_PROMPTS", "1"))
GPU_UTIL = float(os.environ.get("VKS_GPU_UTIL", "0.5"))
PROMPT = "Explain what a GPU kernel is and why fusing operations can make it faster."


def register_kernel():
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.layernorm import RMSNorm

    local = os.environ.get("VKS_KERNEL_PATH")
    if local:
        from kernels import get_local_kernel

        kernel = get_local_kernel(Path(local))
    else:
        from kernels import get_kernel

        kernel = get_kernel("drbh/fused-add-rms-norm", revision="main", trust_remote_code=True)

    @CustomOp.register_oot(name="RMSNorm")
    class KernelRMSNorm(RMSNorm):
        def forward_cuda(self, x, residual=None):
            if self.variance_size_override is not None:
                return self.forward_native(x, residual)
            if residual is None:
                return kernel.rms_norm(x, self.weight.data, self.variance_epsilon)
            return kernel.fused_add_rms_norm(x, residual, self.weight.data,
                                             self.variance_epsilon)


def run_once(mode: str) -> dict:
    import torch
    from vllm import LLM, SamplingParams

    kwargs = dict(model=MODEL, max_model_len=4096, gpu_memory_utilization=GPU_UTIL,
                  trust_remote_code=True)
    if mode == "kernel":
        register_kernel()
        kwargs["compilation_config"] = {"custom_ops": ["+rms_norm"]}

    llm = LLM(**kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)
    conv = [[{"role": "user", "content": PROMPT}]] * NUM_PROMPTS
    llm.chat(conv[:1], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = llm.chat(conv, sp)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    toks = sum(len(o.outputs[0].token_ids) for o in outs)
    return {"mode": mode, "tok_per_s": round(toks / dt, 2)}


def _sub(mode: str) -> dict:
    out = f"/tmp/bench_{mode}.json"
    if os.path.exists(out):
        os.remove(out)
    print(f"\n=== {mode} ===", flush=True)
    rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--mode", mode,
                         "--json", out], env=dict(os.environ)).returncode
    if rc or not os.path.exists(out):
        raise RuntimeError(f"{mode} failed (rc={rc})")
    return json.load(open(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "kernel", "compare"], default="compare")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.mode != "compare":
        r = run_once(args.mode)
        if args.json:
            json.dump(r, open(args.json, "w"))
        print(json.dumps(r))
        return

    base, kern = _sub("baseline"), _sub("kernel")
    speedup = kern["tok_per_s"] / base["tok_per_s"]
    print("\n" + "=" * 52)
    print(f"  {MODEL}  |  batch-{NUM_PROMPTS} decode, {MAX_TOKENS} tokens")
    print("=" * 52)
    print(f"  without kernel:         {base['tok_per_s']:8.1f} tok/s")
    print(f"  with rmsnorm kernel:    {kern['tok_per_s']:8.1f} tok/s   ({speedup:.2f}x)")
    print("=" * 52)


if __name__ == "__main__":
    main()
