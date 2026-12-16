"""A fused RMSNorm kernel in Triton for Qwen2.5-0.5B, checked and timed against the PyTorch version.

In Hugging Face Transformers, Qwen2's RMSNorm is computed with 8 separate PyTorch operations: cast to fp32, square,
mean, add epsilon, rsqrt, multiply, cast back and multiply by the weight. The whole activation is read and written for
each one. Here the norm is computed in 1 pass with 1 row per program, so each activation is read once and written once.

Run: python rmsnorm_triton.py [--smoke]
Writes /kaggle/working/bench/triton_rmsnorm.json
"""
import json
import os
import sys

import torch
import triton
import triton.language as tl

OUT = os.environ.get("OUT", "/kaggle/working/bench")
SMOKE = "--smoke" in sys.argv


@triton.jit
def _rmsnorm_fwd(x_ptr, w_ptr, y_ptr, stride, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    # Same order as Hugging Face: normalize in fp32, cast to the input dtype, then multiply by the weight.
    y = (x * rstd).to(w.dtype) * w
    tl.store(y_ptr + row * stride + cols, y, mask=mask)


def rmsnorm_triton(x, weight, eps=1e-6):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    y = torch.empty_like(x2)
    n_rows, n_cols = x2.shape
    block = triton.next_power_of_2(n_cols)
    _rmsnorm_fwd[(n_rows,)](x2, weight, y, x2.stride(0), n_cols, eps, BLOCK=block, num_warps=4 if block <= 1024 else 8)
    return y.reshape(shape)


def rmsnorm_torch(x, weight, eps=1e-6):
    """The Hugging Face Qwen2RMSNorm forward, written out."""
    dtype = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(dtype)


def kernel_bench():
    torch.manual_seed(0)
    hidden = 896  # Qwen2.5-0.5B hidden size
    rows_list = [512, 2048] if SMOKE else [2048, 8192, 32768, 131072]
    out = []
    for rows in rows_list:
        x = torch.randn(rows, hidden, device="cuda", dtype=torch.float16)
        w = (1 + 0.1 * torch.randn(hidden, device="cuda")).to(torch.float16)
        ref, got = rmsnorm_torch(x, w), rmsnorm_triton(x, w)
        max_err = (ref.float() - got.float()).abs().max().item()
        t_torch = triton.testing.do_bench(lambda: rmsnorm_torch(x, w))
        t_triton = triton.testing.do_bench(lambda: rmsnorm_triton(x, w))
        gb = (2 * rows * hidden * 2 + hidden * 2) / 1e9  # minimum traffic: read x, write y, read w (fp16)
        r = {"rows": rows, "hidden": hidden, "max_abs_err": max_err,
             "torch_ms": t_torch, "triton_ms": t_triton, "speedup": t_torch / t_triton,
             "torch_gbps": gb / (t_torch / 1e3), "triton_gbps": gb / (t_triton / 1e3)}
        out.append(r)
        print(r)
    return out


def model_bench():
    """Forward pass of the whole model in fp16, with Qwen2's RMSNorm swapped for the Triton kernel."""
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16).cuda().eval()
    batch, seq = (2, 64) if SMOKE else (16, 256)
    ids = torch.randint(0, 32000, (batch, seq), device="cuda")
    original = modeling_qwen2.Qwen2RMSNorm.forward

    def patched(self, hidden_states):
        return rmsnorm_triton(hidden_states, self.weight, self.variance_epsilon)

    def timed(n=20):
        with torch.no_grad():
            for _ in range(3):
                model(ids)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(n):
                logits = model(ids).logits
            end.record()
            torch.cuda.synchronize()
        return start.elapsed_time(end) / n, logits

    t_ref, logits_ref = timed()
    modeling_qwen2.Qwen2RMSNorm.forward = patched
    t_tri, logits_tri = timed()
    modeling_qwen2.Qwen2RMSNorm.forward = original
    diff = (logits_ref.float() - logits_tri.float()).abs()
    same_top1 = (logits_ref.argmax(-1) == logits_tri.argmax(-1)).float().mean().item()
    norms = sum(isinstance(m, modeling_qwen2.Qwen2RMSNorm) for m in model.modules())
    r = {"batch": batch, "seq": seq, "rmsnorm_modules": norms, "forward_ms_torch": t_ref, "forward_ms_triton": t_tri,
         "speedup": t_ref / t_tri, "logits_max_abs_diff": diff.max().item(), "logits_mean_abs_diff": diff.mean().item(),
         "same_top1_token": same_top1}
    # fp32 reference: does each fp16 version agree with full precision equally well?
    del diff
    model.float()
    with torch.no_grad():
        logits_32 = model(ids).logits.float()
    top_32 = logits_32.argmax(-1)
    for name, lg in (("torch", logits_ref), ("triton", logits_tri)):
        r[f"top1_vs_fp32_{name}"] = (lg.argmax(-1) == top_32).float().mean().item()
        r[f"mean_abs_diff_vs_fp32_{name}"] = (lg.float() - logits_32).abs().mean().item()
    print(r)
    return r


def _timed_forward(model, ids, n=20, repeats=3):
    """Median over 3 repeats of the mean forward time over n calls, in milliseconds."""
    means = []
    with torch.no_grad():
        for _ in range(3):
            model(ids)
        for _ in range(repeats):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(n):
                model(ids)
            end.record()
            torch.cuda.synchronize()
            means.append(start.elapsed_time(end) / n)
    return sorted(means)[len(means) // 2]


def _trace_totals(path, calls):
    """GPU kernel time, and the GPU-timeline span of the 'rmsnorm' ranges, per forward pass, from a Chrome trace."""
    events = json.load(open(path, encoding="utf-8"))["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("args", {}).get("device", 0) == 0]
    norm = [e for e in events if e.get("cat") == "gpu_user_annotation" and e.get("name") == "rmsnorm"]
    fwd = [e for e in events if e.get("cat") == "gpu_user_annotation" and e.get("name") == "forward"]
    by_name = {}
    for e in kernels:
        by_name[e["name"][:80]] = by_name.get(e["name"][:80], 0) + e["dur"]
    top = sorted(by_name.items(), key=lambda kv: -kv[1])[:8]
    return {"kernel_ms": sum(e["dur"] for e in kernels) / 1000 / calls,
            "kernels_per_forward": len(kernels) / calls,
            "rmsnorm_gpu_span_ms": sum(e["dur"] for e in norm) / 1000 / calls,
            "forward_gpu_span_ms": sum(e["dur"] for e in fwd) / 1000 / calls,
            "top_kernels_ms": [[k, v / 1000 / calls] for k, v in top]}


def forward_profile():
    """Times the whole forward pass with the PyTorch norm, the Triton norm and no norm, at 3 batch sizes. Then profiles
    the 16 x 256 batch to measure how much GPU time the 49 norm layers take with each version."""
    from torch.profiler import ProfilerActivity, profile, record_function
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16).cuda().eval()
    original = modeling_qwen2.Qwen2RMSNorm.forward
    versions = {"torch": original,
                "triton": lambda self, h: rmsnorm_triton(h, self.weight, self.variance_epsilon),
                "none": lambda self, h: h}  # timing only: what the norm layers cost inside the model
    gen = torch.Generator(device="cuda").manual_seed(0)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__,
           "shapes": [], "profile": {}}
    for batch, seq in ((1, 256), (4, 256), (16, 256)):
        ids = torch.randint(0, 32000, (batch, seq), device="cuda", generator=gen)
        row = {"batch": batch, "seq": seq}
        for name, fwd in versions.items():
            modeling_qwen2.Qwen2RMSNorm.forward = fwd
            row[f"forward_ms_{name}"] = _timed_forward(model, ids)
        modeling_qwen2.Qwen2RMSNorm.forward = original
        res["shapes"].append(row)
        print(row)

    def labelled(fn):
        def forward(self, h):
            with record_function("rmsnorm"):
                return fn(self, h)
        return forward

    calls = 3
    for name in ("torch", "triton"):
        modeling_qwen2.Qwen2RMSNorm.forward = labelled(versions[name])
        with torch.no_grad():
            model(ids)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(calls):
                    with record_function("forward"):
                        model(ids)
                torch.cuda.synchronize()
        path = os.path.join(OUT, f"forward_trace_{name}.json")
        prof.export_chrome_trace(path)
        res["profile"][name] = _trace_totals(path, calls)
        os.remove(path)
        print(name, {k: v for k, v in res["profile"][name].items() if k != "top_kernels_ms"})
    modeling_qwen2.Qwen2RMSNorm.forward = original
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--forward" in sys.argv:
        json.dump(forward_profile(), open(os.path.join(OUT, "triton_forward.json"), "w"), indent=1)
        sys.exit(0)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__,
           "kernel": kernel_bench(), "model_forward": model_bench()}
    json.dump(res, open(os.path.join(OUT, "triton_rmsnorm.json"), "w"), indent=1)
