"""Splits the GPU time in a PyTorch Profiler trace into kernel types, and measures how much communication is exposed.

Some time is counted twice in the operator table from `key_averages()`, since an `aten::mm` row includes its GEMM
kernels. So only GPU events (kernels, memory copies and memsets) on device 0 are read here, from the raw Chrome trace.

Exposed communication is NCCL time with no compute kernel running at the same moment on any stream. That part of
the communication time is added to the step time in full; the rest overlaps with compute.

All-gather calls are counted by size, since only some of them carry weights. The others move a few values each, and DDP
makes the same ones.

Usage: python src/profile_summary.py out.json label=trace.json.gz [label=trace.json.gz ...]
"""
import gzip
import json
import sys

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
WEIGHT_VALUES = 100  # an all-gather of fewer values than this isn't collecting weights
ORDER = ["matrix multiply", "attention", "communication", "copies and casts", "optimizer", "other elementwise"]


def kind(name, cat):
    n = name.lower()
    if "nccl" in n:
        return "communication"
    if cat in ("gpu_memcpy", "gpu_memset") or "copy" in n or "split_with_sizes" in n or "cat_" in n or "memset" in n:
        return "copies and casts"
    if "fmha" in n or "attention" in n or "flash" in n:
        return "attention"
    if "gemm" in n or "s1688" in n or "cutlass" in n or "cublas" in n:
        return "matrix multiply"
    if "multi_tensor_apply" in n or "adam" in n:
        return "optimizer"
    return "other elementwise"


def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(merged):
    return sum(e - s for s, e in merged)


def overlap(a, b):
    """Total length of the intersection of 2 merged interval lists."""
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def summarize(path, steps=3):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        trace = json.load(f)
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    gpu = [e for e in events if e.get("cat") in GPU_CATS and e.get("ph") == "X"
           and e.get("args", {}).get("device", 0) == 0]
    by_kind = {k: 0.0 for k in ORDER}
    comm, compute = [], []
    for e in gpu:
        k = kind(e["name"], e["cat"])
        by_kind[k] += e["dur"]
        (comm if k == "communication" else compute).append((e["ts"], e["ts"] + e["dur"]))
    comm_u, compute_u = union(comm), union(compute)
    busy = union(comm + compute)
    start, end = min(s for s, _ in busy), max(e for _, e in busy)
    gathers = [int(e["args"].get("In msg nelems", 0)) for e in gpu if "allgather" in e["name"].lower()]
    ms = 1000.0 * steps  # trace times are in microseconds; report milliseconds per profiled step
    return {
        "profiled_steps": steps,
        "window_ms_per_step": (end - start) / ms,
        "busy_ms_per_step": length(busy) / ms,
        "idle_ms_per_step": ((end - start) - length(busy)) / ms,
        "kernel_ms_per_step": {k: v / ms for k, v in by_kind.items()},
        "communication_ms_per_step": length(comm_u) / ms,
        "exposed_communication_ms_per_step": (length(comm_u) - overlap(comm_u, compute_u)) / ms,
        "all_gather_calls_per_step": len(gathers) / steps,
        "all_gather_weight_calls_per_step": sum(n >= WEIGHT_VALUES for n in gathers) / steps,
        "streams": sorted({e["args"].get("stream") for e in gpu if "stream" in e.get("args", {})}),
        "gpu_events": len(gpu),
    }


if __name__ == "__main__":
    out = {}
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        out[label] = summarize(path)
        print(label, json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in out[label].items()
                                 if k not in ("kernel_ms_per_step", "streams")}))
        print("   ", {k: round(v, 1) for k, v in out[label]["kernel_ms_per_step"].items()})
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
