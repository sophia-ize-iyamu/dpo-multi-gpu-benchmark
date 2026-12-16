"""Draws the README charts from the files in results/ (copied from the Kaggle notebook output)."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
DOCS = Path(os.environ.get("DOCS_DIR", ROOT / "docs"))
SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#a8a7a1"
# One colour per launcher, in a fixed order; the 4 were checked together for colour-blind separation.
LAUNCHERS = [("1gpu", "1 GPU", "#2a78d6"), ("ddp", "DDP", "#eb6834"),
             ("zero2", "ZeRO-2", "#173f6e"), ("fsdp2", "FSDP2", "#b8458f")]
COMPUTE, EXPOSED, IDLE = INK2, "#0b6e4f", "#d6d5d0"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side == ("bottom" if axis == "y" else "left"))
    ax.tick_params(length=0)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)


def footer(fig, text):
    fig.text(0.01, 0.015, text, fontsize=8, color=INK2, ha="left", va="bottom")


def runs():
    out = []
    for key, name, color in LAUNCHERS:
        path = RES / "bench" / f"bench_{key}.json"
        if path.exists():
            out.append((key, name, color, json.loads(path.read_text(encoding="utf-8"))))
    return out


def bar_panel(ax, names, values, colors, heading, fmt):
    bars = ax.bar(names, values, color=colors, width=0.6, edgecolor=SURFACE, linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.18)
    title(ax, heading)
    style(ax)


def throughput_memory(rs):
    names = [n for _, n, _, _ in rs]
    colors = [c for _, _, c, _ in rs]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    bar_panel(a1, names, [b["pairs_per_s"] for *_, b in rs], colors, "Training pairs per second", lambda v: f"{v:.1f}")
    bar_panel(a2, names, [max(b["peak_mem_gb_per_gpu"]) for *_, b in rs], colors,
              "Peak memory per GPU (GB)", lambda v: f"{v:.2f}")
    steps = rs[0][3]["timed_steps"]
    footer(fig, f"Kaggle, 2 Tesla T4 GPUs, fp16. Mean of {steps} timed steps, 32 preference pairs per step. "
                "Peak memory is PyTorch's allocated maximum on each GPU.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(DOCS / "throughput_memory.png", dpi=160)
    plt.close(fig)


def loss_curves(rs):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ref = next(b["losses"] for k, _, _, b in rs if k == "ddp")
    gaps = []
    for key, name, color, b in rs:
        losses = b["losses"]
        xs = list(range(1, len(losses) + 1))
        ax.plot(xs, losses, color=color, linewidth=2, label=f"{name}, last {losses[-1]:.3f}", solid_joinstyle="round")
        if key != "ddp":
            gaps.append(f"{name} {max(abs(a - c) for a, c in zip(losses, ref)):.3f}")
    title(ax, "Training loss at every step (DPO plus SFT)")
    ax.set_xlabel("Training step")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_xlim(0, len(ref) + 1)
    style(ax)
    footer(fig, "Same data order, seed and 32 pairs per step on every launcher. Largest gap from DDP at any step: "
                + ", ".join(gaps) + ".")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(DOCS / "loss_curves.png", dpi=160)
    plt.close(fig)


def step_breakdown(rs):
    prof = load("profile_summary.json")
    step_ms = {k: b["mean_step_s"] * 1000 for k, _, _, b in rs}
    keys = [(k, n) for k, n, _, _ in rs if k in prof]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for i, (k, n) in enumerate(keys):
        p = prof[k]
        exposed = p["exposed_communication_ms_per_step"]
        parts = [(p["busy_ms_per_step"] - exposed, COMPUTE, "GPU compute and copies"),
                 (exposed, EXPOSED, "Exposed communication (no overlap with compute)"),
                 (max(step_ms[k] - p["busy_ms_per_step"], 0), IDLE, "GPU idle (estimate)")]
        left = 0
        for v, c, lab in parts:
            ax.barh(i, v, left=left, color=c, height=0.55, edgecolor=SURFACE, linewidth=2, label=lab if i == 0 else None)
            if v > 120:
                ax.text(left + v / 2, i, f"{v:,.0f}", ha="center", va="center", fontsize=9,
                        color=SURFACE if c != IDLE else INK)
            left += v
    ax.set_yticks(range(len(keys)), [n for _, n in keys])
    ax.invert_yaxis()
    ax.set_xlabel("Milliseconds per training step, GPU 0")
    ax.set_title("Training step time on GPU 0", loc="left", fontsize=11, fontweight="bold", color=INK, pad=30)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    style(ax, axis="x")
    footer(fig, "GPU time from the PyTorch Profiler (3 steps, rank 0). Bar length is the mean step time without the "
                "profiler, so the light grey part is an estimate.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(DOCS / "step_breakdown.png", dpi=160)
    plt.close(fig)


def triton_chart():
    t = load("bench/triton_rmsnorm.json")
    rows = t["kernel"]
    labels = [f"{r['rows']:,}" for r in rows]
    x = range(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    w = 0.38
    for off, key, name, color in ((-w / 2, "torch_ms", "PyTorch (Hugging Face)", MUTED),
                                  (w / 2, "triton_ms", "Triton kernel", "#2a78d6")):
        vals = [r[key] * 1000 for r in rows]
        bars = a1.bar([i + off for i in x], vals, width=w, color=color, edgecolor=SURFACE, linewidth=2, label=name)
        for b, v in zip(bars, vals):
            a1.annotate(f"{v:,.0f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.tick_params(which="minor", length=0)
    a1.set_xticks(list(x), labels)
    a1.set_xlabel("Rows of 896 values (fp16)")
    a1.legend(frameon=False, loc="upper left")
    title(a1, "Time per RMSNorm call (microseconds, log scale)")
    style(a1)
    for key, name, color in (("torch_gbps", "PyTorch (Hugging Face)", MUTED), ("triton_gbps", "Triton kernel", "#2a78d6")):
        vals = [r[key] for r in rows]
        a2.plot(list(x), vals, color=color, linewidth=2, marker="o", markersize=7, label=name,
                markeredgecolor=SURFACE, markeredgewidth=2)
        a2.annotate(f"{vals[-1]:.0f}", (len(rows) - 1, vals[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK, fontweight="bold")
    a2.axhline(320, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    a2.annotate("T4 peak, 320 GB/s", (0, 320), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
    a2.set_ylim(0, 360)
    a2.set_xticks(list(x), labels)
    a2.set_xlabel("Rows of 896 values (fp16)")
    title(a2, "Memory bandwidth reached (GB/s)")
    style(a2)
    note = f"Tesla T4, Triton {t['triton']}."
    fwd = RES / "forward" / "triton_forward.json"
    if fwd.exists():
        prof = json.loads(fwd.read_text(encoding="utf-8"))["profile"]
        note += (f" In the model (16 x 256 tokens), GPU time in the {t['model_forward']['rmsnorm_modules']} norm layers fell "
                 f"from {prof['torch']['rmsnorm_gpu_span_ms']:.1f} to {prof['triton']['rmsnorm_gpu_span_ms']:.1f} ms per forward pass.")
    footer(fig, note)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(DOCS / "triton_rmsnorm.png", dpi=160)
    plt.close(fig)


def launcher_layout():
    """What each GPU holds under DDP, ZeRO-2 and FSDP2, and the traffic between the 2 GPUs."""
    import textwrap
    from matplotlib.patches import Rectangle
    colors = {k: c for k, _, c in LAUNCHERS}
    rows = (("ddp", "DDP", 1.0, 1.0, "All-reduce gradients after the backward pass"),
            ("zero2", "ZeRO-2", 1.0, 0.5, "Reduce-scatter gradients, then all-gather the updated weights"),
            ("fsdp2", "FSDP2", 0.5, 0.5, "All-gather each layer's weights before its forward and backward pass, "
                                         "and reduce-scatter gradients"))
    fig = plt.figure(figsize=(10, 3.3))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")
    ax.text(1, 31, "What each GPU holds, and what crosses between them", fontsize=11, fontweight="bold",
            color=INK, va="center")
    ax.text(1, 28.6, "Top bar: weights. Bottom bar: gradients and optimizer state. The filled part is held on that GPU.",
            fontsize=8.5, color=INK2, va="center")
    cells = ((11, 31, "GPU 0", "left"), (36, 56, "GPU 1", "right"))
    for x0, x1, name, _ in cells:
        ax.text((x0 + x1) / 2, 25.6, name, fontsize=9, fontweight="bold", color=INK2, ha="center", va="center")
    ax.text(62, 25.6, "Traffic between the 2 GPUs", fontsize=9, fontweight="bold", color=INK2, va="center")
    for i, (key, name, weights, state, traffic) in enumerate(rows):
        yc = 21 - 7 * i
        if i:
            ax.plot([1, 99], [yc + 3.5, yc + 3.5], color=GRID, linewidth=1)
        ax.add_patch(Rectangle((1, yc - 0.6), 1.2, 1.2, color=colors[key]))
        ax.text(3, yc, name, fontsize=10, fontweight="bold", color=INK, va="center")
        for x0, x1, _, side in cells:
            for frac, y in ((weights, yc + 0.3), (state, yc - 1.8)):
                ax.add_patch(Rectangle((x0, y), x1 - x0, 1.5, color=GRID, linewidth=0))
                width = (x1 - x0) * frac
                start = x0 if (frac == 1 or side == "left") else x1 - width
                ax.add_patch(Rectangle((start, y), width, 1.5, color=colors[key], linewidth=0))
                ax.text(x1 + 0.6, y + 0.75, "all" if frac == 1 else "half", fontsize=8, color=INK, va="center")
        ax.text(62, yc, "\n".join(textwrap.wrap(traffic, 58)), fontsize=8.5, color=INK, va="center", linespacing=1.4)
    footer(fig, "Gradients and optimizer state exist only for the 8.8 million LoRA parameters. "
                "Traffic between the 2 T4 GPUs goes over PCIe.")
    fig.savefig(DOCS / "launcher_layout.png", dpi=160)
    plt.close(fig)


def forward_chart():
    """GPU time in the norm layers, GPU time in all kernels and kernels launched, per forward pass."""
    prof = load("forward/triton_forward.json")["profile"]
    names = ["PyTorch norm", "Triton norm"]
    colors = [MUTED, "#2a78d6"]
    panels = (("rmsnorm_gpu_span_ms", "Norm layers, GPU time (ms)", lambda v: f"{v:.1f}"),
              ("kernel_ms", "All kernels, GPU time (ms)", lambda v: f"{v:.1f}"),
              ("kernels_per_forward", "Kernels launched", lambda v: f"{v:,.0f}"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, (key, heading, fmt) in zip(axes, panels):
        bar_panel(ax, names, [prof["torch"][key], prof["triton"][key]], colors, heading, fmt)
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    norm_cut = 1 - prof["triton"]["rmsnorm_gpu_span_ms"] / prof["torch"]["rmsnorm_gpu_span_ms"]
    all_cut = 1 - prof["triton"]["kernel_ms"] / prof["torch"]["kernel_ms"]
    footer(fig, f"Tesla T4, PyTorch Profiler, mean of 3 forward passes of 16 x 256 tokens. GPU time fell "
                f"{norm_cut:.0%} in the norm layers and {all_cut:.1%} across all kernels.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(DOCS / "forward_norm_gpu_time.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    rs = runs()
    throughput_memory(rs)
    loss_curves(rs)
    step_breakdown(rs)
    triton_chart()
    forward_chart()
    launcher_layout()
    print("wrote", sorted(p.name for p in DOCS.glob("*.png")))
