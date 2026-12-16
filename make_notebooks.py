"""Builds the Kaggle notebooks (a short smoke run and the full benchmark) from the code in src/.

Usage: python make_notebooks.py <kaggle-username>
The notebooks embed src/*.py with %%writefile, so the code that runs on Kaggle is the code in this folder.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
TITLE = "DPO Multi-GPU Benchmark"
# Same versions as the finance-headline-sentiment-dpo training run, so the timings compare with it.
PINS = "trl==1.16.0 peft==0.21.2 accelerate==1.15.0 transformers==5.20.2 datasets deepspeed"
VERSIONS = '!pip list 2>/dev/null | grep -iE "^(torch|triton|transformers|trl|peft|accelerate|deepspeed) "'


def slug(title):
    return title.lower().replace(" ", "-")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(name):
    return code(f"%%writefile {name}\n" + (SRC / name).read_text(encoding="utf-8"))


def notebook(cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


ZERO2 = '''
%%writefile ds_zero2.yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
deepspeed_config:
  zero_stage: 2
  gradient_accumulation_steps: 4
  offload_optimizer_device: none
  offload_param_device: none
mixed_precision: fp16
num_machines: 1
num_processes: 2
machine_rank: 0
use_cpu: false
'''

FSDP2 = '''
%%writefile fsdp2.yaml
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
fsdp_config:
  fsdp_version: 2
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: Qwen2DecoderLayer
  fsdp_reshard_after_forward: true
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_offload_params: false
  fsdp_cpu_ram_efficient_loading: false
  fsdp_activation_checkpointing: false
mixed_precision: fp16
num_machines: 1
num_processes: 2
machine_rank: 0
use_cpu: false
'''

FSDP1 = '''
%%writefile fsdp1.yaml
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
fsdp_config:
  fsdp_version: 1
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: Qwen2DecoderLayer
  fsdp_sharding_strategy: FULL_SHARD
  fsdp_use_orig_params: true
  fsdp_backward_prefetch: BACKWARD_PRE
  fsdp_sync_module_states: true
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_offload_params: false
mixed_precision: fp16
num_machines: 1
num_processes: 2
machine_rank: 0
use_cpu: false
'''

RUN_LIMITED = '''
import glob, json, os, signal, subprocess, time

def run_limited(cmd, log_path, limit_seconds, env=None):
    """Runs cmd in its own process group with a hard time limit, writing its output to log_path."""
    t0 = time.time()
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, **(env or {})})
        try:
            code = p.wait(timeout=limit_seconds)
        except subprocess.TimeoutExpired:
            code = "timed out"
        try:
            os.killpg(p.pid, signal.SIGKILL)  # ends any worker processes still holding the GPUs
        except ProcessLookupError:
            pass
        p.wait()
    print(open(log_path, errors="replace").read()[-2500:])
    print(f"--- exit {code} after {time.time() - t0:.0f} s")
    return code
'''


def cells(smoke):
    steps, warm, prof_steps, limit = ("4", "1", "6", 600) if smoke else ("40", "5", "8", 900)
    return [
        md(f"""
# DPO multi-GPU benchmark{' (smoke run)' if smoke else ''}

Times the DPO fine-tune from my finance-headline-sentiment-dpo project (Qwen2.5-0.5B-Instruct, LoRA rank 16,
DPO plus an SFT term) under 4 launchers on Kaggle's 2 T4 GPUs: 1 GPU, DDP, DeepSpeed ZeRO-2 and FSDP. Every
launcher trains on 32 preference pairs per optimizer step. Then it profiles each 2-GPU launcher with the PyTorch
Profiler, and benchmarks a fused RMSNorm kernel written in Triton against PyTorch.
"""),
        code("!nvidia-smi\n!python -c \"import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.device_count(), 'GPUs')\""),
        code(f"!pip install -q {PINS}\n# Kaggle ships an old torchao, and PEFT refuses to build LoRA layers while it is installed.\n!pip uninstall -y -q torchao\n{VERSIONS}"),
        writefile("finsent.py"),
        code('''
import random
from datasets import load_dataset
from finsent import to_pair

random.seed(0)
ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
train = ds["train"].shuffle(seed=42).select(range(2000))
pairs = train.map(to_pair, with_indices=True, remove_columns=train.column_names, load_from_cache_file=False)
pairs.save_to_disk("/kaggle/working/dpo_train")
print(len(pairs), pairs[0])
'''),
        writefile("bench_dpo.py"),
        code(ZERO2), code(FSDP2), code(FSDP1),
        code(RUN_LIMITED + f'''
os.makedirs("/kaggle/working/bench", exist_ok=True)
COMMON = {{"MAX_STEPS": "{steps}", "WARMUP": "{warm}"}}
runs = [
    ("1gpu", ["accelerate", "launch", "--num_processes", "1", "--mixed_precision", "fp16", "bench_dpo.py"],
     {{"CUDA_VISIBLE_DEVICES": "0", "GRAD_ACC": "8"}}),
    ("ddp", ["accelerate", "launch", "--multi_gpu", "--num_processes", "2", "--mixed_precision", "fp16", "bench_dpo.py"],
     {{"GRAD_ACC": "4"}}),
    ("zero2", ["accelerate", "launch", "--config_file", "ds_zero2.yaml", "bench_dpo.py"], {{"GRAD_ACC": "4"}}),
    ("fsdp2", ["accelerate", "launch", "--config_file", "fsdp2.yaml", "bench_dpo.py"], {{"GRAD_ACC": "4"}}),
]
status = {{}}
for label, cmd, env in runs:
    print(f"=== {{label}}")
    status[label] = run_limited(cmd, f"/kaggle/working/bench/log_{{label}}.txt", {limit}, {{**COMMON, **env, "LABEL": label}})
if status["fsdp2"] != 0:  # FSDP version 1 as the fallback, so FSDP is still measured
    print("=== fsdp1")
    status["fsdp1"] = run_limited(["accelerate", "launch", "--config_file", "fsdp1.yaml", "bench_dpo.py"],
                                  "/kaggle/working/bench/log_fsdp1.txt", {limit}, {{**COMMON, "GRAD_ACC": "4", "LABEL": "fsdp1"}})
json.dump(status, open("/kaggle/working/bench/status.json", "w"), indent=1)
print(status)
'''),
        code(f'''
# PyTorch Profiler: 3 profiled steps of each 2-GPU launcher that worked, on rank 0.
prof_cmds = {{"ddp": ["accelerate", "launch", "--multi_gpu", "--num_processes", "2", "--mixed_precision", "fp16", "bench_dpo.py"],
             "zero2": ["accelerate", "launch", "--config_file", "ds_zero2.yaml", "bench_dpo.py"],
             "fsdp2": ["accelerate", "launch", "--config_file", "fsdp2.yaml", "bench_dpo.py"],
             "fsdp1": ["accelerate", "launch", "--config_file", "fsdp1.yaml", "bench_dpo.py"]}}
for label, cmd in prof_cmds.items():
    if status.get(label) == 0:
        print(f"=== profile {{label}}")
        status[label + "_profile"] = run_limited(cmd, f"/kaggle/working/bench/log_profile_{{label}}.txt", {limit},
                                                 {{"MAX_STEPS": "{prof_steps}", "WARMUP": "1", "GRAD_ACC": "4",
                                                   "PROFILE": "1", "LABEL": label + "_profile"}})
json.dump(status, open("/kaggle/working/bench/status.json", "w"), indent=1)
'''),
        writefile("rmsnorm_triton.py"),
        code(f'''
status["triton"] = run_limited(["python", "rmsnorm_triton.py"{', "--smoke"' if smoke else ''}],
                               "/kaggle/working/bench/log_triton.txt", 600)
json.dump(status, open("/kaggle/working/bench/status.json", "w"), indent=1)
'''),
        code('''
import gzip, shutil
rows = []
for f in sorted(glob.glob("/kaggle/working/bench/bench_*.json")):
    b = json.load(open(f))
    mems = [json.load(open(m)) for m in sorted(glob.glob(f"/kaggle/working/bench/mem_{b['label']}_rank*.json"))]
    b["peak_mem_gb_per_gpu"] = [round(m["peak_mem_gb"], 2) for m in mems]
    json.dump(b, open(f, "w"), indent=1)
    rows.append(b)
print(f"{'launcher':16}{'GPUs':>5}{'s/step':>8}{'pairs/s':>9}{'peak GB/GPU':>14}{'last loss':>10}{'skipped':>9}")
for b in rows:
    print(f"{b['label']:16}{b['num_processes']:>5}{b['mean_step_s']:>8.2f}{b['pairs_per_s']:>9.1f}"
          f"{max(b['peak_mem_gb_per_gpu'] or [0]):>14.2f}{(b['losses'] or [float('nan')])[-1]:>10.3f}"
          f"{len(b.get('skipped_steps') or []):>9}")
# Chrome traces are large; compress them so the output downloads quickly.
for t in glob.glob("/kaggle/working/bench/*_trace.json"):
    with open(t, "rb") as src, gzip.open(t + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    os.remove(t)
shutil.rmtree("/kaggle/working/dpo_train", ignore_errors=True)
for d in glob.glob("/kaggle/working/bench/ckpt_*"):
    shutil.rmtree(d, ignore_errors=True)
print(json.load(open("/kaggle/working/bench/status.json")))
'''),
    ]


def forward_cells():
    return [
        md("""
# RMSNorm inside the forward pass

Times Qwen2.5-0.5B-Instruct's forward pass on 1 T4 GPU with Hugging Face's RMSNorm, my Triton RMSNorm and no norm
at all, at 3 batch sizes. Then it profiles the 16 x 256 batch to measure the norm layers' share of GPU time.
"""),
        code("!nvidia-smi\n!python -c \"import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__)\""),
        code("!pip install -q transformers==5.20.2\n" + VERSIONS),
        writefile("rmsnorm_triton.py"),
        code(RUN_LIMITED + '''
os.makedirs("/kaggle/working/bench", exist_ok=True)
code = run_limited(["python", "rmsnorm_triton.py", "--forward"], "/kaggle/working/bench/log_forward.txt", 900,
                   {"CUDA_VISIBLE_DEVICES": "0"})
print(code)
print(open("/kaggle/working/bench/triton_forward.json").read() if code == 0 else "failed")
'''),
    ]


def build(user):
    for kind in ("smoke", "bench", "forward"):
        title = TITLE + {"smoke": " Smoke", "bench": "", "forward": " Forward Profile"}[kind]
        d = ROOT / "notebooks" / kind
        d.mkdir(parents=True, exist_ok=True)
        name = f"{kind}.ipynb"
        nb_cells = forward_cells() if kind == "forward" else cells(kind == "smoke")
        (d / name).write_text(json.dumps(notebook(nb_cells), indent=1), encoding="utf-8")
        meta = {"id": f"{user}/{slug(title)}", "title": title, "code_file": name, "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [], "model_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print("wrote", d)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "KAGGLE_USERNAME")
