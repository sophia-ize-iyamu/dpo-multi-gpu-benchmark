"""Times the DPO fine-tune from finance-headline-sentiment-dpo under different multi-GPU launchers.

Same model, data, LoRA adapter and loss as that project's train_dpo.py. What changes is the launcher, set by
`accelerate launch` outside this script. Every launcher trains on 32 pairs per optimizer step, so the runs compare.

Environment variables:
  LABEL       name of the launcher, used in the output file name
  MAX_STEPS   optimizer steps to time (default 40)
  GRAD_ACC    gradient accumulation steps (4 on 2 GPUs, 8 on 1 GPU, so each step still sees 32 pairs)
  WARMUP      steps left out of the timing, because the first steps include compilation and allocator growth
  PROFILE=1   wraps steps 3 to 5 in the PyTorch Profiler on rank 0 and saves the top operators and a trace
"""
import json
import os
import time

import torch
from datasets import load_from_disk
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_DIR = os.environ.get("DATA_DIR", "/kaggle/working/dpo_train")
OUT = os.environ.get("OUT", "/kaggle/working/bench")
LABEL = os.environ.get("LABEL", "run")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "40"))
GRAD_ACC = int(os.environ.get("GRAD_ACC", "4"))
WARMUP = int(os.environ.get("WARMUP", "5"))
PROFILE = os.environ.get("PROFILE") == "1"
RANK = int(os.environ.get("RANK", "0"))
os.makedirs(OUT, exist_ok=True)


class StepTimer(TrainerCallback):
    """Records the wall time of every optimizer step, the loss, and peak GPU memory on this rank."""

    def __init__(self):
        self.times, self.skipped, self.t0, self.trainer = [], [], None, None

    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self.t0)
        # A step is skipped when fp16 gradients overflow. With fused AdamW the skip happens inside the optimizer
        # kernel and isn't flagged here, so the final loss scale is saved too.
        acc = getattr(self.trainer, "accelerator", None)
        self.skipped.append(bool(getattr(acc, "optimizer_step_was_skipped", False)))


class Profile(TrainerCallback):
    """PyTorch Profiler over 3 steps on rank 0, after 2 warm-up steps."""

    def __init__(self):
        self.prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
            record_shapes=True, profile_memory=True)
        self.prof.__enter__()

    def on_step_end(self, args, state, control, **kw):
        self.prof.step()

    def finish(self):
        self.prof.__exit__(None, None, None)
        try:  # PyTorch 2.4+ names it "device"; older versions only accept "cuda"
            table = self.prof.key_averages().table(sort_by="self_device_time_total", row_limit=25)
        except (AttributeError, KeyError, ValueError):
            table = self.prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25)
        open(os.path.join(OUT, f"profile_{LABEL}_top_ops.txt"), "w").write(table)
        rows = []
        for e in self.prof.key_averages():
            rows.append({"name": e.key, "calls": e.count,
                         "self_cuda_ms": getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000,
                         "cpu_ms": e.cpu_time_total / 1000})
        rows.sort(key=lambda r: -r["self_cuda_ms"])
        json.dump(rows[:60], open(os.path.join(OUT, f"profile_{LABEL}_ops.json"), "w"), indent=1)
        self.prof.export_chrome_trace(os.path.join(OUT, f"profile_{LABEL}_trace.json"))
        print(table)


# With DeepSpeed's default fp16 setting (hysteresis 2), the loss scale stays unchanged at the 1st overflow, so more
# early steps are skipped than with PyTorch's GradScaler. These settings match GradScaler (start at 2^16, halve on
# every overflow, double after 2,000 clean steps), so the launchers differ only in how the work is split. The config
# passed to DeepSpeed is saved with the results.
DS_FP16 = {"loss_scale": 0, "initial_scale_power": 16, "hysteresis": 1, "loss_scale_window": 2000, "min_loss_scale": 1}
DS_CONFIG_USED = {}
if os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true":
    import deepspeed

    _ds_initialize = deepspeed.initialize

    def _initialize(*a, **k):
        cfg = k.get("config_params", k.get("config"))
        if isinstance(cfg, dict) and isinstance(cfg.get("fp16"), dict) and cfg["fp16"].get("enabled") in (True, "auto"):
            cfg["fp16"].update(DS_FP16)
        if isinstance(cfg, dict):
            DS_CONFIG_USED.update(json.loads(json.dumps(cfg, default=str)))
        return _ds_initialize(*a, **k)

    deepspeed.initialize = _initialize

tok = AutoTokenizer.from_pretrained(MODEL)
# Transformers 5 loads the checkpoint's own type (bf16). Under fp16 autocast, the frozen base weights are cast to
# fp16 for each matrix multiply; PEFT keeps the LoRA weights in fp32. DeepSpeed instead converts the model to fp16.
model = AutoModelForCausalLM.from_pretrained(MODEL)
train = load_from_disk(DATA_DIR)

args = DPOConfig(
    output_dir=os.path.join(OUT, "ckpt_" + LABEL),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=5e-5,
    num_train_epochs=1,
    beta=0.1,
    loss_type=["sigmoid", "sft"],
    loss_weights=[1.0, 1.0],
    max_length=256,
    bf16=False,  # T4s have no bf16
    fp16=True,
    logging_steps=1,  # a loss for every step, so the launchers' loss curves can be compared
    save_strategy="no",
    report_to="none",
    seed=42,
    max_steps=MAX_STEPS,
    dataloader_drop_last=True,
)
peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
timer = StepTimer()
callbacks = [timer]
prof = Profile() if PROFILE and RANK == 0 else None
if prof:
    callbacks.append(prof)
trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=train, processing_class=tok,
                     peft_config=peft_config, callbacks=callbacks)
timer.trainer = trainer
torch.cuda.reset_peak_memory_stats()
t_start = time.perf_counter()
trainer.train()
wall = time.perf_counter() - t_start
if prof:
    prof.finish()

acc = trainer.accelerator
timed = timer.times[WARMUP:] if len(timer.times) > WARMUP else timer.times
pairs_per_step = args.per_device_train_batch_size * GRAD_ACC * acc.num_processes
rank_info = {"rank": acc.process_index, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
             "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
json.dump(rank_info, open(os.path.join(OUT, f"mem_{LABEL}_rank{acc.process_index}.json"), "w"))
if acc.is_main_process:
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    lrs = [h["learning_rate"] for h in trainer.state.log_history if "learning_rate" in h]
    mean_step = sum(timed) / len(timed)
    final_scale = None
    try:  # PyTorch GradScaler (DDP, FSDP2, 1 GPU) or the DeepSpeed ZeRO optimizer's scaler
        if getattr(acc, "scaler", None) is not None:
            final_scale = float(acc.scaler.get_scale())
        elif hasattr(trainer.model_wrapped, "optimizer"):
            final_scale = float(getattr(trainer.model_wrapped.optimizer, "loss_scale"))
    except Exception as e:  # noqa: BLE001, a missing scale must not lose the timing results
        final_scale = f"unavailable: {e}"
    summary = {
        "label": LABEL,
        "distributed_type": str(acc.distributed_type),
        "num_processes": acc.num_processes,
        "grad_acc": GRAD_ACC,
        "pairs_per_step": pairs_per_step,
        "steps": len(timer.times),
        "timed_steps": len(timed),
        "mean_step_s": mean_step,
        "pairs_per_s": pairs_per_step / mean_step,
        "train_wall_s": wall,
        "step_times_s": timer.times,
        "losses": losses,
        "learning_rates": lrs,
        "skipped_steps": [i + 1 for i, s in enumerate(timer.skipped) if s],
        "final_loss_scale": final_scale,
        "deepspeed_fp16": DS_CONFIG_USED.get("fp16"),
        "deepspeed_zero": DS_CONFIG_USED.get("zero_optimization"),
        "log_history": trainer.state.log_history,
        "torch": torch.__version__,
        "profiled": PROFILE,
    }
    json.dump(summary, open(os.path.join(OUT, f"bench_{LABEL}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("step_times_s", "log_history")}, indent=1))
