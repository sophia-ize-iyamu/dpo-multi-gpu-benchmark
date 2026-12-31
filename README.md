# DPO Multi-GPU Benchmark

![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![DeepSpeed 0.20.3](https://img.shields.io/badge/DeepSpeed-0.20.3-0A66C2)
![Triton 3.6](https://img.shields.io/badge/Triton-3.6-2A78D6)
![Hugging Face TRL 1.16](https://img.shields.io/badge/Hugging%20Face%20TRL-1.16-FFD21E?logo=huggingface&logoColor=black)
![NVIDIA, 2 Tesla T4 GPUs](https://img.shields.io/badge/NVIDIA-2%20Tesla%20T4-76B900?logo=nvidia&logoColor=white)
![Kaggle notebooks](https://img.shields.io/badge/Kaggle-notebooks-20BEFF?logo=kaggle&logoColor=white)

I timed the DPO (direct preference optimization) fine-tune from my [finance headline sentiment project](https://github.com/sophia-ize-iyamu/finance-headline-sentiment-dpo) under 4 launchers on 1 or 2 T4 GPUs, then profiled the 3 that use 2 GPUs. I also wrote a fused RMSNorm (root mean square normalization) kernel in Triton and tested it inside the model.

![Explainer video, 88 seconds. An AI is trained on practice questions, at 8.8 a second on 1 GPU. With a copy of the AI on each of 2 GPUs, training is 1.92x as fast. With the AI split between them, pieces are swapped at every step, and training is 1.43x as fast, with 1.19 GB of memory per GPU instead of 1.48 GB. Then my results: 4 launchers timed, 0.82 seconds of waiting for the other GPU in each 2.56-second FSDP2 step, and a Triton kernel that cut GPU time in the 49 norm layers from 33.6 to 3.0 ms per forward pass.](docs/dpo-multi-gpu-benchmark-demo.webp)

*In the video, a question is 1 training pair: a headline, a right answer and a wrong one (a wrong label, or the right label in the wrong format). Swaps are the all-gather calls used to collect the other half of each layer in the split version (FSDP2). Waiting is its exposed communication, from 3 profiled steps on GPU 0.*

![Training pairs per second and peak memory per GPU for each launcher](docs/throughput_memory.png)

*Kaggle, 13 Dec 2026. Training under DDP (Distributed Data Parallel) was 1.92x as fast as on 1 GPU. FSDP2 (Fully Sharded Data Parallel, version 2) had the lowest memory per GPU and 25.8% fewer pairs per second than DDP.*

## Summary

| Model | Qwen2.5-0.5B-Instruct with a rank-16 LoRA (low-rank adaptation) adapter, 8.8 million trainable parameters |
|---|---|
| Training | DPO plus an SFT (supervised fine-tuning) term on 2,000 preference pairs, 32 pairs per step, 40 steps, fp16 (16-bit floating point) |
| Hardware | Kaggle, 2 NVIDIA Tesla T4 GPUs with 16 GB each |
| Launchers | 1 GPU, DDP, DeepSpeed ZeRO-2 (Zero Redundancy Optimizer, stage 2) and FSDP2, all started with Hugging Face Accelerate |
| Fastest | DDP: 16.8 pairs per second, 1.92x the 1-GPU rate |
| Least memory | FSDP2: 1.19 GB per GPU, 0.29 GB less than DDP |
| Loss | ZeRO-2 and FSDP2 within 0.010 of DDP at every step |
| Triton RMSNorm | 9.2x to 10.2x as fast as the Hugging Face version per call, at 202 to 243 GB/s. In the model, GPU time in the norm layers fell from 33.6 to 3.0 ms per forward pass. |

## Links

- [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/sophiaizeiyamu/dpo-multi-gpu-benchmark) Benchmark notebook
- [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/sophiaizeiyamu/dpo-multi-gpu-benchmark-forward-profile) Forward-pass notebook
- [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/sophiaizeiyamu/dpo-multi-gpu-benchmark-smoke) Smoke-run notebook

## Goal

I wanted to measure the speed and memory of each launcher on a small fine-tuning job, and to find out where the time in a training step is spent. I also wanted practice writing a GPU kernel and checking it against a reference.

## Method

### Training job

- Same model, data, LoRA settings and loss as `train_dpo.py` in the sentiment project. LoRA rank 16 on all linear layers, learning rate 5e-5, beta 0.1 and sequences up to 256 tokens.
- Each launcher trains on 32 pairs per optimizer step. On 2 GPUs that's 4 pairs per GPU with 4 accumulation steps; on 1 GPU it's 8 accumulation steps.
- Each launcher ran 40 steps with the same seed and data order. I timed steps 6 to 40, with a `torch.cuda.synchronize()` at the start and end of each step.
- fp16 mixed precision, since T4 GPUs have no bf16 (bfloat16, a 16-bit format with the range of 32-bit floats) support. Transformers 5 loads the base weights in bf16, the checkpoint's own type.
- Versions: PyTorch 2.11.0 (CUDA 13.0), Transformers 5.20.2, TRL (Transformer Reinforcement Learning) 1.16.0, PEFT (parameter-efficient fine-tuning) 0.21.2, Accelerate 1.15.0, DeepSpeed 0.20.3, Triton 3.6.0.

### Launchers

| Launcher | Setting |
|---|---|
| 1 GPU | `accelerate launch --num_processes 1` |
| DDP | `accelerate launch --multi_gpu --num_processes 2` |
| ZeRO-2 | DeepSpeed stage 2 with no offload, from `ds_zero2.yaml` |
| FSDP2 | 1 shard unit per Qwen2 decoder layer, weights resharded after each forward pass, from `fsdp2.yaml` |

![What each GPU holds under DDP, ZeRO-2 and FSDP2, and the traffic between the 2 GPUs](docs/launcher_layout.png)

### Profiling

- For each 2-GPU launcher, I ran 8 more steps with the PyTorch Profiler on rank 0, recording steps 3 to 5.
- With `src/profile_summary.py`, I added up the GPU time in each Chrome trace by kernel type, and counted the all-gather calls.
- I also measured exposed communication: NCCL (NVIDIA Collective Communications Library) time with no compute kernel running on the GPU at the same moment. All exposed communication time is added to the step time.

### Triton kernel

- In Hugging Face Transformers, Qwen2's RMSNorm is computed with 8 separate PyTorch operations. They are: cast to fp32 (32-bit floating point), square, mean, add epsilon, reciprocal square root, multiply, cast back and multiply by the weight. The whole activation is read and written for each one.
- I wrote 1 Triton kernel with 1 row per program. Each activation is read once and written once, with the arithmetic in fp32.
- I checked it against the Hugging Face formula at 4 sizes and timed both with `triton.testing.do_bench`.
- Then I swapped it into all 49 RMSNorm layers of the model, timed the forward pass and compared the logits with an fp32 run.

## Results

### Speed and memory

| Launcher | Seconds per step (standard deviation) | Pairs per second | Speed-up over 1 GPU | Peak memory per GPU | Loss at step 40 |
|---|---|---|---|---|---|
| 1 GPU | 3.65 (0.08) | 8.8 | 1.00x | 1.41 GB | 0.290 |
| DDP | 1.90 (0.06) | 16.8 | 1.92x | 1.48 GB | 0.290 |
| ZeRO-2 | 1.91 (0.11) | 16.8 | 1.91x | 2.23 GB | 0.293 |
| FSDP2 | 2.56 (0.07) | 12.5 | 1.43x | 1.19 GB | 0.290 |

DDP's speed-up was 96% of a perfect 2x. ZeRO-2 ran at DDP's speed with 0.75 GB more per GPU. With ZeRO-2, gradients and optimizer state are split across GPUs. Here those exist only for the 8.8 million LoRA parameters, about 35 MB in fp32. I didn't break down the extra 0.75 GB.

With FSDP2, the frozen base weights are split too, and memory per GPU was 0.29 GB lower than under DDP. It isn't half of DDP's, because each GPU also holds its activations and a full copy of each layer while that layer runs. I didn't break down the 1.19 GB. Each layer's weights are collected just before it runs, in every forward and backward pass, and throughput was 25.8% lower than DDP's.

### Loss match

![Training loss at every step for each launcher](docs/loss_curves.png)

ZeRO-2 and FSDP2 stayed within 0.010 of DDP's loss at every step. The 1-GPU loss differed by up to 0.225 in the first 4 steps and by at most 0.099 from step 10 on. In all 3 of the 2-GPU runs, the 1st update was skipped after an fp16 overflow. Their loss moved only from 0.917 to 0.908 between steps 1 and 2. On 1 GPU, the 1st update was applied, and the loss fell to 0.683.

#### fp16 loss scaling

<details>
<summary>Show the loss-scale details</summary>

My 6-step test run used DeepSpeed's default fp16 settings. At step 5, ZeRO-2's loss was 0.817 and DDP's was 0.685, on the same data. ZeRO-2's learning rate was 2 steps behind, since in DeepSpeed the schedule isn't stepped on a skipped step. With the default `hysteresis: 2`, the loss scale stays unchanged at the 1st overflow, so the next step can overflow too.

For the full run, I set DeepSpeed's scaler to PyTorch's GradScaler defaults: start at 2^16, halve on every overflow and double after 2,000 clean steps. Under ZeRO-2, steps 1 and 23 were then skipped, and the loss scale ended at 16,384, the same scale as under DDP and FSDP2.

With PyTorch 2.8 or later, the default optimizer in Transformers is fused AdamW. An overflowed update is skipped inside its kernel, and the learning-rate schedule is still stepped. By step 40, ZeRO-2's learning rate was 2 steps behind DDP's, and that lag is part of the reason for the 0.010 gap.

</details>

### Time per step

![GPU compute, exposed communication and idle time in each training step](docs/step_breakdown.png)

| GPU 0, per training step | DDP | ZeRO-2 | FSDP2 |
|---|---|---|---|
| Matrix multiply | 414 ms | 509 ms | 538 ms |
| Attention | 36 ms | 46 ms | 39 ms |
| Copies and type casts | 327 ms | 62 ms | 319 ms |
| Other elementwise kernels | 390 ms | 341 ms | 479 ms |
| Communication (NCCL) | 8.5 ms | 18.5 ms | 1,277 ms |
| Exposed communication | 1.6 ms | 18.5 ms | 819 ms |
| GPU kernels per step | 43,217 | 33,555 | 40,075 |

Under FSDP2, the frozen base weights were collected with 296 all-gather calls per step. Another 62 calls per step were for only 1 to 4 values each, and I counted the same 62 under DDP. Communication took 1,277 ms per step, and for 819 ms of that, no compute kernel was running on GPU 0. T4 GPUs have no NVLink (NVIDIA's direct GPU-to-GPU link), so data between the 2 GPUs goes over PCIe (PCI Express, the standard expansion bus).

Copies took about 320 ms per step under DDP and FSDP2, mostly type casts. Under fp16 autocast, the bf16 base weights are cast to fp16 before each matrix multiply. With DeepSpeed, the model is converted to fp16 once at the start, and copies took 62 ms per step under ZeRO-2.

An unprofiled DDP step took 1.90 s, and GPU 0 was busy for 1.17 s of it. About 43,000 kernels were launched per step, many of them small LoRA and elementwise kernels. I estimate that 0.73 s per step was spent on host-side work, such as Python, kernel launches and data loading, with the GPU idle.

### Triton RMSNorm

![Time per RMSNorm call and memory bandwidth, PyTorch against Triton](docs/triton_rmsnorm.png)

| Rows of 896 values | PyTorch (µs) | Triton (µs) | Speed-up | PyTorch (GB/s) | Triton (GB/s) | Largest difference |
|---|---|---|---|---|---|---|
| 2,048 | 370 | 36 | 10.2x | 20 | 202 | 0.0020 |
| 8,192 | 1,172 | 127 | 9.2x | 25 | 231 | 0.0039 |
| 32,768 | 4,549 | 491 | 9.3x | 26 | 239 | 0.0039 |
| 131,072 | 18,156 | 1,935 | 9.4x | 26 | 243 | 0.0039 |

At the largest size, the kernel ran at 76% of the T4's 320 GB/s memory bandwidth. For bandwidth, I counted only the minimum traffic: reading the input and the weight and writing the output. The largest difference from PyTorch, 0.0039, is 1 fp16 rounding step for values between 4 and 8.

Inside the model, I timed a batch of 16 sequences of 256 tokens. The forward pass took 394.4 ms with the Triton kernel and 398.7 ms with PyTorch's norm, 1.1% faster. Against an fp32 run, the top-1 token matched in 99.44% of positions with the Triton kernel and 99.41% with PyTorch's norm.

#### Inside the forward pass

![GPU time in the norm layers and in all kernels, and kernels launched per forward pass, PyTorch norm against Triton norm](docs/forward_norm_gpu_time.png)

<details>
<summary>Show the profiler and timing details</summary>

I ran a 2nd notebook on 1 T4 to find out why the gain was so small. With the PyTorch Profiler, I recorded 3 forward passes of the 16 x 256 batch with each norm.

| Per forward pass, 16 x 256 tokens | PyTorch norm | Triton norm |
|---|---|---|
| GPU time in the 49 norm layers | 33.6 ms | 3.0 ms |
| GPU time in all kernels | 393.2 ms | 372.2 ms |
| Kernels launched | 1,533 | 1,190 |

With the Triton kernel, GPU time in the norm layers fell by 91%, and GPU time across all kernels fell by 5.3%. There were 343 fewer kernels per forward pass, 7 for each norm layer, since 8 operations became 1.

I also timed the forward pass without the profiler at 3 batch sizes, with a run that skips the norm layers as a lower bound.

| Forward pass, no profiler | PyTorch norm | Triton norm | No norm |
|---|---|---|---|
| 1 x 256 tokens | 33.6 ms | 31.8 ms | 26.4 ms |
| 4 x 256 tokens | 82.6 ms | 79.8 ms | 76.2 ms |
| 16 x 256 tokens | 350.1 ms | 352.5 ms | 359.1 ms |

At 16 x 256, the times rose in the order I ran them, and the run with no norm layers was the slowest. That pattern fits GPU clocks dropping under sustained load, though I didn't record clock speeds. At this size, wall-clock differences of a few % are within that noise, including the 1.1% gain above.

At 1 x 256, skipping the norm layers saved 7.2 ms per forward pass, and the Triton kernel saved 1.8 ms. At 4 x 256, the savings were 6.3 ms and 2.8 ms. My reading is that at these sizes, host-side time per norm call is larger than GPU time. My Triton call costs almost as much host time as the 8 PyTorch operations. I haven't measured host time per call. CUDA graphs or `torch.compile` would reduce launch overhead, and I'd test those next.

</details>

## Run it yourself

<details>
<summary>Show the steps and Kaggle notes</summary>

```mermaid
flowchart LR
    S["src/"] --> N["make_notebooks.py"]
    N -->|"kaggle kernels push"| K["3 Kaggle notebooks<br/>smoke, bench, forward"]
    K -->|"kaggle kernels output"| R["results/"]
    R --> P["profile_summary.py"]
    P --> M["make_figures.py"]
    M --> D["docs/ charts"]
```

1. Create a Kaggle account and verify your phone number, which Kaggle requires for GPUs and internet access. Save a Kaggle API token in the `KAGGLE_API_TOKEN` environment variable.
2. Run `python make_notebooks.py <kaggle-username>` to build the 3 notebooks from the code in `src/`.
3. Run `kaggle kernels push -p notebooks/smoke` first, a 4-step check of every launcher. Then push `notebooks/bench` for the full benchmark and `notebooks/forward` for the forward-pass check.
4. Download each notebook's output with `kaggle kernels output <user>/<notebook> -p <folder>`. Copy the JSON and text files from its `bench` folder into `results/bench/`, and the `*_trace.json.gz` files into `results/traces/`.
5. Run `python src/profile_summary.py results/profile_summary.json ddp=results/traces/profile_ddp_profile_trace.json.gz zero2=results/traces/profile_zero2_profile_trace.json.gz fsdp2=results/traces/profile_fsdp2_profile_trace.json.gz`.
6. For the charts, run `pip install -r requirements.txt`, then `python make_figures.py`.

### Kaggle notes

- The `NvidiaTeslaT4` machine type has 2 T4 GPUs. On a Sunday, my smoke run was queued for about 2 hours and the forward-pass run for 52 minutes. The full run started at once.
- LoRA layers fail to build in PEFT 0.21 while Kaggle's torchao 0.10 is installed, so I uninstall torchao first.
- Each launcher is run in its own process group, with a hard time limit and its own log file in `/kaggle/working/bench`.
- Each profiler trace is 30 to 40 MB, so the traces are compressed and kept out of git.

</details>

## Limitations

- I tested 1 small model with a LoRA adapter. ZeRO-2 and FSDP2 are built for models whose weights, gradients or optimizer state don't fit on 1 GPU. This model already fits on 1 GPU, and with ZeRO-2 there's almost nothing to split.
- Each launcher ran once, on 1 Kaggle machine. The standard deviation across the 35 timed steps was 0.06 to 0.11 s, but run-to-run variation is unmeasured.
- The host-side times in the step chart are estimates. GPU time is from the profiled runs, which were slower (2.70 s per DDP step), and step time is from the unprofiled runs.
- Peak memory is PyTorch's allocated maximum. NCCL's own buffers aren't included.
- With the fused AdamW optimizer, skipped steps aren't flagged in Accelerate. For 1 GPU, DDP and FSDP2, I inferred the number of fp16 overflows from the final loss scale.
- Matrix multiplies took 95 ms more per step under ZeRO-2 than under DDP, and I haven't found the cause.
- GPU clock speeds weren't recorded, and the wall-clock forward timings at 16 x 256 rose with run order. I used profiler GPU time to compare the 2 norms at that size.

## Files

| File | Contents |
|---|---|
| `src/bench_dpo.py` | The DPO training run, with step timing, skipped-step and loss-scale records, and the optional profiler |
| `src/finsent.py` | Prompt and preference pairs, copied from the sentiment project |
| `src/rmsnorm_triton.py` | The Triton RMSNorm kernel, its accuracy and speed checks, and the forward-pass check |
| `src/profile_summary.py` | GPU time by kernel type, exposed communication and all-gather calls, from a profiler trace |
| `make_notebooks.py` | Code to build the 3 Kaggle notebooks from `src/` |
| `notebooks/` | The generated notebooks and their `kernel-metadata.json` files |
| `results/bench/` | Timings, losses, memory, profiler tables and logs from the full run |
| `results/profile_summary.json` | GPU time per step by kernel type for each 2-GPU launcher |
| `results/forward/` | Forward-pass timings and profiler totals for each norm |
| `make_figures.py` | Code for the charts in `docs/` |
