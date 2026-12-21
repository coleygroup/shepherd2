# GPU recommendations

`batch_size` is the number of molecules denoised in one pass. It should be tuned for both the number of atoms (`N_x1`) and the available GPU.

## Fast inference (recommended)

For CUDA inference, enable the Triton fast path (`shepherd.fast_inference`) to get **8×–9×** higher peak throughput on both **ShEPhERD-2** and **ShEPhERD-2 Max**. At the same batch size, it uses **1.9×–9.9×** less GPU memory on **ShEPhERD-2** and **1.6×–3.4×** less on **ShEPhERD-2 Max**, with larger savings at larger batch sizes. The figures below compare each model with its reference implementation.

```python
from shepherd import load_model

model = load_model(fast_inference=True)
# or, for a model that is already loaded:
model.enable_fast_inference()   # model.disable_fast_inference() switches back
```

Fast inference is opt-in and CUDA-only. The first batch of a given shape incurs a one-time compile/warmup cost. It requires sm_80+ (Ampere or newer) and is tuned for sm_89 (L40S) and sm_90 (H100). See [Tested hardware](#tested-hardware-fast-inference) for details.

We benchmark conditional generation on one MOSES test reference (index 27, `N_x1 = 50`, `N_x4 = 8`), sweeping batch sizes from 24 to 2048 (400-step schedule with early stop at 0.9, i.e. 360 steps; `fp32`/TF32). Each batch size gets one warmup call and the median of three timed calls. Peak throughput compares speed at the batch size that maximizes throughput for both settings. Peak GPU memory is measured on H100.

![Peak throughput and peak GPU memory by batch size](figures/peak_throughput_conditional_nx1-50.png)

![Batch-size scaling on RTX 4090, L40S, and H100](figures/gpu_timings_conditional_nx1-50_throughput.png)

On H100 (80 GB), each at its best batch size. ShEPhERD-2 is compared to ShEPhERD; ShEPhERD-2 Max fast is compared to Max base. 2048 was the largest batch size tested.

| model | bs | mol/s | speedup |
| --- | ---: | ---: | ---: |
| ShEPhERD | 32 | 0.152 | – |
| **ShEPhERD-2** | 768 | 1.60 | 11× |
| **ShEPhERD-2** (fast) | 1024 | 12.9 | 85× |
| **ShEPhERD-2 Max** | 192 | 0.490 | – |
| **ShEPhERD-2 Max** (fast) | 2048 | 4.06 | 8.3× |

The table below gives recommended fast-path batch sizes at the throughput plateau, the smallest measured batch size within 5% of peak throughput:

| model | card | estimate | druglike (`N_x1` = 50) bs `[s/batch; mol/s]` | peak VRAM |
| --- | --- | --- | --- | --- |
| **ShEPhERD-2** | RTX 4090 (24 GB) | `20,000 / N_x1` | 384 `[53; 7.24]` | 2.3 GB |
| **ShEPhERD-2** | L40S (45 GB) | `10,000 / N_x1` | 192 `[30; 6.45]` | 1.4 GB |
| **ShEPhERD-2** | H100 (80 GB) | `40,000 / N_x1` | 768 `[60; 12.73]` | 4.5 GB |
| **ShEPhERD-2 Max** | RTX 4090 (24 GB) | `5,000 / N_x1` | 96 `[48; 2.02]` | 3.5 GB |
| **ShEPhERD-2 Max** | L40S (45 GB) | `5,000 / N_x1` | 96 `[49; 1.95]` | 3.5 GB |
| **ShEPhERD-2 Max** | H100 (80 GB) | `20,000 / N_x1` | 384 `[99; 3.89]` | 13.4 GB |

- **Practical bounds:** avoid very small batches (`bs <= 48`), which underutilize the GPU on the fast path (ShEPhERD-2 at `bs = 24` reaches about a third of its plateau throughput). Past the plateau, throughput stays flat or dips while memory grows with batch size.

To measure both paths on the release checkpoints, run:

```bash
python examples/experiments/run_timing_benchmark.py --out out/timing/mosesaq_base.json
python examples/experiments/run_timing_benchmark.py --fast --out out/timing/mosesaq_fast.json
python examples/experiments/run_timing_benchmark.py --model max --out out/timing/max_base.json
python examples/experiments/run_timing_benchmark.py --model max --fast --out out/timing/max_fast.json
```

## Tested hardware (fast inference)

The Triton kernels select launch tiles by compute capability: sm_90 and newer use the configuration tuned on H100, and everything older uses the one tuned on L40S. Only the GPUs below have been benchmarked with fast inference:

| GPU (arch) | tiles tuned here | fast-path benchmarks | status |
| --- | --- | --- | --- |
| H100 80 GB (sm_90) | yes | yes | tested, tuned |
| L40S 45 GB (sm_89) | yes | yes | tested, tuned |
| RTX 4090 24 GB (sm_89) | uses L40S tiles | yes | tested |
| H200 (sm_90) | uses H100 tiles | no | expected to work, untested |
| Ampere: A100, A5000, RTX 3090 (sm_80/86) | uses L40S tiles | no | expected to work, untested and untuned |
| Blackwell (sm_100/120) | uses H100 tiles | no | untested |
| Turing / Volta: RTX 2080 Ti, V100 (sm_75/70) | — | tried, fails | **not supported** (needs sm_80+); use [base inference](#base-inference-gpus-without-fast-inference) |

To check accuracy and tune the tiles on a GPU that is not listed (or to try a new kernel), run `python -m shepherd.fast_inference.tune autotune`. It writes a config that `SHEPHERD_FAST_CONFIG` loads. See [Tuning and writing fast-inference kernels](kernel_tuning.md).

## Base inference (GPUs without fast inference)

Use base inference (without `fast_inference`) on GPUs older than sm_80, such as the RTX 2080 Ti, or when fast inference is off. The table below is for base **ShEPhERD-2** across molecule sizes. It comes from an earlier benchmark with a different setup from the one above. For base `N_x1 = 50` on the RTX 4090, L40S and H100, use the figures above.

These are the smallest measured batch sizes within 7% of the best throughput.

| card                | estimate        | druglike (`N_x1` ~ 50) bs (s/batch; mol/s) | large (`N_x1` ~ 80) bs (s/batch; mol/s) | extra large (`N_x1` ~ 120) bs (s/batch; mol/s) |
| ------------------- | --------------- | ------------------------------------------ | --------------------------------------- | ---------------------------------------------- |
| RTX 2080 Ti (11 GB) | `2,000 / N_x1`  | 48 [130; 0.37]                             | 24 [117; 0.21]                          | 12 [111; 0.11]                                 |
| RTX 4090 (24 GB)    | `6,000 / N_x1`  | –                                          | 96 [172; 0.56]                          | 48 [160; 0.30]                                 |
| L40S (45 GB)        | `3,000 / N_x1`  | –                                          | 48 [124; 0.39]                          | 24 [114; 0.21]                                 |
| H100 (80 GB)        | `10,000 / N_x1` | –                                          | 96 [98; 0.98]                           | 96 [174; 0.55]                                 |
| H200 (140 GB)       | `10,000 / N_x1` | 192 [100; 1.92]                            | 96 [89; 1.08]                           | 96 [159; 0.60]                                 |

Each entry reports the batch size followed by seconds per batch and molecules per second. Use a smaller batch when requesting fewer molecules or on OOM, and avoid operating near the GPU memory limit.

The RTX 2080 Ti does not support TF32, so its `fp32`/`matmul-precision=high` settings execute FP32 matmuls while the Ada and Hopper cards use TF32. Use this table for per-card batch-size selection, not as a direct performance ranking between GPU models.
