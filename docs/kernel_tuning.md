# Tuning and writing fast-inference kernels

The fast-inference Triton kernels (`shepherd.fast_inference`) ship with launch configurations ("tiles") tuned on H100 (`sm_90`) and L40S (`sm_89`). At runtime, GPUs with compute capability `sm_90` or newer select the H100 table, and GPUs from `sm_80` to `sm_89` select the L40S table. Those defaults are usually close to optimal, but cards with different shared-memory sizes or memory bandwidths, such as the A100, can benefit from retuning.

`python -m shepherd.fast_inference.tune` runs on a single NVIDIA GPU (`sm_80` or newer) with Triton and supports three tasks.

* **Accuracy verification** compares kernels against the shipped kernels and compares whole encoders against the reference model on real trajectory inputs.
* **Tile tuning** sweeps kernel launch configurations for your GPU and writes the winning settings to a JSON file that `shepherd.fast_inference` can load.
* **Custom kernel testing** lets you drop in a Python function for a kernel slot and run accuracy checks, profiling, and benchmarks without editing the package.

## Quick start

```bash
python -m shepherd.fast_inference.tune autotune                  # ShEPhERD-2
python -m shepherd.fast_inference.tune autotune --model max      # ShEPhERD-2 Max
```

On an RTX 4090, `autotune` takes roughly 15 minutes for ShEPhERD-2 and 35 minutes for ShEPhERD-2 Max, with most of that time spent in the tile sweep. It runs five steps.

1. **Capture** encoder inputs from one unconditional generation (`N_x1 = 50`, `N_x4 = 8`, and `--bs 96` for ShEPhERD-2 or `--bs 48` for Max by default), recording calls at 30%, 70%, and 98% of the trajectory into `tune_inputs_<model>_bs<bs>.pt` (a few hundred MB; existing files are reused).
2. **Check** the starting configuration, typically the shipped defaults (see [Accuracy checks](#accuracy-checks)).
3. **Sweep** tile configurations one kernel at a time, rejecting any candidate that exceeds the kernel accuracy limit.
4. **Check** the tuned configuration, including one full generation that counts non-finite samples.
5. **Benchmark** the shipped and tuned configurations end to end (`--bench-bs 96,192`; pass `--bench-bs ''` to skip).

The sweep writes `tuned_<gpu>_<model>.json`. Point `SHEPHERD_FAST_CONFIG` to that file before importing `shepherd.fast_inference` to apply it automatically.

```bash
export SHEPHERD_FAST_CONFIG=/path/to/tuned_a100_mosesaq.json
python my_generation_script.py
```

Alternatively, emit plain shell exports with `env`.

```bash
eval "$(python -m shepherd.fast_inference.tune env tuned_a100_mosesaq.json)"
```

Environment variables already set in your shell take precedence over `SHEPHERD_FAST_CONFIG`. The output JSON records only tile variables that differ from the shipped defaults (plus any active import-time overrides); an empty `env` object means the shipped tiles were already optimal.

Capture inputs at the batch size you intend to generate with, because edge counts per call affect optimal tile choices. To tune for a different batch size, re-run `capture` with `--bs` and `--out`. Note that the encoder-level check also runs the reference model in fp32, which consumes substantially more memory than the fast path. For ShEPhERD-2 Max, the fp32 reference exceeds 20 GB at `bs = 96`, so its default capture uses `bs = 48`. Any encoder call that runs out of memory is reported as `SKIP`, yielding an `INCOMPLETE` verdict rather than `PASS`, whereas kernel-level checks and the tile sweep run only the fast kernels and work with larger captures.

## Individual commands

`autotune` chains the subcommands below, each of which can be run on its own. Without `-i`, commands default to `tune_inputs_mosesaq_bs96.pt` (or `tune_inputs_max_bs48.pt` when `--model max` is passed) and infer the model type from that capture file. Similarly, `bench --config tuned.json` infers the model from the config file unless `--model` is specified.

```bash
T="python -m shepherd.fast_inference.tune"
$T info                                   # GPU details and active tile configuration
$T capture --bs 96 -o caps.pt             # add --model max --bs 48 for ShEPhERD-2 Max; --charge is optional
$T check   -i caps.pt                     # accuracy check; exits 0 (pass), 1 (fail), or 2 (incomplete)
$T check   -i caps.pt --e2e 3             # accuracy check plus 3 full generations counting non-finite samples
$T profile -i caps.pt                     # time per Triton kernel and per encoder
$T sweep   -i caps.pt -o tuned.json       # tune all knob groups
$T sweep   -i caps.pt --groups attn.so2,attn.so2_ck --passes 2
$T bench   --config tuned.json --ref --bs 96,192,384   # end-to-end ms/step, mol/s, and peak memory
$T env     tuned.json                     # print config as shell exports
```

`check`, `profile`, `sweep`, and `bench` all accept the options below.

| option | effect |
| --- | --- |
| `--config FILE` | apply a tuned JSON file (repeatable; later files win) |
| `--set VAR=VALUE` | set one `SHEPHERD_*` variable, e.g. `--set SHEPHERD_FAST_SO2_CK=32,0` |
| `--impl SLOT=FILE.py:FN` | substitute a custom Python function for a kernel slot (see below) |
| `--matmul-precision` | PyTorch matmul precision for the run (default `high`, i.e. TF32) |

Variables such as dot precisions and kernel implementations are read once when the kernel modules are imported. Whenever `--config` or `--set` changes an environment variable, the CLI transparently re-executes itself with the updated environment.

## Accuracy checks

`check` evaluates accuracy at three levels, each with its own pass threshold.

| level | comparison | default limit |
| --- | --- | --- |
| kernel | every kernel call vs. the **shipped kernel with shipped tiles** on identical recorded inputs | rel. L2 error <= `1e-3` (`--tol-kernel`), all finite |
| encoder | each fast encoder vs. the **reference encoder in fp32** on captured inputs with matched random edge frames | <= `4x` the reference TF32 error (`--tol-ratio`), or <= `2e-3` (`--tol-abs`) |
| end to end (`--e2e N`) | `N` full fast generations | zero samples with non-finite values |

The encoder-level *floor* is the error of the reference model when running matmuls in TF32, which matches normal inference. On an RTX 4090, the shipped fast kernels stay within roughly 0.6 to 1.4x of this floor. Changing launch tiles only reorders floating-point additions, so its kernel-level error is typically `1e-6` or smaller; a kernel-level error near `1e-3` indicates that the underlying computation changed.

End-to-end checks are essential when testing lower precisions. With all-fp16 tensor-core inputs, roughly 1 in 150 to 300 generated samples turned out all-NaN because late-trajectory activations in the `x3` encoder exceed the fp16 dynamic range. Single-step checks often miss this failure mode, so validate precision changes with multiple full runs such as `--e2e 3 --e2e-bs 192`.

## What gets tuned

Every knob corresponds to an environment variable read by the kernels (see [`src/shepherd/fast_inference/tune/config.py`](../src/shepherd/fast_inference/tune/config.py)). The sweep optimizes knobs by coordinate descent over groups, testing each group's grid while holding all other knobs fixed and keeping the winner before moving on. The top three candidates and the current incumbent are then re-timed with three times as many repetitions, and the incumbent is replaced only if a candidate improves runtime by more than `--min-gain` (2% by default).

| model | group | variable | kernel |
| --- | --- | --- | --- |
| ShEPhERD-2 (`lmax = 1`, split) | `attn.msg` | `SHEPHERD_FAST_SPLIT_TILE[0:2]` | radial MLP + rotation (`_eqv3_attn_msg`) |
| | `attn.so2` | `SHEPHERD_FAST_SPLIT_TILE[2:4]` | SO(2) linears + S2 activation (`_eqv3_attn_so2`) |
| | `attn.so2_ck` | `SHEPHERD_FAST_SO2_CK` | channel chunking of `_eqv3_attn_so2` |
| | `attn.agg` | `SHEPHERD_FAST_SPLIT_TILE[4:6]` | softmax + aggregation (`_eqv3_attn_agg_t`) |
| | `attn.chunk` | `SHEPHERD_FAST_SPLIT_TILE[6]` | edges per chunk (buffer size vs. launches) |
| | `edge.hidden`, `edge.agg` | `SHEPHERD_FAST_EDGE_SPLIT_TILE` | edge-degree embedding |
| ShEPhERD-2 Max (`lmax = 2`) | `attn.s1_impl` | `SHEPHERD_L2_S1_IMPL` | `msg` (pre-rotated buffer) or `fused` form of SO(2) linear 1 |
| | `attn.radial`, `attn.rotate`, `attn.so2_1`, `attn.act`, `attn.out` | `SHEPHERD_L2_*` | the five `lmax = 2` kernels |

Setting `SHEPHERD_FAST_ATTN_IMPL=fused` switches `lmax = 1` to the `l1-fused` search space (`attn.fused` and `edge.fused`). To expand any search grid, edit `SPACES` in `config.py`. Configurations that fail to compile due to shared-memory or register limits are printed as `FAIL` and skipped.

Dot-precision knobs (`SHEPHERD_FAST_DOT_PRECISION`, `SHEPHERD_FAST_PREC_*`) are excluded from the sweep because they trade numerical accuracy for speed. Test them explicitly with `--set` and validate them with `check --e2e`.

## Writing a custom kernel

The fast encoders invoke kernels through two dispatch slots per model.

| slot | `lmax = 1` (ShEPhERD-2) | `lmax = 2` (ShEPhERD-2 Max) |
| --- | --- | --- |
| `attn` | `attention_kernel.attention(pw, x, e0, src, rowptr, wig, wiginv, env, dst)` | `attention_kernel_l2.fused_attention_l2(pw, x, e0, src, dst, rowptr, wig, env)` |
| `edge` | `attention_kernel.edge_degree(pw, x_input, e0, src, rowptr, wiginv, env, dst)` | `attention_kernel_l2.fused_edge_degree_l2(pw, x_input, e0, src, dst, rowptr, wig, env)` |

Any Python function matching the slot's signature and return tensor can be tested without modifying the package. Capture inputs first if you do not already have a `.pt` capture file, then start from [`examples/kernel_tuning/custom_kernel_template.py`](../examples/kernel_tuning/custom_kernel_template.py), which documents every input tensor and wraps the shipped kernels.

```bash
python -m shepherd.fast_inference.tune capture --bs 96 -o tune_inputs_mosesaq_bs96.pt
cp examples/kernel_tuning/custom_kernel_template.py my_kernel.py
# copy the kernel you want to modify from src/shepherd/fast_inference/attention_kernel*.py into my_kernel.py
python -m shepherd.fast_inference.tune check   --impl attn=my_kernel.py:attention
python -m shepherd.fast_inference.tune profile --impl attn=my_kernel.py:attention
python -m shepherd.fast_inference.tune bench   --impl attn=my_kernel.py:attention --ref
```

* `check` compares every call of your replacement against the shipped kernel on the captured inputs, printing the encoder, step, and block of any failure.
* `profile` times every module-level `@triton.jit` kernel in your file alongside the shipped kernels and reports the remaining PyTorch op and launch overhead.
* `bench` runs full generations under `torch.compile` through the same custom op used in normal inference.

Import any shipped functions you build on *by name* (for example `from shepherd.fast_inference.attention_kernel import split_attention`). The tool patches `encoder.attention` / `encoder.edge_degree` for `lmax = 1` and `attention_kernel_l2.fused_attention_l2` / `fused_edge_degree_l2` for `lmax = 2`, so calling a slot through its patched module attribute inside your replacement would recurse into itself.

To ship a new kernel in the package, move it into `src/shepherd/fast_inference/` and select it in the slot's dispatch function by compute capability (like `_split_tile`) or environment variable (like `SHEPHERD_FAST_ATTN_IMPL`). To add tuned tile defaults for a new GPU architecture, add an entry to `_SPLIT_TILE_ARCH` and `_so2_ck` in `attention_kernel.py` or to `_ARCH_CFG` and `_S1_IMPL_ARCH` in `attention_kernel_l2.py`.

## Background reading

* [`src/shepherd/fast_inference/__init__.py`](../src/shepherd/fast_inference/__init__.py) explains what `enable` modifies in the model and sampler.
* [`src/shepherd/fast_inference/attention_kernel.py`](../src/shepherd/fast_inference/attention_kernel.py), [`src/shepherd/fast_inference/attention_kernel_l2.py`](../src/shepherd/fast_inference/attention_kernel_l2.py), and [`src/shepherd/fast_inference/triton_common.py`](../src/shepherd/fast_inference/triton_common.py) document kernel structure, buffer layouts, and precision choices.
