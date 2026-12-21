"""Building blocks of the tuning tool: model loading, input capture, kernel-call replay, timing.

The fast encoders call the kernels through four dispatch functions, the *slots*:

    lmax = 1    attn  attention_kernel.attention(pw, x, e0, src, rowptr, wig, wiginv, env, dst)
                edge  attention_kernel.edge_degree(pw, x_input, e0, src, rowptr, wiginv, env, dst)
    lmax = 2    attn  attention_kernel_l2.fused_attention_l2(pw, x, e0, src, dst, rowptr, wig, env)
                edge  attention_kernel_l2.fused_edge_degree_l2(pw, x_input, e0, src, dst, rowptr, wig, env)

A new kernel replaces one slot. Everything here works at one of two levels:

* Encoder level. `capture` records the arguments of every encoder's `_forward_direct` at a few
  points of a real sampling trajectory. Replaying them through the reference forward and the
  fast forward compares the two on exactly the inputs the model sees.
* Kernel level. `record_kernel_calls` replays the captured encoder calls through the fast
  forward and records every slot call (packed weights, tensors and output). Replaying those
  calls times one kernel in isolation and compares it with the shipped kernel on the same input.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import os
import statistics
import sys
from dataclasses import dataclass, field

import torch
import triton

from .. import _ENCODER_ATTRS, _find_net
from .. import attention_kernel as ak
from .. import attention_kernel_l2 as k2
from .. import encoder as enc_mod
from . import config


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------

def load(model_type: str = "mosesaq", ckpt: str | None = None):
    """Load a ShepherdModel on the current CUDA device (reference forward, nothing patched)."""
    from shepherd import load_model
    return load_model(model_type=model_type, local_checkpoint_path=ckpt, device="cuda")


def encoders(model) -> dict:
    """{attribute name: encoder module} with any torch.compile wrapper removed."""
    net = _find_net(model)
    out = {}
    for name in _ENCODER_ATTRS:
        enc = getattr(net, name, None)
        if enc is not None:
            out[name] = getattr(enc, "_orig_mod", enc)
    return out


def model_lmax(model) -> int:
    return next(iter(encoders(model).values())).lmax


def enable_eager(model):
    """The fast path without torch.compile, so every slot call goes through Python and can be patched."""
    from .. import disable, enable
    net = _find_net(model)
    encs = [getattr(net, n) for n in _ENCODER_ATTRS if getattr(net, n, None) is not None]
    if encs and all(not hasattr(e, "_orig_mod") and getattr(e, "_fast_patched", False) for e in encs):
        return model
    disable(model)
    enable(model, compile_encoders=False, compile_others=False)
    return model


def ensure_compiled(model):
    """Enable the compiled fast path unless the model's encoders are already patched and compiled."""
    from .. import disable, enable
    net = _find_net(model)
    encs = [getattr(net, n) for n in _ENCODER_ATTRS if getattr(net, n, None) is not None]
    if encs and all(hasattr(e, "_orig_mod") and getattr(e._orig_mod, "_fast_patched", False) for e in encs):
        return model
    disable(model)
    return enable(model)


def gpu_info(device=None) -> dict:
    device = device if device is not None else torch.cuda.current_device()
    p = torch.cuda.get_device_properties(device)
    cc = torch.cuda.get_device_capability(device)
    return dict(name=p.name, sm=f"sm_{cc[0]}{cc[1]}", memory_gb=round(p.total_memory / 1e9, 1),
                sms=p.multi_processor_count, torch=torch.__version__, triton=triton.__version__)


def gpu_slug(device=None) -> str:
    name = torch.cuda.get_device_name(device).lower()
    for drop in ("nvidia", "geforce", "tesla"):
        name = name.replace(drop, "")
    return "_".join(name.split()).replace("/", "-") or "gpu"


# ---------------------------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------------------------

def _map_tensors(obj, fn):
    if torch.is_tensor(obj):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    return obj


def to_cpu(obj):
    return _map_tensors(obj, lambda t: t.detach().cpu().clone())


def to_cuda(obj):
    return _map_tensors(obj, lambda t: t.cuda())


def capture(model, batch_size: int, n_x1: int, n_x4: int, fractions=(0.3, 0.7, 0.98),
            num_steps: int = 400, early_stop: float = 0.9, seed: int = 0, charge=None) -> list[dict]:
    """Run one unconditional generation on the fast path and record encoder inputs.

    The encoder inputs are recorded at the given fractions of the trajectory. Late steps matter:
    near the clean molecule some activations are largest (that is where fp16 overflowed).
    Returns a list of {"encoder", "step", "args", "kwargs"} with tensors on the CPU.
    """
    enable_eager(model)
    n_run = int(early_stop * num_steps) if early_stop <= 1 else int(early_stop)
    targets = {min(n_run - 1, max(0, round(f * n_run))) for f in fractions}
    calls, counts, saved = [], {}, {}
    for name, enc in encoders(model).items():
        fwd = enc._forward_direct
        saved[name] = fwd

        def rec(*args, _fwd=fwd, _name=name, **kwargs):
            i = counts.get(_name, 0)
            counts[_name] = i + 1
            if i in targets:
                calls.append(dict(encoder=_name, step=i, args=to_cpu(args), kwargs=to_cpu(kwargs)))
            return _fwd(*args, **kwargs)
        enc._forward_direct = rec
    try:
        torch.manual_seed(seed)
        kw = dict(charge=charge) if charge is not None else {}
        with torch.no_grad():
            model.generate(batch_size=batch_size, N_x1=n_x1, N_x4=n_x4, num_steps=num_steps,
                           early_stop_edm=early_stop, verbose=False, **kw)
    finally:
        for name, enc in encoders(model).items():
            enc._forward_direct = saved[name]
    per = {n: c for n, c in counts.items()}
    if any(c != n_run for c in per.values()):
        print(f"note: encoder calls per run {per} (expected {n_run}); captured call indices {sorted(targets)}")
    return calls


def save_capture(path, calls, meta):
    torch.save(dict(meta=meta, calls=calls), path)


def load_capture(path) -> tuple[list[dict], dict]:
    d = torch.load(path, weights_only=False)
    return d["calls"], d["meta"]


# ---------------------------------------------------------------------------------------------
# Slots and custom kernels
# ---------------------------------------------------------------------------------------------

SLOTS = {
    1: {"attn": (enc_mod, "attention"), "edge": (enc_mod, "edge_degree")},
    2: {"attn": (k2, "fused_attention_l2"), "edge": (k2, "fused_edge_degree_l2")},
}


def shipped(lmax: int, slot: str):
    mod, attr = SLOTS[lmax][slot]
    f = getattr(mod, attr)
    return getattr(f, "_tune_orig", f)


def load_impl(spec: str):
    """Load `path/to/file.py:function` or `package.module:function`; return (function, module)."""
    target, _, fn_name = spec.rpartition(":")
    if not target or not fn_name:
        raise ValueError(f"--impl expects SLOT=FILE.py:FUNCTION or SLOT=module:FUNCTION, got {spec!r}")
    if target.endswith(".py") or os.path.sep in target:
        path = os.path.abspath(target)
        stem = os.path.splitext(os.path.basename(path))[0]
        digest = hashlib.sha1(path.encode()).hexdigest()[:8]
        name = f"_tune_impl_{stem}_{digest}"
        sp = importlib.util.spec_from_file_location(name, path)
        if sp is None or sp.loader is None:
            raise ValueError(f"cannot load Python module from {path!r}")
        mod = importlib.util.module_from_spec(sp)
        sys.modules[name] = mod
        sp.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, fn_name), mod


def parse_impls(specs) -> dict:
    """["attn=my.py:fn", ...] -> {"attn": (fn, module)}."""
    out = {}
    for s in specs or []:
        slot, _, rest = s.partition("=")
        if slot not in ("attn", "edge"):
            raise ValueError(f"--impl slot must be attn or edge, got {slot!r}")
        out[slot] = load_impl(rest)
    return out


@contextlib.contextmanager
def install(lmax: int, impls: dict):
    """Route the given slots to custom functions for the duration of the block."""
    saved = []
    try:
        for slot, (fn, _) in impls.items():
            mod, attr = SLOTS[lmax][slot]
            saved.append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, fn)
        yield
    finally:
        for mod, attr, f in reversed(saved):
            setattr(mod, attr, f)


# ---------------------------------------------------------------------------------------------
# Kernel-call recording and replay
# ---------------------------------------------------------------------------------------------

@dataclass
class KernelCall:
    slot: str
    layer: str           # e.g. "x1_decoder_encoder@120[block 1]"
    args: tuple
    kwargs: dict
    out: torch.Tensor = None   # shipped kernel, shipped default tiles
    n_edges: int = 0


def record_kernel_calls(model, calls: list[dict], lmax: int) -> list[KernelCall]:
    """Replay the captured encoder calls through the fast forward and record every slot call.

    The recorded output of each call is that of the shipped kernel with the shipped default tiles
    for this GPU, which is what the kernel-level accuracy check compares against.
    """
    rec: list[KernelCall] = []
    state = {}
    wrappers = {}
    for slot in ("attn", "edge"):
        orig = shipped(lmax, slot)

        def w(*args, _slot=slot, _orig=orig, **kwargs):
            out = _orig(*args, **kwargs)
            i = state["block"]
            state["block"] += _slot == "attn"
            where = "edge degree" if _slot == "edge" else f"block {i}"
            rec.append(KernelCall(_slot, f"{state['enc']}@{state['step']}[{where}]", args, kwargs,
                                  out.detach().clone(), int(args[3].shape[0])))
            return out
        w._tune_orig = orig
        wrappers[slot] = (w, None)
    dev = torch.device("cuda", torch.cuda.current_device())
    encs = encoders(model)
    with torch.no_grad(), install(lmax, wrappers), config.override(config.shipped_defaults(lmax, dev)):
        for c in calls:
            state.update(enc=c["encoder"].replace("decoder_joint_heterogeneous_graph_encoder", "joint_encoder"),
                         step=c["step"], block=0)
            torch.manual_seed(0)
            encs[c["encoder"]]._forward_direct(*to_cuda(c["args"]), **to_cuda(c["kwargs"]))
    torch.cuda.synchronize()
    return rec


def move_calls(kcalls: list[KernelCall], device):
    """Move recorded calls to `device` in place, keeping tensors that several calls share shared.

    The recorded inputs of one step can take several GB (lmax = 2, large batches), so they are
    parked on the CPU while the reference encoders run.
    """
    memo = {}

    def mv(t):
        if id(t) not in memo:
            memo[id(t)] = (t, t.to(device))  # keep t alive so its id is not reused
        return memo[id(t)][1]
    for k in kcalls:
        k.args, k.kwargs, k.out = _map_tensors(k.args, mv), _map_tensors(k.kwargs, mv), mv(k.out)
    memo.clear()
    if torch.device(device).type == "cpu":
        torch.cuda.empty_cache()


@contextlib.contextmanager
def parked(kcalls: list[KernelCall]):
    """Keep the recorded calls on the CPU for the duration of the block."""
    move_calls(kcalls, "cpu")
    try:
        yield
    finally:
        move_calls(kcalls, "cuda")


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def replay(kcalls: list[KernelCall], fn):
    with torch.no_grad():
        return [fn(*k.args, **k.kwargs) for k in kcalls]


# ---------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------

def time_ms(fn, reps: int = 10, warmup: int = 2) -> float:
    """Median wall time of `fn()` on the GPU in ms, from CUDA events around each call."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


class _TimedJIT:
    """Stands in for a @triton.jit function and times each `kernel[grid](...)` launch."""

    def __init__(self, name, fn, sink):
        self._name, self._fn, self._sink = name, fn, sink

    def __getitem__(self, grid):
        launch = self._fn[grid]

        def run(*args, **kwargs):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            r = launch(*args, **kwargs)
            e.record()
            self._sink.append((self._name, s, e))
            return r
        return run

    def __getattr__(self, name):
        return getattr(self._fn, name)


@contextlib.contextmanager
def time_triton_kernels(modules):
    """Time every Triton kernel launched from the given modules; yields the list of (name, start, end)."""
    from triton.runtime.jit import JITFunction
    sink, saved = [], []
    for m in modules:
        for name, v in list(vars(m).items()):
            if isinstance(v, JITFunction):
                saved.append((m, name, v))
                setattr(m, name, _TimedJIT(name, v, sink))
    try:
        yield sink
    finally:
        for m, name, v in saved:
            setattr(m, name, v)


def kernel_modules(impls: dict):
    return [ak, k2] + [m for _, m in impls.values() if m is not None]


@dataclass
class Check:
    name: str
    rel: float
    finite: bool
    limit: float
    extra: dict = field(default_factory=dict)
    skipped: str = ""    # reason, if the comparison could not run

    @property
    def ok(self) -> bool:
        return not self.skipped and self.finite and self.rel <= self.limit
