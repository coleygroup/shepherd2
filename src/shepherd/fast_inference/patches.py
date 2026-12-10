"""Model and sampler patches that do not depend on the Triton kernels.

`patch_model`: no dense bond adjacency
    `Model.forward_x1_decoder_encoder` looks up the bond features of the fully connected x1
    edges with

        dense = to_dense_adj(bond_edge_index, edge_attr=..., max_num_nodes=N_total)[0]  # (N, N, C)
        edge_attr = dense[edge_index[0], edge_index[1]]

    N_total counts the x1 nodes of the whole batch, so every step allocates and zero-fills an
    O((batch * N_x1)^2 * C) tensor (about 1.9 GB at batch size 192 with 50 x1 nodes) to read only
    O(E * C) entries. The enabled model uses a lazy adjacency object that
    answers the same `[0][rows, cols]` indexing with a binary search over sorted keys. The results
    are identical: absent pairs read as zero, and `to_undirected(reduce='mean')` has already
    merged duplicate edges.

`patch_sampler`: the EDM sampler state stays on the GPU
    See the comment above `patch_sampler`.
"""
from __future__ import annotations

import functools
from contextvars import ContextVar
from weakref import WeakSet

import torch


class _LazySparseAdj:
    """Stands in for `to_dense_adj(edge_index, edge_attr=..., max_num_nodes=N)` with batch=None.

    Only the indexing pattern `adj[0][rows, cols]` is supported.
    """

    def __init__(self, edge_index, edge_attr, max_num_nodes):
        self.n = int(max_num_nodes)
        keys = edge_index[0].long() * self.n + edge_index[1].long()
        self.keys, order = torch.sort(keys)
        self.attr = edge_attr.index_select(0, order)

    def __getitem__(self, idx):
        if isinstance(idx, int) and idx == 0:
            return self
        rows, cols = idx
        q = rows.long() * self.n + cols.long()
        pos = torch.searchsorted(self.keys, q).clamp_(max=max(self.keys.numel() - 1, 0))
        if self.keys.numel() == 0:
            return self.attr.new_zeros((q.numel(), self.attr.shape[1]))
        hit = self.keys.index_select(0, pos) == q
        out = self.attr.index_select(0, pos)
        return out * hit.unsqueeze(1).to(out.dtype)


def patch_model(net):
    net._fast_bond_adjacency = _LazySparseAdj


def unpatch_model(net):
    if hasattr(net, "_fast_bond_adjacency"):
        del net._fast_bond_adjacency


# ----------------------------------------------------------------------------------------------
# Device-resident EDM sampler
# ----------------------------------------------------------------------------------------------
# The reference sampler copies every model output to the CPU (`.detach().cpu()`), does the
# denoising update and the noise draw there, and copies the state back for the next step. At
# batch size 384 that noise draw alone covers about a million x 5 bond features. The patch
# instead moves the initial state and every tensor argument of the per-step helpers to the GPU,
# removes the `.cpu()` copies from `_edm_ode_step`, and goes back to the CPU only where the code
# converts to numpy (sample extraction).
#
# Noise is then drawn from the CUDA generator rather than the CPU one, so a given seed gives
# different, though statistically equivalent, samples than the reference sampler.

def _on(t, device):
    """True if tensor `t` already lives on `device` (an unindexed device matches any index)."""
    return t.device.type == device.type and (device.index is None or t.device.index == device.index)


def _to_many(vals, device):
    """Move a sequence made only of tensors to `device` in one copy, or return None.

    Inpainting dicts hold one same-shaped tensor per step ({step: tensor}) and are passed to
    every per-step call. If they are already on the device they are returned unchanged.
    Otherwise they are moved with one stacked copy instead of num_steps small blocking copies,
    and `unbind` gives back per-step views. Returns None if `vals` does not have this form.
    """
    if len(vals) < 2 or not all(torch.is_tensor(v) for v in vals):
        return None
    if all(_on(v, device) for v in vals):
        return vals
    t0 = vals[0]
    if all(v.shape == t0.shape and v.dtype == t0.dtype and v.device == t0.device for v in vals):
        return torch.stack(vals).to(device).unbind(0)
    return None


def _to(obj, device):
    """Move every tensor in `obj` (nested dicts, lists and tuples included) to `device`."""
    if torch.is_tensor(obj):
        return obj if _on(obj, device) else obj.to(device, non_blocking=False)
    if isinstance(obj, dict):
        vals = list(obj.values())
        moved = _to_many(vals, device)
        if moved is vals:
            return obj
        if moved is not None:
            return dict(zip(obj.keys(), moved))
        return {k: _to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = _to_many(obj, device)
        if moved is obj:
            return obj
        if moved is None:
            moved = [_to(v, device) for v in obj]
        return list(moved) if isinstance(obj, list) else tuple(moved)
    return obj


# Target device of the generate call in progress. A `torch.device(...)` context would be simpler,
# but it is a TorchFunctionMode and adds Python overhead to every op, model forward included.
_CURRENT = ContextVar("shepherd_sampler_device", default=None)
_SAMPLER_MODELS = WeakSet()


def _cur_device(*_):
    return _CURRENT.get() or torch.device("cpu")


def _args_to(fn, device_of):
    """Wrap `fn` so that its tensor arguments are first moved to `device_of(args, kwargs)`."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        dev = device_of(args, kwargs)
        return fn(*_to(args, dev), **_to(kwargs, dev))
    wrapper._fast_orig = fn
    return wrapper


def _outputs_to_default_device(fn):
    """Wrap `fn` so that its outputs are moved to the device of the generate call in progress."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return _to(fn(*args, **kwargs), _cur_device())
    wrapper._fast_orig = fn
    return wrapper


def _device_resident_generate(fn):
    """Wrap a sampler entry point so that the whole call runs with its state on the model's GPU."""
    @functools.wraps(fn)
    def wrapper(model_pl, *args, **kwargs):
        dev = torch.device(model_pl.device)
        if dev.type != "cuda" or model_pl.model not in _SAMPLER_MODELS:
            return fn(model_pl, *args, **kwargs)
        token = _CURRENT.set(dev)
        try:
            return fn(model_pl, *_to(args, dev), **_to(kwargs, dev))
        finally:
            _CURRENT.reset(token)
    wrapper._fast_orig = fn
    return wrapper


_SAMPLER_PATCHED = {}


def patch_sampler(net):
    """Patch the plain and compositional EDM samplers to keep their state on the GPU. Idempotent.

    Every replaced attribute is recorded, so `unpatch_sampler` can restore it.
    """
    import inspect
    import textwrap
    from shepherd.inference import edm_sampler as es
    from shepherd.inference import sampler as sp
    _SAMPLER_MODELS.add(net)
    if _SAMPLER_PATCHED:
        return
    saved = {}

    def setattr_saved(mod, name, value):
        original = getattr(mod, name)
        saved[(mod, name)] = original
        if name.startswith("generate"):
            setattr(mod, name, value)
        else:
            @functools.wraps(original)
            def dispatch(*args, **kwargs):
                fn = original if _CURRENT.get() is None else value
                return fn(*args, **kwargs)
            setattr(mod, name, dispatch)

    # 1. `_edm_ode_step` without the `.detach().cpu()` copy of each model output.
    src = textwrap.dedent(inspect.getsource(es._edm_ode_step))
    assert src.count(".detach().cpu()") >= 8, "edm_sampler._edm_ode_step changed; update patch"
    src = src.replace(".detach().cpu()", ".detach()")
    ns = {}
    exec(compile(src, es.__file__ + ":<fast _edm_ode_step>", "exec"), es.__dict__, ns)
    gpu_step = ns["_edm_ode_step"]
    default_dev = _cur_device
    setattr_saved(es, "_edm_ode_step", _args_to(gpu_step, default_dev))
    # 2. Helpers that receive CPU tensors made by numpy or the initializers: move inputs to the device.
    for name in ("_edm_add_churn_noise", "_apply_edm_inpainting_replacement", "_edm_maybe_release_scaffold",
                 "_edm_shift_system_to_reference_com"):
        if hasattr(es, name):
            setattr_saved(es, name, _args_to(getattr(es, name), default_dev))
    for name in ("_initialize_x1_state", "_initialize_x2_state", "_initialize_x3_state", "_initialize_x4_state"):
        setattr_saved(es, name, _outputs_to_default_device(getattr(es, name)))
    # 3. Places that convert to numpy: move inputs to the CPU.
    cpu = lambda a, k: torch.device("cpu")  # noqa: E731
    #    Not `_add_trajectories_to_generated_structures`: it fills `generated_structures` in place,
    #    and `_to` rebuilds containers, so the wrapped call would write the trajectories to a copy.
    #    Its inputs come from `_extract_generated_samples` and are already numpy.
    setattr_saved(es, "_extract_generated_samples", _args_to(es._extract_generated_samples, cpu))
    # 4. Entry points, also rebound in sampler.py, which imported them by name.
    for name in ("generate_edm_unconditional", "generate_edm_conditional"):
        wrapped = _device_resident_generate(getattr(es, name))
        setattr_saved(es, name, wrapped)
        if hasattr(sp, name):
            setattr_saved(sp, name, wrapped)
    # 5. The compositional sampler (shepherd.comp_inference).
    try:
        _patch_comp_sampler(es, setattr_saved)
    except Exception:
        for (mod, name), original in saved.items():
            setattr(mod, name, original)
        _SAMPLER_MODELS.discard(net)
        raise
    _SAMPLER_PATCHED.update(saved)


def _cpu_in_device_out(fn):
    """Wrap `fn` to run on CPU inputs and move its outputs to the device of the current generate call.

    For functions that build tensors with numpy or `torch.tensor`.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        cpu = torch.device("cpu")
        return _to(fn(*_to(args, cpu), **_to(kwargs, cpu)), _cur_device())
    wrapper._fast_orig = fn
    return wrapper


def _patch_comp_sampler(es, setattr_saved):
    """Keep the state of `comp_inference.generate_composition` on the GPU.

    The compositional sampler has its own loop. `_inference_step_comp_edm` does the
    per-condition inpainting, one batched model call and the weighted combination of the
    D_theta outputs, and `_edm_ode_step_from_D_theta` then takes the step. The reference copies
    every model output to the CPU and does the combination, update and noise draw there.

    As for the plain sampler, the state, the inpainting trajectories and the composition weights
    stay on the GPU. Only two things still run on the CPU: the ESP overlay alignment
    (`utils.align_model_states`, unchanged, whose SE(3) transforms are moved back to the GPU
    when applied) and sample extraction.
    """
    import inspect
    import sys
    import textwrap
    from shepherd.comp_inference import sampler as cs
    from shepherd.comp_inference import steps as cst
    from shepherd.comp_inference import utils as cu

    dev = _cur_device
    cpu = lambda a, k: torch.device("cpu")  # noqa: E731

    # 1. The per-step model call and condition combination, without CPU round trips.
    src = textwrap.dedent(inspect.getsource(cst._inference_step_comp_edm))
    assert src.count(".detach().cpu()") >= 9 and src.count("_batched.cpu()") == 2 \
        and src.count("torch.tensor(_need_x4_fix_inds)") == 1, \
        "comp_inference.steps._inference_step_comp_edm changed; update patch"
    src = (src.replace(".detach().cpu()", ".detach()")
              .replace("_batched.cpu()", "_batched")
              .replace("torch.tensor(_need_x4_fix_inds)",
                       "torch.tensor(_need_x4_fix_inds, device=eff_w.device)"))
    ns = {}
    exec(compile(src, cst.__file__ + ":<fast _inference_step_comp_edm>", "exec"), cst.__dict__, ns)
    step = _args_to(ns["_inference_step_comp_edm"], dev)
    setattr_saved(cst, "_inference_step_comp_edm", step)
    setattr_saved(cs, "_inference_step_comp_edm", step)
    ode = _args_to(cst._edm_ode_step_from_D_theta, dev)
    setattr_saved(cst, "_edm_ode_step_from_D_theta", ode)
    setattr_saved(cs, "_edm_ode_step_from_D_theta", ode)

    # 2. Helpers shared with the plain sampler (already wrapped on `es`), imported here by name.
    for mod in (cs, cst):
        setattr_saved(mod, "_apply_edm_inpainting_replacement", es._apply_edm_inpainting_replacement)
    setattr_saved(cs, "_edm_add_churn_noise", es._edm_add_churn_noise)

    # 3. Initial state and inpainting dicts, built on the CPU from numpy: move them to the device.
    for name in ("_initialize_x1_state", "_initialize_x2_state", "_initialize_x3_state", "_initialize_x4_state"):
        setattr_saved(cs, name, _outputs_to_default_device(getattr(cs, name)))
    for name in ("gen_edm_inpainting_dict", "gen_x1_edm_inpainting_dict"):
        setattr_saved(cs, name, _cpu_in_device_out(getattr(cs, name)))

    # 4. CPU sites: the ESP overlay alignment and the numpy sample extraction.
    setattr_saved(cu, "align_model_states", _args_to(cu.align_model_states, cpu))
    #    (Not `_add_trajectories_to_generated_structures`, which works in place: see `patch_sampler`.)
    setattr_saved(cs, "_extract_generated_samples", _args_to(cs._extract_generated_samples, cpu))

    # 5. The entry point, rebound wherever it was imported by name (comp_inference/__init__, ga,
    #    ...). ShepherdModel.generate_composition imports it from the sampler module at call time.
    orig = cs.generate_composition
    wrapped = _device_resident_generate(orig)
    for mod in list(sys.modules.values()):
        if isinstance(mod, type(cs)) and vars(mod).get("generate_composition") is orig:
            setattr_saved(mod, "generate_composition", wrapped)


def unpatch_sampler(net):
    """Restore everything `patch_sampler` replaced."""
    _SAMPLER_MODELS.discard(net)
    if _SAMPLER_MODELS:
        return
    for (mod, name), value in _SAMPLER_PATCHED.items():
        setattr(mod, name, value)
    _SAMPLER_PATCHED.clear()
