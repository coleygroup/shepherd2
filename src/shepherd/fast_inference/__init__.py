"""Opt-in fast inference for ShEPhERD-2 generation, without edits to the model code.

    from shepherd import load_model
    model = load_model(..., fast_inference=True)
    model.generate(...)                # the API is unchanged
    model.generate_composition(...)

An already loaded model can be switched with `model.enable_fast_inference(**opts)` and
`model.disable_fast_inference()`; the debugging options are documented on
`ShepherdModel.enable_fast_inference`. Both call `enable` / `disable` below, which also
work directly on a LightningModule or Model.

What `enable` changes
---------------------
* Every EquiformerV3 encoder (x1, x2, x3, x4 and the joint heterogeneous graph) gets a faster
  forward pass (`encoder.py`). Edges are sorted by destination once per call. The edge-degree
  embedding and the graph attention of every block run as Triton kernels:
    - at lmax = 1 (`attention_kernel.py`), the default split path runs three kernels over edge
      chunks with small intermediate buffers (a single-kernel fused path with online softmax is
      also available via `SHEPHERD_FAST_ATTN_IMPL=fused`);
    - at lmax = 2, used by the ShEPhERD-2 "max" checkpoints (`attention_kernel_l2.py`), the layer
      is split into four kernels, and edges beyond the envelope cutoff are dropped.
  The kernels are registered as torch custom ops, so the encoders stay `torch.compile`d.
* The joint e3nn mixers (`x*_decoder_equiformer_tensor_product`) are rebuilt from the trained
  weights (`mixer.py`). At lmax = 1 each tensor product becomes one dense matrix product; at
  lmax = 2 the compact per-path weights are kept and compiled. A runtime check, once per
  power-of-two batch size, falls back to the e3nn forward where that is faster, as it is for
  large batches on H100.
* `model.forward_x1_decoder_encoder` no longer builds the O(N_total^2) dense bond adjacency
  (`patches.py`).
* The EDM sampler keeps its state on the GPU (`patches.py`). This covers `generate` and the
  compositional sampler (`generate_composition` and `comp_inference`). For the latter, only
  the ESP overlay alignment (`alignment_start_frac > 0`) and sample extraction still run on
  the CPU.

Only inference is supported (no autograd).

Tuning for another GPU
----------------------
The kernel launch tiles are tuned for H100 (sm_90) and L40S (sm_89). Run
`python -m shepherd.fast_inference.tune autotune` to check accuracy and tune tiles on another
GPU, writing a JSON config file of `SHEPHERD_*` variables. Set `SHEPHERD_FAST_CONFIG` to that
file before importing this package; variables already set in the environment take precedence.
See `docs/kernel_tuning.md`.
"""
from __future__ import annotations

from .tune.config_file import load_env
import os as _os


def _load_config_file():
    """Apply SHEPHERD_FAST_CONFIG (a tuned JSON file) to the environment before the kernels read it."""
    path = _os.environ.get("SHEPHERD_FAST_CONFIG")
    if not path:
        return
    for k, v in load_env(path).items():
        _os.environ.setdefault(k, v)


_load_config_file()

import torch  # noqa: E402

from .mixer import fold_mixers as _fold_mixers, unfold_mixers as _unfold_mixers  # noqa: E402

__all__ = ["enable", "disable"]

_ENCODER_ATTRS = (
    "x1_decoder_encoder", "x2_decoder_encoder", "x3_decoder_encoder", "x4_decoder_encoder",
    "decoder_joint_heterogeneous_graph_encoder",
)

# Small joint-processing and denoiser submodules that are worth compiling. The mixers
# (`*_decoder_equiformer_tensor_product`) are not listed: `mixer.py` replaces them.
_OTHER_COMPILE_ATTRS = (
    "{x}_decoder_global_l1_embedding",
    "{x}_decoder_global_timestep_embedding", "{x}_decoder_denoiser_MLP", "{x}_decoder_denoiser_E3NN",
)


def _find_net(model):
    """Return the module that owns the encoders (`model` itself or a nested `.model`)."""
    net = model
    while not any(hasattr(net, a) for a in _ENCODER_ATTRS) and hasattr(net, "model"):
        net = net.model
    return net


def _compile_others(net):
    """Compile the small joint-processing and denoiser submodules to cut per-step launch overhead.

    The list is the same as the model's own `compile_joint_processing` and `compile_denoisers`
    flags.
    """
    names = [t.format(x=x) for x in getattr(net, "explicit_diffusion_variables", []) for t in _OTHER_COMPILE_ATTRS]
    names += ["x1_decoder_denoiser_bond_MLP", "x4_decoder_denoiser_E3NN_direction"]
    originals = {}
    for name in names:
        mod = getattr(net, name, None)
        if isinstance(mod, torch.nn.Module) and not hasattr(mod, "_orig_mod"):
            originals[name] = mod
            setattr(net, name, torch.compile(mod, dynamic=True))
    return originals


def enable(model, compile_encoders: bool = True, compile_others: bool = True,
           patch_model: bool = True, patch_sampler: bool = True, fold_mixers: bool = True,
           mixer_backend: str = "auto"):
    """Patch a loaded ShepherdModel, LightningModule or Model in place, and return it.

    Each flag turns off one part of the fast path, which is useful for isolating a problem.
    `mixer_backend` is passed to `mixer.fold_mixers`.
    """
    net = _find_net(model)
    if hasattr(net, "_fast_original_modules"):
        return model
    from .encoder import _patch_encoder
    originals = {}
    net._fast_original_modules = originals
    try:
        found = 0
        for name in _ENCODER_ATTRS:
            enc = getattr(net, name, None)
            if enc is None:
                continue
            originals[name] = enc
            enc = getattr(enc, "_orig_mod", enc)  # drop any existing torch.compile wrapper
            _patch_encoder(enc)
            setattr(net, name, torch.compile(enc, dynamic=True) if compile_encoders else enc)
            found += 1
        if found == 0:
            raise ValueError("no EquiformerV3 encoders found on model")
        if compile_others:
            originals.update(_compile_others(net))
        if fold_mixers:
            _fold_mixers(net, mixer_backend)
        if patch_model or patch_sampler:
            from . import patches
            if patch_model:
                patches.patch_model(net)
            if patch_sampler:
                patches.patch_sampler(net)
    except Exception:
        disable(model)
        raise
    return model


def disable(model):
    """Restore the reference encoder forwards, mixers, and model patch. Restore pre-existing compile wrappers."""
    net = _find_net(model)
    if not hasattr(net, "_fast_original_modules"):
        return model
    for name in _ENCODER_ATTRS:
        enc = getattr(net, name, None)
        if enc is None:
            continue
        enc = getattr(enc, "_orig_mod", enc)
        if getattr(enc, "_fast_patched", False):
            enc._forward_direct = enc._orig_forward_direct
            enc._fast_patched = False
            del enc._fast_weights
            if hasattr(enc, "_fast_wigner_G"):
                del enc._fast_wigner_G
        setattr(net, name, enc)
    for name, original in net._fast_original_modules.items():
        setattr(net, name, original)
    del net._fast_original_modules
    _unfold_mixers(net)
    from . import patches
    patches.unpatch_model(net)
    patches.unpatch_sampler(net)
    return model
