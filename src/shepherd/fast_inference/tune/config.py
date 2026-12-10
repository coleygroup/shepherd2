"""Launch-configuration knobs of the fast-inference kernels, and how to read and set them.

Every knob is an environment variable that the kernel modules read once at import (see
`attention_kernel.py`, `attention_kernel_l2.py` and `triton_common.py`). A tuned configuration is
therefore just a set of environment variables, stored as JSON:

    {"env": {"SHEPHERD_FAST_SPLIT_TILE": "32,4,64,4,16,2,262144", ...}, "gpu": ..., ...}

which can be used in three ways:

    export SHEPHERD_FAST_CONFIG=tuned.json     # read when shepherd.fast_inference is imported
    eval "$(python -m shepherd.fast_inference.tune env tuned.json)"   # plain exports
    python -m shepherd.fast_inference.tune check --config tuned.json  # in the tuning tool

There are two kinds of knob.

* Tile knobs (block sizes, warps, chunk sizes, kernel variants). The kernels look these up at
  every call, so `override` can change them in a running process. The sweep uses that.
* Compile-time knobs (dot precisions, `SHEPHERD_FAST_ATTN_IMPL`, ...). These become Triton
  constexprs at import and cannot change in a running process, so the CLI re-executes itself
  with the new environment when a config sets one (see `__main__.py`).

Search spaces
-------------
`SPACES` lists, per code path, the groups of knobs that the sweep tunes together. Each group is
one kernel (or one kernel's tiling), and groups are tuned one after another (coordinate descent).
Edit the value lists here to search further; a value that the kernel cannot compile (out of
shared memory or registers) is reported and skipped, so generous lists are safe, only slower.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import torch

from .. import attention_kernel as ak
from .. import attention_kernel_l2 as k2


# ---------------------------------------------------------------------------------------------
# Knobs and search spaces
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Knob:
    """One tunable value: a whole environment variable (index None) or one entry of a comma tuple."""
    env: str
    index: int | None
    values: tuple
    label: str


def _k(env, index, values, label):
    return Knob(env, index, tuple(values), label)


_ST = "SHEPHERD_FAST_SPLIT_TILE"        # (BM_msg, warps_msg, BM_so2, warps_so2, BLOCK_E_agg, warps_agg, chunk)
_CK = "SHEPHERD_FAST_SO2_CK"            # (channel chunk CK, pipeline depth NS; 0 = unrolled)
_ET = "SHEPHERD_FAST_EDGE_SPLIT_TILE"   # (BM_hidden, warps_hidden, BLOCK_E_agg, warps_agg, chunk)
_L2 = "SHEPHERD_L2_"

# Groups are tuned in this order. "slot" names the dispatch function the group is timed through.
SPACES = {
    # lmax = 1, split path (the default; SHEPHERD_FAST_ATTN_IMPL=split)
    "l1-split": {
        "attn.msg": ("attn", [_k(_ST, 0, [16, 32, 64, 128], "BM_msg"), _k(_ST, 1, [2, 4, 8], "warps_msg")]),
        "attn.so2": ("attn", [_k(_ST, 2, [16, 32, 64, 128], "BM_so2"), _k(_ST, 3, [2, 4, 8], "warps_so2")]),
        "attn.so2_ck": ("attn", [_k(_CK, 0, [8, 16, 32, 64], "CK"), _k(_CK, 1, [0, 1, 2], "NS")]),
        "attn.agg": ("attn", [_k(_ST, 4, [8, 16, 32, 64], "BLOCK_E_agg"), _k(_ST, 5, [1, 2, 4, 8], "warps_agg")]),
        "attn.chunk": ("attn", [_k(_ST, 6, [1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20], "chunk_edges")]),
        "edge.hidden": ("edge", [_k(_ET, 0, [16, 32, 64, 128], "BM_hidden"), _k(_ET, 1, [2, 4, 8], "warps_hidden")]),
        "edge.agg": ("edge", [_k(_ET, 2, [8, 16, 32, 64], "BLOCK_E_agg"), _k(_ET, 3, [1, 2, 4, 8], "warps_agg")]),
    },
    # lmax = 1, single fused kernel (SHEPHERD_FAST_ATTN_IMPL=fused)
    "l1-fused": {
        "attn.fused": ("attn", [_k("SHEPHERD_FAST_ATTN_TILE", 0, [8, 16, 32, 64], "BLOCK_E"),
                                _k("SHEPHERD_FAST_ATTN_TILE", 1, [2, 4, 8], "warps"),
                                _k("SHEPHERD_FAST_ATTN_TILE", 2, [1, 2, 3], "stages")]),
        "edge.fused": ("edge", [_k("SHEPHERD_FAST_EDGE_TILE", 0, [8, 16, 32, 64], "BLOCK_E"),
                                _k("SHEPHERD_FAST_EDGE_TILE", 1, [2, 4, 8], "warps")]),
    },
    # lmax = 2 (ShEPhERD-2 Max)
    "l2": {
        "attn.s1_impl": ("attn", [_k(_L2 + "S1_IMPL", None, ["msg", "fused"], "s1_impl")]),
        "attn.radial": ("attn", [_k(_L2 + "RAD_BE", None, [32, 64, 128], "rad_block_e"),
                                 _k(_L2 + "RAD_CN", None, [32, 64, 128], "rad_cn"),
                                 _k(_L2 + "RAD_WARPS", None, [4, 8], "rad_warps")]),
        "attn.rotate": ("attn", [_k(_L2 + "ROT_BE", None, [32, 64, 128], "rot_block_e"),
                                 _k(_L2 + "ROT_CK", None, [32, 64, 128], "rot_ck"),
                                 _k(_L2 + "ROT_WARPS", None, [2, 4, 8], "rot_warps")]),
        "attn.so2_1": ("attn", [_k(_L2 + "S1_BE", None, [32, 64, 128], "s1_block_e"),
                                _k(_L2 + "S1_CK", None, [16, 32, 64], "s1_ck"),
                                _k(_L2 + "S1_WARPS", None, [4, 8], "s1_warps")]),
        "attn.act": ("attn", [_k(_L2 + "ACT_BE", None, [16, 32, 64, 128], "act_block_e"),
                              _k(_L2 + "ACT_CC", None, [8, 16, 32], "act_cc"),
                              _k(_L2 + "ACT_WARPS", None, [2, 4, 8], "act_warps")]),
        "attn.out": ("attn", [_k(_L2 + "OUT_BE", None, [16, 32, 64], "out_block_e"),
                              _k(_L2 + "OUT_WARPS", None, [2, 4, 8], "out_warps")]),
    },
}

# Knobs read once at import (Triton constexprs or module constants). Changing one needs a new process.
IMPORT_TIME_KNOBS = {
    "SHEPHERD_FAST_DOT_PRECISION": "fp16 | tf32 | tf32x3 | ieee: default precision of tensor-core inputs",
    "SHEPHERD_FAST_PREC_RAD": "precision of the radial MLP products",
    "SHEPHERD_FAST_PREC_S1": "precision of the first SO(2) linear",
    "SHEPHERD_FAST_PREC_S2": "precision of the second SO(2) linear (default tf32: fp16 overflows)",
    "SHEPHERD_FAST_AGG_PREC": "lmax=1 aggregation precision (default ieee)",
    "SHEPHERD_FAST_ATTN_IMPL": "lmax=1 attention: split (default) | fused",
    "SHEPHERD_FAST_AGG_IMPL": "lmax=1 split aggregation: t (default, chunked) | direct",
    "SHEPHERD_FAST_VPROJ_TF32": "1: TF32 for the lmax=1 value projection",
    "SHEPHERD_FAST_FFN": "0: reference feed-forward instead of the fast one",
    "SHEPHERD_FAST_RBF": "0: read the (E, R) RBF buffer instead of computing it in-kernel",
    "SHEPHERD_L2_WRAD_FP32": "1: keep the lmax=2 radial weights in fp32",
}


def space_name(lmax: int) -> str:
    if lmax == 2:
        return "l2"
    return "l1-fused" if ak._ATTN_IMPL == "fused" else "l1-split"


def space_for(lmax: int) -> dict:
    """The groups of SPACES that apply on this lmax path."""
    return SPACES[space_name(lmax)]


# ---------------------------------------------------------------------------------------------
# Reading and setting the tile knobs in a running process
# ---------------------------------------------------------------------------------------------
# Defaults that live as literals inside the kernel modules. They are only used when the matching
# environment variable is set, which hides the module default; keep them in sync with the modules.
_LITERAL_DEFAULTS = {
    _ET: (64, 4, 16, 4, 1 << 30),
    "SHEPHERD_FAST_ATTN_TILE": (16, 4, 1),
    "SHEPHERD_FAST_EDGE_TILE": (16, 4),
    _L2 + "MSG_CHUNK": 1 << 18,
}
_L2_KEY = {v: k for k, v in k2._ENV_KEYS.items()}  # "RAD_BE" -> "rad_block_e"


def _arch(device) -> int:
    return 9 if torch.cuda.get_device_capability(device)[0] >= 9 else 8


def tile_env_names(lmax: int) -> list[str]:
    """The runtime tile variables used on the lmax path (and attention implementation), in a stable order."""
    if lmax == 1:
        if ak._ATTN_IMPL == "fused":
            return ["SHEPHERD_FAST_ATTN_TILE", "SHEPHERD_FAST_EDGE_TILE"]
        return [_ST, _CK, _ET]
    return [_L2 + v for v in k2._ENV_KEYS.values()] + [_L2 + "S1_IMPL", _L2 + "MSG_CHUNK"]


def _fmt(v) -> str:
    return ",".join(str(int(i)) for i in v) if isinstance(v, tuple) else str(v)


def _parse(env: str, s: str):
    if env.startswith(_L2):
        return s if env == _L2 + "S1_IMPL" else int(s)
    return tuple(int(i) for i in s.split(","))


def current(lmax: int, device) -> dict[str, str]:
    """The tile configuration in effect now, as {env var: value string}."""
    if lmax == 1:
        return {_ST: _fmt(ak._split_tile(device)), _CK: _fmt(ak._so2_ck(device)),
                _ET: _fmt(tuple(ak._EDGE_SPLIT_TILE)), "SHEPHERD_FAST_ATTN_TILE": _fmt(tuple(ak._ATTN_TILE)),
                "SHEPHERD_FAST_EDGE_TILE": _fmt(tuple(ak._EDGE_TILE))}
    cfg = k2.tile_cfg(device)
    out = {_L2 + v: str(cfg[k]) for k, v in k2._ENV_KEYS.items()}
    out[_L2 + "S1_IMPL"] = k2.s1_impl(device)
    out[_L2 + "MSG_CHUNK"] = str(k2._MSG_CHUNK)
    return out


def shipped_defaults(lmax: int, device) -> dict[str, str]:
    """The configuration the package uses on this GPU when no environment variable is set."""
    a = _arch(device)
    if lmax == 1:
        return {_ST: _fmt(ak._SPLIT_TILE_ARCH[a]), _CK: _fmt((32, 0) if a >= 9 else (16, 1)),
                **{e: _fmt(v) for e, v in _LITERAL_DEFAULTS.items() if not e.startswith(_L2)}}
    out = {_L2 + v: str(k2._ARCH_CFG[a][k]) for k, v in k2._ENV_KEYS.items()}
    out[_L2 + "S1_IMPL"] = k2._S1_IMPL_ARCH[a]
    out[_L2 + "MSG_CHUNK"] = str(_LITERAL_DEFAULTS[_L2 + "MSG_CHUNK"])
    return out


def _set(env: str, s: str):
    v = _parse(env, s)
    if env == _ST:
        ak._SPLIT_TILE, ak._SPLIT_TILE_SET = v, True
    elif env == _CK:
        ak._SO2_CK = v
    elif env == _ET:
        ak._EDGE_SPLIT_TILE = v
    elif env == "SHEPHERD_FAST_ATTN_TILE":
        ak._ATTN_TILE = v
    elif env == "SHEPHERD_FAST_EDGE_TILE":
        ak._EDGE_TILE = v
    elif env == _L2 + "S1_IMPL":
        k2._S1_IMPL_ENV = v
    elif env == _L2 + "MSG_CHUNK":
        k2._MSG_CHUNK = v
    elif env.startswith(_L2) and env[len(_L2):] in _L2_KEY:
        k2._CFG[_L2_KEY[env[len(_L2):]]] = v
    else:
        raise KeyError(f"{env} is not a runtime tile knob")


_STATE_ATTRS = ((ak, ("_SPLIT_TILE", "_SPLIT_TILE_SET", "_SO2_CK", "_EDGE_SPLIT_TILE", "_ATTN_TILE", "_EDGE_TILE")),
                (k2, ("_S1_IMPL_ENV", "_MSG_CHUNK")))


@contextlib.contextmanager
def override(env: dict[str, str]):
    """Run with the given tile knobs set; restore the previous values afterwards."""
    saved = [(m, a, getattr(m, a)) for m, attrs in _STATE_ATTRS for a in attrs]
    saved_cfg = dict(k2._CFG)
    try:
        for e, s in env.items():
            _set(e, s)
        yield
    finally:
        for m, a, v in saved:
            setattr(m, a, v)
        k2._CFG.clear()
        k2._CFG.update(saved_cfg)


def with_knobs(base: dict[str, str], knobs, values) -> dict[str, str]:
    """`base` with each knob set to the matching value (tuple entries replaced in place)."""
    out = dict(base)
    for kn, v in zip(knobs, values):
        if kn.index is None:
            out[kn.env] = str(v)
        else:
            t = list(_parse(kn.env, out[kn.env]))
            t[kn.index] = v
            out[kn.env] = _fmt(tuple(t))
    return out


def knob_value(env: dict[str, str], kn: Knob):
    v = _parse(kn.env, env[kn.env]) if kn.env in env else None
    return v if kn.index is None or v is None else v[kn.index]


# ---------------------------------------------------------------------------------------------
# Config files
# ---------------------------------------------------------------------------------------------

def import_time_env() -> dict[str, str]:
    """The import-time knobs that are set in this process."""
    return {k: os.environ[k] for k in IMPORT_TIME_KNOBS if k in os.environ}
