"""Building blocks shared by the lmax = 1 and lmax = 2 attention kernels.

This module holds block loads, precision-switched matrix products, LayerNorm, SiLU, and the
`_alpha_to_logits` helper. Triton inlines `@triton.jit` helpers at their call sites, so factoring
code into these functions changes how the source reads but not what runs on the GPU. The host-side
half of the file packs weights into the layouts the kernels read.

Precision of the tensor-core products
-------------------------------------
Every `tl.dot` in the kernels accumulates in fp32. What varies is the precision of the two
inputs, chosen per group of weights by environment variables read once at import:

  * "fp16" (the default). Inputs are cast to fp16, which keeps the same 10-bit mantissa as TF32
    while halving registers and bytes moved and doubling the tensor-core rate. On captured
    inputs its error matches torch's TF32 matmuls (`set_float32_matmul_precision("high")`).
  * "tf32". Inputs are rounded to TF32 with round-to-nearest. Without that rounding the tensor
    cores truncate the low mantissa bits, which biases every product toward zero.
  * "tf32x3". Close to fp32 accuracy at roughly 2.5 times the cost.
  * "ieee". Exact fp32. This is slow and meant only for debugging.

The weight groups are the radial MLP (`_P_RAD`), the first SO(2) linear layer (`_P_S1`), and
the second SO(2) linear layer (`_P_S2`). The second SO(2) layer defaults to TF32 rather than
fp16 because its inputs are products of two S2-grid values and can grow past the fp16 maximum
of 65504. On real sampling trajectories they reach about 6.6e4 in the x3 encoder, which would
overflow to inf and turn the whole molecule into NaN. Every other product input stays below
about 3e2.

The host side stores each weight group already in its dot precision (fp16, or fp32 values
pre-rounded to TF32), so the kernels only convert the activation operand.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_DOT_PRECISION = tl.constexpr(os.environ.get("SHEPHERD_FAST_DOT_PRECISION", "fp16"))
_P_RAD = tl.constexpr(os.environ.get("SHEPHERD_FAST_PREC_RAD", _DOT_PRECISION.value))
_P_S1 = tl.constexpr(os.environ.get("SHEPHERD_FAST_PREC_S1", _DOT_PRECISION.value))
_P_S2 = tl.constexpr(os.environ.get(
    "SHEPHERD_FAST_PREC_S2", "tf32" if _DOT_PRECISION.value == "fp16" else _DOT_PRECISION.value))


# ---------------------------------------------------------------------------------------------
# Matrix products
# ---------------------------------------------------------------------------------------------

@triton.jit
def _rna_tf32(x):
    """Round fp32 values to TF32 with round-to-nearest (the PTX `cvt.rna` instruction).

    Left to itself, the tensor core truncates the 13 low mantissa bits. Truncation biases every
    product toward zero and gives about six times the error of cuBLAS's TF32 path.
    """
    return tl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", "=r,r", [x],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _dot(a, b, PREC: tl.constexpr):
    """Return `a @ b` in fp32, with input precision PREC.

    `b` is a weight block that the host has already stored in the right format, so only the
    activation `a` is converted here.
    """
    if PREC == "fp16":
        return tl.dot(a.to(tl.float16), b, out_dtype=tl.float32)
    else:
        if PREC == "tf32":
            a = _rna_tf32(a)
        return tl.dot(a, b, input_precision=PREC)


@triton.jit
def _dot_rad(a, b):
    """Matrix product for the radial MLP weights."""
    return _dot(a, b, _P_RAD)


@triton.jit
def _dot_s1(a, b):
    """Matrix product for the first SO(2) linear layer."""
    return _dot(a, b, _P_S1)


@triton.jit
def _dot_s2(a, b):
    """Matrix product for the second SO(2) linear layer."""
    return _dot(a, b, _P_S2)


# ---------------------------------------------------------------------------------------------
# Loads and elementwise functions
# ---------------------------------------------------------------------------------------------

@triton.jit
def _wblk(ptr, ld, k0, n0, K: tl.constexpr, N: tl.constexpr):
    """Load the K x N block at row k0, column n0 of a row-major matrix with row stride `ld`."""
    rk = tl.arange(0, K)
    rn = tl.arange(0, N)
    return tl.load(ptr + (k0 + rk)[:, None] * ld + (n0 + rn)[None, :])


@triton.jit
def _vec(ptr, n0, N: tl.constexpr):
    """Load N consecutive values starting at offset n0."""
    return tl.load(ptr + n0 + tl.arange(0, N))


@triton.jit
def _layernorm(h, w, b, N: tl.constexpr, eps):
    """LayerNorm over the last axis of a 2-D block, with weight `w` and bias `b`."""
    mean = tl.sum(h, axis=1) / N
    hc = h - mean[:, None]
    var = tl.sum(hc * hc, axis=1) / N
    return hc * tl.rsqrt(var + eps)[:, None] * w[None, :] + b[None, :]


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _alpha_to_logits(alpha, ALNW, ALNB, ADOT, alpha_ln_eps,
                     BM: tl.constexpr, NH: tl.constexpr, A: tl.constexpr, A_REAL: tl.constexpr):
    """Turn the alpha channels of each head into one attention logit per head.

    The steps are a LayerNorm over the A_REAL true channels (the padded lanes are exactly zero
    and are masked out of the variance), SmoothLeakyReLU(0.2), and a dot with `alpha_dot`.
    Returns a [BM, NH] block.
    """
    al = tl.reshape(alpha, (BM, NH, A))
    ra = tl.arange(0, A)
    mu = tl.sum(al, axis=2) / A_REAL
    alc = tl.where((ra < A_REAL)[None, None, :], al - mu[:, :, None], 0.0)
    var = tl.sum(alc * alc, axis=2) / A_REAL
    al = (alc * tl.rsqrt(var + alpha_ln_eps)[:, :, None] * tl.load(ALNW + ra)[None, None, :]
          + tl.load(ALNB + ra)[None, None, :])
    al = 0.6 * al + 0.4 * al * (2.0 * tl.sigmoid(al) - 1.0)  # SmoothLeakyReLU(0.2)
    adot = tl.load(ADOT + tl.arange(0, NH)[:, None] * A + ra[None, :])
    return tl.sum(al * adot[None, :, :], axis=2)


# ---------------------------------------------------------------------------------------------
# Host-side helpers
# ---------------------------------------------------------------------------------------------

def round_to_tf32(t: torch.Tensor) -> torch.Tensor:
    """Round fp32 values to TF32 (10 mantissa bits, round half to even) and return them as fp32."""
    i = t.float().contiguous().view(torch.int32)
    lsb = (i >> 13) & 1
    i = (i + 0xFFF + lsb) & ~0x1FFF
    return i.view(torch.float32)


def cast_for_dot(packed, groups):
    """Store each named weight of `packed` in the format its dot precision expects.

    `groups` maps attribute names to a precision constant such as `_P_RAD`. TF32 weights are
    rounded once here, so the kernels never round them again, and fp16 weights are cast to
    half. Other precisions keep the fp32 weights unchanged.
    """
    for name, prec in groups.items():
        t = getattr(packed, name).contiguous()
        if prec.value == "tf32":
            t = round_to_tf32(t)
        elif prec.value == "fp16":
            t = t.half().contiguous()
        setattr(packed, name, t)


def pack_radial_mlp(packed, rad_net, source_embedding, target_embedding):
    """Copy the edge radial MLP into kernel layout and fold the atom embeddings into layer 1.

    The radial MLP is Linear, LayerNorm, SiLU, Linear, LayerNorm, SiLU, Linear. Its input is the
    concatenation [rbf(d_ij) | source_embedding(x_j) | target_embedding(x_i)]. Because the first
    layer is linear, the two embedding terms depend only on the nodes, so they are computed once
    per node rather than once per edge:

        P[j] = x_j @ P_w + P_b      (source term)
        Q[i] = x_i @ Q_w + Q_b      (target term, which also carries the layer-1 bias)

    The kernels then only multiply the rbf features by W1A and add P[src] + Q[dst]. W1A is
    zero-padded from R_REAL to R rows, the next power of two, which Triton block shapes need.

    Sets H1, R, R_REAL, ln_eps, W1A, P_w, P_b, Q_w, Q_b, LN1W, LN1B, W2, B2, LN2W, LN2B, W3
    and B3 on `packed`. Weight matrices are stored transposed (in_features, out_features).
    """
    lin1, ln1, _, lin2, ln2, _, lin3 = rad_net
    f = lambda t: t.detach().float().contiguous()  # noqa: E731
    dev = lin1.weight.device
    E_emb = source_embedding.out_features
    H1 = lin1.out_features
    R_REAL = lin1.in_features - 2 * E_emb
    R = triton.next_power_of_2(R_REAL)
    packed.H1, packed.R, packed.R_REAL = H1, R, R_REAL
    packed.ln_eps = ln1.eps

    W1 = lin1.weight.detach().float()                    # (H1, R_REAL + 2 * E_emb)
    w1a = torch.zeros(R, H1, device=dev)
    w1a[:R_REAL] = W1[:, :R_REAL].t()
    packed.W1A = w1a.contiguous()
    W1s, W1t = W1[:, R_REAL:R_REAL + E_emb], W1[:, R_REAL + E_emb:]
    Ws, bs = source_embedding.weight.detach().float(), source_embedding.bias.detach().float()
    Wt, bt = target_embedding.weight.detach().float(), target_embedding.bias.detach().float()
    packed.P_w, packed.P_b = f((W1s @ Ws).t()), f(W1s @ bs)
    packed.Q_w, packed.Q_b = f((W1t @ Wt).t()), f(W1t @ bt + lin1.bias.detach().float())
    packed.LN1W, packed.LN1B = f(ln1.weight), f(ln1.bias)
    packed.W2, packed.B2 = f(lin2.weight.t()), f(lin2.bias)
    packed.LN2W, packed.LN2B = f(ln2.weight), f(ln2.bias)
    packed.W3, packed.B3 = f(lin3.weight.t()), f(lin3.bias)


def _tile_env(var, default):
    """Read a launch-configuration override from the environment.

    For example, SHEPHERD_FAST_ATTN_TILE="32,8,2" sets (BLOCK_E, num_warps, num_stages). The
    defaults were tuned on H100 and L40S; `python -m shepherd.fast_inference.tune` tunes them
    for other GPUs.
    """
    v = os.environ.get(var)
    if not v:
        return default
    t = tuple(int(i) for i in v.split(","))
    assert len(t) == len(default), f"{var}={v!r}: expected {len(default)} comma-separated ints"
    return t
