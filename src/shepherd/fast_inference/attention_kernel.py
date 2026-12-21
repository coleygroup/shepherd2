"""Triton kernels for EquiformerV3 graph attention at lmax = 1 (inference only).

This file replaces two EquiformerV3 modules in the ShEPhERD-2 encoders:

  * `EquivariantGraphAttention`, the attention layer inside every transformer block, and
  * `EdgeDegreeEmbedding`, the input block that seeds each node with a sum over its edges.

Both assume the ShEPhERD-2 configuration (lmax = mmax = 1, `sep-merge_gates2_swiglu`
activation, `use_rad_l_parametrization=True`, `use_add_merge=False`, polynomial envelope,
LayerNorm on attention logits, and no dropout).

What one attention layer computes
---------------------------------
For every edge j -> i the layer

  1. runs a radial MLP on the edge length to get per-channel weights for each degree l,
  2. scales the source and target node features by those weights and rotates both into the
     edge frame with the Wigner-D matrix D_ij (at lmax = 1 this is a 4 x 4 block matrix),
  3. applies the first SO(2) linear layer, which produces the attention logits and the inputs
     of the activation,
  4. applies a gated SwiGLU evaluated on a 16-point S2 grid,
  5. applies the second SO(2) linear layer to get the value vectors, and
  6. weights the values by a softmax over the incoming edges of i (times the envelope),
     rotates them back with D_ij^-1 and sums them into node i.

Two implementations
-------------------
`fused_attention` launches one kernel, `_eqv3_attn_fwd`, with one program per destination node.
The program streams over the node's incoming edges in tiles of BLOCK_E and keeps every per-edge
intermediate in registers. The softmax is computed online, as in flash attention, so nothing of
size (edges x channels) ever reaches GPU memory.

`split_attention` (the default) computes the same result with three kernels that exchange small
buffers. It is faster on Hopper, where the fused kernel spills registers heavily. The section
above `_eqv3_attn_msg` explains the split in detail.

Work that is linear in the node features is moved out of the edge loop. The atom-embedding
terms of the radial MLP's first layer are computed once per node (P and Q, see
`triton_common.pack_radial_mlp`), and the final SO3Linear projection runs in torch on the
(N, 4, HV) output.

Tensor layouts
--------------
All tensors are contiguous fp32 unless noted. Edges are sorted by destination node.

  X       (N, 4, C)     node features, rows ordered (l=0, l=1 m=-1, l=1 m=0, l=1 m=+1)
  P, Q    (N, H1)       radial-MLP layer-1 terms for source and target nodes (Q includes the bias)
  E0      (E, R_REAL)   rbf edge features (the split kernels can take the distance (E,) instead)
  SRC     (E,) int32    source node of each edge
  ROWPTR  (N + 1,)      CSR offsets: the edges of node i are ROWPTR[i] .. ROWPTR[i+1] - 1
  WIG     (E, 16)       Wigner-D matrix of each edge, rows in m-primary order
  WIGINV  (E, 16)       its inverse, already rescaled
  ENV     (E,)          polynomial envelope of the edge length
  OUT     (N, 4, HV)    sum_j softmax_ij * env_ij * D_ij^-1 v_ij, before the output projection

Channel groups (alpha, hidden and value channels) are zero-padded to powers of two on the host
so that every block shape is a power of two. The padded lanes stay exactly zero.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .triton_common import (  # noqa: F401  (re-exported: older scripts import these from here)
    _DOT_PRECISION, _P_RAD, _P_S1, _P_S2, _alpha_to_logits, _dot_rad, _dot_s1, _dot_s2, _layernorm,
    _rna_tf32, _silu, _tile_env, _vec, _wblk, cast_for_dot, pack_radial_mlp, round_to_tf32,
)

_ATTN_TILE = _tile_env("SHEPHERD_FAST_ATTN_TILE", (16, 4, 1))   # (BLOCK_E, num_warps, num_stages)
_EDGE_TILE = _tile_env("SHEPHERD_FAST_EDGE_TILE", (16, 4))      # (BLOCK_E, num_warps)

# Precision of the edge-to-node reductions written as tensor-core products in the split path.
_P_AGG = tl.constexpr(os.environ.get("SHEPHERD_FAST_AGG_PREC", "ieee"))


# =============================================================================================
# Building blocks used by several kernels
# =============================================================================================
#
# A note on `zoff`. The per-node kernels loop over edge tiles and reload weight blocks inside
# the loop. The loop computes `zoff = e_start // 2**30`, which is always zero at run time but
# opaque to the compiler, and adds it to every weight pointer. Without it the compiler hoists
# all weight loads out of the loop and keeps every block resident in shared memory at once,
# which costs occupancy. Edge-parallel kernels have no loop and pass zoff = 0.

@triton.jit
def _rot(d_ptr, offs_e, emask, a: tl.constexpr, m0, m1, m2, m3):
    """Row `a` of a per-edge 4 x 4 matrix applied to four coefficient blocks.

    Returns sum_b D[e, a, b] * m_b for each edge e, where D is stored row-major as (E, 16).
    """
    base = d_ptr + offs_e * 16 + a * 4
    d0 = tl.load(base + 0, mask=emask, other=0.0)
    d1 = tl.load(base + 1, mask=emask, other=0.0)
    d2 = tl.load(base + 2, mask=emask, other=0.0)
    d3 = tl.load(base + 3, mask=emask, other=0.0)
    return d0[:, None] * m0 + d1[:, None] * m1 + d2[:, None] * m2 + d3[:, None] * m3


@triton.jit
def _radial_mlp_tail(h, zoff, LN1W, LN1B, W2, B2, LN2W, LN2B, ln_eps, H1: tl.constexpr):
    """Run the radial MLP after its first linear layer (LN, SiLU, Linear, LN, SiLU)."""
    h = _silu(_layernorm(h, _vec(LN1W, 0, H1), _vec(LN1B, 0, H1), H1, ln_eps))
    h = _dot_rad(h, _wblk(zoff + W2, H1, 0, 0, H1, H1)) + _vec(B2, 0, H1)[None, :]
    return _silu(_layernorm(h, _vec(LN2W, 0, H1), _vec(LN2B, 0, H1), H1, ln_eps))


@triton.jit
def _radial_mlp_out(h, zoff, W3, B3, ld, col: tl.constexpr, H1: tl.constexpr, N: tl.constexpr):
    """Columns col .. col + N of the radial MLP's last linear layer."""
    return _dot_rad(h, _wblk(zoff + W3, ld, 0, col, H1, N)) + _vec(B3, col, N)[None, :]


@triton.jit
def _grid_g(g_ptr, a: tl.constexpr, i0, i1, i2, i3):
    """Value at S2 grid point `a` of the function with coefficients (i0, i1, i2, i3)."""
    return (tl.load(g_ptr + a * 4 + 0) * i0 + tl.load(g_ptr + a * 4 + 1) * i1
            + tl.load(g_ptr + a * 4 + 2) * i2 + tl.load(g_ptr + a * 4 + 3) * i3)


@triton.jit
def _s2_grid_product(i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b, GRID_TO, GRID_FROM,
                     NGRID: tl.constexpr, BM: tl.constexpr, N: tl.constexpr):
    """Multiply two functions on the sphere pointwise and project back to coefficients.

    Both inputs (a and b) are evaluated at every point of the S2 grid, multiplied, and projected
    back onto the four lmax = 1 coefficients. This is the SwiGLU product of the activation, done
    on the grid so that it stays equivariant.
    """
    o0 = tl.zeros([BM, N], tl.float32)
    o1 = tl.zeros([BM, N], tl.float32)
    o2 = tl.zeros([BM, N], tl.float32)
    o3 = tl.zeros([BM, N], tl.float32)
    for a in tl.static_range(NGRID):
        pa = _grid_g(GRID_TO, a, i0a, i1a, i2a, i3a) * _grid_g(GRID_TO, a, i0b, i1b, i2b, i3b)
        o0 += tl.load(GRID_FROM + 0 * NGRID + a) * pa
        o1 += tl.load(GRID_FROM + 1 * NGRID + a) * pa
        o2 += tl.load(GRID_FROM + 2 * NGRID + a) * pa
        o3 += tl.load(GRID_FROM + 3 * NGRID + a) * pa
    return o0, o1, o2, o3


@triton.jit
def _so2_linear_2(o0, o1, o2, o3, zoff, VM0, VB0, VM1, CHH: tl.constexpr, HV: tl.constexpr):
    """Apply the second SO(2) linear layer, mapping activation output (4 rows) to value vectors (4 rows).

    The m = 0 rows (0 and 1) go through an ordinary linear map with bias. The m = 1 rows (2 and 3)
    are the real and imaginary parts of one complex coefficient, so they are multiplied by the
    complex weight wr + i wi.
    """
    v0 = (_dot_s2(o0, _wblk(zoff + VM0, 2 * HV, 0, 0, CHH, HV)) + _dot_s2(o1, _wblk(zoff + VM0, 2 * HV, CHH, 0, CHH, HV))
          + _vec(VB0, 0, HV)[None, :])
    v1 = (_dot_s2(o0, _wblk(zoff + VM0, 2 * HV, 0, HV, CHH, HV)) + _dot_s2(o1, _wblk(zoff + VM0, 2 * HV, CHH, HV, CHH, HV))
          + _vec(VB0, HV, HV)[None, :])
    wr = _wblk(zoff + VM1, 2 * HV, 0, 0, CHH, HV)
    wi = _wblk(zoff + VM1, 2 * HV, 0, HV, CHH, HV)
    v2 = _dot_s2(o2, wr) - _dot_s2(o3, wi)
    v3 = _dot_s2(o3, wr) + _dot_s2(o2, wi)
    return v0, v1, v2, v3


@triton.jit
def _online_softmax_step(logit, env, emask, m_run, s_run):
    """Fold one tile of logits into a running softmax, flash-attention style.

    `m_run` is the running maximum and `s_run` the running sum of exp(logit - m_run) * env, both
    per head. Returns the tile's weights p, the factor `scale` by which everything accumulated
    so far must be multiplied to move it onto the new maximum, and the updated m_run and s_run.
    """
    m_new = tl.maximum(m_run, tl.max(logit, axis=0))
    scale = tl.exp(m_run - m_new)
    p = tl.exp(logit - m_new[None, :]) * env[:, None]
    p = tl.where(emask[:, None], p, 0.0)
    s_run = s_run * scale + tl.sum(p, axis=0)
    return p, scale, m_new, s_run


@triton.jit
def _accumulate_rotated_back(acc0, acc1, acc2, acc3, p, env, scale, v0, v1, v2, v3,
                             WIGINV, offs_e, emask,
                             BLOCK_E: tl.constexpr, NH: tl.constexpr, HV: tl.constexpr):
    """Rotate one tile of values back to the global frame and add them to the node's sums.

    Each edge's weight is p * env: the envelope enters once inside the softmax weights and once
    more on the values, as in the reference module. The weight of head h applies to that head's
    HV / NH value channels.
    """
    VH: tl.constexpr = HV // NH
    coef = tl.reshape(tl.broadcast_to((p * env[:, None])[:, :, None], (BLOCK_E, NH, VH)), (BLOCK_E, HV))
    scale_c = tl.reshape(tl.broadcast_to(scale[:, None], (NH, VH)), (HV,))
    u0 = _rot(WIGINV, offs_e, emask, 0, v0, v1, v2, v3)
    acc0 = acc0 * scale_c + tl.sum(coef * u0, axis=0)
    u1 = _rot(WIGINV, offs_e, emask, 1, v0, v1, v2, v3)
    acc1 = acc1 * scale_c + tl.sum(coef * u1, axis=0)
    u2 = _rot(WIGINV, offs_e, emask, 2, v0, v1, v2, v3)
    acc2 = acc2 * scale_c + tl.sum(coef * u2, axis=0)
    u3 = _rot(WIGINV, offs_e, emask, 3, v0, v1, v2, v3)
    acc3 = acc3 * scale_c + tl.sum(coef * u3, axis=0)
    return acc0, acc1, acc2, acc3


@triton.jit
def _store_normalized(OUT, i, acc0, acc1, acc2, acc3, s_run, softmax_eps,
                      NH: tl.constexpr, HV: tl.constexpr):
    """Divide node i's accumulated values by the softmax denominator and write them to OUT."""
    VH: tl.constexpr = HV // NH
    rv = tl.arange(0, HV)
    denom = tl.reshape(tl.broadcast_to((s_run + softmax_eps)[:, None], (NH, VH)), (HV,))
    ob = OUT + i * 4 * HV + rv
    tl.store(ob + 0 * HV, acc0 / denom)
    tl.store(ob + 1 * HV, acc1 / denom)
    tl.store(ob + 2 * HV, acc2 / denom)
    tl.store(ob + 3 * HV, acc3 / denom)


# =============================================================================================
# Fused attention: one kernel, one program per destination node
# =============================================================================================

@triton.jit
def _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, col: tl.constexpr,
                 C: tl.constexpr, NM0: tl.constexpr, N: tl.constexpr):
    """Columns col .. col + N of the m = 0 part of the first SO(2) linear layer.

    The m = 0 input is the four C-wide blocks [r0s | r0t | r1s | r1t] (the m = 0 coefficient of
    l = 0 and l = 1, each for the source and target message), so the product is four K = C dots.
    """
    return (_dot_s1(r0s, _wblk(zoff + WM0, NM0, 0 * C, col, C, N)) + _dot_s1(r0t, _wblk(zoff + WM0, NM0, 1 * C, col, C, N))
            + _dot_s1(r1s, _wblk(zoff + WM0, NM0, 2 * C, col, C, N)) + _dot_s1(r1t, _wblk(zoff + WM0, NM0, 3 * C, col, C, N))
            + _vec(BM0, col, N)[None, :])


@triton.jit
def _so2_m1_cols(rs, rt, zoff, WM1, col: tl.constexpr, C: tl.constexpr, CHH: tl.constexpr):
    """Columns col .. col + CHH of the m = 1 weight applied to one component [rs | rt]."""
    LD1: tl.constexpr = 4 * CHH
    return _dot_s1(rs, _wblk(zoff + WM1, LD1, 0, col, C, CHH)) + _dot_s1(rt, _wblk(zoff + WM1, LD1, C, col, C, CHH))


@triton.jit
def _eqv3_attn_fwd(
    X, P, Q, E0, SRC, ROWPTR, WIG, WIGINV, ENV, OUT,
    W1A, LN1W, LN1B, W2, B2, LN2W, LN2B, W3, B3,
    WM0, BM0, WM1,            # so2_linear_1: fc_m0 (2*2C, NM0) + bias, m=1 fc (2C, 2*CH2)
    VM0, VB0, VM1,            # so2_linear_2: fc_m0 (2*CHH, 2*HV) + bias, m=1 fc (CHH, 2*HV)
    ALNW, ALNB, ADOT,         # alpha LayerNorm (A,), (A,), alpha_dot (NH, A)
    GRID_TO, GRID_FROM,       # (16, 4), (4, 16)
    ln_eps, alpha_ln_eps, softmax_eps,
    C: tl.constexpr,          # node channels (64)
    R: tl.constexpr,          # padded rbf width (128)
    R_REAL: tl.constexpr,     # true rbf width (100)
    H1: tl.constexpr,         # radial hidden (128)
    CHH: tl.constexpr,        # attn hidden after swiglu halving (32)
    NH: tl.constexpr,         # heads (4)
    A: tl.constexpr,          # alpha channels per head, padded to a power of 2 (32)
    A_REAL: tl.constexpr,     # true alpha channels per head
    HV: tl.constexpr,         # heads * value channels (128)
    NM0: tl.constexpr,        # fc_m0 out width (352)
    NGRID: tl.constexpr,      # grid points (16)
    BLOCK_E: tl.constexpr,
):
    """The whole attention layer for destination node i = program_id(0).

    The loop visits the node's incoming edges in tiles of BLOCK_E. The last tile is masked.
    """
    i = tl.program_id(0)
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)

    rc = tl.arange(0, C)
    rr = tl.arange(0, R)
    rh = tl.arange(0, H1)

    # Quantities of the destination node, shared by every edge.
    xt0 = tl.load(X + i * 4 * C + 0 * C + rc)
    xt1 = tl.load(X + i * 4 * C + 1 * C + rc)
    xt2 = tl.load(X + i * 4 * C + 2 * C + rc)
    xt3 = tl.load(X + i * 4 * C + 3 * C + rc)
    q = tl.load(Q + i * H1 + rh)

    # Running softmax state and the four accumulated output rows.
    m_run = tl.full([NH], float("-inf"), tl.float32)
    s_run = tl.zeros([NH], tl.float32)
    acc0 = tl.zeros([HV], tl.float32)
    acc1 = tl.zeros([HV], tl.float32)
    acc2 = tl.zeros([HV], tl.float32)
    acc3 = tl.zeros([HV], tl.float32)

    for e_start in range(start, end, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        zoff = e_start // 1073741824  # opaque zero, see the note on `zoff` above
        emask = offs_e < end
        j = tl.load(SRC + offs_e, mask=emask, other=0)

        # Step 1. The radial MLP gives a weight per channel for each degree and each half.
        e0 = tl.load(E0 + offs_e[:, None] * R_REAL + rr[None, :],
                     mask=emask[:, None] & (rr[None, :] < R_REAL), other=0.0)
        h = _dot_rad(e0, _wblk(zoff + W1A, H1, 0, 0, R, H1))
        h += tl.load(P + j[:, None] * H1 + rh[None, :]) + q[None, :]
        h = _radial_mlp_tail(h, zoff, LN1W, LN1B, W2, B2, LN2W, LN2B, ln_eps, H1)
        # The last layer's 4C outputs are [l=0 source | l=0 target | l=1 source | l=1 target].
        w0s = _radial_mlp_out(h, zoff, W3, B3, 4 * C, 0 * C, H1, C)
        w0t = _radial_mlp_out(h, zoff, W3, B3, 4 * C, 1 * C, H1, C)
        w1s = _radial_mlp_out(h, zoff, W3, B3, 4 * C, 2 * C, H1, C)
        w1t = _radial_mlp_out(h, zoff, W3, B3, 4 * C, 3 * C, H1, C)

        # Step 2. Weight the source (s) and target (t) features and rotate them into the edge frame.
        xb = X + j[:, None] * (4 * C) + rc[None, :]
        ms0 = w0s * tl.load(xb + 0 * C)
        ms1 = w1s * tl.load(xb + 1 * C)
        ms2 = w1s * tl.load(xb + 2 * C)
        ms3 = w1s * tl.load(xb + 3 * C)
        mt0 = w0t * xt0[None, :]
        mt1 = w1t * xt1[None, :]
        mt2 = w1t * xt2[None, :]
        mt3 = w1t * xt3[None, :]
        r0s = _rot(WIG, offs_e, emask, 0, ms0, ms1, ms2, ms3)
        r1s = _rot(WIG, offs_e, emask, 1, ms0, ms1, ms2, ms3)
        r2s = _rot(WIG, offs_e, emask, 2, ms0, ms1, ms2, ms3)
        r3s = _rot(WIG, offs_e, emask, 3, ms0, ms1, ms2, ms3)
        r0t = _rot(WIG, offs_e, emask, 0, mt0, mt1, mt2, mt3)
        r1t = _rot(WIG, offs_e, emask, 1, mt0, mt1, mt2, mt3)
        r2t = _rot(WIG, offs_e, emask, 2, mt0, mt1, mt2, mt3)
        r3t = _rot(WIG, offs_e, emask, 3, mt0, mt1, mt2, mt3)

        # Step 3. First SO(2) linear layer. The m = 0 output columns are, in order,
        #   alpha (NH*A) | SwiGLU a (CHH) | SwiGLU b (CHH) | gate (CHH) |
        #   m=0 grid input, component 0, a and b (2 CHH) | component 1, a and b (2 CHH)
        o: tl.constexpr = NH * A
        alpha = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, 0, C, NM0, NH * A)
        sca = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 0 * CHH, C, NM0, CHH)
        scb = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 1 * CHH, C, NM0, CHH)
        gate = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 2 * CHH, C, NM0, CHH)
        i0a = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 3 * CHH, C, NM0, CHH)
        i0b = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 4 * CHH, C, NM0, CHH)
        i1a = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 5 * CHH, C, NM0, CHH)
        i1b = _so2_m0_cols(r0s, r0t, r1s, r1t, zoff, WM0, BM0, o + 6 * CHH, C, NM0, CHH)
        # The m = 1 components 2 and 3 are the real and imaginary parts of one complex
        # coefficient, so the weight's real columns (RE) and imaginary columns (IM) combine
        # as a complex product.
        RE: tl.constexpr = 0
        IM: tl.constexpr = 2 * CHH
        xr2a = _so2_m1_cols(r2s, r2t, zoff, WM1, RE, C, CHH)
        xr2b = _so2_m1_cols(r2s, r2t, zoff, WM1, RE + CHH, C, CHH)
        xi2a = _so2_m1_cols(r2s, r2t, zoff, WM1, IM, C, CHH)
        xi2b = _so2_m1_cols(r2s, r2t, zoff, WM1, IM + CHH, C, CHH)
        xr3a = _so2_m1_cols(r3s, r3t, zoff, WM1, RE, C, CHH)
        xr3b = _so2_m1_cols(r3s, r3t, zoff, WM1, RE + CHH, C, CHH)
        xi3a = _so2_m1_cols(r3s, r3t, zoff, WM1, IM, C, CHH)
        xi3b = _so2_m1_cols(r3s, r3t, zoff, WM1, IM + CHH, C, CHH)
        i2a = xr2a - xi3a
        i2b = xr2b - xi3b
        i3a = xr3a + xi2a
        i3b = xr3b + xi2b

        # Step 4. Gated SwiGLU on the S2 grid. The scalar SwiGLU term is added to the l = 0 row.
        sc = _silu(sca) * scb
        g = tl.sigmoid(gate)
        o0, o1, o2, o3 = _s2_grid_product(i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b,
                                          GRID_TO, GRID_FROM, NGRID, BLOCK_E, CHH)
        o0 = o0 * g + sc
        o1 = o1 * g
        o2 = o2 * g
        o3 = o3 * g

        # Step 5. Second SO(2) linear layer gives the values, still in the edge frame.
        v0, v1, v2, v3 = _so2_linear_2(o0, o1, o2, o3, zoff, VM0, VB0, VM1, CHH, HV)

        # Step 6. Softmax over the node's edges, rotation back, and accumulation.
        logit = _alpha_to_logits(alpha, ALNW, ALNB, ADOT, alpha_ln_eps, BLOCK_E, NH, A, A_REAL)
        logit = tl.where(emask[:, None], logit, float("-inf"))
        env = tl.load(ENV + offs_e, mask=emask, other=0.0)
        p, scale, m_run, s_run = _online_softmax_step(logit, env, emask, m_run, s_run)
        acc0, acc1, acc2, acc3 = _accumulate_rotated_back(
            acc0, acc1, acc2, acc3, p, env, scale, v0, v1, v2, v3, WIGINV, offs_e, emask, BLOCK_E, NH, HV)

    _store_normalized(OUT, i, acc0, acc1, acc2, acc3, s_run, softmax_eps, NH, HV)


# =============================================================================================
# Split attention: three kernels with small intermediate buffers
# =============================================================================================
#
# The fused kernel needs about 1.5 KB of live state per thread at BLOCK_E = 16, so it spills
# registers heavily, and every product has only 16 rows. On Hopper the spilled values are
# reloaded from the L2 cache, which has higher latency there, and the fused kernel runs about
# twice as slowly as on Ada. The split path instead runs
#
#   A  `_eqv3_attn_msg`  over edge tiles, with no per-node padding. It runs the radial MLP,
#      weights the messages and rotates them into the edge frame, and writes RBUF (E, 4, 2C).
#      RBUF is fp16 by default because the next product casts its input to fp16 anyway.
#   B  `_eqv3_attn_so2`  over edge tiles. It runs the first SO(2) linear layer as products with
#      K = 4C and K = 2C, turns alpha into logits, and applies the gated S2-grid SwiGLU. It
#      writes OBUF (E, 4, CHH) and LOGIT (E, NH), both fp32.
#   C  `_eqv3_attn_agg_t` (the default) or `_eqv3_attn_agg`, one program per destination node.
#      They run the second SO(2) linear layer, the online softmax, the rotation back and the
#      reduction. The default reorders that work, see its docstring.
#
# Kernels A and B run over chunks of edges so that RBUF stays small enough for the L2 cache.

@triton.jit
def _load_e0(E0, RBF_OFF, offs_e, emask, rr, rbf_coeff, R_REAL: tl.constexpr, RBF: tl.constexpr):
    """Load the rbf edge features e0 as a [BM, R] block, zero beyond R_REAL.

    With RBF set, E0 holds only the edge distance d (E,), and the Gaussian smearing
    exp(coeff * (d - offset)^2) is evaluated here. That avoids an (E, R) fp32 buffer, which is
    776 MB at E = 1.2M.
    """
    rmask = rr < R_REAL
    if RBF:
        d = tl.load(E0 + offs_e, mask=emask, other=0.0)
        off = tl.load(RBF_OFF + rr, mask=rmask, other=0.0)
        x = d[:, None] - off[None, :]
        e0 = tl.where(emask[:, None] & rmask[None, :], tl.exp(rbf_coeff * (x * x)), 0.0)
    else:
        e0 = tl.load(E0 + offs_e[:, None] * R_REAL + rr[None, :],
                     mask=emask[:, None] & rmask[None, :], other=0.0)
    return e0


@triton.jit
def _store_rotated_message(rb, h, X, node, W3, B3, WIG, offs_e, emask,
                           COL0: tl.constexpr, COL1: tl.constexpr, HALF: tl.constexpr,
                           C: tl.constexpr, H1: tl.constexpr):
    """Weight one node's features by the radial MLP, rotate them, and store them in RBUF.

    `node` is the source or target node of each edge. COL0 and COL1 select the radial weights
    for l = 0 and l = 1, and HALF puts the result in the first (source) or second (target)
    C-wide half of each RBUF row.
    """
    rc = tl.arange(0, C)
    w0 = _radial_mlp_out(h, 0, W3, B3, 4 * C, COL0, H1, C)
    w1 = _radial_mlp_out(h, 0, W3, B3, 4 * C, COL1, H1, C)
    xb = X + node[:, None] * (4 * C) + rc[None, :]
    m0 = w0 * tl.load(xb + 0 * C)
    m1 = w1 * tl.load(xb + 1 * C)
    m2 = w1 * tl.load(xb + 2 * C)
    m3 = w1 * tl.load(xb + 3 * C)
    for a in tl.static_range(4):
        tl.store(rb + a * 2 * C + HALF, _rot(WIG, offs_e, emask, a, m0, m1, m2, m3).to(rb.dtype.element_ty),
                 mask=emask[:, None])


@triton.jit
def _eqv3_attn_msg(
    X, P, Q, E0, SRC, DST, WIG, RBUF,
    W1A, LN1W, LN1B, W2, B2, LN2W, LN2B, W3, B3,
    e_lo, e_hi, ln_eps, RBF_OFF, rbf_coeff,
    C: tl.constexpr, R: tl.constexpr, R_REAL: tl.constexpr, H1: tl.constexpr,
    BM: tl.constexpr, RBF: tl.constexpr,
):
    """Compute rotated, weighted messages for BM edges in [e_lo, e_hi) (kernel A).

    RBUF row (edge - e_lo) holds four components a = 0..3, each [source C | target C].
    """
    offs_e = e_lo + tl.program_id(0) * BM + tl.arange(0, BM)
    emask = offs_e < e_hi
    rc = tl.arange(0, C)
    rr = tl.arange(0, R)
    rh = tl.arange(0, H1)
    j = tl.load(SRC + offs_e, mask=emask, other=0)
    i = tl.load(DST + offs_e, mask=emask, other=0)

    e0 = _load_e0(E0, RBF_OFF, offs_e, emask, rr, rbf_coeff, R_REAL, RBF)
    h = _dot_rad(e0, _wblk(W1A, H1, 0, 0, R, H1))
    h += tl.load(P + j[:, None] * H1 + rh[None, :]) + tl.load(Q + i[:, None] * H1 + rh[None, :])
    h = _radial_mlp_tail(h, 0, LN1W, LN1B, W2, B2, LN2W, LN2B, ln_eps, H1)

    rb = RBUF + (offs_e - e_lo)[:, None] * (8 * C) + rc[None, :]
    _store_rotated_message(rb, h, X, j, W3, B3, WIG, offs_e, emask, 0 * C, 2 * C, 0, C, H1)
    _store_rotated_message(rb, h, X, i, W3, B3, WIG, offs_e, emask, 1 * C, 3 * C, C, C, H1)


@triton.jit
def _so2_chunk(c0, r01, r2, r3, offs_e, smask, OBUF, WM0, BM0, WM1, GRID_TO, GRID_FROM,
               C: tl.constexpr, CHH: tl.constexpr, NH: tl.constexpr, A: tl.constexpr, NM0: tl.constexpr,
               NGRID: tl.constexpr, BM: tl.constexpr, CK: tl.constexpr):
    """Run SO(2) linear 1 and the gated S2 SwiGLU for hidden channels c0 .. c0 + CK of kernel B.

    The channels are independent after the alpha columns, so kernel B can process them in
    chunks of CK to limit the number of live registers.
    """
    LD1: tl.constexpr = 4 * CHH
    o = NH * A + c0
    sca = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]
    o += CHH
    scb = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]
    o += CHH
    sc = _silu(sca) * scb
    gate = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]
    g = tl.sigmoid(gate)
    o += CHH
    i0a = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]
    o += CHH
    i0b = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]
    o += CHH
    i1a = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]
    o += CHH
    i1b = _dot_s1(r01, _wblk(WM0, NM0, 0, o, 4 * C, CK)) + _vec(BM0, o, CK)[None, :]

    # m = 1, as a complex product. Each of r2, r3 is [source C | target C]; the weight
    # columns are [real a | real b | imaginary a | imaginary b].
    i2a = _dot_s1(r2, _wblk(WM1, LD1, 0, c0, 2 * C, CK)) - _dot_s1(r3, _wblk(WM1, LD1, 0, 2 * CHH + c0, 2 * C, CK))
    i2b = _dot_s1(r2, _wblk(WM1, LD1, 0, CHH + c0, 2 * C, CK)) - _dot_s1(r3, _wblk(WM1, LD1, 0, 3 * CHH + c0, 2 * C, CK))
    i3a = _dot_s1(r3, _wblk(WM1, LD1, 0, c0, 2 * C, CK)) + _dot_s1(r2, _wblk(WM1, LD1, 0, 2 * CHH + c0, 2 * C, CK))
    i3b = _dot_s1(r3, _wblk(WM1, LD1, 0, CHH + c0, 2 * C, CK)) + _dot_s1(r2, _wblk(WM1, LD1, 0, 3 * CHH + c0, 2 * C, CK))

    o0, o1, o2, o3 = _s2_grid_product(i0a, i1a, i2a, i3a, i0b, i1b, i2b, i3b,
                                      GRID_TO, GRID_FROM, NGRID, BM, CK)
    ob = OBUF + offs_e[:, None] * (4 * CHH) + c0 + tl.arange(0, CK)[None, :]
    tl.store(ob + 0 * CHH, o0 * g + sc, mask=smask)
    tl.store(ob + 1 * CHH, o1 * g, mask=smask)
    tl.store(ob + 2 * CHH, o2 * g, mask=smask)
    tl.store(ob + 3 * CHH, o3 * g, mask=smask)


@triton.jit
def _eqv3_attn_so2(
    RBUF, OBUF, LOGIT,
    WM0, BM0, WM1, ALNW, ALNB, ADOT, GRID_TO, GRID_FROM,
    e_lo, e_hi, o_lo, alpha_ln_eps,
    C: tl.constexpr, CHH: tl.constexpr, NH: tl.constexpr, A: tl.constexpr, A_REAL: tl.constexpr,
    NM0: tl.constexpr, NGRID: tl.constexpr, BM: tl.constexpr, CK: tl.constexpr, NS: tl.constexpr,
):
    """Compute logits and activation output for BM edges in [e_lo, e_hi) (kernel B).

    OBUF and LOGIT rows are indexed by edge - o_lo, which is chunk-local when they hold only one
    chunk. NS = 0 unrolls the channel-chunk loop; NS > 0 pipelines it with NS stages.
    """
    offs_e = e_lo + tl.program_id(0) * BM + tl.arange(0, BM)
    emask = offs_e < e_hi
    rb = RBUF + (offs_e - e_lo)[:, None] * (8 * C)
    # The m = 0 input [r0s | r0t | r1s | r1t] is the first 4C of each RBUF row.
    r01 = tl.load(rb + tl.arange(0, 4 * C)[None, :], mask=emask[:, None], other=0.0)

    # Logits first, so that alpha's registers are free before the activation starts.
    alpha = _dot_s1(r01, _wblk(WM0, NM0, 0, 0, 4 * C, NH * A)) + _vec(BM0, 0, NH * A)[None, :]
    logit = _alpha_to_logits(alpha, ALNW, ALNB, ADOT, alpha_ln_eps, BM, NH, A, A_REAL)
    offs_o = offs_e - o_lo
    tl.store(LOGIT + offs_o[:, None] * NH + tl.arange(0, NH)[None, :], logit, mask=emask[:, None])

    r2 = tl.load(rb + 4 * C + tl.arange(0, 2 * C)[None, :], mask=emask[:, None], other=0.0)
    r3 = tl.load(rb + 6 * C + tl.arange(0, 2 * C)[None, :], mask=emask[:, None], other=0.0)
    smask = emask[:, None]
    if NS == 0:
        for c0 in tl.static_range(0, CHH, CK):
            _so2_chunk(c0, r01, r2, r3, offs_o, smask, OBUF, WM0, BM0, WM1, GRID_TO, GRID_FROM,
                       C, CHH, NH, A, NM0, NGRID, BM, CK)
    else:
        for c0 in tl.range(0, CHH, CK, num_stages=NS):
            _so2_chunk(c0, r01, r2, r3, offs_o, smask, OBUF, WM0, BM0, WM1, GRID_TO, GRID_FROM,
                       C, CHH, NH, A, NM0, NGRID, BM, CK)


@triton.jit
def _eqv3_attn_agg(
    OBUF, LOGIT, ROWPTR, WIGINV, ENV, OUT,
    VM0, VB0, VM1, softmax_eps,
    CHH: tl.constexpr, NH: tl.constexpr, HV: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Run the direct form of kernel C, computing the value projection and reduction from OBUF and LOGIT.

    Used when SHEPHERD_FAST_AGG_IMPL is not "t". OBUF and LOGIT then hold all edges at once.
    """
    i = tl.program_id(0)
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)
    rch = tl.arange(0, CHH)
    rn = tl.arange(0, NH)
    m_run = tl.full([NH], float("-inf"), tl.float32)
    s_run = tl.zeros([NH], tl.float32)
    acc0 = tl.zeros([HV], tl.float32)
    acc1 = tl.zeros([HV], tl.float32)
    acc2 = tl.zeros([HV], tl.float32)
    acc3 = tl.zeros([HV], tl.float32)
    for e_start in range(start, end, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        zoff = e_start // 1073741824  # opaque zero, see the note on `zoff` above
        emask = offs_e < end
        ob = OBUF + offs_e[:, None] * (4 * CHH) + rch[None, :]
        o0 = tl.load(ob + 0 * CHH, mask=emask[:, None], other=0.0)
        o1 = tl.load(ob + 1 * CHH, mask=emask[:, None], other=0.0)
        o2 = tl.load(ob + 2 * CHH, mask=emask[:, None], other=0.0)
        o3 = tl.load(ob + 3 * CHH, mask=emask[:, None], other=0.0)
        logit = tl.load(LOGIT + offs_e[:, None] * NH + rn[None, :], mask=emask[:, None], other=float("-inf"))

        v0, v1, v2, v3 = _so2_linear_2(o0, o1, o2, o3, zoff, VM0, VB0, VM1, CHH, HV)

        env = tl.load(ENV + offs_e, mask=emask, other=0.0)
        p, scale, m_run, s_run = _online_softmax_step(logit, env, emask, m_run, s_run)
        acc0, acc1, acc2, acc3 = _accumulate_rotated_back(
            acc0, acc1, acc2, acc3, p, env, scale, v0, v1, v2, v3, WIGINV, offs_e, emask, BLOCK_E, NH, HV)

    _store_normalized(OUT, i, acc0, acc1, acc2, acc3, s_run, softmax_eps, NH, HV)


@triton.jit
def _eqv3_attn_agg_t(
    OBUF, LOGIT, ROWPTR, WIGINV, ENV, TBUF, STATE, softmax_eps, e_lo, e_hi, E_TOT,
    CHH: tl.constexpr, NH: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Run the default reordered form of kernel C, summing over edges before projecting to values.

    The second SO(2) layer is linear, so it can move outside the sum over edges. For output
    row a, with coef_e the softmax weight of edge e and D_e its inverse Wigner matrix,

        out_a = sum_e coef_e sum_b D_e[a, b] (sum_c o_{e,c} W_cb + bias_b)
              = sum_{c,b} T[a, b, c] W_cb + sum_b S[a, b] bias_b,

    where T[a, b, c] = sum_e coef_e D_e[a, b] o_{e,c} and S[a, b] = sum_e coef_e D_e[a, b].
    W_cb is zero unless c and b are both in {0, 1} or both in {2, 3}, so only two columns b' of
    D per component pair are needed. This kernel writes T and S, already divided by the softmax
    denominator, as one (N * 4, W) matrix TBUF. The host then gets the output with a single
    fp32 product TBUF @ VPROJ, where VPROJ is block-diagonal over heads.

    The kernel runs once per edge chunk [e_lo, e_hi), and OBUF and LOGIT hold only that chunk.
    A node whose edges span several chunks keeps its partial T and S in TBUF and its softmax
    state (m_run, s_run) in STATE between launches, and the launch that holds its last edge
    normalises them. A persistent grid that strides over nodes, to skip the mostly empty
    programs of later chunks, measured no faster on H100.
    """
    i = tl.program_id(0)
    KR: tl.constexpr = NH * 8
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)
    lo = tl.maximum(start, e_lo)
    hi = tl.minimum(end, e_hi)
    first = start >= e_lo
    last = end <= e_hi
    # A node with no edges is written by the chunk that holds its CSR position.
    owner = first & ((start < e_hi) | ((start == e_hi) & (e_hi == E_TOT)))
    active = (lo < hi) | ((start == end) & owner)
    if active:
        # Rows of the T blocks are (head h, output row a, column b'), 8 per head.
        rch = tl.arange(0, CHH)
        rn = tl.arange(0, NH)
        rk = tl.arange(0, KR)
        dcol = ((rk % 8) // 2) * 4 + rk % 2          # position of D[a, b'] in the 16-wide row
        W: tl.constexpr = NH * 8 * CHH + 2 * NH
        h_r = rk // 8
        a_r = (rk % 8) // 2
        b_r = rk % 2
        rowp = TBUF + i * (4 * W) + a_r * W
        tb = rowp[:, None] + (h_r * (8 * CHH) + b_r * CHH)[:, None] + rch[None, :]
        # Resume the partial sums of an earlier chunk, or start from zero.
        cont = ~first
        m_run = tl.load(STATE + i * (2 * NH) + rn, mask=cont & (rn >= 0), other=float("-inf"))
        s_run = tl.load(STATE + i * (2 * NH) + NH + rn, mask=cont & (rn >= 0), other=0.0)
        cm = cont & (rk >= 0)[:, None]
        t0 = tl.load(tb + 0 * CHH, mask=cm, other=0.0)
        t1 = tl.load(tb + 2 * CHH, mask=cm, other=0.0)
        t2 = tl.load(tb + 4 * CHH, mask=cm, other=0.0)
        t3 = tl.load(tb + 6 * CHH, mask=cm, other=0.0)
        sacc = tl.load(rowp + NH * 8 * CHH + 2 * h_r + b_r, mask=cont & (rk >= 0), other=0.0)
        _agg_t_loop(OBUF, LOGIT, WIGINV, ENV, TBUF, STATE, softmax_eps, e_lo, lo, hi, last, i,
                    m_run, s_run, t0, t1, t2, t3, sacc, tb, rowp, rch, rn, rk, dcol, h_r, b_r,
                    CHH, NH, BLOCK_E)


@triton.jit
def _agg_t_loop(OBUF, LOGIT, WIGINV, ENV, TBUF, STATE, softmax_eps, e_lo, lo, hi, last, i,
                m_run, s_run, t0, t1, t2, t3, sacc, tb, rowp, rch, rn, rk, dcol, h_r, b_r,
                CHH: tl.constexpr, NH: tl.constexpr, BLOCK_E: tl.constexpr):
    """Edge loop and final store of `_eqv3_attn_agg_t` for edges lo .. hi - 1 of node i."""
    KR: tl.constexpr = NH * 8
    for e_start in range(lo, hi, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        emask = offs_e < hi
        offs_c = offs_e - e_lo                      # row in the chunk-sized OBUF and LOGIT
        logit = tl.load(LOGIT + offs_c[:, None] * NH + rn[None, :], mask=emask[:, None], other=float("-inf"))
        env = tl.load(ENV + offs_e, mask=emask, other=0.0)
        p, scale, m_run, s_run = _online_softmax_step(logit, env, emask, m_run, s_run)
        coef = tl.reshape(tl.broadcast_to((p * env[:, None])[:, :, None], (BLOCK_E, NH, 8)), (BLOCK_E, KR))
        scale_r = tl.reshape(tl.broadcast_to(scale[:, None], (NH, 8)), (KR,))
        # k01 and k23 are the weighted D columns for components (0, 1) and (2, 3), transposed so
        # that the sums over edges become tensor-core products.
        dp = WIGINV + offs_e[:, None] * 16 + dcol[None, :]
        k01 = tl.trans(coef * tl.load(dp, mask=emask[:, None], other=0.0))
        k23 = tl.trans(coef * tl.load(dp + 2, mask=emask[:, None], other=0.0))
        ob = OBUF + offs_c[:, None] * (4 * CHH) + rch[None, :]
        o0 = tl.load(ob + 0 * CHH, mask=emask[:, None], other=0.0)
        o1 = tl.load(ob + 1 * CHH, mask=emask[:, None], other=0.0)
        o2 = tl.load(ob + 2 * CHH, mask=emask[:, None], other=0.0)
        o3 = tl.load(ob + 3 * CHH, mask=emask[:, None], other=0.0)
        t0 = tl.dot(k01, o0, t0 * scale_r[:, None], input_precision=_P_AGG)
        t1 = tl.dot(k01, o1, t1 * scale_r[:, None], input_precision=_P_AGG)
        t2 = tl.dot(k23, o2, t2 * scale_r[:, None], input_precision=_P_AGG)
        t3 = tl.dot(k23, o3, t3 * scale_r[:, None], input_precision=_P_AGG)
        sacc = sacc * scale_r + tl.sum(k01, axis=1)
    # TBUF is (N, 4, W) with W = NH*8*CHH + 2*NH. Row (h, a, b') of t_c goes to
    # [i, a, h*8*CHH + (2c + b')*CHH + channel], and S goes to [i, a, NH*8*CHH + 2h + b'].
    # If this is not the node's last chunk, keep the running state and store unnormalised sums.
    inv_h = tl.where(last, 1.0 / (s_run + softmax_eps), 1.0)
    inv = tl.reshape(tl.broadcast_to(inv_h[:, None], (NH, 8)), (KR,))
    keep = (~last) & (rn >= 0)
    tl.store(STATE + i * (2 * NH) + rn, m_run, mask=keep)
    tl.store(STATE + i * (2 * NH) + NH + rn, s_run, mask=keep)
    tl.store(tb + 0 * CHH, t0 * inv[:, None])
    tl.store(tb + 2 * CHH, t1 * inv[:, None])
    tl.store(tb + 4 * CHH, t2 * inv[:, None])
    tl.store(tb + 6 * CHH, t3 * inv[:, None])
    tl.store(rowp + NH * 8 * CHH + 2 * h_r + b_r, sacc * inv)


# =============================================================================================
# Host side: weight packing and launches
# =============================================================================================

def _column_map(n_groups, real, pad, base=0):
    """Map `n_groups` consecutive groups of `real` columns onto groups padded to `pad` columns."""
    return [base + g * pad + c for g in range(n_groups) for c in range(real)]


class PackedAttentionWeights:
    """The parameters of one lmax = 1 `EquivariantGraphAttention`, in the layout the kernels read.

    Alpha, hidden and value channel groups are zero-padded to powers of two (AP, CHP, VHP), and
    each weight group is stored in its dot precision (see `triton_common`).
    """

    def __init__(self, ga):
        assert ga.lmax == 1 and ga.mmax == 1, "fused kernel supports lmax=mmax=1"
        assert ga.activation == "sep-merge_gates2_swiglu"
        assert not ga.use_add_merge and ga.use_rad_l_parametrization
        assert ga.use_atom_edge_embedding
        assert isinstance(ga.alpha_norm, torch.nn.LayerNorm)
        assert ga.attn_softmax.softcap.__class__.__name__ == "Identity"
        dev = ga.rad_func.net[0].weight.device
        f = lambda t: t.detach().float().contiguous()  # noqa: E731

        C = ga.num_in_channels
        self.C = C
        self.NH, self.A = ga.num_heads, ga.attn_alpha_channels
        self.HV = ga.num_heads * ga.attn_value_channels
        self.CHH = ga.num_hidden_channels // 2
        self.alpha_ln_eps = ga.alpha_norm.eps
        self.softmax_eps = ga.attn_softmax.eps

        pack_radial_mlp(self, ga.rad_func.net, ga.source_embedding, ga.target_embedding)
        assert self.W3.shape[1] == 4 * C

        # Padded channel group sizes.
        NH, A, CHH = self.NH, self.A, self.CHH
        VH = ga.attn_value_channels
        AP, CHP, VHP = (triton.next_power_of_2(v) for v in (A, CHH, VH))
        self.AP, self.CHP, self.VHP = AP, CHP, VHP
        self.HVP = NH * VHP

        # First SO(2) linear layer. fc_m0 columns: alpha per head, then 7 hidden groups.
        s1 = ga.so2_linear_1
        assert len(s1.so2_m_linear) == 1 and s1.so2_m_linear[0].fc.bias is None
        wm0, bm0 = s1.fc_m0.weight.detach().float().t(), s1.fc_m0.bias.detach().float()  # (4C, NM0)
        assert wm0.shape[1] == NH * A + 7 * CHH
        cmap = _column_map(NH, A, AP) + _column_map(7, CHH, CHP, base=NH * AP)
        self.NM0 = NH * AP + 7 * CHP
        self.WM0 = torch.zeros(wm0.shape[0], self.NM0, device=dev)
        self.WM0[:, cmap] = wm0
        self.BM0 = torch.zeros(self.NM0, device=dev)
        self.BM0[cmap] = bm0
        wm1 = s1.so2_m_linear[0].fc.weight.detach().float().t()  # (2C, 4*CHH): [re a|re b|im a|im b]
        self.WM1 = torch.zeros(wm1.shape[0], 4 * CHP, device=dev)
        self.WM1[:, _column_map(4, CHH, CHP)] = wm1

        # Second SO(2) linear layer. Rows are [o0 | o1]; columns [v0 | v1] for m = 0 and
        # [real | imaginary] for m = 1, each padded per head.
        s2 = ga.so2_linear_2
        rmap = _column_map(2, CHH, CHP)
        vmap = _column_map(NH, VH, VHP) + _column_map(NH, VH, VHP, base=self.HVP)
        vm0 = s2.fc_m0.weight.detach().float().t()               # (2CHH, 2HV)
        self.VM0 = torch.zeros(2 * CHP, 2 * self.HVP, device=dev)
        self.VM0[torch.tensor(rmap, device=dev)[:, None], torch.tensor(vmap, device=dev)[None, :]] = vm0
        self.VB0 = torch.zeros(2 * self.HVP, device=dev)
        self.VB0[vmap] = s2.fc_m0.bias.detach().float()
        vm1 = s2.so2_m_linear[0].fc.weight.detach().float().t()  # (CHH, 2HV)
        self.VM1 = torch.zeros(CHP, 2 * self.HVP, device=dev)
        self.VM1[:CHH][:, vmap] = vm1

        # VPROJ, the per-head projection for the reordered aggregation in `_eqv3_attn_agg_t`.
        # Its rows are (c, b', channel) for component c of o and value component b, with b = b'
        # for c < 2 and b = 2 + b' for c >= 2. The last 2*NH rows carry the m = 0 bias.
        HVP = self.HVP
        w00, w01 = self.VM0[:CHP, :HVP], self.VM0[:CHP, HVP:]
        w10, w11 = self.VM0[CHP:, :HVP], self.VM0[CHP:, HVP:]
        wr, wi = self.VM1[:, :HVP], self.VM1[:, HVP:]
        wbig = torch.cat([w00, w01, w10, w11, wr, wi, -wi, wr], 0)              # (8*CHP, HVP)
        self.VPROJ = torch.zeros(NH * 8 * CHP + 2 * NH, HVP, device=dev)
        for h in range(NH):
            cols = slice(h * VHP, (h + 1) * VHP)
            self.VPROJ[h * 8 * CHP:(h + 1) * 8 * CHP, cols] = wbig[:, cols]
            self.VPROJ[NH * 8 * CHP + 2 * h, cols] = self.VB0[cols]
            self.VPROJ[NH * 8 * CHP + 2 * h + 1, cols] = self.VB0[HVP:][cols]

        # Alpha LayerNorm and the per-head alpha dot product.
        self.ALNW = torch.zeros(AP, device=dev)
        self.ALNW[:A] = ga.alpha_norm.weight.detach().float()
        self.ALNB = torch.zeros(AP, device=dev)
        self.ALNB[:A] = ga.alpha_norm.bias.detach().float()
        self.ADOT = torch.zeros(NH, AP, device=dev)
        self.ADOT[:, :A] = ga.alpha_dot.detach().float()

        cast_for_dot(self, {"W1A": _P_RAD, "W2": _P_RAD, "W3": _P_RAD,
                            "WM0": _P_S1, "WM1": _P_S1, "VM0": _P_S2, "VM1": _P_S2})
        self.out_index = torch.tensor(_column_map(NH, VH, VHP), device=dev)  # padded -> real channels
        self.out_is_padded = VHP != VH

        # S2 grid: to_grid evaluates 4 coefficients at NGRID points, from_grid projects back.
        grid = ga.act.so3_grid
        self.GRID_TO = f(grid.to_grid_mat)      # (16, 4)
        self.GRID_FROM = f(grid.from_grid_mat)  # (4, 16)
        self.NGRID = self.GRID_TO.shape[0]
        assert self.GRID_TO.shape == (self.NGRID, 4) and self.GRID_FROM.shape == (4, self.NGRID)


def _node_terms(pw, x):
    """Per-node radial-MLP layer-1 terms P (source) and Q (target, with the bias)."""
    x0 = x[:, 0, :]
    return torch.addmm(pw.P_b, x0, pw.P_w), torch.addmm(pw.Q_b, x0, pw.Q_w)


def fused_attention(pw: PackedAttentionWeights, x, e0, src, rowptr, wig, wiginv, env,
                    block_e: int | None = None, num_warps: int | None = None, num_stages: int | None = None):
    """Attention output before the final projection, (N, 4, HV), from the single fused kernel."""
    block_e = block_e or _ATTN_TILE[0]
    num_warps = num_warps or _ATTN_TILE[1]
    num_stages = num_stages or _ATTN_TILE[2]
    N = x.shape[0]
    x = x.float().contiguous()
    P, Q = _node_terms(pw, x)
    out = torch.empty((N, 4, pw.HVP), device=x.device, dtype=torch.float32)
    _eqv3_attn_fwd[(N,)](
        x, P, Q, e0, src, rowptr, wig, wiginv, env, out,
        pw.W1A, pw.LN1W, pw.LN1B, pw.W2, pw.B2, pw.LN2W, pw.LN2B, pw.W3, pw.B3,
        pw.WM0, pw.BM0, pw.WM1, pw.VM0, pw.VB0, pw.VM1,
        pw.ALNW, pw.ALNB, pw.ADOT, pw.GRID_TO, pw.GRID_FROM,
        pw.ln_eps, pw.alpha_ln_eps, pw.softmax_eps,
        C=pw.C, R=pw.R, R_REAL=pw.R_REAL, H1=pw.H1, CHH=pw.CHP, NH=pw.NH, A=pw.AP, A_REAL=pw.A,
        HV=pw.HVP,
        NM0=pw.NM0, NGRID=pw.NGRID, BLOCK_E=block_e,
        num_warps=num_warps, num_stages=num_stages,
    )
    if pw.out_is_padded:
        out = out.index_select(2, pw.out_index)
    return out


def dst_from_rowptr(rowptr: torch.Tensor, E: int) -> torch.Tensor:
    """Destination node of each CSR-sorted edge, computed without a host sync."""
    N = rowptr.numel() - 1
    return torch.repeat_interleave(torch.arange(N, device=rowptr.device, dtype=torch.int32),
                                   rowptr.diff(), output_size=E)


# Split-path launch configuration, chosen per GPU architecture (sm_90 is H100, sm_89 is L40S):
#   (BM_msg, warps_msg, BM_so2, warps_so2, BLOCK_E_agg, warps_agg, chunk_edges)
_SPLIT_TILE_ARCH = {9: (64, 4, 64, 8, 16, 2, 1 << 18), 8: (32, 4, 64, 4, 16, 2, 1 << 18)}
_SPLIT_TILE = _tile_env("SHEPHERD_FAST_SPLIT_TILE", _SPLIT_TILE_ARCH[9])
_SPLIT_TILE_SET = bool(os.environ.get("SHEPHERD_FAST_SPLIT_TILE"))


def _split_tile(device):
    if _SPLIT_TILE_SET:
        return _SPLIT_TILE
    return _SPLIT_TILE_ARCH[9 if torch.cuda.get_device_capability(device)[0] >= 9 else 8]


# Kernel B's channel chunk CK and pipeline depth NS. NS = 0 unrolls the loop, and CK = CHH means
# no chunking. Hopper (228 KB shared memory per SM and more registers per SM) is fastest
# unchunked. On sm_89 the unchunked kernel spills heavily: 51 ms per iteration against 12.9 ms
# with CK = 16.
_SO2_CK = _tile_env("SHEPHERD_FAST_SO2_CK", (0, 0))


def _so2_ck(device):
    if _SO2_CK[0]:
        return _SO2_CK
    return (32, 0) if torch.cuda.get_device_capability(device)[0] >= 9 else (16, 1)


_AGG_IMPL = os.environ.get("SHEPHERD_FAST_AGG_IMPL", "t")
_VPROJ_TF32 = os.environ.get("SHEPHERD_FAST_VPROJ_TF32", "0") == "1"


def set_rbf(pw, gaussian_smearing):
    """Let the split kernels evaluate the Gaussian rbf themselves.

    Afterwards callers can pass the edge distance d (E,) in place of
    e0 = gaussian_smearing(d) (E, R_REAL).
    """
    off = gaussian_smearing.offset.detach().float()
    assert off.numel() == pw.R_REAL
    pw.RBF_OFF = off.contiguous()
    pw.rbf_coeff = float(gaussian_smearing.coeff)


def _rbf_args(pw, e0):
    """The RBF flag and the (RBF_OFF, rbf_coeff) kernel arguments for e0 given as d or as rbf(d)."""
    if e0.dim() == 1:
        return True, (pw.RBF_OFF, pw.rbf_coeff)
    return False, (e0, 0.0)  # RBF_OFF is unused


def _materialize_e0(pw, e0):
    """The (E, R_REAL) rbf features, for the kernels that cannot take the distance."""
    if e0.dim() == 1:
        return torch.exp(pw.rbf_coeff * (e0.float()[:, None] - pw.RBF_OFF[None, :]).pow(2)).contiguous()
    return e0


def _mm_vproj(a, b, out=None):
    """fp32 product for the value projection, with TF32 only if SHEPHERD_FAST_VPROJ_TF32=1."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = _VPROJ_TF32
    try:
        return torch.mm(a, b, out=out)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def split_attention(pw: PackedAttentionWeights, x, e0, src, rowptr, wig, wiginv, env, dst=None,
                    tile=None):
    """Same result as `fused_attention`, computed by the three split kernels."""
    bm_a, nw_a, bm_b, nw_b, be_c, nw_c, chunk = tile or _split_tile(x.device)
    ck, ck_ns = _so2_ck(x.device)
    rbf, rbf_args = _rbf_args(pw, e0)
    N = x.shape[0]
    E = src.shape[0]
    C, CHH, NH = pw.C, pw.CHP, pw.NH
    x = x.float().contiguous()
    P, Q = _node_terms(pw, x)
    if dst is None:
        dst = dst_from_rowptr(rowptr, E)
    out = torch.empty((N, 4, pw.HVP), device=x.device, dtype=torch.float32)

    # Use one chunk when it covers every edge; otherwise round the chunk to a multiple of both
    # edge tiles.
    chunk = max(E, 1) if chunk >= E else max(bm_a, bm_b, chunk // max(bm_a, bm_b) * max(bm_a, bm_b))
    # The reordered kernel C consumes each chunk as it is produced, so OBUF and LOGIT only need
    # to hold one chunk. The direct kernel C needs every edge at once.
    by_chunk = _AGG_IMPL == "t"
    ne = min(chunk, E) if by_chunk else E
    obuf = torch.empty((ne, 4, CHH), device=x.device, dtype=torch.float32)
    logit = torch.empty((ne, NH), device=x.device, dtype=torch.float32)
    rbuf = torch.empty((min(chunk, E), 4, 2 * C), device=x.device,
                       dtype=torch.float16 if _P_S1.value == "fp16" else torch.float32)
    if by_chunk:
        tbuf = torch.empty((N * 4, pw.VPROJ.shape[0]), device=x.device, dtype=torch.float32)
        state = torch.empty((N, 2 * NH), device=x.device, dtype=torch.float32)

    for lo in range(0, max(E, 1), chunk):
        hi = min(lo + chunk, E)
        off = lo if by_chunk else 0
        if hi > lo:
            _eqv3_attn_msg[(triton.cdiv(hi - lo, bm_a),)](
                x, P, Q, e0, src, dst, wig, rbuf,
                pw.W1A, pw.LN1W, pw.LN1B, pw.W2, pw.B2, pw.LN2W, pw.LN2B, pw.W3, pw.B3,
                lo, hi, pw.ln_eps, *rbf_args,
                C=C, R=pw.R, R_REAL=pw.R_REAL, H1=pw.H1, BM=bm_a, RBF=rbf, num_warps=nw_a, num_stages=1,
            )
            _eqv3_attn_so2[(triton.cdiv(hi - lo, bm_b),)](
                rbuf, obuf, logit,
                pw.WM0, pw.BM0, pw.WM1, pw.ALNW, pw.ALNB, pw.ADOT, pw.GRID_TO, pw.GRID_FROM,
                lo, hi, off, pw.alpha_ln_eps,
                C=C, CHH=CHH, NH=NH, A=pw.AP, A_REAL=pw.A, NM0=pw.NM0, NGRID=pw.NGRID, BM=bm_b,
                CK=min(ck, CHH), NS=ck_ns, num_warps=nw_b, num_stages=1,
            )
        if by_chunk:
            _eqv3_attn_agg_t[(N,)](
                obuf, logit, rowptr, wiginv, env, tbuf, state, pw.softmax_eps, lo, hi, E,
                CHH=CHH, NH=NH, BLOCK_E=be_c, num_warps=nw_c, num_stages=1,
            )

    if by_chunk:
        _mm_vproj(tbuf, pw.VPROJ, out=out.view(N * 4, pw.HVP))
    else:
        _eqv3_attn_agg[(N,)](
            obuf, logit, rowptr, wiginv, env, out,
            pw.VM0, pw.VB0, pw.VM1, pw.softmax_eps,
            CHH=CHH, NH=NH, HV=pw.HVP, BLOCK_E=be_c, num_warps=nw_c, num_stages=1,
        )
    if pw.out_is_padded:
        out = out.index_select(2, pw.out_index)
    return out


# SHEPHERD_FAST_ATTN_IMPL picks "split" (the default, the three kernels above) or "fused".
_ATTN_IMPL = os.environ.get("SHEPHERD_FAST_ATTN_IMPL", "split")
assert _ATTN_IMPL in ("split", "fused"), f"SHEPHERD_FAST_ATTN_IMPL={_ATTN_IMPL!r}"


def attention(pw: PackedAttentionWeights, x, e0, src, rowptr, wig, wiginv, env, dst=None):
    """Attention output before the final projection, using the implementation chosen above."""
    if _ATTN_IMPL == "fused":
        return fused_attention(pw, x, _materialize_e0(pw, e0), src, rowptr, wig, wiginv, env)
    return split_attention(pw, x, e0, src, rowptr, wig, wiginv, env, dst=dst)


# =============================================================================================
# EdgeDegreeEmbedding, the input block
# =============================================================================================
#
# out_i = sum_j D_ij^-1[:, :2] (env_ij * radial_mlp(e_ij)) / rescale
#
# The radial MLP gives an l = 0 and an l = 1 weight per channel. Those two rows are the m = 0
# coefficients in the edge frame, and rotating them back to the global frame needs only the
# first two columns of D_ij^-1.

@triton.jit
def _eqv3_edge_degree_fwd(
    P, Q, E0, SRC, ROWPTR, WIGINV, ENV, OUT,
    W1A, LN1W, LN1B, W2, B2, LN2W, LN2B, W3, B3,
    ln_eps, inv_rescale,
    C: tl.constexpr, R: tl.constexpr, R_REAL: tl.constexpr, H1: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Compute the fused edge-degree embedding with one program per destination node, as in `_eqv3_attn_fwd`."""
    i = tl.program_id(0)
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)
    rc = tl.arange(0, C)
    rr = tl.arange(0, R)
    rh = tl.arange(0, H1)
    q = tl.load(Q + i * H1 + rh)
    acc0 = tl.zeros([C], tl.float32)
    acc1 = tl.zeros([C], tl.float32)
    acc2 = tl.zeros([C], tl.float32)
    acc3 = tl.zeros([C], tl.float32)
    for e_start in range(start, end, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        emask = offs_e < end
        zoff = e_start // 1073741824  # opaque zero, see the note on `zoff` above
        j = tl.load(SRC + offs_e, mask=emask, other=0)
        e0 = tl.load(E0 + offs_e[:, None] * R_REAL + rr[None, :],
                     mask=emask[:, None] & (rr[None, :] < R_REAL), other=0.0)
        h = _dot_rad(e0, _wblk(zoff + W1A, H1, 0, 0, R, H1))
        h += tl.load(P + j[:, None] * H1 + rh[None, :]) + q[None, :]
        h = _radial_mlp_tail(h, zoff, LN1W, LN1B, W2, B2, LN2W, LN2B, ln_eps, H1)
        env = tl.load(ENV + offs_e, mask=emask, other=0.0)[:, None]
        w0 = _radial_mlp_out(h, zoff, W3, B3, 2 * C, 0, H1, C) * env
        w1 = _radial_mlp_out(h, zoff, W3, B3, 2 * C, C, H1, C) * env
        zero = tl.zeros([BLOCK_E, C], tl.float32)
        acc0 += tl.sum(_rot(WIGINV, offs_e, emask, 0, w0, w1, zero, zero), axis=0)
        acc1 += tl.sum(_rot(WIGINV, offs_e, emask, 1, w0, w1, zero, zero), axis=0)
        acc2 += tl.sum(_rot(WIGINV, offs_e, emask, 2, w0, w1, zero, zero), axis=0)
        acc3 += tl.sum(_rot(WIGINV, offs_e, emask, 3, w0, w1, zero, zero), axis=0)
    ob = OUT + i * 4 * C + rc
    tl.store(ob + 0 * C, acc0 * inv_rescale)
    tl.store(ob + 1 * C, acc1 * inv_rescale)
    tl.store(ob + 2 * C, acc2 * inv_rescale)
    tl.store(ob + 3 * C, acc3 * inv_rescale)


@triton.jit
def _eqv3_rad_hidden(
    P, Q, E0, SRC, DST, HBUF,
    W1A, LN1W, LN1B, W2, B2, LN2W, LN2B,
    e_lo, e_hi, ln_eps, RBF_OFF, rbf_coeff,
    R: tl.constexpr, R_REAL: tl.constexpr, H1: tl.constexpr, BM: tl.constexpr, RBF: tl.constexpr,
):
    """Run the radial MLP up to its last hidden layer for BM edges (split edge degree, step 1).

    Writes HBUF row (edge - e_lo) for edges of the chunk [e_lo, e_hi). The last linear layer is
    applied after the sum over edges, on the host.
    """
    offs_e = e_lo + tl.program_id(0) * BM + tl.arange(0, BM)
    emask = offs_e < e_hi
    rr = tl.arange(0, R)
    rh = tl.arange(0, H1)
    j = tl.load(SRC + offs_e, mask=emask, other=0)
    i = tl.load(DST + offs_e, mask=emask, other=0)
    e0 = _load_e0(E0, RBF_OFF, offs_e, emask, rr, rbf_coeff, R_REAL, RBF)
    h = _dot_rad(e0, _wblk(W1A, H1, 0, 0, R, H1))
    h += tl.load(P + j[:, None] * H1 + rh[None, :]) + tl.load(Q + i[:, None] * H1 + rh[None, :])
    h = _radial_mlp_tail(h, 0, LN1W, LN1B, W2, B2, LN2W, LN2B, ln_eps, H1)
    tl.store(HBUF + (offs_e - e_lo)[:, None] * H1 + rh[None, :], h.to(HBUF.dtype.element_ty),
             mask=emask[:, None])


@triton.jit
def _eqv3_edge_degree_agg(
    HBUF, ROWPTR, WIGINV, ENV, TBUF, e_lo, e_hi, E_TOT,
    H1: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Sum the hidden features over each node's edges (split edge degree, step 2).

    For b' in {0, 1} this writes
        T[i, a, b'*H1 + k] = sum_e env_e D_e[a, b'] h_e[k]   and
        T[i, a, 2*H1 + b'] = sum_e env_e D_e[a, b'],
    and the host finishes with one product, out = T @ W3PROJ. The kernel runs once per edge
    chunk [e_lo, e_hi), and a node whose edges span several chunks accumulates into TBUF.
    """
    i = tl.program_id(0)
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)
    lo = tl.maximum(start, e_lo)
    hi = tl.minimum(end, e_hi)
    first = start >= e_lo
    owner = first & ((start < e_hi) | ((start == e_hi) & (e_hi == E_TOT)))
    if (lo < hi) | ((start == end) & owner):
        _edge_degree_agg_body(HBUF, WIGINV, ENV, TBUF, e_lo, lo, hi, first, i, H1, BLOCK_E)


@triton.jit
def _edge_degree_agg_body(HBUF, WIGINV, ENV, TBUF, e_lo, lo, hi, first, i,
                          H1: tl.constexpr, BLOCK_E: tl.constexpr):
    rk = tl.arange(0, 16)          # rows (a, b'); rows 8 and above are padding
    rh = tl.arange(0, H1)
    dcol = ((rk % 8) // 2) * 4 + rk % 2
    rvalid = rk < 8
    W: tl.constexpr = 2 * H1 + 2
    rowp = TBUF + i * (4 * W) + ((rk % 8) // 2) * W
    tp = rowp[:, None] + ((rk % 2) * H1)[:, None] + rh[None, :]
    cont = ~first
    t = tl.load(tp, mask=cont & rvalid[:, None], other=0.0)
    sacc = tl.load(rowp + 2 * H1 + rk % 2, mask=cont & rvalid, other=0.0)
    for e_start in range(lo, hi, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        emask = offs_e < hi
        env = tl.load(ENV + offs_e, mask=emask, other=0.0)
        d = tl.load(WIGINV + offs_e[:, None] * 16 + dcol[None, :],
                    mask=emask[:, None] & rvalid[None, :], other=0.0)
        k = tl.trans(d * env[:, None])
        h = tl.load(HBUF + (offs_e - e_lo)[:, None] * H1 + rh[None, :], mask=emask[:, None], other=0.0)
        t = tl.dot(k, h.to(tl.float32), t, input_precision=_P_AGG)
        sacc += tl.sum(k, axis=1)
    tl.store(tp, t, mask=rvalid[:, None])
    tl.store(rowp + 2 * H1 + rk % 2, sacc, mask=rvalid)


class PackedEdgeDegreeWeights:
    """The parameters of one lmax = 1 `EdgeDegreeEmbedding`, in the layout the kernels read."""

    def __init__(self, ede):
        assert ede.lmax == 1 and ede.mmax == 1 and ede.use_atom_edge_embedding
        C = ede.num_channels
        self.C = C
        self.inv_rescale = 1.0 / float(ede.rescale_factor)
        pack_radial_mlp(self, ede.rad_func.net, ede.source_embedding, ede.target_embedding)
        assert self.W3.shape[1] == 2 * C
        # Projection for the split path, applied after the sum over edges. Its rows are
        # [b'=0: W3[:, :C] | b'=1: W3[:, C:] | the two B3 rows], scaled by 1 / rescale.
        self.W3PROJ = torch.cat([self.W3[:, :C], self.W3[:, C:], self.B3[:C][None], self.B3[C:][None]],
                                0).mul(self.inv_rescale).contiguous()
        cast_for_dot(self, {"W1A": _P_RAD, "W2": _P_RAD, "W3": _P_RAD})


# Split edge-degree launch configuration: (BM_hidden, warps_hidden, BLOCK_E_agg, warps_agg,
# edge chunk). The edge degree runs once, outside the attention blocks, so its (E, H1) fp16
# HBUF is not at the step's memory peak. The default is therefore one chunk, since chunking
# costs about 0.3 ms per step on H100. A smaller chunk bounds HBUF if that ever matters.
_EDGE_SPLIT_TILE = _tile_env("SHEPHERD_FAST_EDGE_SPLIT_TILE", (64, 4, 16, 4, 1 << 30))


def split_edge_degree(pw: PackedEdgeDegreeWeights, x_input, e0, src, rowptr, wiginv, env, dst=None,
                      tile=None):
    """Edge-degree embedding (N, 4, C) from the split kernels."""
    t = tile or _EDGE_SPLIT_TILE
    bm, nw, be, nw2 = t[:4]
    chunk = t[4] if len(t) > 4 else 1 << 30
    rbf, rbf_args = _rbf_args(pw, e0)
    N = x_input.shape[0]
    E = src.shape[0]
    H1 = pw.H1
    P, Q = _node_terms(pw, x_input.float())
    if dst is None:
        dst = dst_from_rowptr(rowptr, E)
    chunk = max(E, 1) if chunk >= E else max(bm, chunk // bm * bm)
    hbuf = torch.empty((min(chunk, E), H1), device=x_input.device, dtype=torch.float16)
    tbuf = torch.empty((N * 4, 2 * H1 + 2), device=x_input.device, dtype=torch.float32)
    for lo in range(0, max(E, 1), chunk):
        hi = min(lo + chunk, E)
        if hi > lo:
            _eqv3_rad_hidden[(triton.cdiv(hi - lo, bm),)](
                P, Q, e0, src, dst, hbuf,
                pw.W1A, pw.LN1W, pw.LN1B, pw.W2, pw.B2, pw.LN2W, pw.LN2B,
                lo, hi, pw.ln_eps, *rbf_args,
                R=pw.R, R_REAL=pw.R_REAL, H1=H1, BM=bm, RBF=rbf, num_warps=nw, num_stages=1,
            )
        _eqv3_edge_degree_agg[(N,)](
            hbuf, rowptr, wiginv, env, tbuf, lo, hi, E,
            H1=H1, BLOCK_E=be, num_warps=nw2, num_stages=1,
        )
    return _mm_vproj(tbuf, pw.W3PROJ).view(N, 4, pw.C)


def edge_degree(pw: PackedEdgeDegreeWeights, x_input, e0, src, rowptr, wiginv, env, dst=None):
    """Edge-degree embedding, using the implementation chosen by SHEPHERD_FAST_ATTN_IMPL."""
    if _ATTN_IMPL == "fused":
        return fused_edge_degree(pw, x_input, _materialize_e0(pw, e0), src, rowptr, wiginv, env)
    return split_edge_degree(pw, x_input, e0, src, rowptr, wiginv, env, dst=dst)


def fused_edge_degree(pw: PackedEdgeDegreeWeights, x_input, e0, src, rowptr, wiginv, env,
                      block_e: int | None = None, num_warps: int | None = None):
    """Edge-degree embedding (N, 4, C) from the single fused kernel."""
    block_e = block_e or _EDGE_TILE[0]
    num_warps = num_warps or _EDGE_TILE[1]
    N = x_input.shape[0]
    P, Q = _node_terms(pw, x_input.float())
    out = torch.empty((N, 4, pw.C), device=x_input.device, dtype=torch.float32)
    _eqv3_edge_degree_fwd[(N,)](
        P, Q, e0, src, rowptr, wiginv, env, out,
        pw.W1A, pw.LN1W, pw.LN1B, pw.W2, pw.B2, pw.LN2W, pw.LN2B, pw.W3, pw.B3,
        pw.ln_eps, pw.inv_rescale,
        C=pw.C, R=pw.R, R_REAL=pw.R_REAL, H1=pw.H1, BLOCK_E=block_e, num_warps=num_warps, num_stages=1,
    )
    return out
