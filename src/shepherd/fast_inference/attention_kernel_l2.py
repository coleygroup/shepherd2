"""Triton kernels for EquiformerV3 graph attention at lmax = mmax = 2 (inference only).

These kernels serve the ShEPhERD-2 "max" checkpoints. They replace `EquivariantGraphAttention`
and `EdgeDegreeEmbedding` in the same configuration as `attention_kernel.py`, except that every
node feature now has nine spherical-harmonic coefficients (l = 0, 1, 2) instead of four.

Why the lmax = 1 design does not carry over
-------------------------------------------
At lmax = 2 with 128 channels, one edge carries 9 x 256 rotated message coefficients and about
1.3 MFLOP of SO(2)-linear work. Keeping all of that in registers, one program per destination
node, would spill badly. The layer is therefore split into four kernels, freeing each per-edge
intermediate buffer as soon as the next stage no longer needs it.

  1. `_l2_radial_fwd`, over edge tiles. It runs the radial MLP and writes WRAD (E, 6C) in fp16,
     one weight per (degree l, source or target half, channel). As at lmax = 1, the atom-embedding
     terms of the first layer are precomputed per node as P and Q.
  2. The first SO(2) linear layer. It is launched once per group of output columns, and it comes
     in two forms (see `s1_impl`):
       * "msg": `_l2_rotate_fwd` first writes the rotated, weighted messages MSG (E, 9, 2C) in
         fp16, and `_l2_so2_1_msg_fwd` then runs plain matrix products over MSG;
       * "fused": `_l2_so2_1_fwd` rotates the node features on the fly inside every group launch.
     The output groups G are
       G = 0  the extra m = 0 columns: attention logits (alpha LayerNorm, SmoothLeakyReLU,
              alpha_dot) and the activation scalars silu(a) * b and sigmoid(gate)
       G = 1  the m = 0 coefficient rows (l = 0, 1, 2)
       G = 2  the m = 1 rows (output degree LO = 1 or 2 in the fused form, both in the msg form)
       G = 3  the m = 2 rows (l = 2)
     The outputs are I (E, 9, 2 CH) fp32, S (E, 2, CH) and LOGIT (E, NH).
  3. `_l2_act_fwd`, over edge tiles and channel blocks. It applies the gated SwiGLU on the S2
     grid and writes O (E, 9, CH).
  4. `_l2_attn_out_fwd`, one program per (destination node, head). It applies the second SO(2)
     linear layer, the online softmax with the envelope, the inverse rotation and the sum over
     edges. Its output (N, 9, HV) is the layer output before the final projection.

Edge order and the Wigner matrices
----------------------------------
Edges are sorted by destination, with dead edges (envelope exactly zero) moved to the end. ROWPTR
counts live edges only, and every edge-tile kernel reads the live-edge count ROWPTR[N] on the
device, so the host never waits for it.

WIG (E, 9, 9) is the Wigner matrix of each edge with rows in m-primary order (see `_ROWS_OF_L`).
For lmax = mmax its inverse is its transpose, so no separate inverse is stored. `wigner_l2_poly`
builds WIG cheaply from the edge rotation matrices.

Tile sizes come from `tile_cfg`, which overlays `SHEPHERD_L2_*` environment overrides on the
per-architecture defaults in `_ARCH_CFG`.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .triton_common import (  # noqa: F401  (round_to_tf32 re-exported for older scripts)
    _P_RAD, _P_S1, _P_S2, _alpha_to_logits, _dot_rad, _dot_s1, _dot_s2, _layernorm, _silu, _vec,
    _wblk, cast_for_dot, pack_radial_mlp, round_to_tf32,
)

# The precision groups are shared with the lmax = 1 kernels. These aliases keep the old names.
_P_RAD2, _P_S12, _P_S22 = _P_RAD, _P_S1, _P_S2

# m-primary row order. For each degree l, the rows that hold its coefficients:
#   m = 0:                      rows 0, 1, 2 for l = 0, 1, 2
#   m = 1, first component:     rows 3, 4 for l = 1, 2;  second component: rows 5, 6
#   m = 2, first component:     row 7 (l = 2);           second component: row 8
_ROWS_OF_L = {0: (0,), 1: (1, 3, 5), 2: (2, 4, 6, 7, 8)}


def _np2(v):
    return triton.next_power_of_2(int(v))


# =============================================================================================
# Weight packing
# =============================================================================================

class PackedAttentionWeightsL2:
    """The parameters of one lmax = 2 `EquivariantGraphAttention`, in the layout the kernels read.

    Channel groups are zero-padded to powers of two: alpha channels to AP, SwiGLU hidden channels
    (CHH) to CH, and value channels per head to VHP.
    """

    def __init__(self, ga):
        assert ga.lmax == 2 and ga.mmax == 2, "lmax=2 kernel needs lmax=mmax=2"
        assert ga.activation == "sep-merge_gates2_swiglu"
        assert not ga.use_add_merge and ga.use_rad_l_parametrization and ga.use_atom_edge_embedding
        assert isinstance(ga.alpha_norm, torch.nn.LayerNorm)
        assert ga.attn_softmax.softcap.__class__.__name__ == "Identity"
        dev = ga.rad_func.net[0].weight.device
        f = lambda t: t.detach().float().contiguous()  # noqa: E731
        C = ga.num_in_channels
        NH, A, VH = ga.num_heads, ga.attn_alpha_channels, ga.attn_value_channels
        CHH = ga.num_hidden_channels // 2  # hidden width after the SwiGLU halving (32 or 24)
        AP, CH, VHP = _np2(A), _np2(CHH), _np2(VH)
        HV, HVP = NH * VH, NH * VHP
        self.C = C
        self.NH, self.A, self.AP, self.CHH, self.CH, self.VH, self.VHP, self.HV, self.HVP = \
            NH, A, AP, CHH, CH, VH, VHP, HV, HVP
        self.alpha_ln_eps, self.softmax_eps = ga.alpha_norm.eps, ga.attn_softmax.eps

        # Radial MLP. The last layer's columns are ordered (l, half, channel): l * 2C + half * C + c.
        pack_radial_mlp(self, ga.rad_func.net, ga.source_embedding, ga.target_embedding)
        assert self.W3.shape[1] == 6 * C

        # First SO(2) linear layer. The input (K) index is (l - m) * 2C + half * C + c, as in the
        # module. hid(base) lists the CHH real columns of an [a | b] pair padded to [CH | CH].
        s1 = ga.so2_linear_1
        assert len(s1.so2_m_linear) == 2
        wm0, bm0 = s1.fc_m0.weight.detach().float().t(), s1.fc_m0.bias.detach().float()  # (6C, NH*A + 3CHH + 6CHH)
        assert wm0.shape == (6 * C, NH * A + 3 * CHH + 6 * CHH)
        hid = lambda base: list(range(base, base + CHH)) + list(range(base + CH, base + CH + CHH))  # noqa: E731
        # G0 columns: [alpha (NH * AP) | silu input a, b (2 CH) | gate (CH)].
        c_alpha = [h * AP + c for h in range(NH) for c in range(A)]
        c_sc = [NH * AP + c for c in range(CHH)] + [NH * AP + CH + c for c in range(CHH)]
        c_gate = [NH * AP + 2 * CH + c for c in range(CHH)]
        self.NG0 = NH * AP + 3 * CH
        self.WG0 = torch.zeros(6 * C, self.NG0, device=dev)
        self.BG0 = torch.zeros(self.NG0, device=dev)
        cols = c_alpha + c_sc + c_gate
        self.WG0[:, cols] = wm0[:, :NH * A + 3 * CHH]
        self.BG0[cols] = bm0[:NH * A + 3 * CHH]
        # G1 columns: output degrees l = 0, 1, 2, each [a (CH) | b (CH)].
        c_i = sum((hid(lo * 2 * CH) for lo in range(3)), [])
        self.WG1 = torch.zeros(6 * C, 6 * CH, device=dev)
        self.BG1 = torch.zeros(6 * CH, device=dev)
        self.WG1[:, c_i] = wm0[:, NH * A + 3 * CHH:]
        self.BG1[c_i] = bm0[NH * A + 3 * CHH:]
        # G2 (m = 1): the module's fc maps 2 * 2C inputs to [real | imaginary], each 2 degrees x 2 CHH.
        w1 = s1.so2_m_linear[0].fc.weight.detach().float().t()  # (4C, 8CHH)
        o1 = 4 * CHH
        c2 = sum((hid(lo * 2 * CH) for lo in range(2)), [])
        self.WG2R = torch.zeros(4 * C, 4 * CH, device=dev)
        self.WG2R[:, c2] = w1[:, :o1]
        self.WG2I = torch.zeros(4 * C, 4 * CH, device=dev)
        self.WG2I[:, c2] = w1[:, o1:]
        # G3 (m = 2): fc maps 2C inputs to [real | imaginary], each 2 CHH.
        w2 = s1.so2_m_linear[1].fc.weight.detach().float().t()  # (2C, 4CHH)
        c3 = hid(0)
        self.WG3R = torch.zeros(2 * C, 2 * CH, device=dev)
        self.WG3R[:, c3] = w2[:, :2 * CHH]
        self.WG3I = torch.zeros(2 * C, 2 * CH, device=dev)
        self.WG3I[:, c3] = w2[:, 2 * CHH:]
        self.ALNW = torch.zeros(AP, device=dev)
        self.ALNW[:A] = ga.alpha_norm.weight.detach().float()
        self.ALNB = torch.zeros(AP, device=dev)
        self.ALNB[:A] = ga.alpha_norm.bias.detach().float()
        self.ADOT = torch.zeros(NH, AP, device=dev)
        self.ADOT[:, :A] = ga.alpha_dot.detach().float()

        # Second SO(2) linear layer. Inputs are CH-padded hidden channels per degree, outputs are
        # HVP head-padded value channels per output degree.
        s2 = ga.so2_linear_2
        vcols = lambda lo: [lo * HVP + h * VHP + v for h in range(NH) for v in range(VH)]  # noqa: E731
        vm0 = s2.fc_m0.weight.detach().float().t()  # (3CHH, 3HV)
        self.VM0 = torch.zeros(3 * CH, 3 * HVP, device=dev)
        self.VB0 = torch.zeros(3 * HVP, device=dev)
        rows0 = [lp * CH + c for lp in range(3) for c in range(CHH)]
        cols0 = sum((vcols(lo) for lo in range(3)), [])
        self.VM0[torch.tensor(rows0, device=dev)[:, None], torch.tensor(cols0, device=dev)[None, :]] = vm0
        self.VB0[cols0] = s2.fc_m0.bias.detach().float()
        vm1 = s2.so2_m_linear[0].fc.weight.detach().float().t()  # (2CHH, [real 2HV | imaginary 2HV])
        rows1 = [lp * CH + c for lp in range(2) for c in range(CHH)]
        cols1 = torch.tensor(sum((vcols(lo) for lo in range(2)), []), device=dev)[None, :]
        r1 = torch.tensor(rows1, device=dev)[:, None]
        self.VM1R = torch.zeros(2 * CH, 2 * HVP, device=dev)
        self.VM1R[r1, cols1] = vm1[:, :2 * HV]
        self.VM1I = torch.zeros(2 * CH, 2 * HVP, device=dev)
        self.VM1I[r1, cols1] = vm1[:, 2 * HV:]
        vm2 = s2.so2_m_linear[1].fc.weight.detach().float().t()  # (CHH, [real HV | imaginary HV])
        cols2 = torch.tensor(vcols(0), device=dev)[None, :]
        r2 = torch.arange(CHH, device=dev)[:, None]
        self.VM2R = torch.zeros(CH, HVP, device=dev)
        self.VM2R[r2, cols2] = vm2[:, :HV]
        self.VM2I = torch.zeros(CH, HVP, device=dev)
        self.VM2I[r2, cols2] = vm2[:, HV:]
        self.out_index = torch.tensor(vcols(0), device=dev)  # padded -> real value channels
        self.out_is_padded = VHP != VH

        grid = ga.act.so3_grid
        self.GRID_TO = f(grid.to_grid_mat)      # (NGRID, 9), m-primary
        self.GRID_FROM = f(grid.from_grid_mat)  # (9, NGRID)
        self.NGRID = self.GRID_TO.shape[0]
        assert self.GRID_TO.shape == (self.NGRID, 9) and self.GRID_FROM.shape == (9, self.NGRID)

        # For the msg form of SO(2) linear 1, each complex product is written as two real products.
        # With first component F and second component S of the input,
        #   [out_F | out_S] = F @ [Re | Im] + S @ [-Im | Re].
        self.WG2F, self.WG2S = torch.cat((self.WG2R, self.WG2I), 1), torch.cat((-self.WG2I, self.WG2R), 1)
        self.WG3F, self.WG3S = torch.cat((self.WG3R, self.WG3I), 1), torch.cat((-self.WG3I, self.WG3R), 1)

        cast_for_dot(self, {"W1A": _P_RAD, "W2": _P_RAD, "W3": _P_RAD,
                            "WG0": _P_S1, "WG1": _P_S1, "WG2R": _P_S1, "WG2I": _P_S1, "WG3R": _P_S1,
                            "WG3I": _P_S1, "WG2F": _P_S1, "WG2S": _P_S1, "WG3F": _P_S1, "WG3S": _P_S1,
                            "VM0": _P_S2, "VM1R": _P_S2, "VM1I": _P_S2, "VM2R": _P_S2, "VM2I": _P_S2})


# =============================================================================================
# Pure-torch reference for the packed layouts
# =============================================================================================

def emulate_attention_l2(pw: PackedAttentionWeightsL2, x, e0, src, dst, wig, env):
    """The kernels' math in fp32 torch, for validating the packed weights.

    x is (N, 9, C) and wig is (E, 9, 9). The edges need not be sorted.
    """
    F = lambda t: t.float()  # noqa: E731
    N, C, CH, NH, AP = x.shape[0], pw.C, pw.CH, pw.NH, pw.AP
    E = src.shape[0]
    x0 = x[:, 0]
    P = x0 @ pw.P_w + pw.P_b
    Q = x0 @ pw.Q_w + pw.Q_b
    ln = lambda h, w, b: torch.nn.functional.layer_norm(h, (h.shape[-1],), w, b, pw.ln_eps)  # noqa: E731
    h = e0 @ F(pw.W1A)[:pw.R_REAL] + P[src] + Q[dst]
    h = torch.nn.functional.silu(ln(h, pw.LN1W, pw.LN1B))
    h = torch.nn.functional.silu(ln(h @ F(pw.W2) + pw.B2, pw.LN2W, pw.LN2B))
    w = (h @ F(pw.W3) + pw.B3).view(E, 3, 2, C)  # (l, half, c)

    # Rotated, weighted messages per m-primary row: (E, 9, 2C) with K index half * C + c.
    xs, xt = x[src], x[dst]
    msg = torch.zeros(E, 9, 2, C, device=x.device)
    for l, rows in _ROWS_OF_L.items():
        cols = list(range(l * l, l * l + 2 * l + 1))
        for r in rows:
            D = wig[:, r, cols]  # (E, 2l+1)
            msg[:, r, 0] = torch.einsum("ek,ekc->ec", D, xs[:, cols]) * w[:, l, 0]
            msg[:, r, 1] = torch.einsum("ek,ekc->ec", D, xt[:, cols]) * w[:, l, 1]
    msg = msg.reshape(E, 9, 2 * C)

    # First SO(2) linear layer.
    m0in = msg[:, 0:3].reshape(E, 6 * C)
    g0 = m0in @ F(pw.WG0) + pw.BG0
    i0 = (m0in @ F(pw.WG1) + pw.BG1).view(E, 3, 2 * CH)
    first, second = msg[:, 3:5].reshape(E, 4 * C), msg[:, 5:7].reshape(E, 4 * C)
    i1f = (first @ F(pw.WG2R) - second @ F(pw.WG2I)).view(E, 2, 2 * CH)
    i1s = (second @ F(pw.WG2R) + first @ F(pw.WG2I)).view(E, 2, 2 * CH)
    f2, s2_ = msg[:, 7], msg[:, 8]
    i2f = (f2 @ F(pw.WG3R) - s2_ @ F(pw.WG3I)).view(E, 1, 2 * CH)
    i2s = (s2_ @ F(pw.WG3R) + f2 @ F(pw.WG3I)).view(E, 1, 2 * CH)
    I = torch.cat((i0, i1f, i1s, i2f, i2s), 1)  # (E, 9, 2CH), m-primary

    # G0: logits and activation scalars.
    al = g0[:, :NH * AP].view(E, NH, AP)[..., :pw.A]
    al = torch.nn.functional.layer_norm(al, (pw.A,), pw.ALNW[:pw.A], pw.ALNB[:pw.A], pw.alpha_ln_eps)
    al = 0.6 * al + 0.4 * al * (2.0 * torch.sigmoid(al) - 1.0)
    logit = (al * pw.ADOT[:, :pw.A]).sum(-1)  # (E, NH)
    o = NH * AP
    sc = torch.nn.functional.silu(g0[:, o:o + CH]) * g0[:, o + CH:o + 2 * CH]
    gate = torch.sigmoid(g0[:, o + 2 * CH:o + 3 * CH])

    # Gated SwiGLU on the S2 grid.
    ga_ = torch.einsum("pk,ekc->epc", pw.GRID_TO, I[..., :CH])
    gb_ = torch.einsum("pk,ekc->epc", pw.GRID_TO, I[..., CH:])
    act = torch.einsum("kp,epc->ekc", pw.GRID_FROM, ga_ * gb_) * gate[:, None]
    act[:, 0] += sc

    # Second SO(2) linear layer.
    HVP = pw.HVP
    v0 = (act[:, 0:3].reshape(E, 3 * CH) @ F(pw.VM0) + pw.VB0).view(E, 3, HVP)
    a1f, a1s = act[:, 3:5].reshape(E, 2 * CH), act[:, 5:7].reshape(E, 2 * CH)
    v1f = (a1f @ F(pw.VM1R) - a1s @ F(pw.VM1I)).view(E, 2, HVP)
    v1s = (a1s @ F(pw.VM1R) + a1f @ F(pw.VM1I)).view(E, 2, HVP)
    v2f = act[:, 7] @ F(pw.VM2R) - act[:, 8] @ F(pw.VM2I)
    v2s = act[:, 8] @ F(pw.VM2R) + act[:, 7] @ F(pw.VM2I)
    v = torch.cat((v0, v1f, v1s, v2f[:, None], v2s[:, None]), 1)  # (E, 9, HVP)

    # Softmax over each node's incoming edges per head, envelope, inverse rotation, and sum.
    mx = torch.full((N, NH), float("-inf"), device=x.device).scatter_reduce(0, dst[:, None].expand(-1, NH), logit, "amax")
    p = torch.exp(logit - mx[dst]) * env[:, None]
    s = torch.zeros(N, NH, device=x.device).index_add_(0, dst, p) + pw.softmax_eps
    a = p / s[dst] * env[:, None]  # (E, NH)
    v = v.view(E, 9, NH, pw.VHP) * a[:, None, :, None]
    u = torch.bmm(wig.transpose(1, 2), v.reshape(E, 9, HVP))
    out = torch.zeros(N, 9, HVP, device=x.device).index_add_(0, dst, u)
    if pw.out_is_padded:
        out = out.index_select(2, pw.out_index)
    return out


# =============================================================================================
# Kernel 1: radial MLP
# =============================================================================================

@triton.jit
def _l2_radial_fwd(
    E0, P, Q, SRC, DST, ENV, WOUT,
    W1A, LN1W, LN1B, W2, B2, LN2W, LN2B, W3, B3,
    ROWPTR, n_nodes, ln_eps,
    R: tl.constexpr, R_REAL: tl.constexpr, H1: tl.constexpr, NOUT: tl.constexpr, CN: tl.constexpr,
    USE_ENV: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Radial MLP for one tile of edges, written to WOUT (E, NOUT).

    WOUT[e] = Linear(SiLU(LN(Linear(SiLU(LN(e0 W1 + P[src] + Q[dst])))))), times env[e] if
    USE_ENV. The last layer is computed in column blocks of CN to bound register use.
    """
    n_edges = tl.load(ROWPTR + n_nodes)  # live edges (env > 0) come first
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    emask = offs_e < n_edges
    j = tl.load(SRC + offs_e, mask=emask, other=0)
    d = tl.load(DST + offs_e, mask=emask, other=0)
    rr = tl.arange(0, R)
    rh = tl.arange(0, H1)
    e0 = tl.load(E0 + offs_e[:, None] * R_REAL + rr[None, :],
                 mask=emask[:, None] & (rr[None, :] < R_REAL), other=0.0)
    h = _dot_rad(e0, _wblk(W1A, H1, 0, 0, R, H1))
    h += tl.load(P + j[:, None] * H1 + rh[None, :]) + tl.load(Q + d[:, None] * H1 + rh[None, :])
    h = _silu(_layernorm(h, _vec(LN1W, 0, H1), _vec(LN1B, 0, H1), H1, ln_eps))
    h = _dot_rad(h, _wblk(W2, H1, 0, 0, H1, H1)) + _vec(B2, 0, H1)[None, :]
    h = _silu(_layernorm(h, _vec(LN2W, 0, H1), _vec(LN2B, 0, H1), H1, ln_eps))
    h = h.to(W3.dtype.element_ty)
    if USE_ENV:
        env = tl.load(ENV + offs_e, mask=emask, other=0.0)[:, None]
    rn = tl.arange(0, CN)
    for cn in tl.static_range(NOUT // CN):
        w = _dot_rad(h, _wblk(W3, NOUT, 0, cn * CN, H1, CN)) + _vec(B3, cn * CN, CN)[None, :]
        if USE_ENV:
            w = w * env
        tl.store(WOUT + offs_e.to(tl.int64)[:, None] * NOUT + cn * CN + rn[None, :], w.to(WOUT.dtype.element_ty),
                 mask=emask[:, None])


# =============================================================================================
# Kernel 2: rotation into the edge frame and the first SO(2) linear layer
# =============================================================================================

@triton.jit
def _wig(WIG, offs_e, emask, r: tl.constexpr, c: tl.constexpr):
    """Entry (r, c) of each edge's 9 x 9 Wigner matrix, as a [BLOCK_E, 1] column."""
    return tl.load(WIG + offs_e * 81 + r * 9 + c, mask=emask, other=0.0)[:, None]


@triton.jit
def _rot_pair(X, WIG, node, offs_e, emask, c0, l: tl.constexpr, rF: tl.constexpr, rS: tl.constexpr,
              C: tl.constexpr, CK: tl.constexpr, BLOCK_E: tl.constexpr):
    """Rows rF and rS of WIG @ x[node], restricted to the degree-l block and channels c0 .. c0 + CK.

    Only the 2l + 1 columns of degree l contribute, because the Wigner matrix is block diagonal in
    l. Pass rS = -1 when only one row is needed; the second result is then zero.
    """
    rk = tl.arange(0, CK)
    aF = tl.zeros([BLOCK_E, CK], tl.float32)
    aS = tl.zeros([BLOCK_E, CK], tl.float32)
    xb = X + node[:, None] * (9 * C) + c0 + rk[None, :]
    for k in tl.static_range(2 * l + 1):
        col = l * l + k
        xk = tl.load(xb + col * C).to(tl.float32)
        aF += tl.load(WIG + offs_e * 81 + rF * 9 + col, mask=emask, other=0.0)[:, None] * xk
        if rS >= 0:
            aS += tl.load(WIG + offs_e * 81 + rS * 9 + col, mask=emask, other=0.0)[:, None] * xk
    return aF, aS


@triton.jit
def _l2_rotate_fwd(
    X, WRAD, SRC, DST, WIG, MSG, ROWPTR, n_nodes,
    C: tl.constexpr, CK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Rotated, weighted messages for the msg form of SO(2) linear 1.

    MSG[e, r, half * C + c] = WRAD[e, l(r), half, c] * (WIG[e] @ x[node])[r, c], where node is the
    source (half = 0) or target (half = 1) of edge e and r is an m-primary row. The grid is
    (edge tiles, C // CK). Running this once per edge means the four group launches only read MSG.

    Each degree l is written out by hand so its Wigner entries are loaded once and reused for both
    halves. The sums are in the same fp32 order as `_rot_pair`, so the rows match it bit for bit.
    """
    n_edges = tl.load(ROWPTR + n_nodes)
    offs_e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    c0 = tl.program_id(1) * CK
    emask = offs_e < n_edges
    om = emask[:, None]
    rk = c0 + tl.arange(0, CK)
    C2: tl.constexpr = 2 * C
    j = tl.load(SRC + offs_e, mask=emask, other=0)
    d = tl.load(DST + offs_e, mask=emask, other=0)
    e64 = offs_e.to(tl.int64)[:, None]  # E * 18C overflows int32 at large batch or early (dense) steps
    mb = MSG + e64 * (9 * C2) + rk[None, :]
    wb = WRAD + e64 * (6 * C) + rk[None, :]
    odt = MSG.dtype.element_ty

    # l = 0: row 0, column 0.
    d00 = _wig(WIG, offs_e, emask, 0, 0)
    for half in tl.static_range(2):
        if half == 0:
            xb = X + j[:, None] * (9 * C) + rk[None, :]
        else:
            xb = X + d[:, None] * (9 * C) + rk[None, :]
        w = tl.load(wb + 0 * C2 + half * C, mask=om, other=0.0).to(tl.float32)
        x0 = tl.load(xb + 0 * C)
        tl.store(mb + 0 * C2 + half * C, ((d00 * x0) * w).to(odt), mask=om)

    # l = 1: rows 1, 3, 5, columns 1..3.
    d11 = _wig(WIG, offs_e, emask, 1, 1)
    d12 = _wig(WIG, offs_e, emask, 1, 2)
    d13 = _wig(WIG, offs_e, emask, 1, 3)
    d31 = _wig(WIG, offs_e, emask, 3, 1)
    d32 = _wig(WIG, offs_e, emask, 3, 2)
    d33 = _wig(WIG, offs_e, emask, 3, 3)
    d51 = _wig(WIG, offs_e, emask, 5, 1)
    d52 = _wig(WIG, offs_e, emask, 5, 2)
    d53 = _wig(WIG, offs_e, emask, 5, 3)
    for half in tl.static_range(2):
        if half == 0:
            xb = X + j[:, None] * (9 * C) + rk[None, :]
        else:
            xb = X + d[:, None] * (9 * C) + rk[None, :]
        w = tl.load(wb + 1 * C2 + half * C, mask=om, other=0.0).to(tl.float32)
        x1 = tl.load(xb + 1 * C)
        x2 = tl.load(xb + 2 * C)
        x3 = tl.load(xb + 3 * C)
        tl.store(mb + 1 * C2 + half * C, (((d11 * x1 + d12 * x2) + d13 * x3) * w).to(odt), mask=om)
        tl.store(mb + 3 * C2 + half * C, (((d31 * x1 + d32 * x2) + d33 * x3) * w).to(odt), mask=om)
        tl.store(mb + 5 * C2 + half * C, (((d51 * x1 + d52 * x2) + d53 * x3) * w).to(odt), mask=om)

    # l = 2: rows 2, 4, 6, 7, 8, columns 4..8.
    d24 = _wig(WIG, offs_e, emask, 2, 4)
    d25 = _wig(WIG, offs_e, emask, 2, 5)
    d26 = _wig(WIG, offs_e, emask, 2, 6)
    d27 = _wig(WIG, offs_e, emask, 2, 7)
    d28 = _wig(WIG, offs_e, emask, 2, 8)
    d44 = _wig(WIG, offs_e, emask, 4, 4)
    d45 = _wig(WIG, offs_e, emask, 4, 5)
    d46 = _wig(WIG, offs_e, emask, 4, 6)
    d47 = _wig(WIG, offs_e, emask, 4, 7)
    d48 = _wig(WIG, offs_e, emask, 4, 8)
    d64 = _wig(WIG, offs_e, emask, 6, 4)
    d65 = _wig(WIG, offs_e, emask, 6, 5)
    d66 = _wig(WIG, offs_e, emask, 6, 6)
    d67 = _wig(WIG, offs_e, emask, 6, 7)
    d68 = _wig(WIG, offs_e, emask, 6, 8)
    d74 = _wig(WIG, offs_e, emask, 7, 4)
    d75 = _wig(WIG, offs_e, emask, 7, 5)
    d76 = _wig(WIG, offs_e, emask, 7, 6)
    d77 = _wig(WIG, offs_e, emask, 7, 7)
    d78 = _wig(WIG, offs_e, emask, 7, 8)
    d84 = _wig(WIG, offs_e, emask, 8, 4)
    d85 = _wig(WIG, offs_e, emask, 8, 5)
    d86 = _wig(WIG, offs_e, emask, 8, 6)
    d87 = _wig(WIG, offs_e, emask, 8, 7)
    d88 = _wig(WIG, offs_e, emask, 8, 8)
    for half in tl.static_range(2):
        if half == 0:
            xb = X + j[:, None] * (9 * C) + rk[None, :]
        else:
            xb = X + d[:, None] * (9 * C) + rk[None, :]
        w = tl.load(wb + 2 * C2 + half * C, mask=om, other=0.0).to(tl.float32)
        x4 = tl.load(xb + 4 * C)
        x5 = tl.load(xb + 5 * C)
        x6 = tl.load(xb + 6 * C)
        x7 = tl.load(xb + 7 * C)
        x8 = tl.load(xb + 8 * C)
        tl.store(mb + 2 * C2 + half * C, (((((d24 * x4 + d25 * x5) + d26 * x6) + d27 * x7) + d28 * x8) * w).to(odt), mask=om)
        tl.store(mb + 4 * C2 + half * C, (((((d44 * x4 + d45 * x5) + d46 * x6) + d47 * x7) + d48 * x8) * w).to(odt), mask=om)
        tl.store(mb + 6 * C2 + half * C, (((((d64 * x4 + d65 * x5) + d66 * x6) + d67 * x7) + d68 * x8) * w).to(odt), mask=om)
        tl.store(mb + 7 * C2 + half * C, (((((d74 * x4 + d75 * x5) + d76 * x6) + d77 * x7) + d78 * x8) * w).to(odt), mask=om)
        tl.store(mb + 8 * C2 + half * C, (((((d84 * x4 + d85 * x5) + d86 * x6) + d87 * x7) + d88 * x8) * w).to(odt), mask=om)


@triton.jit
def _g0_epilogue(acc_al, acc_sc, acc_g, BA, ALNW, ALNB, ADOT, S_OUT, LOGIT, offs_e, om, alpha_ln_eps,
                 CH: tl.constexpr, NH: tl.constexpr, AP: tl.constexpr, A_REAL: tl.constexpr, BLOCK_E: tl.constexpr):
    """Finish group G0 by writing the activation scalars to S and the attention logits to LOGIT.

    S[e] = [silu(a) * b | sigmoid(gate)], and the logits come from the alpha channels as in
    `_alpha_to_logits`.
    """
    o = NH * AP
    sc = acc_sc + _vec(BA, o, 2 * CH)[None, :]
    sca, scb = tl.split(tl.permute(tl.reshape(sc, (BLOCK_E, 2, CH)), (0, 2, 1)))
    rc = tl.arange(0, CH)
    sb = S_OUT + offs_e.to(tl.int64)[:, None] * (2 * CH) + rc[None, :]
    tl.store(sb, _silu(sca) * scb, mask=om)
    tl.store(sb + CH, tl.sigmoid(acc_g + _vec(BA, o + 2 * CH, CH)[None, :]), mask=om)
    logit = _alpha_to_logits(acc_al + _vec(BA, 0, NH * AP)[None, :], ALNW, ALNB, ADOT, alpha_ln_eps,
                             BLOCK_E, NH, AP, A_REAL)
    tl.store(LOGIT + offs_e[:, None] * NH + tl.arange(0, NH)[None, :], logit, mask=om)


@triton.jit
def _l2_so2_1_fwd(
    X, WRAD, SRC, DST, WIG,
    WA, BA, WB,               # group weights; for G2 and G3, WB holds the imaginary part
    ALNW, ALNB, ADOT,
    I_OUT, S_OUT, LOGIT,
    ROWPTR, n_nodes, alpha_ln_eps,
    G: tl.constexpr, LO: tl.constexpr,
    C: tl.constexpr, CH: tl.constexpr, NH: tl.constexpr, AP: tl.constexpr, A_REAL: tl.constexpr,
    CK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Compute output group G (and degree LO for G = 2) of SO(2) linear 1 for one edge tile (fused form).

    The node features are rotated into the edge frame on the fly, in chunks of CK channels, and
    multiplied by the radial weights before each product. Group G only needs input degrees
    l >= LMIN, because an m-component exists only for l >= m.
    """
    n_edges = tl.load(ROWPTR + n_nodes)  # live edges (env > 0) come first
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    emask = offs_e < n_edges
    om = emask[:, None]
    j = tl.load(SRC + offs_e, mask=emask, other=0)
    d = tl.load(DST + offs_e, mask=emask, other=0)
    rk = tl.arange(0, CK)
    C2: tl.constexpr = 2 * C
    W2CH: tl.constexpr = 2 * CH
    if G == 0:
        NG0: tl.constexpr = NH * AP + 3 * CH
        acc_al = tl.zeros([BLOCK_E, NH * AP], tl.float32)
        acc_sc = tl.zeros([BLOCK_E, 2 * CH], tl.float32)
        acc_g = tl.zeros([BLOCK_E, CH], tl.float32)
        LMIN: tl.constexpr = 0
    elif G == 1:
        acc0 = tl.zeros([BLOCK_E, W2CH], tl.float32)
        acc1 = tl.zeros([BLOCK_E, W2CH], tl.float32)
        acc2 = tl.zeros([BLOCK_E, W2CH], tl.float32)
        LMIN: tl.constexpr = 0
    elif G == 2:  # m = 1, output degree LO only
        accF = tl.zeros([BLOCK_E, W2CH], tl.float32)
        accS = tl.zeros([BLOCK_E, W2CH], tl.float32)
        LMIN: tl.constexpr = 1
    else:
        accF = tl.zeros([BLOCK_E, W2CH], tl.float32)
        accS = tl.zeros([BLOCK_E, W2CH], tl.float32)
        LMIN: tl.constexpr = 2

    for l in tl.static_range(LMIN, 3):
        for half in tl.static_range(2):
            if half == 0:
                node = j
            else:
                node = d
            for cc in tl.static_range(C // CK):
                c0 = cc * CK
                wcol = l * C2 + half * C + c0
                w = tl.load(WRAD + offs_e.to(tl.int64)[:, None] * (6 * C) + wcol + rk[None, :], mask=om, other=0.0).to(tl.float32)
                kr = (l - LMIN) * C2 + half * C + c0  # row offset in the group weights
                if G == 0:
                    aF, aS = _rot_pair(X, WIG, node, offs_e, emask, c0, l, l, -1, C, CK, BLOCK_E)
                    aF = aF * w
                    acc_al += _dot_s1(aF, _wblk(WA, NG0, kr, 0, CK, NH * AP))
                    acc_sc += _dot_s1(aF, _wblk(WA, NG0, kr, NH * AP, CK, 2 * CH))
                    acc_g += _dot_s1(aF, _wblk(WA, NG0, kr, NH * AP + 2 * CH, CK, CH))
                elif G == 1:
                    aF, aS = _rot_pair(X, WIG, node, offs_e, emask, c0, l, l, -1, C, CK, BLOCK_E)
                    aF = aF * w
                    acc0 += _dot_s1(aF, _wblk(WA, 3 * W2CH, kr, 0, CK, W2CH))
                    acc1 += _dot_s1(aF, _wblk(WA, 3 * W2CH, kr, W2CH, CK, W2CH))
                    acc2 += _dot_s1(aF, _wblk(WA, 3 * W2CH, kr, 2 * W2CH, CK, W2CH))
                elif G == 2:
                    # The m = 1 components of degree l sit in rows 2 + l and 4 + l.
                    aF, aS = _rot_pair(X, WIG, node, offs_e, emask, c0, l, 2 + l, 4 + l, C, CK, BLOCK_E)
                    aF = aF * w
                    aS = aS * w
                    wr = _wblk(WA, 2 * W2CH, kr, (LO - 1) * W2CH, CK, W2CH)
                    wi = _wblk(WB, 2 * W2CH, kr, (LO - 1) * W2CH, CK, W2CH)
                    accF += _dot_s1(aF, wr) - _dot_s1(aS, wi)
                    accS += _dot_s1(aS, wr) + _dot_s1(aF, wi)
                else:
                    aF, aS = _rot_pair(X, WIG, node, offs_e, emask, c0, 2, 7, 8, C, CK, BLOCK_E)
                    aF = aF * w
                    aS = aS * w
                    wr = _wblk(WA, W2CH, kr, 0, CK, W2CH)
                    wi = _wblk(WB, W2CH, kr, 0, CK, W2CH)
                    accF += _dot_s1(aF, wr) - _dot_s1(aS, wi)
                    accS += _dot_s1(aS, wr) + _dot_s1(aF, wi)

    r2 = tl.arange(0, W2CH)
    ob = I_OUT + offs_e.to(tl.int64)[:, None] * (9 * W2CH) + r2[None, :]
    if G == 0:
        _g0_epilogue(acc_al, acc_sc, acc_g, BA, ALNW, ALNB, ADOT, S_OUT, LOGIT, offs_e, om, alpha_ln_eps,
                     CH, NH, AP, A_REAL, BLOCK_E)
    elif G == 1:
        tl.store(ob + 0 * W2CH, acc0 + _vec(BA, 0, W2CH)[None, :], mask=om)
        tl.store(ob + 1 * W2CH, acc1 + _vec(BA, W2CH, W2CH)[None, :], mask=om)
        tl.store(ob + 2 * W2CH, acc2 + _vec(BA, 2 * W2CH, W2CH)[None, :], mask=om)
    elif G == 2:
        tl.store(ob + (2 + LO) * W2CH, accF, mask=om)
        tl.store(ob + (4 + LO) * W2CH, accS, mask=om)
    else:
        tl.store(ob + 7 * W2CH, accF, mask=om)
        tl.store(ob + 8 * W2CH, accS, mask=om)


@triton.jit
def _l2_so2_1_msg_fwd(
    MSG, WA, BA, WB,          # G2, G3: WA = [Re | Im] for the first component, WB = [-Im | Re] for the second
    ALNW, ALNB, ADOT,
    I_OUT, S_OUT, LOGIT,
    ROWPTR, n_nodes, alpha_ln_eps,
    G: tl.constexpr,
    C: tl.constexpr, CH: tl.constexpr, NH: tl.constexpr, AP: tl.constexpr, A_REAL: tl.constexpr,
    CK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Compute output group G of SO(2) linear 1 from the precomputed MSG (E, 9, 2C) buffer.

    Each group is a plain matrix product over a runtime K loop. The m-primary layout makes every
    group's input rows contiguous:
      G0, G1  read rows 0..2 (K = 6C);
      G2      reads rows 3, 4 (first component) and 5, 6 (second) and writes I rows 3..6 as
              [F(lo=1) | F(lo=2) | S(lo=1) | S(lo=2)], both output degrees at once;
      G3      reads rows 7 and 8 and writes I rows 7 and 8.
    """
    n_edges = tl.load(ROWPTR + n_nodes)
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    om = (offs_e < n_edges)[:, None]
    rk = tl.arange(0, CK)
    C2: tl.constexpr = 2 * C
    W2CH: tl.constexpr = 2 * CH
    e64 = offs_e.to(tl.int64)[:, None]  # E * 18C overflows int32 at large batch or early (dense) steps
    mb = MSG + e64 * (9 * C2) + rk[None, :]
    ob = I_OUT + e64 * (9 * W2CH)
    if G == 0:
        NG0: tl.constexpr = NH * AP + 3 * CH
        acc_al = tl.zeros([BLOCK_E, NH * AP], tl.float32)
        acc_sc = tl.zeros([BLOCK_E, 2 * CH], tl.float32)
        acc_g = tl.zeros([BLOCK_E, CH], tl.float32)
        for k0 in range(0, 3 * C2, CK):
            a = tl.load(mb + k0, mask=om, other=0.0)
            acc_al += _dot_s1(a, _wblk(WA, NG0, k0, 0, CK, NH * AP))
            acc_sc += _dot_s1(a, _wblk(WA, NG0, k0, NH * AP, CK, 2 * CH))
            acc_g += _dot_s1(a, _wblk(WA, NG0, k0, NH * AP + 2 * CH, CK, CH))
        _g0_epilogue(acc_al, acc_sc, acc_g, BA, ALNW, ALNB, ADOT, S_OUT, LOGIT, offs_e, om, alpha_ln_eps,
                     CH, NH, AP, A_REAL, BLOCK_E)
    elif G == 1:
        acc0 = tl.zeros([BLOCK_E, W2CH], tl.float32)
        acc1 = tl.zeros([BLOCK_E, W2CH], tl.float32)
        acc2 = tl.zeros([BLOCK_E, W2CH], tl.float32)
        for k0 in range(0, 3 * C2, CK):
            a = tl.load(mb + k0, mask=om, other=0.0)
            acc0 += _dot_s1(a, _wblk(WA, 3 * W2CH, k0, 0, CK, W2CH))
            acc1 += _dot_s1(a, _wblk(WA, 3 * W2CH, k0, W2CH, CK, W2CH))
            acc2 += _dot_s1(a, _wblk(WA, 3 * W2CH, k0, 2 * W2CH, CK, W2CH))
        r2 = tl.arange(0, W2CH)[None, :]
        tl.store(ob + 0 * W2CH + r2, acc0 + _vec(BA, 0, W2CH)[None, :], mask=om)
        tl.store(ob + 1 * W2CH + r2, acc1 + _vec(BA, W2CH, W2CH)[None, :], mask=om)
        tl.store(ob + 2 * W2CH + r2, acc2 + _vec(BA, 2 * W2CH, W2CH)[None, :], mask=om)
    else:
        if G == 2:
            ROW0: tl.constexpr = 3
            KG: tl.constexpr = 2 * C2
        else:
            ROW0: tl.constexpr = 7
            KG: tl.constexpr = C2
        NOUT: tl.constexpr = 2 * KG // C2 * W2CH
        acc = tl.zeros([BLOCK_E, NOUT], tl.float32)
        for k0 in range(0, KG, CK):
            aF = tl.load(mb + ROW0 * C2 + k0, mask=om, other=0.0)
            aS = tl.load(mb + ROW0 * C2 + KG + k0, mask=om, other=0.0)
            acc += _dot_s1(aF, _wblk(WA, NOUT, k0, 0, CK, NOUT))
            acc += _dot_s1(aS, _wblk(WB, NOUT, k0, 0, CK, NOUT))
        tl.store(ob + ROW0 * W2CH + tl.arange(0, NOUT)[None, :], acc, mask=om)


# =============================================================================================
# Kernel 3: gated SwiGLU on the S2 grid
# =============================================================================================

@triton.jit
def _g9(G, base, stride: tl.constexpr, t0, t1, t2, t3, t4, t5, t6, t7, t8):
    """sum_k G[base + k * stride] * t_k over the nine coefficients."""
    return (tl.load(G + base + 0 * stride) * t0 + tl.load(G + base + 1 * stride) * t1
            + tl.load(G + base + 2 * stride) * t2 + tl.load(G + base + 3 * stride) * t3
            + tl.load(G + base + 4 * stride) * t4 + tl.load(G + base + 5 * stride) * t5
            + tl.load(G + base + 6 * stride) * t6 + tl.load(G + base + 7 * stride) * t7
            + tl.load(G + base + 8 * stride) * t8)


@triton.jit
def _l2_act_fwd(
    I_IN, S_IN, O_OUT, GRID_TO, GRID_FROM, ROWPTR, n_nodes,
    CH: tl.constexpr, CC: tl.constexpr, NGRID: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Apply gated SwiGLU on the S2 grid, computing O = from_grid(to_grid(a) * to_grid(b)) * gate with O[0] += silu(sa) * sb.

    a and b are the two halves of each I row. The grid is (edge tiles, CH // CC), since the
    channels are independent.
    """
    n_edges = tl.load(ROWPTR + n_nodes)  # live edges (env > 0) come first
    pid = tl.program_id(0)
    c0 = tl.program_id(1) * CC
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    om = (offs_e < n_edges)[:, None]
    rc = c0 + tl.arange(0, CC)
    W2CH: tl.constexpr = 2 * CH
    ib = I_IN + offs_e.to(tl.int64)[:, None] * (9 * W2CH) + rc[None, :]
    a0 = tl.load(ib + 0 * W2CH, mask=om, other=0.0)
    a1 = tl.load(ib + 1 * W2CH, mask=om, other=0.0)
    a2 = tl.load(ib + 2 * W2CH, mask=om, other=0.0)
    a3 = tl.load(ib + 3 * W2CH, mask=om, other=0.0)
    a4 = tl.load(ib + 4 * W2CH, mask=om, other=0.0)
    a5 = tl.load(ib + 5 * W2CH, mask=om, other=0.0)
    a6 = tl.load(ib + 6 * W2CH, mask=om, other=0.0)
    a7 = tl.load(ib + 7 * W2CH, mask=om, other=0.0)
    a8 = tl.load(ib + 8 * W2CH, mask=om, other=0.0)
    b0 = tl.load(ib + 0 * W2CH + CH, mask=om, other=0.0)
    b1 = tl.load(ib + 1 * W2CH + CH, mask=om, other=0.0)
    b2 = tl.load(ib + 2 * W2CH + CH, mask=om, other=0.0)
    b3 = tl.load(ib + 3 * W2CH + CH, mask=om, other=0.0)
    b4 = tl.load(ib + 4 * W2CH + CH, mask=om, other=0.0)
    b5 = tl.load(ib + 5 * W2CH + CH, mask=om, other=0.0)
    b6 = tl.load(ib + 6 * W2CH + CH, mask=om, other=0.0)
    b7 = tl.load(ib + 7 * W2CH + CH, mask=om, other=0.0)
    b8 = tl.load(ib + 8 * W2CH + CH, mask=om, other=0.0)
    o0 = tl.zeros([BLOCK_E, CC], tl.float32)
    o1 = tl.zeros([BLOCK_E, CC], tl.float32)
    o2 = tl.zeros([BLOCK_E, CC], tl.float32)
    o3 = tl.zeros([BLOCK_E, CC], tl.float32)
    o4 = tl.zeros([BLOCK_E, CC], tl.float32)
    o5 = tl.zeros([BLOCK_E, CC], tl.float32)
    o6 = tl.zeros([BLOCK_E, CC], tl.float32)
    o7 = tl.zeros([BLOCK_E, CC], tl.float32)
    o8 = tl.zeros([BLOCK_E, CC], tl.float32)
    for p in range(NGRID):
        pa = (_g9(GRID_TO, p * 9, 1, a0, a1, a2, a3, a4, a5, a6, a7, a8)
              * _g9(GRID_TO, p * 9, 1, b0, b1, b2, b3, b4, b5, b6, b7, b8))
        o0 += tl.load(GRID_FROM + 0 * NGRID + p) * pa
        o1 += tl.load(GRID_FROM + 1 * NGRID + p) * pa
        o2 += tl.load(GRID_FROM + 2 * NGRID + p) * pa
        o3 += tl.load(GRID_FROM + 3 * NGRID + p) * pa
        o4 += tl.load(GRID_FROM + 4 * NGRID + p) * pa
        o5 += tl.load(GRID_FROM + 5 * NGRID + p) * pa
        o6 += tl.load(GRID_FROM + 6 * NGRID + p) * pa
        o7 += tl.load(GRID_FROM + 7 * NGRID + p) * pa
        o8 += tl.load(GRID_FROM + 8 * NGRID + p) * pa
    sb = S_IN + offs_e[:, None] * W2CH + rc[None, :]
    g = tl.load(sb + CH, mask=om, other=0.0)
    ob = O_OUT + offs_e.to(tl.int64)[:, None] * (9 * CH) + rc[None, :]
    tl.store(ob + 0 * CH, o0 * g + tl.load(sb, mask=om, other=0.0), mask=om)
    tl.store(ob + 1 * CH, o1 * g, mask=om)
    tl.store(ob + 2 * CH, o2 * g, mask=om)
    tl.store(ob + 3 * CH, o3 * g, mask=om)
    tl.store(ob + 4 * CH, o4 * g, mask=om)
    tl.store(ob + 5 * CH, o5 * g, mask=om)
    tl.store(ob + 6 * CH, o6 * g, mask=om)
    tl.store(ob + 7 * CH, o7 * g, mask=om)
    tl.store(ob + 8 * CH, o8 * g, mask=om)


# =============================================================================================
# Kernel 4: values, softmax, inverse rotation and the sum over edges
# =============================================================================================

@triton.jit
def _l2_attn_out_fwd(
    O_IN, LOGIT, ROWPTR, WIG, ENV, OUT,
    VM0, VB0, VM1R, VM1I, VM2R, VM2I,
    softmax_eps,
    CH: tl.constexpr, NH: tl.constexpr, HV: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """Attention output of destination node i = program_id(0) for head h = program_id(1).

    A head's output channels h * VH .. (h + 1) * VH depend only on that head's softmax weight, so
    each program handles one (node, head) pair. That gives NH times more programs, each with
    fewer live registers.

    The inverse Wigner matrix is WIG transposed, so the rotation back to the global frame reads
    WIG[r, c] for output column c. Value rows are produced one degree at a time and folded into
    the accumulators right away to keep few of them live. `zoff` keeps the weight loads inside
    the loop, see the note in `attention_kernel.py`.
    """
    i = tl.program_id(0)
    h = tl.program_id(1)
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)
    rc = tl.arange(0, CH)
    VH: tl.constexpr = HV // NH
    n0 = h * VH
    rv = n0 + tl.arange(0, VH)
    m_run = tl.full([1], float("-inf"), tl.float32)
    s_run = tl.zeros([1], tl.float32)
    acc0 = tl.zeros([VH], tl.float32)
    acc1 = tl.zeros([VH], tl.float32)
    acc2 = tl.zeros([VH], tl.float32)
    acc3 = tl.zeros([VH], tl.float32)
    acc4 = tl.zeros([VH], tl.float32)
    acc5 = tl.zeros([VH], tl.float32)
    acc6 = tl.zeros([VH], tl.float32)
    acc7 = tl.zeros([VH], tl.float32)
    acc8 = tl.zeros([VH], tl.float32)
    for e_start in range(start, end, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        emask = offs_e < end
        zoff = e_start // 1073741824  # opaque zero, keeps the weight loads inside the loop
        om = emask[:, None]
        ob_ = O_IN + offs_e.to(tl.int64)[:, None] * (9 * CH) + rc[None, :]
        o0 = tl.load(ob_ + 0 * CH, mask=om, other=0.0)
        o1 = tl.load(ob_ + 1 * CH, mask=om, other=0.0)
        o2 = tl.load(ob_ + 2 * CH, mask=om, other=0.0)

        # Online softmax for this head (see `_online_softmax_step` in attention_kernel.py).
        logit = tl.load(LOGIT + offs_e * NH + h, mask=emask, other=0.0)
        logit = tl.where(emask, logit, float("-inf"))
        env = tl.load(ENV + offs_e, mask=emask, other=0.0)
        m_new = tl.maximum(m_run, tl.max(logit, axis=0))
        scale = tl.exp(m_run - m_new)
        pr = tl.exp(logit - m_new) * env
        pr = tl.where(emask, pr, 0.0)
        s_run = s_run * scale + tl.sum(pr, axis=0)
        m_run = m_new
        coef = (pr * env)[:, None]

        # Degree 0 (row 0). The m = 0 values v0, v1, v2 use input rows 0..2.
        M0 = VM0 + zoff
        v0 = (_dot_s2(o0, _wblk(M0, 3 * HV, 0, n0, CH, VH)) + _dot_s2(o1, _wblk(M0, 3 * HV, CH, n0, CH, VH))
              + _dot_s2(o2, _wblk(M0, 3 * HV, 2 * CH, n0, CH, VH)) + _vec(VB0, n0, VH)[None, :])
        acc0 = acc0 * scale + tl.sum(coef * (_wig(WIG, offs_e, emask, 0, 0) * v0), axis=0)

        # Degree 1 (rows 1, 3, 5 into output columns 1..3).
        v1 = (_dot_s2(o0, _wblk(M0, 3 * HV, 0, HV + n0, CH, VH)) + _dot_s2(o1, _wblk(M0, 3 * HV, CH, HV + n0, CH, VH))
              + _dot_s2(o2, _wblk(M0, 3 * HV, 2 * CH, HV + n0, CH, VH)) + _vec(VB0, HV + n0, VH)[None, :])
        v2 = (_dot_s2(o0, _wblk(M0, 3 * HV, 0, 2 * HV + n0, CH, VH)) + _dot_s2(o1, _wblk(M0, 3 * HV, CH, 2 * HV + n0, CH, VH))
              + _dot_s2(o2, _wblk(M0, 3 * HV, 2 * CH, 2 * HV + n0, CH, VH)) + _vec(VB0, 2 * HV + n0, VH)[None, :])
        # `oz` is always zero, but it depends on v2, so the compiler cannot issue the loads of
        # rows 3..8 before the m = 0 products finish. Loading them early raises register pressure.
        oz = (tl.sum(v2, axis=1) * 0.0).to(tl.int32) * 0
        ob1 = ob_ + oz[:, None]
        o3 = tl.load(ob1 + 3 * CH, mask=om, other=0.0)
        o4 = tl.load(ob1 + 4 * CH, mask=om, other=0.0)
        o5 = tl.load(ob1 + 5 * CH, mask=om, other=0.0)
        o6 = tl.load(ob1 + 6 * CH, mask=om, other=0.0)
        # m = 1 as a complex product: first component (rows 3, 4) and second component (rows 5, 6).
        R1 = VM1R + zoff
        I1 = VM1I + zoff
        v3 = (_dot_s2(o3, _wblk(R1, 2 * HV, 0, n0, CH, VH)) + _dot_s2(o4, _wblk(R1, 2 * HV, CH, n0, CH, VH))
              - _dot_s2(o5, _wblk(I1, 2 * HV, 0, n0, CH, VH)) - _dot_s2(o6, _wblk(I1, 2 * HV, CH, n0, CH, VH)))
        v5 = (_dot_s2(o5, _wblk(R1, 2 * HV, 0, n0, CH, VH)) + _dot_s2(o6, _wblk(R1, 2 * HV, CH, n0, CH, VH))
              + _dot_s2(o3, _wblk(I1, 2 * HV, 0, n0, CH, VH)) + _dot_s2(o4, _wblk(I1, 2 * HV, CH, n0, CH, VH)))
        u = _wig(WIG, offs_e, emask, 1, 1) * v1 + _wig(WIG, offs_e, emask, 3, 1) * v3 + _wig(WIG, offs_e, emask, 5, 1) * v5
        acc1 = acc1 * scale + tl.sum(coef * u, axis=0)
        u = _wig(WIG, offs_e, emask, 1, 2) * v1 + _wig(WIG, offs_e, emask, 3, 2) * v3 + _wig(WIG, offs_e, emask, 5, 2) * v5
        acc2 = acc2 * scale + tl.sum(coef * u, axis=0)
        u = _wig(WIG, offs_e, emask, 1, 3) * v1 + _wig(WIG, offs_e, emask, 3, 3) * v3 + _wig(WIG, offs_e, emask, 5, 3) * v5
        acc3 = acc3 * scale + tl.sum(coef * u, axis=0)

        # Degree 2 (rows 2, 4, 6, 7, 8 into output columns 4..8).
        v4 = (_dot_s2(o3, _wblk(R1, 2 * HV, 0, HV + n0, CH, VH)) + _dot_s2(o4, _wblk(R1, 2 * HV, CH, HV + n0, CH, VH))
              - _dot_s2(o5, _wblk(I1, 2 * HV, 0, HV + n0, CH, VH)) - _dot_s2(o6, _wblk(I1, 2 * HV, CH, HV + n0, CH, VH)))
        v6 = (_dot_s2(o5, _wblk(R1, 2 * HV, 0, HV + n0, CH, VH)) + _dot_s2(o6, _wblk(R1, 2 * HV, CH, HV + n0, CH, VH))
              + _dot_s2(o3, _wblk(I1, 2 * HV, 0, HV + n0, CH, VH)) + _dot_s2(o4, _wblk(I1, 2 * HV, CH, HV + n0, CH, VH)))
        o7 = tl.load(ob1 + 7 * CH, mask=om, other=0.0)
        o8 = tl.load(ob1 + 8 * CH, mask=om, other=0.0)
        wr = _wblk(VM2R + zoff, HV, 0, n0, CH, VH)
        wi = _wblk(VM2I + zoff, HV, 0, n0, CH, VH)
        v7 = _dot_s2(o7, wr) - _dot_s2(o8, wi)
        v8 = _dot_s2(o8, wr) + _dot_s2(o7, wi)
        u = (_wig(WIG, offs_e, emask, 2, 4) * v2 + _wig(WIG, offs_e, emask, 4, 4) * v4 + _wig(WIG, offs_e, emask, 6, 4) * v6
             + _wig(WIG, offs_e, emask, 7, 4) * v7 + _wig(WIG, offs_e, emask, 8, 4) * v8)
        acc4 = acc4 * scale + tl.sum(coef * u, axis=0)
        u = (_wig(WIG, offs_e, emask, 2, 5) * v2 + _wig(WIG, offs_e, emask, 4, 5) * v4 + _wig(WIG, offs_e, emask, 6, 5) * v6
             + _wig(WIG, offs_e, emask, 7, 5) * v7 + _wig(WIG, offs_e, emask, 8, 5) * v8)
        acc5 = acc5 * scale + tl.sum(coef * u, axis=0)
        u = (_wig(WIG, offs_e, emask, 2, 6) * v2 + _wig(WIG, offs_e, emask, 4, 6) * v4 + _wig(WIG, offs_e, emask, 6, 6) * v6
             + _wig(WIG, offs_e, emask, 7, 6) * v7 + _wig(WIG, offs_e, emask, 8, 6) * v8)
        acc6 = acc6 * scale + tl.sum(coef * u, axis=0)
        u = (_wig(WIG, offs_e, emask, 2, 7) * v2 + _wig(WIG, offs_e, emask, 4, 7) * v4 + _wig(WIG, offs_e, emask, 6, 7) * v6
             + _wig(WIG, offs_e, emask, 7, 7) * v7 + _wig(WIG, offs_e, emask, 8, 7) * v8)
        acc7 = acc7 * scale + tl.sum(coef * u, axis=0)
        u = (_wig(WIG, offs_e, emask, 2, 8) * v2 + _wig(WIG, offs_e, emask, 4, 8) * v4 + _wig(WIG, offs_e, emask, 6, 8) * v6
             + _wig(WIG, offs_e, emask, 7, 8) * v7 + _wig(WIG, offs_e, emask, 8, 8) * v8)
        acc8 = acc8 * scale + tl.sum(coef * u, axis=0)

    denom = s_run + softmax_eps
    ob = OUT + i * 9 * HV + rv
    tl.store(ob + 0 * HV, acc0 / denom)
    tl.store(ob + 1 * HV, acc1 / denom)
    tl.store(ob + 2 * HV, acc2 / denom)
    tl.store(ob + 3 * HV, acc3 / denom)
    tl.store(ob + 4 * HV, acc4 / denom)
    tl.store(ob + 5 * HV, acc5 / denom)
    tl.store(ob + 6 * HV, acc6 / denom)
    tl.store(ob + 7 * HV, acc7 / denom)
    tl.store(ob + 8 * HV, acc8 / denom)


# =============================================================================================
# Host side: edge order, launch configuration and launches
# =============================================================================================

def csr_rowptr(dst_sorted, num_nodes, live=None):
    """CSR offsets of edges sorted by destination.

    With `live` (one bool per sorted edge) only live edges are counted. They must come first (see
    `sort_edges`), and rowptr[-1] is then the number of live edges.
    """
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.int32, device=dst_sorted.device)
    if live is None:
        counts = torch.bincount(dst_sorted, minlength=num_nodes)
    else:
        counts = torch.zeros(num_nodes, dtype=torch.int64, device=dst_sorted.device).index_add_(
            0, dst_sorted, live.long())
    rowptr[1:] = torch.cumsum(counts, 0)
    return rowptr


def sort_edges(dst, num_nodes, live=None):
    """Permutation that sorts edges by destination and moves all dead (live == False) edges to the end."""
    key = dst if live is None else dst + num_nodes * (~live).long()
    return torch.argsort(key, stable=True)


# Default tiles per architecture: compute capability 9 (Hopper) and 8 (Ada, Ampere), tuned with a
# per-kernel tile sweep on H100 and L40S (`python -m shepherd.fast_inference.tune sweep` runs one
# on other GPUs). SHEPHERD_L2_* environment variables override single entries. Entries in _CFG,
# from the environment or set by a script, take precedence over the table.
_ARCH_CFG = {
    9: dict(rad_block_e=64, rad_cn=64, rad_warps=4, rot_block_e=32, rot_ck=128, rot_warps=8,
            s1_block_e=64, s1_ck=64, s1_warps=4,
            act_block_e=32, act_cc=16, act_warps=4, out_block_e=32, out_warps=2),
    8: dict(rad_block_e=64, rad_cn=64, rad_warps=4, rot_block_e=32, rot_ck=128, rot_warps=8,
            s1_block_e=64, s1_ck=64, s1_warps=4,
            act_block_e=32, act_cc=32, act_warps=8, out_block_e=64, out_warps=4),
}
_ENV_KEYS = dict(rad_block_e="RAD_BE", rad_cn="RAD_CN", rad_warps="RAD_WARPS", rot_block_e="ROT_BE",
                 rot_ck="ROT_CK", rot_warps="ROT_WARPS", s1_block_e="S1_BE",
                 s1_ck="S1_CK", s1_warps="S1_WARPS", act_block_e="ACT_BE", act_cc="ACT_CC",
                 act_warps="ACT_WARPS", out_block_e="OUT_BE", out_warps="OUT_WARPS")
_CFG = {k: int(os.environ["SHEPHERD_L2_" + v]) for k, v in _ENV_KEYS.items() if "SHEPHERD_L2_" + v in os.environ}
_ARCH_CACHE = {}


def tile_cfg(device):
    """Return the tile configuration for `device` (architecture defaults overlaid with _CFG)."""
    idx = torch.device(device).index
    if idx not in _ARCH_CACHE:
        _ARCH_CACHE[idx] = 9 if torch.cuda.get_device_capability(device)[0] >= 9 else 8
    return {**_ARCH_CFG[_ARCH_CACHE[idx]], **_CFG}


# Form of SO(2) linear 1 per architecture (SHEPHERD_L2_S1_IMPL overrides):
#   "msg"    rotate once per edge into an fp16 (E, 9, 2C) buffer with `_l2_rotate_fwd`. The group
#            launches are then plain matrix products without spills. This costs about 23 GB of
#            extra DRAM traffic per forward pass at batch size 96: a win on H100 (3.35 TB/s), a
#            loss on L40S (864 GB/s).
#   "fused"  every group launch gathers and rotates on the fly. No extra buffer, but it spills
#            registers on sm_90.
_S1_IMPL_ARCH = {9: "msg", 8: "fused"}
_S1_IMPL_ENV = os.environ.get("SHEPHERD_L2_S1_IMPL")
_MSG_CHUNK = int(os.environ.get("SHEPHERD_L2_MSG_CHUNK", 1 << 18))  # edges per MSG chunk


def s1_impl(device):
    tile_cfg(device)  # fills _ARCH_CACHE
    return _S1_IMPL_ENV or _S1_IMPL_ARCH[_ARCH_CACHE[torch.device(device).index]]


_WRAD_DTYPE = torch.float16 if os.environ.get("SHEPHERD_L2_WRAD_FP32", "0") != "1" else torch.float32


def radial_l2(pw, x0, e0, src, dst, rowptr, env=None, out_dtype=None):
    """Radial MLP output (E, NOUT) for edges sorted by destination, times env if it is given.

    Only the first rowptr[-1] edges (the live ones) are computed.
    """
    E = src.shape[0]
    P = torch.addmm(pw.P_b, x0, pw.P_w)
    Q = torch.addmm(pw.Q_b, x0, pw.Q_w)
    nout = pw.W3.shape[1]
    out = torch.empty((E, nout), device=x0.device, dtype=out_dtype or _WRAD_DTYPE)
    if E == 0:
        return out
    cfg = tile_cfg(x0.device)
    be = cfg["rad_block_e"]
    _l2_radial_fwd[(triton.cdiv(E, be),)](
        e0, P, Q, src, dst, env if env is not None else e0, out,
        pw.W1A, pw.LN1W, pw.LN1B, pw.W2, pw.B2, pw.LN2W, pw.LN2B, pw.W3, pw.B3,
        rowptr, rowptr.shape[0] - 1, pw.ln_eps,
        R=pw.R, R_REAL=pw.R_REAL, H1=pw.H1, NOUT=nout, CN=cfg["rad_cn"], USE_ENV=env is not None,
        BLOCK_E=be, num_warps=cfg["rad_warps"], num_stages=1,
    )
    return out


def fused_attention_l2(pw: PackedAttentionWeightsL2, x, e0, src, dst, rowptr, wig, env):
    """Attention output before the final projection, (N, 9, HV).

    Edges must be sorted by destination. src and dst are int32, and wig is (E, 9, 9).
    Intermediate buffers are freed as soon as the next kernel no longer needs them, which keeps
    the peak memory low.
    """
    N = x.shape[0]
    E = src.shape[0]
    x = x.float().contiguous()
    dev = x.device
    wrad = radial_l2(pw, x[:, 0, :], e0, src, dst, rowptr)
    I = torch.empty((E, 9, 2 * pw.CH), device=dev, dtype=torch.float32)
    S = torch.empty((E, 2, pw.CH), device=dev, dtype=torch.float32)
    logit = torch.empty((E, pw.NH), device=dev, dtype=torch.float32)
    cfg = tile_cfg(dev)
    be, ck, nw = cfg["s1_block_e"], cfg["s1_ck"], cfg["s1_warps"]
    if E > 0:
        if s1_impl(dev) == "msg":
            # The SO(2) products cast MSG to fp16 anyway. Keep fp32 if they run in another precision.
            mdt = torch.float16 if _P_S1.value == "fp16" else torch.float32
            # MSG is built in edge chunks so that it never exists for all E at once (18C bytes per
            # edge in fp16, about 4 GB at batch size 96). The kernels read their edge count from
            # ROWPTR[n_nodes], so each chunk gets a one-element device tensor holding its number
            # of live edges, passed with n_nodes = 0. No host sync is needed.
            ch = min(E, _MSG_CHUNK)
            msg = torch.empty((ch, 9, 2 * pw.C), device=dev, dtype=mdt)
            rbe, rck = cfg["rot_block_e"], cfg["rot_ck"]
            for e0_ in range(0, E, ch):
                n = min(ch, E - e0_)
                cnt = (rowptr[N:N + 1] - e0_).clamp_(0, n)
                sl = slice(e0_, e0_ + n)
                _l2_rotate_fwd[(triton.cdiv(n, rbe), pw.C // rck)](
                    x, wrad[sl], src[sl], dst[sl], wig[sl], msg, cnt, 0,
                    C=pw.C, CK=rck, BLOCK_E=rbe, num_warps=cfg["rot_warps"], num_stages=1,
                )
                for g, wa, ba, wb in ((0, pw.WG0, pw.BG0, pw.WG0), (1, pw.WG1, pw.BG1, pw.WG1),
                                      (2, pw.WG2F, pw.BG0, pw.WG2S), (3, pw.WG3F, pw.BG0, pw.WG3S)):
                    _l2_so2_1_msg_fwd[(triton.cdiv(n, be),)](
                        msg, wa, ba, wb, pw.ALNW, pw.ALNB, pw.ADOT, I[sl], S[sl], logit[sl], cnt, 0,
                        pw.alpha_ln_eps, G=g, C=pw.C, CH=pw.CH, NH=pw.NH, AP=pw.AP, A_REAL=pw.A,
                        CK=ck, BLOCK_E=be, num_warps=nw, num_stages=1,
                    )
            del msg
        else:
            # (G, LO, weights, bias, imaginary weights). Unused arguments get a valid placeholder.
            groups = ((0, 0, pw.WG0, pw.BG0, pw.WG0), (1, 0, pw.WG1, pw.BG1, pw.WG1),
                      (2, 1, pw.WG2R, pw.BG0, pw.WG2I), (2, 2, pw.WG2R, pw.BG0, pw.WG2I),
                      (3, 0, pw.WG3R, pw.BG0, pw.WG3I))
            for g, lo, wa, ba, wb in groups:
                _l2_so2_1_fwd[(triton.cdiv(E, be),)](
                    x, wrad, src, dst, wig, wa, ba, wb, pw.ALNW, pw.ALNB, pw.ADOT, I, S, logit,
                    rowptr, N, pw.alpha_ln_eps,
                    G=g, LO=lo, C=pw.C, CH=pw.CH, NH=pw.NH, AP=pw.AP, A_REAL=pw.A,
                    CK=ck, BLOCK_E=be, num_warps=nw, num_stages=1,
                )
        del wrad
        O = torch.empty((E, 9, pw.CH), device=dev, dtype=torch.float32)  # allocated after s1: lower peak
        abe, acc_ = cfg["act_block_e"], cfg["act_cc"]
        _l2_act_fwd[(triton.cdiv(E, abe), pw.CH // acc_)](
            I, S, O, pw.GRID_TO, pw.GRID_FROM, rowptr, N,
            CH=pw.CH, CC=acc_, NGRID=pw.NGRID, BLOCK_E=abe, num_warps=cfg["act_warps"], num_stages=1,
        )
        del I, S
    else:
        O = torch.empty((0, 9, pw.CH), device=dev, dtype=torch.float32)
    out = torch.empty((N, 9, pw.HVP), device=dev, dtype=torch.float32)
    _l2_attn_out_fwd[(N, pw.NH)](
        O, logit, rowptr, wig, env, out,
        pw.VM0, pw.VB0, pw.VM1R, pw.VM1I, pw.VM2R, pw.VM2I,
        pw.softmax_eps,
        CH=pw.CH, NH=pw.NH, HV=pw.HVP, BLOCK_E=cfg["out_block_e"],
        num_warps=cfg["out_warps"], num_stages=1,
    )
    if pw.out_is_padded:
        out = out.index_select(2, pw.out_index)
    return out


# =============================================================================================
# EdgeDegreeEmbedding, the input block
# =============================================================================================
#
# out_i = sum_j WIG_ij^T[:, m = 0 rows] (env_ij * radial_mlp(e_ij)) / rescale
#
# The radial MLP gives one weight per degree and channel. These are the m = 0 coefficients in the
# edge frame (all other rows are zero), so the rotation back only needs WIG rows 0, 1 and 2.

class PackedEdgeDegreeWeightsL2:
    """The parameters of one lmax = 2 `EdgeDegreeEmbedding`, in the layout the kernels read."""

    def __init__(self, ede):
        assert ede.lmax == 2 and ede.mmax == 2 and ede.use_atom_edge_embedding
        self.C = ede.num_channels
        self.inv_rescale = 1.0 / float(ede.rescale_factor)
        pack_radial_mlp(self, ede.rad_func.net, ede.source_embedding, ede.target_embedding)
        assert self.W3.shape[1] == 3 * self.C
        cast_for_dot(self, {"W1A": _P_RAD, "W2": _P_RAD, "W3": _P_RAD})


@triton.jit
def _l2_edge_degree_fwd(WRAD, ROWPTR, WIG, OUT, inv_rescale, C: tl.constexpr, BLOCK_E: tl.constexpr):
    """Sum the rotated radial weights over the incoming edges of node i = program_id(0)."""
    i = tl.program_id(0)
    start = tl.load(ROWPTR + i)
    end = tl.load(ROWPTR + i + 1)
    rc = tl.arange(0, C)
    acc0 = tl.zeros([C], tl.float32)
    acc1 = tl.zeros([C], tl.float32)
    acc2 = tl.zeros([C], tl.float32)
    acc3 = tl.zeros([C], tl.float32)
    acc4 = tl.zeros([C], tl.float32)
    acc5 = tl.zeros([C], tl.float32)
    acc6 = tl.zeros([C], tl.float32)
    acc7 = tl.zeros([C], tl.float32)
    acc8 = tl.zeros([C], tl.float32)
    for e_start in range(start, end, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        emask = offs_e < end
        om = emask[:, None]
        wb = WRAD + offs_e.to(tl.int64)[:, None] * (3 * C) + rc[None, :]
        w0 = tl.load(wb, mask=om, other=0.0).to(tl.float32)
        acc0 += tl.sum(_wig(WIG, offs_e, emask, 0, 0) * w0, axis=0)
        w1 = tl.load(wb + C, mask=om, other=0.0).to(tl.float32)
        acc1 += tl.sum(_wig(WIG, offs_e, emask, 1, 1) * w1, axis=0)
        acc2 += tl.sum(_wig(WIG, offs_e, emask, 1, 2) * w1, axis=0)
        acc3 += tl.sum(_wig(WIG, offs_e, emask, 1, 3) * w1, axis=0)
        w2 = tl.load(wb + 2 * C, mask=om, other=0.0).to(tl.float32)
        acc4 += tl.sum(_wig(WIG, offs_e, emask, 2, 4) * w2, axis=0)
        acc5 += tl.sum(_wig(WIG, offs_e, emask, 2, 5) * w2, axis=0)
        acc6 += tl.sum(_wig(WIG, offs_e, emask, 2, 6) * w2, axis=0)
        acc7 += tl.sum(_wig(WIG, offs_e, emask, 2, 7) * w2, axis=0)
        acc8 += tl.sum(_wig(WIG, offs_e, emask, 2, 8) * w2, axis=0)
    ob = OUT + i * 9 * C + rc
    tl.store(ob + 0 * C, acc0 * inv_rescale)
    tl.store(ob + 1 * C, acc1 * inv_rescale)
    tl.store(ob + 2 * C, acc2 * inv_rescale)
    tl.store(ob + 3 * C, acc3 * inv_rescale)
    tl.store(ob + 4 * C, acc4 * inv_rescale)
    tl.store(ob + 5 * C, acc5 * inv_rescale)
    tl.store(ob + 6 * C, acc6 * inv_rescale)
    tl.store(ob + 7 * C, acc7 * inv_rescale)
    tl.store(ob + 8 * C, acc8 * inv_rescale)


def fused_edge_degree_l2(pw: PackedEdgeDegreeWeightsL2, x_input, e0, src, dst, rowptr, wig, env):
    """Edge-degree embedding (N, 9, C). The envelope is folded into the radial weights."""
    N = x_input.shape[0]
    wrad = radial_l2(pw, x_input[:, 0, :].float(), e0, src, dst, rowptr, env=env)
    out = torch.empty((N, 9, pw.C), device=x_input.device, dtype=torch.float32)
    _l2_edge_degree_fwd[(N,)](wrad, rowptr, wig, out, pw.inv_rescale, C=pw.C, BLOCK_E=16, num_warps=4)
    return out


# =============================================================================================
# Wigner matrices
# =============================================================================================

def wigner_l2(so3_rotation, rot_mat):
    """(E, 9, 9) m-primary Wigner matrices, as `SO3Rotation.set_wigner` builds them (no autocast)."""
    wigner = so3_rotation._rotation_to_wigner_matrix(rot_mat, 0, so3_rotation.lmax)
    return torch.einsum("mi, nij -> nmj", so3_rotation.wigner_index_to_m_array, wigner).contiguous()


# In the real e3nn basis used here, the l = 1 block of the Wigner matrix is the edge rotation
# matrix M itself, and the l = 2 block is a quadratic polynomial in the entries of M. So the whole
# 9 x 9 m-primary matrix is features(M) @ G, with features = [1, M_ab, M_ab * M_cd for ab <= cd]
# (1 + 9 + 45 = 55 columns). G is fitted once per SO3Rotation in float64 against the reference
# construction, with a residual of about 1e-15. This replaces the round trip through Euler angles
# and the per-edge 5 x 5 batched products with a single matrix product.
_IU = torch.triu_indices(9, 9)


def _wigner_features(M):
    m = M.reshape(-1, 9)
    quad = m[:, _IU[0].to(m.device)] * m[:, _IU[1].to(m.device)]
    return torch.cat((torch.ones_like(m[:, :1]), m, quad), 1)


def fit_wigner_map(so3_rotation, n=512, seed=0):
    """Fit the (55, 81) map G from rotation-matrix features to Wigner matrices."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    M = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), 1).view(n, 3, 3)
    import copy
    rot = copy.deepcopy(so3_rotation).to(device="cpu", dtype=torch.float64)
    from shepherd.model.equiformer_v3.models.equiformer_v3 import so3 as _so3
    zeros = _so3.torch.zeros
    try:  # the reference allocates its Wigner buffer in the default dtype
        _so3.torch.zeros = lambda *a, **k: zeros(*a, **{**k, "dtype": torch.float64})
        ref = rot._rotation_to_wigner_matrix(M, 0, rot.lmax)
    finally:
        _so3.torch.zeros = zeros
    ref = torch.einsum("mi, nij -> nmj", rot.wigner_index_to_m_array, ref).reshape(n, 81)
    F = _wigner_features(M)
    G = torch.linalg.lstsq(F, ref, driver="gelsd").solution  # the features are rank deficient (M M^T = I)
    resid = (F @ G - ref).abs().max().item()
    assert resid < 1e-6, f"wigner polynomial fit failed (residual {resid:.2e})"
    return G


def wigner_l2_poly(G, M):
    """(E, 9, 9) m-primary Wigner matrices from rotation matrices M (E, 3, 3), using the fitted map."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # keep the frames at full fp32 accuracy
    try:
        return (_wigner_features(M) @ G).view(-1, 9, 9)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
