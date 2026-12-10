"""Fast forward pass for the EquiformerV3 encoders.

`_patch_encoder` replaces an encoder's `_forward_direct` on the instance. The new forward does
the same math as the reference, with four changes that matter for speed.

  * The edges are sorted by destination once per call, into CSR form, and every block reuses
    that order. The attention kernels then give each destination node a contiguous run of edges.
  * The edge frames and Wigner matrices are built without host syncs and without converting to
    Euler angles and back. At lmax = 1 the Wigner block is the rotation matrix itself. At
    lmax = 2 it is a fixed quadratic polynomial in the matrix entries, see
    `attention_kernel_l2.fit_wigner_map`.
  * `EdgeDegreeEmbedding` and every `EquivariantGraphAttention` run as Triton kernels. They are
    registered as torch custom ops, so the encoder can stay under `torch.compile`: inductor fuses
    the node-level norms and feed-forward networks, and treats the kernels as opaque calls.
  * Charge AdaLN uses static slicing to avoid dynamo graph breaks, and `GraphDropPath` (an
    identity at inference that syncs on `batch.max()`) is skipped.

Only inference is supported (no autograd).
"""
from __future__ import annotations

import os
import types
from weakref import WeakValueDictionary

import torch

from .attention_kernel import (
    PackedAttentionWeights, PackedEdgeDegreeWeights, attention, edge_degree, set_rbf,
)
from . import attention_kernel_l2 as _l2

_FAST_FFN = os.environ.get("SHEPHERD_FAST_FFN", "1") == "1"
_FAST_RBF = os.environ.get("SHEPHERD_FAST_RBF", "1") == "1"


# ----------------------------------------------------------------------------------------------
# Custom ops
# ----------------------------------------------------------------------------------------------
# torch.compile cannot trace into a Triton launch that carries a Python object, so the packed
# weights stay in a module-level list and each op takes an integer key into it. The fake
# implementations only report output shapes, which is all the compiler needs.

_PACKED = WeakValueDictionary()


def _register_packed(enc, pw) -> int:
    enc._fast_weights.append(pw)
    _PACKED[id(pw)] = pw
    return id(pw)


@torch.library.custom_op("shepherd_fast::eqv3_attention", mutates_args=())
def _attn_op(key: int, x: torch.Tensor, e0: torch.Tensor, src: torch.Tensor, rowptr: torch.Tensor,
             wig: torch.Tensor, wiginv: torch.Tensor, env: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    return attention(_PACKED[key], x, e0, src, rowptr, wig, wiginv, env, dst)


@_attn_op.register_fake
def _(key, x, e0, src, rowptr, wig, wiginv, env, dst):
    return x.new_empty((x.shape[0], 4, _PACKED[key].HV), dtype=torch.float32)


@torch.library.custom_op("shepherd_fast::eqv3_edge_degree", mutates_args=())
def _edge_degree_op(key: int, x: torch.Tensor, e0: torch.Tensor, src: torch.Tensor,
                    rowptr: torch.Tensor, wiginv: torch.Tensor, env: torch.Tensor,
                    dst: torch.Tensor) -> torch.Tensor:
    return edge_degree(_PACKED[key], x, e0, src, rowptr, wiginv, env, dst)


@_edge_degree_op.register_fake
def _(key, x, e0, src, rowptr, wiginv, env, dst):
    return x.new_empty((x.shape[0], 4, _PACKED[key].C), dtype=torch.float32)


@torch.library.custom_op("shepherd_fast::eqv3_attention_l2", mutates_args=())
def _attn_l2_op(key: int, x: torch.Tensor, e0: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
                rowptr: torch.Tensor, wig: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    return _l2.fused_attention_l2(_PACKED[key], x, e0, src, dst, rowptr, wig, env)


@_attn_l2_op.register_fake
def _(key, x, e0, src, dst, rowptr, wig, env):
    return x.new_empty((x.shape[0], 9, _PACKED[key].HV), dtype=torch.float32)


@torch.library.custom_op("shepherd_fast::eqv3_edge_degree_l2", mutates_args=())
def _edge_degree_l2_op(key: int, x: torch.Tensor, e0: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
                       rowptr: torch.Tensor, wig: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    return _l2.fused_edge_degree_l2(_PACKED[key], x, e0, src, dst, rowptr, wig, env)


@_edge_degree_l2_op.register_fake
def _(key, x, e0, src, dst, rowptr, wig, env):
    return x.new_empty((x.shape[0], 9, _PACKED[key].C), dtype=torch.float32)


# ----------------------------------------------------------------------------------------------
# Edge geometry
# ----------------------------------------------------------------------------------------------

def edge_rot_mat(edge_distance_vec: torch.Tensor) -> torch.Tensor:
    """Edge frames, identical to `edge_rot_mat.init_edge_rot_mat` but without its two host syncs.

    The reference prints the minimum distance and asserts on it, and both force a sync. This
    version makes the same `rand_like` draw, so the global RNG stream advances exactly as it
    would in the reference. The rows of the result are (z, x, -y).
    """
    v = edge_distance_vec
    norm_x = v / v.norm(dim=1, keepdim=True)
    r = torch.rand_like(v) - 0.5
    r = r / r.norm(dim=1, keepdim=True)
    rb = torch.stack((-r[:, 1], r[:, 0], r[:, 2]), dim=1)
    rc = torch.stack((r[:, 0], -r[:, 2], r[:, 1]), dim=1)

    def dot(a):
        return (a * norm_x).sum(dim=1, keepdim=True).abs()

    r = torch.where(dot(r) > dot(rb), rb, r)
    r = torch.where(dot(r) > dot(rc), rc, r)
    norm_z = torch.cross(norm_x, r, dim=1)
    norm_z = norm_z / norm_z.norm(dim=1, keepdim=True)
    norm_y = torch.cross(norm_x, norm_z, dim=1)
    norm_y = norm_y / norm_y.norm(dim=1, keepdim=True)
    return torch.stack((norm_z, norm_x, -norm_y), dim=1)


def wigner_from_rot_mat(M: torch.Tensor):
    """Wigner matrices at lmax = 1, and their inverses, both flattened to (E, 16).

    At lmax = 1 the e3nn Wigner block is the edge rotation matrix M itself. In SO3Rotation's
    m-primary row order the full matrix is therefore P @ blockdiag(1, M), where P permutes the
    rows as [0, 2, 3, 1]. The inverse is the transpose, because the inverse rescaling is all ones
    when lmax = mmax = 1.
    """
    E = M.shape[0]
    z = M.new_zeros(E, 1)
    one = M.new_ones(E, 1)
    zero3 = M.new_zeros(E, 3)
    wig = torch.cat((torch.cat((one, zero3), 1), torch.cat((z, M[:, 1]), 1),
                     torch.cat((z, M[:, 2]), 1), torch.cat((z, M[:, 0]), 1)), 1).view(E, 4, 4)
    wiginv = wig.transpose(1, 2).reshape(E, 16).contiguous()
    return wig.reshape(E, 16), wiginv


# ----------------------------------------------------------------------------------------------
# Node-level layers
# ----------------------------------------------------------------------------------------------

def _so3_linear_2d(lin, x):
    """SO3Linear at lmax = 1 on contiguous x (N, 4, Cin), using only 2-D matrix products.

    The reference einsum uses an index_select-expanded weight. Inductor lowers it to a batched
    product with a stride-0 weight, which is N separate matrix-vector products. One
    (4N, Cin) x (Cin, 2 Cout) product followed by selecting each row's component is much faster.
    """
    N, M, Cin = x.shape
    Cout = lin.out_features
    y = torch.mm(x.reshape(N * M, Cin), lin.weight.reshape(2 * Cout, Cin).t()).view(N, M, 2, Cout)
    out = torch.cat((y[:, :1, 0] + lin.bias, y[:, 1:, 1]), dim=1)
    return out


def _fast_ffn_supported(ffn) -> bool:
    from shepherd.model.equiformer_v3.models.equiformer_v3.transformer_block import GatedSwiGLUGridMLP
    return (ffn.use_grid_mlp and ffn.activation == "sep-merge_gates2_swiglu" and ffn.lmax == 1
            and isinstance(ffn.grid_mlp, GatedSwiGLUGridMLP) and ffn.scalar_mlp is not None
            and ffn.so3_linear_1.bias is not None and ffn.so3_linear_2.bias is not None)


def _fast_ffn(ffn, x):
    """FeedForwardNetwork.forward for the S2-grid SwiGLU at lmax = 1.

    It uses the same math as the module, written as 2-D matrix products and pointwise ops (see
    `_so3_linear_2d`).
    """
    x = x.contiguous()
    N = x.shape[0]
    x0 = x[:, 0]
    gm = ffn.grid_mlp
    gating = ffn.scalar_mlp[0].act(torch.nn.functional.linear(x0, ffn.scalar_mlp[0].linear.weight,
                                                              ffn.scalar_mlp[0].linear.bias))  # (N, H)
    h = _so3_linear_2d(ffn.so3_linear_1, x)                                  # (N, 4, H)
    H = h.shape[-1]
    G = ffn.so3_grid.to_grid_mat                                             # (A, 4)
    grid = (G[None, :, :, None] * h[:, None, :, :]).sum(2)                   # (N, A, H)
    A = grid.shape[1]
    gate = torch.sigmoid(torch.nn.functional.linear(x0, gm.gating_linear.weight, gm.gating_linear.bias))
    g = torch.mm(grid.reshape(N * A, H), gm.grid_linear_1.weight.t()).view(N, A, 2 * H)
    g1, g2 = torch.chunk(g, 2, dim=-1)
    g = (g1 * gate[:, None, :]) * g2
    g = torch.mm(g.reshape(N * A, H), gm.grid_linear_2.weight.t()).view(N, A, H)
    F = ffn.so3_grid.from_grid_mat                                           # (4, A)
    emb = (F[None, :, :, None] * g[:, None, :, :]).sum(2)                    # (N, 4, H)
    emb = torch.cat((emb[:, :1] + gating[:, None, :], emb[:, 1:]), dim=1)
    return _so3_linear_2d(ffn.so3_linear_2, emb)


def _charge_modulate(blk, out, layer, charge_context):
    """`transformer_block.charge_adaln_modulate` without its data-dependent `repeat_interleave`.

    That call causes a dynamo graph break in every block. Here each degree's gain is expanded
    to its 2l + 1 rows with static slices instead.
    """
    if layer is None:
        return out
    lmax, C = blk.lmax, out.shape[-1]
    mod = layer(charge_context)
    gains = mod[:, :(lmax + 1) * C].view(-1, lmax + 1, C)
    beta = mod[:, (lmax + 1) * C:]
    g = torch.cat([gains[:, l:l + 1, :].expand(-1, 2 * l + 1, -1) for l in range(lmax + 1)], dim=1)
    out = out * (1.0 + g)
    return torch.cat((out[:, :1, :] + beta.unsqueeze(1), out[:, 1:, :]), dim=1)


def _fast_block(blk, x, ctx, charge_context=None, attn_op=None):
    """TransBlockV3.forward at inference, where drop path and projection dropout are identities."""
    ga = blk.ga
    attn_op = attn_op or torch.ops.shepherd_fast.eqv3_attention
    out = blk.norm_1(x)
    out = _charge_modulate(blk, out, getattr(blk, "charge_conditioning_attn_modulation", None), charge_context)
    out = attn_op(ga._fast_key, out, *ctx)
    out = ga.proj(out) + x
    res = out
    out = blk.norm_2(out)
    out = _charge_modulate(blk, out, getattr(blk, "charge_conditioning_ffn_modulation", None), charge_context)
    out = _fast_ffn(blk.ffn, out) if getattr(blk.ffn, "_fast_ok", False) else blk.ffn(out)
    if blk.ffn_shortcut is not None:
        res = blk.ffn_shortcut(res)
    return out + res


# ----------------------------------------------------------------------------------------------
# Encoder forwards
# ----------------------------------------------------------------------------------------------

def _fast_forward_direct(self, x_input, pos, edge_index, edge_distance, edge_distance_vec, batch,
                         edge_attr=None, charge_context=None):
    """Encoder forward at lmax = 1. It is bound to the encoder as `_forward_direct`."""
    N = x_input.shape[0]
    dst = edge_index[1]
    # Sort the edges by destination once. Everything below works on the sorted order.
    dst_s, perm = torch.sort(dst, stable=True)
    dst_s = dst_s.int()
    rowptr = torch.zeros(N + 1, dtype=torch.int32, device=dst.device)
    rowptr[1:] = torch.cumsum(torch.bincount(dst, minlength=N), 0)
    src = edge_index[0].index_select(0, perm).int()
    d = edge_distance.index_select(0, perm)
    # The frames are built in the original edge order, so that each edge gets the same rand_like
    # draw as in the reference, and only then permuted.
    M = edge_rot_mat(edge_distance_vec).index_select(0, perm)
    wig, wiginv = wigner_from_rot_mat(M)
    env = self.envelope_func(d).reshape(-1).contiguous()
    # With `_fast_rbf` the kernels take the distance d (E,) and evaluate the RBF themselves.
    e0 = d.float().contiguous() if self._fast_rbf else self.distance_expansion(d).contiguous()

    e0_deg = e0
    if edge_attr is not None:
        e0_deg = (self.distance_expansion(d) + self.edge_attr_embedding(edge_attr.index_select(0, perm))).contiguous()
    x = x_input + torch.ops.shepherd_fast.eqv3_edge_degree(
        self.edge_degree_embedding._fast_key, x_input, e0_deg, src, rowptr, wiginv, env, dst_s)

    ctx = (e0, src, rowptr, wig, wiginv, env, dst_s)
    for blk in self.blocks:
        x = _fast_block(blk, x, ctx, charge_context)
    x = self.norm(x)
    x_final = self.final_block(x) if self.final_block is not None else x
    return x, x_final


def _fast_forward_direct_l2(self, x_input, pos, edge_index, edge_distance, edge_distance_vec, batch,
                            edge_attr=None, charge_context=None):
    """Encoder forward at lmax = mmax = 2 (see `attention_kernel_l2.py`)."""
    N = x_input.shape[0]
    dst_u = edge_index[1]
    # An edge at or beyond the envelope cutoff has weight exactly zero, both in the attention
    # (numerator and denominator of the softmax) and in the edge-degree embedding. Such edges
    # are sorted to the end and skipped by every kernel, which read the live count rowptr[N]
    # on the device, so no host sync is needed.
    env_u = self.envelope_func(edge_distance).reshape(-1)
    live = env_u > 0
    perm = _l2.sort_edges(dst_u, N, live)
    dst_l = dst_u.index_select(0, perm)
    rowptr = _l2.csr_rowptr(dst_l, N, live.index_select(0, perm))
    src = edge_index[0].index_select(0, perm).int()
    dst = dst_l.int()
    d = edge_distance.index_select(0, perm)
    # Frames in the original edge order (same rand_like draw as the reference), then permuted.
    M = edge_rot_mat(edge_distance_vec).index_select(0, perm)
    wig = _l2.wigner_l2_poly(self._fast_wigner_G, M)
    env = env_u.index_select(0, perm).contiguous()
    e0 = self.distance_expansion(d).contiguous()
    e0_deg = e0
    if edge_attr is not None:
        e0_deg = (e0 + self.edge_attr_embedding(edge_attr.index_select(0, perm))).contiguous()
    x = x_input + torch.ops.shepherd_fast.eqv3_edge_degree_l2(
        self.edge_degree_embedding._fast_key, x_input, e0_deg, src, dst, rowptr, wig, env)
    ctx = (e0, src, dst, rowptr, wig, env)
    op = torch.ops.shepherd_fast.eqv3_attention_l2
    for blk in self.blocks:
        x = _fast_block(blk, x, ctx, charge_context, attn_op=op)
    x = self.norm(x)
    x_final = self.final_block(x) if self.final_block is not None else x
    return x, x_final


def _patch_encoder(enc):
    """Pack the encoder's weights for the kernels and swap in the fast forward. Idempotent."""
    if getattr(enc, "_fast_patched", False):
        return
    assert enc.use_envelope and enc.lmax == enc.mmax and enc.lmax in (1, 2), "fast path needs lmax=mmax in {1, 2}"
    enc._fast_weights = []
    if enc.lmax == 1:
        pws = [PackedEdgeDegreeWeights(enc.edge_degree_embedding)]
        enc.edge_degree_embedding._fast_key = _register_packed(enc, pws[0])
        for blk in enc.blocks:
            pws.append(PackedAttentionWeights(blk.ga))  # also checks the configuration is supported
            blk.ga._fast_key = _register_packed(enc, pws[-1])
            blk.ffn._fast_ok = _FAST_FFN and _fast_ffn_supported(blk.ffn)
        # The kernels can evaluate the Gaussian RBF from the edge distance instead of reading an
        # (E, R) buffer, when every packed radial MLP expects that many features.
        enc._fast_rbf = (_FAST_RBF and type(enc.distance_expansion).__name__ == "GaussianSmearing"
                         and all(pw.R_REAL == enc.distance_expansion.num_output for pw in pws))
        if enc._fast_rbf:
            for pw in pws:
                set_rbf(pw, enc.distance_expansion)
        fwd = _fast_forward_direct
    else:
        enc._fast_rbf = False  # the lmax = 2 kernels read the (E, R) RBF buffer
        enc.edge_degree_embedding._fast_key = _register_packed(enc, _l2.PackedEdgeDegreeWeightsL2(enc.edge_degree_embedding))
        for blk in enc.blocks:
            blk.ga._fast_key = _register_packed(enc, _l2.PackedAttentionWeightsL2(blk.ga))
        # The polynomial map [1, M, M x M] -> Wigner matrix is fitted once, here, outside compile.
        enc._fast_wigner_G = _l2.fit_wigner_map(enc.so3_rotation).to(
            device=next(enc.parameters()).device, dtype=torch.float32)
        fwd = _fast_forward_direct_l2
    enc._orig_forward_direct = enc._forward_direct
    enc._forward_direct = types.MethodType(fwd, enc)
    enc._fast_patched = True
