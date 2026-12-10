"""Faster replacements for the joint mixers (`x*_decoder_equiformer_tensor_product`).

Each mixer is a `FeedForwardNetwork_equiformer` consisting of an e3nn 'uvw'
FullyConnectedTensorProduct (`fctp_1`), a SiLU/sigmoid Gate, and a second tensor product
(`fctp_2`). It acts on one row per molecule, so N is the batch size. At that size e3nn's per-path
einsums are almost pure launch overhead, about 0.8 ms per mixer on H100.

A uvw tensor product is a single bilinear map. `DenseFCTP` folds all of its paths, once and in
fp64, into one matrix over the flat e3nn layouts of x (index a), y (index b) and the output (o):

    M[a = (u, i), b = (v, j), o = (w, k)] = sum over paths of path_weight * W[u, v, w] * w3j[i, j, k]

This matches e3nn's generated code, which computes `path_weight * einsum(w, w3j, x1, x2)`. The
forward is then outer(x, y) @ M + bias: one elementwise kernel and one matrix product, whatever
the irreps. For l = 2 irreps the dense M grows too large, and `StructFCTP` keeps the compact
per-path weights instead.

The replacements are built from the loaded checkpoint, so trained models work unchanged and
nothing is retrained or re-saved. `fold_mixers` installs them on a model.
"""
import os
import time
import types

import torch
from e3nn import o3


def _layout(irreps):
    """(start, multiplicity, dimension) of each irrep, as plain ints.

    e3nn Irreps objects break dynamo's guards, so the compiled forward only sees these tuples.
    """
    return tuple((s.start, mul, ir.dim) for s, (mul, ir) in zip(irreps.slices(), irreps))


def _split(x, layout):
    n = x.shape[0]
    return [x[:, s:s + mul * d].reshape(n, mul, d) for s, mul, d in layout]


class DenseFCTP(torch.nn.Module):
    """Folded copy of a TensorProductRescale with 'uvw' instructions and an optional bias.

    All paths are folded into one matrix M[(a, b), o], so the forward is outer(x, y) @ M + bias
    (see the module docstring). With `symmetric=True`, used when x is y as in the mixer's
    `fctp_1`, only the pairs a <= b are kept, with M_sym[a, b] = M[a, b] + M[b, a] for a != b.
    That halves both the matrix product and the weight read.
    """

    def __init__(self, tprs, dtype=None, symmetric=False):
        super().__init__()
        tp = tprs.tp
        ir1, ir2, iro = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
        dev = tp.weight.device
        d1, d2, do = ir1.dim, ir2.dim, iro.dim
        M = torch.zeros(d1, d2, do, device=dev, dtype=torch.float64)
        s1, s2, so = ir1.slices(), ir2.slices(), iro.slices()
        for ins, w in zip(tp.instructions, tp.weight_views()):
            assert ins.connection_mode == "uvw" and ins.has_weight
            l1, l2, lo = (ir1[ins.i_in1].ir.l, ir2[ins.i_in2].ir.l, iro[ins.i_out].ir.l)
            C = o3.wigner_3j(l1, l2, lo).to(device=dev, dtype=torch.float64)
            u, v, wo = w.shape
            blk = ins.path_weight * torch.einsum("uvw,ijk->uivjwk", w.detach().double(), C)
            M[s1[ins.i_in1], s2[ins.i_in2], so[ins.i_out]] += blk.reshape(u * C.shape[0], v * C.shape[1], wo * C.shape[2])
        self.symmetric = bool(symmetric)
        if self.symmetric:
            assert d1 == d2
            iu = torch.triu_indices(d1, d1, device=dev)
            Msym = M + M.transpose(0, 1)
            Msym[torch.arange(d1), torch.arange(d1)] = M[torch.arange(d1), torch.arange(d1)]
            M = Msym[iu[0], iu[1]]
            self.register_buffer("iu0", iu[0].contiguous(), persistent=False)
            self.register_buffer("iu1", iu[1].contiguous(), persistent=False)
        else:
            M = M.reshape(d1 * d2, do)
        dtype = dtype or tp.weight.dtype
        self.register_buffer("M", M.to(dtype).contiguous(), persistent=False)
        bias = torch.zeros(do, device=dev, dtype=torch.float32)
        if tprs.use_bias:
            for sl, b in zip(tprs.bias_slices, tprs.bias):
                bias[sl] += b.detach().float()
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x, y):
        dt = self.M.dtype
        if self.symmetric:
            z = x[:, self.iu0] * x[:, self.iu1]
        else:
            z = (x[:, :, None] * y[:, None, :]).reshape(x.shape[0], -1)
        return torch.matmul(z.to(dt), self.M).float() + self.bias


def _act_const(act):
    """The constant c in e3nn's normalize2mom(f) = c * f (1 when f is left unscaled)."""
    return 1.0 if getattr(act, "_is_id", True) else float(act.cst)


class DenseGate(torch.nn.Module):
    """Replacement for the Gate in equiformer_operations, computing [c_s * silu(scalars), c_g * sigmoid(gates) * gated].

    The normalization constant of e3nn's elementwise product (l x 0e -> l) is measured once and
    folded into c_g.
    """

    def __init__(self, gate):
        super().__init__()
        assert len(gate.act_scalars.acts) == 1 and len(gate.act_gates.acts) == 1
        self.ds, self.dg = gate.irreps_scalars.dim, gate.irreps_gates.dim
        self.cs = _act_const(gate.act_scalars.acts[0])
        self.cg = _act_const(gate.act_gates.acts[0])
        self.gated = tuple((mul, ir.dim) for mul, ir in gate.irreps_gated)
        dev = next(iter(gate.mul.buffers()), torch.zeros(())).device
        with torch.no_grad():
            ones = torch.ones(1, gate.irreps_gated.dim, device=dev)
            g1 = torch.ones(1, gate.irreps_gates.dim, device=dev)
            f = gate.mul(ones, g1)
        assert torch.allclose(f, f.flatten()[0].expand_as(f)), "non-uniform gate normalization"
        self.cg = self.cg * float(f.flatten()[0])

    def forward(self, x):
        n = x.shape[0]
        s = torch.nn.functional.silu(x[:, :self.ds]) * self.cs
        g = torch.sigmoid(x[:, self.ds:self.ds + self.dg]) * self.cg
        outs, off, goff = [s], self.ds + self.dg, 0
        for mul, d in self.gated:
            v = x[:, off:off + mul * d].reshape(n, mul, d) * g[:, goff:goff + mul, None]
            outs.append(v.reshape(n, -1))
            off += mul * d
            goff += mul
        return torch.cat(outs, -1)


class DenseMixer(torch.nn.Module):
    """Drop-in for FeedForwardNetwork_equiformer.forward(node_input, node_attr).

    The model always calls the mixer as ffn(x, x), so by default only the symmetric `fctp_1` is
    built. The general (x, y) form is folded the first time it is needed.
    """

    def __init__(self, ffn, dtype=None, symmetric=True):
        super().__init__()
        assert ffn.proj_drop is None
        self._ffn1, self._dtype = (ffn.fctp_1,), dtype  # a tuple, so it is not registered as a submodule
        self.fctp_1 = None if symmetric else DenseFCTP(ffn.fctp_1, dtype=dtype, symmetric=False)
        self.fctp_1s = DenseFCTP(ffn.fctp_1, dtype=dtype, symmetric=True) if symmetric else None
        self.gate = DenseGate(ffn.fctp_1.gate)
        self.fctp_2 = DenseFCTP(ffn.fctp_2, dtype=dtype)

    def forward(self, node_input, node_attr, **kwargs):
        if self.fctp_1s is not None and node_input is node_attr:
            f1 = self.fctp_1s
        else:
            if self.fctp_1 is None:
                self.fctp_1 = DenseFCTP(self._ffn1[0], dtype=self._dtype, symmetric=False)
            f1 = self.fctp_1
        h = self.gate(f1(node_input, node_attr))
        return self.fctp_2(h, node_attr)


# ----------------------------------------------------------------------------------------------
# Structured backend (lmax >= 2)
# ----------------------------------------------------------------------------------------------

class StructFCTP(torch.nn.Module):
    """A uvw tensor product that keeps the compact per-path weights.

    The dense matrix of `DenseFCTP` has a factor (2 l1 + 1)(2 l2 + 1)(2 l3 + 1) per path. For l = 2
    irreps that makes it gigabytes in size, and reading it limits the speed. Instead the sum

        out[n, w, k] = sum_p pw_p sum_{u, v, i, j} W_p[u, v, w] C_p[i, j, k] x1[n, u, i] x2[n, v, j]

    is evaluated weights first, in three steps:

        Y[n, j, (p, u, w)] = x2[n, :, j] @ Wcat[v, (p, u, w)]     one matrix product per x2 irrep
        Z_p[n, k, j, u]    = sum_i x1[n, u, i] C_p[i, j, k]         a small einsum per path
        out[n, k, w]       = bmm(cat_p Z_p, cat_p Y_p)               one bmm per output irrep,
                                                                     summing over (p, j, u)
    """

    def __init__(self, tprs):
        super().__init__()
        tp = tprs.tp
        ir1, ir2, iro = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
        dev = tp.weight.device
        self.l1, self.l2, self.lo = _layout(ir1), _layout(ir2), _layout(iro)
        by_in2, paths = {}, []
        for ins, w in zip(tp.instructions, tp.weight_views()):
            assert ins.connection_mode == "uvw" and ins.has_weight
            u, v, wo = w.shape
            col = sum(c.shape[1] for c in by_in2.get(ins.i_in2, []))
            wp = (ins.path_weight * w.detach().double()).permute(1, 0, 2).reshape(v, u * wo)
            by_in2.setdefault(ins.i_in2, []).append(wp)
            C = o3.wigner_3j(ir1[ins.i_in1].ir.l, ir2[ins.i_in2].ir.l, iro[ins.i_out].ir.l)
            name = f"C{len(paths)}"
            self.register_buffer(name, C.to(device=dev, dtype=torch.float32).contiguous(), persistent=False)
            paths.append((ins.i_in1, ins.i_in2, ins.i_out, col, u, wo, name))
        self.in2 = tuple(sorted(by_in2))
        for i2 in self.in2:
            self.register_buffer(f"W{i2}", torch.cat(by_in2[i2], 1).float().contiguous(), persistent=False)
        self.paths = tuple(paths)
        self.outs = tuple(sorted({p[2] for p in paths}))
        bias = torch.zeros(iro.dim, device=dev, dtype=torch.float32)
        if tprs.use_bias:
            for sl, b in zip(tprs.bias_slices, tprs.bias):
                bias[sl] += b.detach().float()
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x, y):
        n = x.shape[0]
        xs, ys = _split(x, self.l1), _split(y, self.l2)
        Y = {i2: torch.matmul(ys[i2].transpose(1, 2), getattr(self, f"W{i2}")) for i2 in self.in2}
        zs, yw = {}, {}
        for i1, i2, io, col, u, wo, name in self.paths:
            C = getattr(self, name)
            j = C.shape[1]
            zs.setdefault(io, []).append(torch.einsum("nui,ijk->nkju", xs[i1], C).reshape(n, C.shape[2], j * u))
            yw.setdefault(io, []).append(Y[i2][:, :, col:col + u * wo].reshape(n, j * u, wo))
        out = []
        for io in range(len(self.lo)):
            if io not in zs:
                out.append(x.new_zeros(n, self.lo[io][1] * self.lo[io][2]))
                continue
            o = torch.bmm(torch.cat(zs[io], 2), torch.cat(yw[io], 1))      # (n, k, w)
            out.append(o.transpose(1, 2).reshape(n, -1))
        return torch.cat(out, 1) + self.bias


class StructMixer(torch.nn.Module):
    """Drop-in for FeedForwardNetwork_equiformer.forward, built from `StructFCTP`s."""

    def __init__(self, ffn):
        super().__init__()
        assert ffn.proj_drop is None
        self.fctp_1 = StructFCTP(ffn.fctp_1)
        self.gate = DenseGate(ffn.fctp_1.gate)
        self.fctp_2 = StructFCTP(ffn.fctp_2)

    def forward(self, node_input, node_attr, **kwargs):
        return self.fctp_2(self.gate(self.fctp_1(node_input, node_attr)), node_attr)


# ----------------------------------------------------------------------------------------------
# Installing the replacements on a model
# ----------------------------------------------------------------------------------------------

_MIXER_ATTR = "{x}_decoder_equiformer_tensor_product"


class _MixerDispatch:
    """Send each mixer call to the replacement or to the original e3nn forward, whichever is faster.

    The mixer acts on one row per molecule, so its cost depends only on the number of molecules
    in the batch. The first time a power-of-two bucket of row counts appears, both forwards are
    timed on that input. The timing is wall clock over back-to-back calls, so launch overhead
    and GPU time both count. The choice is cached per device, because the crossover point
    differs between GPUs (by more than four times between H100 and L40S).
    """

    def __init__(self, fast, ref, reps: int = 10):
        self.fast, self.ref, self.reps, self.choice = fast, ref, reps, {}

    def _wall(self, fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(self.reps):
            fn()
        torch.cuda.synchronize()
        return time.perf_counter() - t

    def _pick(self, f, r):
        with torch.no_grad():
            for fn in (f, r, f, r):  # warm-up; the first fast call may trigger compilation
                fn()
            tf, tr = min(self._wall(f), self._wall(f)), min(self._wall(r), self._wall(r))
        return tf <= tr

    @torch.compiler.disable
    def __call__(self, node_input, node_attr, *args, **kwargs):
        def f():
            return self.fast(node_input, node_attr, **kwargs)

        def r():
            return self.ref(node_input, node_attr, *args, **kwargs)

        if not node_input.is_cuda:
            return f()
        key = (node_input.device.index, max(node_input.shape[0] - 1, 0).bit_length())
        use_fast = self.choice.get(key)
        if use_fast is None:
            use_fast = self.choice[key] = self._pick(f, r)
            if os.environ.get("SHEPHERD_FAST_VERBOSE"):
                print(f"[mixer-dispatch] rows={node_input.shape[0]} bucket<={2 ** key[1]} "
                      f"-> {'fast' if use_fast else 'e3nn'}", flush=True)
        return f() if use_fast else r()


def _mixer_lmax(ffn):
    return max(ir.l for _, ir in ffn.fctp_1.tp.irreps_in1)


def fold_mixers(net, backend: str = "auto"):
    """Route the joint mixers of `net` through replacements built from the checkpoint weights.

    `backend` is one of
      "dense"   the folded outer-product matrix (`DenseMixer`);
      "struct"  compact per-path weights, compiled (`StructMixer`);
      "auto"    dense for mixers up to l = 1 and struct above (the dense matrices grow to
                gigabytes at l = 2), with every call routed through `_MixerDispatch`.
    An explicit backend is always used. The replacement is attached as a child of the original
    module, holding only non-persistent buffers, and the forward is overridden on the instance,
    so `state_dict()` does not change.
    """
    for x in getattr(net, "explicit_diffusion_variables", []):
        ffn = getattr(net, _MIXER_ATTR.format(x=x), None)
        if ffn is None:
            continue
        ffn = getattr(ffn, "_orig_mod", ffn)
        if "_fast_dense" in ffn._modules:
            continue
        b = backend if backend != "auto" else ("dense" if _mixer_lmax(ffn) <= 1 else "struct")
        if b == "dense":
            ffn._fast_dense = DenseMixer(ffn)
        elif b == "struct":
            ffn._fast_dense = StructMixer(ffn)
        else:
            raise ValueError(f"unknown mixer backend {backend!r}")
        fwd = ffn._fast_dense.forward
        if b == "struct":
            fwd = torch.compile(fwd)
        if backend == "auto":
            fwd = _MixerDispatch(fwd, types.MethodType(type(ffn).forward, ffn))
        # A plain attribute: assigning a Module would register it as a submodule instead.
        object.__setattr__(ffn, "forward", fwd)


def unfold_mixers(net):
    """Undo `fold_mixers`."""
    for x in getattr(net, "explicit_diffusion_variables", []):
        ffn = getattr(net, _MIXER_ATTR.format(x=x), None)
        if ffn is None:
            continue
        ffn = getattr(ffn, "_orig_mod", ffn)
        if "_fast_dense" in ffn._modules:
            del ffn._modules["_fast_dense"]
            ffn.__dict__.pop("forward", None)
