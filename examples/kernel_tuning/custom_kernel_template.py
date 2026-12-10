"""Starting point for your own fast-inference kernel.

The fast encoders call the kernels through two *slots* per model, `attn` (graph attention, every
block) and `edge` (the edge-degree embedding, once per encoder). A replacement is a plain Python
function with the slot's signature that returns the same tensor. Try it without touching the
package:

    python -m shepherd.fast_inference.tune check   -i tune_inputs_mosesaq_bs96.pt \
        --impl attn=examples/kernel_tuning/custom_kernel_template.py:attention
    python -m shepherd.fast_inference.tune profile -i tune_inputs_mosesaq_bs96.pt \
        --impl attn=examples/kernel_tuning/custom_kernel_template.py:attention
    python -m shepherd.fast_inference.tune bench --ref \
        --impl attn=examples/kernel_tuning/custom_kernel_template.py:attention

`check` compares every call of your function with the shipped kernel on real captured inputs, and
the whole encoder with the reference model. `profile` times each Triton kernel your module
launches (any `@triton.jit` function defined at module level here is picked up).

Workflow
--------
1. Copy the kernel you want to change from `src/shepherd/fast_inference/attention_kernel.py`
   (lmax = 1, ShEPhERD-2) or `attention_kernel_l2.py` (lmax = 2, ShEPhERD-2 Max) into this file,
   together with its host function (`split_attention`, `fused_attention_l2`, ...).
2. Point the slot function below at your copy and run `check`: it should pass unchanged.
3. Change the kernel, re-run `check` and `profile` after every step.
4. To ship it, move the code into the package and make the dispatch function (`attention`,
   `edge_degree`, `fused_attention_l2` or `fused_edge_degree_l2`) select it, for example by
   compute capability as `_split_tile` does.

Import the shipped functions you build on *by name*, as below. The tool patches the slot
attribute directly (`encoder.attention` / `encoder.edge_degree` for lmax = 1, and
`attention_kernel_l2.fused_attention_l2` / `fused_edge_degree_l2` for lmax = 2), so calling a
slot through its patched module attribute (for example `attention_kernel_l2.fused_attention_l2(...)`)
would recurse into your replacement. Importing by name captures the original function first.

Inputs (lmax = 1)
-----------------
pw      PackedAttentionWeights / PackedEdgeDegreeWeights: the layer's weights in kernel layout
x       (N, 4, C) fp32 node features (l = 0 and l = 1 coefficients)
e0      (E,) edge distance when the kernel evaluates the RBF itself (`pw.RBF_OFF` is set), else
        (E, R_REAL) RBF features
src     (E,) int32 source node of each edge; edges are sorted by destination
rowptr  (N + 1,) int32 CSR offsets: the edges of node i are rowptr[i]:rowptr[i + 1]
wig, wiginv  (E, 16) per-edge 4 x 4 Wigner matrices (rotation into / out of the edge frame)
env     (E,) envelope weight of each edge
dst     (E,) int32 destination node of each edge
returns attn: (N, 4, HV) before the output projection; edge: (N, 4, C)

Inputs (lmax = 2)
-----------------
As above with 9 coefficients per node, wig (E, 9, 9) (its inverse is its transpose), e0 always
(E, R_REAL), and rowptr counting live edges only: edges with env == 0 are sorted to the end and
must be skipped (rowptr[N] is the live-edge count; read it on the device to avoid a host sync).
returns attn: (N, 9, HV); edge: (N, 9, C)
"""
from __future__ import annotations

from shepherd.fast_inference.attention_kernel import split_attention, split_edge_degree
from shepherd.fast_inference.attention_kernel_l2 import fused_attention_l2, fused_edge_degree_l2  # noqa: F401


# ---- lmax = 1 (ShEPhERD-2) ------------------------------------------------------------------

def attention(pw, x, e0, src, rowptr, wig, wiginv, env, dst=None):
    """Example: the shipped split kernels with one fixed launch configuration.

    (BM_msg, warps_msg, BM_so2, warps_so2, BLOCK_E_agg, warps_agg, chunk_edges). Replace the body
    with your own kernel launches.
    """
    return split_attention(pw, x, e0, src, rowptr, wig, wiginv, env, dst=dst,
                           tile=(32, 4, 64, 4, 16, 2, 1 << 18))


def edge_degree(pw, x_input, e0, src, rowptr, wiginv, env, dst=None):
    return split_edge_degree(pw, x_input, e0, src, rowptr, wiginv, env, dst=dst)


# ---- lmax = 2 (ShEPhERD-2 Max) --------------------------------------------------------------

def attention_l2(pw, x, e0, src, dst, rowptr, wig, env):
    return fused_attention_l2(pw, x, e0, src, dst, rowptr, wig, env)


def edge_degree_l2(pw, x_input, e0, src, dst, rowptr, wig, env):
    return fused_edge_degree_l2(pw, x_input, e0, src, dst, rowptr, wig, env)
