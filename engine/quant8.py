"""Per-channel W8A16 and group-wise W4A16 quantization with local linear() execution.

Avoids TPU 2D-scale VREG padding waste ([in, 1] / [1, out] -> 128x overhead) by storing:
- W8A16 column-parallel / unsharded weights: {"q": int8[in, out], "s_col": float32[out]}
- W8A16 row-parallel weights (sharded on axis 0): {"q": int8[in, out], "s_row": float32[in]}
- W4A16 group-wise weights (symmetric [-7, 7]): {"q4": int4[G, gsz, out], "s4": bfloat16[G, out]}

No global dequant_tree() is provided: linear() converts quantized weights to bfloat16 locally
right at the matmul boundary so XLA fuses int8/int4->bf16 casts directly in VMEM.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P

DEFAULT_MIN_SIZE = 1 << 20
DEFAULT_GROUP_SIZE = 128
_ROW_CHUNK_SIZE = 16384

# Keys always kept unquantized (bf16/fp32) for numerical accuracy or low-rank / small geometry.
SKIP_KEYS = frozenset(
    {
        "embed",
        "lm_head",
        "k_proj",
        "v_proj",
        "in_proj_ba",
        "conv1d",
        "A_log",
        "dt_bias",
        "ln1",
        "ln2",
    }
)

_EMBED_LM_HEAD_KEYS = frozenset({"embed", "lm_head"})
_Q8_COL_KEYS = frozenset({"q", "s_col"})
_Q8_ROW_KEYS = frozenset({"q", "s_row"})
_Q4_KEYS = frozenset({"q4", "s4"})
_INT4_NP_DTYPE = np.dtype(ml_dtypes.int4)
_ELIGIBLE_DTYPES = (
    np.dtype(np.float32),
    np.dtype(np.float16),
    np.dtype(ml_dtypes.bfloat16),
)


def is_q8(node: Any) -> bool:
    """Return True if node is a 1D-scaled W8A16 weight dictionary."""
    if not isinstance(node, dict):
        return False
    keys = node.keys()
    return keys == _Q8_COL_KEYS or keys == _Q8_ROW_KEYS


def is_q4(node: Any) -> bool:
    """Return True if node is a group-wise W4A16 weight dictionary."""
    if not isinstance(node, dict):
        return False
    return node.keys() == _Q4_KEYS


def eligible(key: str, arr: Any, spec: Any, min_size: int = DEFAULT_MIN_SIZE) -> bool:
    """Return True if a 2D weight tensor is eligible for W8A16/W4A16 quantization."""
    if key in SKIP_KEYS or "norm" in key.lower():
        return False
    if not isinstance(spec, P):
        return False
    if getattr(arr, "ndim", 0) != 2:
        return False
    if int(getattr(arr, "size", 0)) < min_size:
        return False
    dtype = np.dtype(arr.dtype)
    return dtype in _ELIGIBLE_DTYPES


def scale_axis(spec: P) -> int:
    """Determine scale axis from PartitionSpec: 0 (s_row) if axis 0 is sharded, else 1 (s_col)."""
    if len(spec) >= 1 and spec[0] is not None:
        return 0
    return 1


def scale_spec_1d(spec: P, axis: int) -> P:
    """Derive a safe 1D PartitionSpec from a 2D weight PartitionSpec (guards spec=P())."""
    ax_spec = spec[axis] if len(spec) > axis else None
    return P() if ax_spec is None else P(ax_spec)


def quantize_host_1d(w_np: np.ndarray, axis: int) -> dict[str, np.ndarray]:
    """Quantize a 2D NumPy weight [in, out] on host in fp32 using 1D absmax scales.

    Processes rows in chunks of up to 16384 rows to cap temporary host fp32 scratch memory
    (e.g., ~335 MB instead of ~16 GB for [248320, 5120] embed/lm_head matrices).

    Args:
        w_np: 2D array of shape (in_dim, out_dim).
        axis: Dimension along which the 1D scale lives:
            - axis=1 -> per-column scale s_col of shape (out_dim,)
            - axis=0 -> per-row scale s_row of shape (in_dim,)

    Returns:
        Dict {"q": int8[in, out], "s_col": float32[out]} or {"q": int8[in, out], "s_row": float32[in]}.
    """
    arr = np.asarray(w_np)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for W8A16 quantization, got shape {arr.shape}")
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (s_row) or 1 (s_col), got {axis}")

    in_dim, out_dim = arr.shape
    if axis == 0:
        q = np.empty((in_dim, out_dim), dtype=np.int8)
        scale = np.empty((in_dim,), dtype=np.float32)
        for r0 in range(0, in_dim, _ROW_CHUNK_SIZE):
            r1 = min(r0 + _ROW_CHUNK_SIZE, in_dim)
            chunk = arr[r0:r1].astype(np.float32, copy=False)
            amax = np.max(np.abs(chunk), axis=1)
            sc = (np.maximum(amax, 1e-12) / 127.0).astype(np.float32)
            q[r0:r1] = np.clip(np.rint(chunk / sc[:, None]), -127, 127).astype(np.int8)
            scale[r0:r1] = sc
        return {"q": q, "s_row": scale}

    if in_dim <= _ROW_CHUNK_SIZE:
        w32 = arr.astype(np.float32, copy=False)
        amax = np.max(np.abs(w32), axis=0)
        scale = (np.maximum(amax, 1e-12) / 127.0).astype(np.float32)
        q = np.clip(np.rint(w32 / scale[None, :]), -127, 127).astype(np.int8)
        return {"q": q, "s_col": scale}

    amax = np.zeros((out_dim,), dtype=np.float32)
    for r0 in range(0, in_dim, _ROW_CHUNK_SIZE):
        r1 = min(r0 + _ROW_CHUNK_SIZE, in_dim)
        chunk = arr[r0:r1].astype(np.float32, copy=False)
        np.maximum(amax, np.max(np.abs(chunk), axis=0), out=amax)
    scale = (np.maximum(amax, 1e-12) / 127.0).astype(np.float32)
    q = np.empty((in_dim, out_dim), dtype=np.int8)
    for r0 in range(0, in_dim, _ROW_CHUNK_SIZE):
        r1 = min(r0 + _ROW_CHUNK_SIZE, in_dim)
        chunk = arr[r0:r1].astype(np.float32, copy=False)
        q[r0:r1] = np.clip(np.rint(chunk / scale[None, :]), -127, 127).astype(np.int8)
    return {"q": q, "s_col": scale}


def quantize_host_w4(w_np: np.ndarray, group_size: int = DEFAULT_GROUP_SIZE) -> dict[str, np.ndarray]:
    """Quantize a 2D NumPy weight [in, out] on host using symmetric group-wise W4A16.

    Processes groups in chunks (<= 16384 rows per chunk) to avoid host RAM spikes.

    Args:
        w_np: 2D array of shape (in_dim, out_dim) with in_dim divisible by group_size.
        group_size: Number of input rows per quantization group (default 128).

    Returns:
        Dict {"q4": int4[G, group_size, out], "s4": bfloat16[G, out]} with q4 in [-7, 7].
    """
    arr = np.asarray(w_np)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for W4A16 quantization, got shape {arr.shape}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    in_dim, out_dim = arr.shape
    if in_dim % group_size != 0:
        raise ValueError(
            f"W4A16 input dimension ({in_dim}) must be divisible by group_size ({group_size})"
        )

    num_groups = in_dim // group_size
    q4 = np.empty((num_groups, group_size, out_dim), dtype=ml_dtypes.int4)
    s4 = np.empty((num_groups, out_dim), dtype=ml_dtypes.bfloat16)
    groups_per_chunk = max(1, _ROW_CHUNK_SIZE // group_size)

    for g0 in range(0, num_groups, groups_per_chunk):
        g1 = min(g0 + groups_per_chunk, num_groups)
        block = arr[g0 * group_size : g1 * group_size].astype(np.float32, copy=False)
        block = block.reshape(g1 - g0, group_size, out_dim)
        amax = np.max(np.abs(block), axis=1)
        scale = np.maximum(amax, 1e-12) / 7.0
        q4[g0:g1] = np.clip(np.rint(block / scale[:, None, :]), -7, 7).astype(ml_dtypes.int4)
        s4[g0:g1] = scale.astype(ml_dtypes.bfloat16)

    return {"q4": q4, "s4": s4}


def quantize_tree_host(
    tree: Any,
    spec_tree: Any,
    min_size: int = DEFAULT_MIN_SIZE,
    *,
    mode: str = "w8a16",
    group_size: int = DEFAULT_GROUP_SIZE,
    quant_embed_lm_head: bool = False,
) -> tuple[Any, Any]:
    """Recursively quantize eligible 2D leaves on host and return (quantized_tree, expanded_specs)."""
    if mode not in ("w8a16", "w4a16"):
        raise ValueError(f"Unsupported quantization mode {mode!r}; expected 'w8a16' or 'w4a16'")

    if isinstance(tree, dict) and isinstance(spec_tree, dict):
        out_p: dict[str, Any] = {}
        out_s: dict[str, Any] = {}
        for k, v in tree.items():
            sp = spec_tree[k]
            if v is None:
                out_p[k] = None
                out_s[k] = sp
            elif is_q8(v) or is_q4(v):
                out_p[k] = v
                out_s[k] = expand_specs(v, sp)
            elif isinstance(v, (dict, list, tuple)):
                out_p[k], out_s[k] = quantize_tree_host(
                    v,
                    sp,
                    min_size=min_size,
                    mode=mode,
                    group_size=group_size,
                    quant_embed_lm_head=quant_embed_lm_head,
                )
            elif (
                quant_embed_lm_head
                and k in _EMBED_LM_HEAD_KEYS
                and isinstance(sp, P)
                and getattr(v, "ndim", 0) == 2
                and np.dtype(v.dtype) in _ELIGIBLE_DTYPES
            ):
                if k == "lm_head" and "embed" in out_p and tree.get("embed") is v:
                    qnode = out_p["embed"]
                else:
                    qnode = quantize_host_1d(v, axis=0)
                out_p[k] = qnode
                out_s[k] = expand_specs(qnode, sp)
            elif eligible(k, v, sp, min_size=min_size):
                if mode == "w4a16":
                    qnode = quantize_host_w4(v, group_size=group_size)
                else:
                    qnode = quantize_host_1d(v, axis=scale_axis(sp))
                out_p[k] = qnode
                out_s[k] = expand_specs(qnode, sp)
            else:
                out_p[k] = v
                out_s[k] = sp
        return out_p, out_s

    if isinstance(tree, (list, tuple)) and isinstance(spec_tree, (list, tuple)):
        pairs = [
            quantize_tree_host(
                a,
                b,
                min_size=min_size,
                mode=mode,
                group_size=group_size,
                quant_embed_lm_head=quant_embed_lm_head,
            )
            for a, b in zip(tree, spec_tree, strict=True)
        ]
        seq_t = type(tree)
        spec_t = type(spec_tree)
        return seq_t(p for p, _ in pairs), spec_t(s for _, s in pairs)

    return tree, spec_tree


def expand_specs(tree: Any, spec_tree: Any) -> Any:
    """Expand PartitionSpecs for W8A16/W4A16 dict nodes while guarding spec=P() in TP=1."""
    if tree is None:
        return spec_tree
    if is_q4(tree):
        if isinstance(spec_tree, dict):
            return spec_tree
        if not isinstance(spec_tree, P):
            raise TypeError(f"Expected PartitionSpec for q4 leaf, got {type(spec_tree).__name__}")
        ax0 = spec_tree[0] if len(spec_tree) >= 1 else None
        ax1 = spec_tree[1] if len(spec_tree) >= 2 else None
        return {"q4": P(ax0, None, ax1), "s4": P(ax0, ax1)}
    if is_q8(tree):
        if isinstance(spec_tree, dict):
            return spec_tree
        if not isinstance(spec_tree, P):
            raise TypeError(f"Expected PartitionSpec for q8 leaf, got {type(spec_tree).__name__}")
        if "s_col" in tree:
            return {"q": spec_tree, "s_col": scale_spec_1d(spec_tree, axis=1)}
        return {"q": spec_tree, "s_row": scale_spec_1d(spec_tree, axis=0)}
    if isinstance(tree, dict) and isinstance(spec_tree, dict):
        return {k: expand_specs(tree[k], spec_tree[k]) for k in tree}
    if isinstance(tree, (list, tuple)) and isinstance(spec_tree, (list, tuple)):
        return type(spec_tree)(expand_specs(a, b) for a, b in zip(tree, spec_tree, strict=True))
    return spec_tree


def linear(x: jax.Array, w: jax.Array | dict[str, jax.Array]) -> jax.Array:
    """Compute x @ W supporting dense bf16/fp32, 1D-scaled W8A16, and group-wise W4A16 weights.

    Accumulates matmul in float32 and returns x.dtype without global tree dequantization.
    Casts activations to bfloat16 on quantized branches to avoid fp32 weight promotion in VMEM,
    and enforces Precision.HIGHEST when both dense operands are float32.
    """
    if isinstance(w, dict):
        if is_q4(w):
            q4 = w["q4"]
            g, gsz = q4.shape[0], q4.shape[1]
            x_g = x.astype(jnp.bfloat16).reshape(*x.shape[:-1], g, gsz)
            w_bf16 = q4.astype(jnp.bfloat16) * w["s4"].astype(jnp.bfloat16)[:, None, :]
            out = jnp.einsum("...gk,gko->...o", x_g, w_bf16, preferred_element_type=jnp.float32)
            return out.astype(x.dtype)
        q_bf16 = w["q"].astype(jnp.bfloat16)
        if "s_col" in w:
            out = jnp.matmul(x.astype(jnp.bfloat16), q_bf16, preferred_element_type=jnp.float32) * w["s_col"]
            return out.astype(x.dtype)
        x_scaled = (x.astype(jnp.float32) * w["s_row"]).astype(jnp.bfloat16)
        return jnp.matmul(x_scaled, q_bf16, preferred_element_type=jnp.float32).astype(x.dtype)
    if x.dtype != w.dtype:
        w = w.astype(x.dtype)
    prec = lax.Precision.HIGHEST if x.dtype == jnp.float32 else lax.Precision.DEFAULT
    return jnp.matmul(x, w, preferred_element_type=jnp.float32, precision=prec).astype(x.dtype)


def _array_nbytes(arr: Any) -> int:
    """Return exact logical byte size of a NumPy or JAX array, fixing sub-byte int4 (0.5 B/elem)."""
    dtype = getattr(arr, "dtype", None)
    if dtype is None:
        return 0
    if dtype == _INT4_NP_DTYPE or dtype == jnp.int4:
        return (int(arr.size) + 1) // 2
    return int(getattr(arr, "nbytes", 0))


def count_bytes(tree: Any) -> int:
    """Return total logical byte footprint of a parameter PyTree (NumPy or JAX)."""
    if tree is None:
        return 0
    if is_q4(tree):
        return _array_nbytes(tree["q4"]) + _array_nbytes(tree["s4"])
    if is_q8(tree):
        scale_key = "s_col" if "s_col" in tree else "s_row"
        return _array_nbytes(tree["q"]) + _array_nbytes(tree[scale_key])
    if isinstance(tree, dict):
        return sum(count_bytes(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(count_bytes(v) for v in tree)
    return _array_nbytes(tree)
