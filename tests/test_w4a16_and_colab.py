"""Plan v2 tests: W4A16 (int4), W8A16 embed/lm_head, TP=1 Pallas/MTP/AOT/SnapStore, TPU lowering, and Colab."""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
import os
import re
import struct
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from engine import aot
from engine.aot import AOTDiskCache, engine_context
from engine.config import Cfg
from engine.engine import DeviceSampler, Qwen38Engine, delete_cache, make_mesh
from engine.model import (
    dot_t,
    forward_backbone_single_device,
    full_attn_attend_row,
    init_kv_cache,
    init_superblock_caches,
    update_kv_cache,
)
from engine.mtp import embed_lookup
from engine.quant8 import (
    count_bytes,
    expand_specs,
    is_q4,
    is_q8,
    linear,
    quantize_host_1d,
    quantize_host_w4,
    quantize_tree_host,
)
from engine.scheduler import SnapStore, free_gb_chip0
from engine.weights import SafeTensorsMmap, init_random_params, load_weights, param_specs

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_colab_module() -> Any:
    """Import `colab/serve_colab.py` without creating `colab/__init__.py`."""
    path = REPO_ROOT / "colab" / "serve_colab.py"
    spec = importlib.util.spec_from_file_location("_qwen38_serve_colab", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_qwen38_serve_colab"] = mod
    spec.loader.exec_module(mod)
    return mod


serve_colab = _load_colab_module()

_DTYPE_TO_ST = {
    np.dtype(ml_dtypes.bfloat16): "BF16",
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int32): "I32",
    np.dtype(np.int8): "I8",
}


def _mini_w4_cfg(**overrides: Any) -> Cfg:
    base: dict[str, Any] = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 256,
        "tie_word_embeddings": False,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "max_position_embeddings": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "partial_rotary_factor": 0.25,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "num_nextn_predict_layers": 1,
        "max_len": 128,
        "kv_block": 32,
        "snap_chunk": 32,
        "weight_dtype": "w4a16",
        "quant_group_size": 32,
        "quant_embed_lm_head": True,
        "quant_min_size": 0,
        "kv_dtype": "int8",
    }
    base.update(overrides)
    return Cfg(**base)


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        contig = np.ascontiguousarray(arr)
        raw = contig.tobytes()
        header[name] = {
            "dtype": _DTYPE_TO_ST[np.dtype(contig.dtype)],
            "shape": list(contig.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _build_hf_tensors_for_cfg(cfg: Cfg, *, include_visual: bool = False, seed: int = 17) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg.hidden_size
    inter = cfg.intermediate_size
    prefix = "model.language_model."

    def _bf16(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16)

    def _f32(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.1).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        f"{prefix}embed_tokens.weight": _bf16((cfg.vocab_size, d)),
        f"{prefix}norm.weight": _f32((d,)),
    }
    if not cfg.tie_word_embeddings:
        tensors["lm_head.weight"] = _bf16((cfg.vocab_size, d))
    if include_visual:
        tensors["model.visual.patch_embed.proj.weight"] = _bf16((16, 3, 2, 2))
        tensors["model.visual.blocks.0.norm1.weight"] = _f32((16,))

    for i in range(cfg.num_hidden_layers):
        lp = f"{prefix}layers.{i}."
        tensors[f"{lp}input_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}post_attention_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}mlp.gate_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.up_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.down_proj.weight"] = _bf16((d, inter))
        if cfg.is_full_layer(i):
            sa = f"{lp}self_attn."
            tensors[f"{sa}q_proj.weight"] = _bf16((2 * cfg.full_q_dim, d))
            tensors[f"{sa}k_proj.weight"] = _bf16((cfg.full_kv_dim, d))
            tensors[f"{sa}v_proj.weight"] = _bf16((cfg.full_kv_dim, d))
            tensors[f"{sa}o_proj.weight"] = _bf16((d, cfg.full_q_dim))
            tensors[f"{sa}q_norm.weight"] = _f32((cfg.head_dim,))
            tensors[f"{sa}k_norm.weight"] = _f32((cfg.head_dim,))
        else:
            la = f"{lp}linear_attn."
            tensors[f"{la}in_proj_qkv.weight"] = _bf16((cfg.gdn_qkv_dim, d))
            tensors[f"{la}conv1d.weight"] = _bf16((cfg.gdn_qkv_dim, 1, cfg.linear_conv_kernel_dim))
            tensors[f"{la}in_proj_z.weight"] = _bf16((cfg.gdn_v_dim, d))
            tensors[f"{la}in_proj_b.weight"] = _bf16((cfg.linear_num_value_heads, d))
            tensors[f"{la}in_proj_a.weight"] = _bf16((cfg.linear_num_value_heads, d))
            tensors[f"{la}A_log"] = _f32((cfg.linear_num_value_heads,))
            tensors[f"{la}dt_bias"] = _f32((cfg.linear_num_value_heads,))
            tensors[f"{la}norm.weight"] = (1.0 + _f32((cfg.linear_value_head_dim,))).astype(np.float32)
            tensors[f"{la}out_proj.weight"] = _bf16((d, cfg.gdn_v_dim))

    if cfg.num_nextn_predict_layers > 0:
        tensors["mtp.pre_fc_norm_embedding.weight"] = _f32((d,))
        tensors["mtp.pre_fc_norm_hidden.weight"] = _f32((d,))
        tensors["mtp.fc.weight"] = _bf16((d, 2 * d))
        tensors["mtp.norm.weight"] = _f32((d,))
        lp = "mtp.layers.0."
        tensors[f"{lp}input_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}post_attention_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}self_attn.q_proj.weight"] = _bf16((2 * cfg.full_q_dim, d))
        tensors[f"{lp}self_attn.k_proj.weight"] = _bf16((cfg.full_kv_dim, d))
        tensors[f"{lp}self_attn.v_proj.weight"] = _bf16((cfg.full_kv_dim, d))
        tensors[f"{lp}self_attn.o_proj.weight"] = _bf16((d, cfg.full_q_dim))
        tensors[f"{lp}self_attn.q_norm.weight"] = _f32((cfg.head_dim,))
        tensors[f"{lp}self_attn.k_norm.weight"] = _f32((cfg.head_dim,))
        tensors[f"{lp}mlp.gate_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.up_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.down_proj.weight"] = _bf16((d, inter))
    return tensors


def _dense_causal_attention(
    q: np.ndarray, k_all: np.ndarray, v_all: np.ndarray, pos: int, valid_len: int
) -> np.ndarray:
    t_len, h_q, d_h = q.shape
    s_len, h_kv, _ = k_all.shape
    g_rep = h_q // h_kv
    k_rep = np.repeat(k_all, g_rep, axis=1)
    v_rep = np.repeat(v_all, g_rep, axis=1)
    end_pos = pos + valid_len
    out = np.zeros((t_len, h_q, d_h), dtype=np.float32)
    scale = d_h**-0.5
    for t in range(t_len):
        q_pos = pos + t
        if q_pos >= end_pos:
            continue
        k_lim = min(q_pos + 1, end_pos, s_len)
        scores = np.einsum("hd,shd->hs", q[t].astype(np.float32), k_rep[:k_lim].astype(np.float32)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        out[t] = np.einsum("hs,shd->hd", probs, v_rep[:k_lim].astype(np.float32))
    return out


def _prefill_streaming(eng: Qwen38Engine, cache: dict[str, Any], prompt: np.ndarray, piece: int = 32):
    pos = 0
    logits_last = None
    while pos < len(prompt):
        chunk = prompt[pos : pos + piece]
        bucket = np.zeros((piece,), dtype=np.int32)
        bucket[: len(chunk)] = chunk
        logits_last = eng.prefill_piece(cache, bucket, pos=pos, valid_len=len(chunk))
        pos += len(chunk)
    assert logits_last is not None
    return logits_last


def _gen_plain(eng: Qwen38Engine, prompt: np.ndarray, n_tokens: int, piece: int = 32) -> list[int]:
    c = eng.alloc_cache()
    s = DeviceSampler(0.0, 1.0, 0, seed=0)
    try:
        z0 = _prefill_streaming(eng, c, prompt, piece=piece)
        tok = eng.sample_first_token(z0, s)
        out = [tok]
        pos = len(prompt)
        while len(out) < n_tokens:
            tok = int(eng.decode_rows([c], [tok], [pos], s)[0])
            out.append(tok)
            pos += 1
        return out
    finally:
        delete_cache(c)


def _gen_mtp(eng: Qwen38Engine, prompt: np.ndarray, n_tokens: int, piece: int = 32) -> list[int]:
    c = eng.alloc_cache()
    s = DeviceSampler(0.0, 1.0, 0, seed=0)
    try:
        z0 = _prefill_streaming(eng, c, prompt, piece=piece)
        anchor = eng.sample_first_token(z0, s)
        out = [anchor]
        pos = len(prompt)
        dr, ca, q = eng.mtp_start(c, anchor, pos, s)
        while len(out) < n_tokens:
            a, bonus, dr_n, ca_n, q_n = eng.mtp_step(c, anchor, dr, ca, q, pos, s)
            out.extend(np.asarray(dr[0, :a], dtype=np.int32).tolist())
            out.append(bonus)
            pos += a + 1
            anchor = bonus
            dr, ca, q = dr_n, ca_n, q_n
        delete_cache((dr, ca, q))
        return out[:n_tokens]
    finally:
        delete_cache(c)


# ---------------------------------------------------------------------------
# 1. W4A16 Quantization, expand_specs (TP=1 & TP=8), and Cfg Validation
# ---------------------------------------------------------------------------


def test_w4a16_quantize_linear_and_chunked_host_1d() -> None:
    """Verify symmetric int4 [-7, 7], bf16 scales, linear() accuracy, and chunked W8A16 parity."""
    rng = np.random.default_rng(123)
    w = (rng.standard_normal((256, 96)).astype(np.float32) * 0.4)
    w[:, 0] = 0.0  # all-zero column stability
    w[:128, 1] = 0.0  # all-zero single group stability

    q4_pack = quantize_host_w4(w, group_size=128)
    assert is_q4(q4_pack) and not is_q8(q4_pack)
    assert q4_pack["q4"].dtype == np.dtype(ml_dtypes.int4)
    assert q4_pack["q4"].shape == (2, 128, 96)
    assert q4_pack["s4"].dtype == np.dtype(ml_dtypes.bfloat16)
    assert q4_pack["s4"].shape == (2, 96)
    q_int = q4_pack["q4"].astype(np.int8)
    assert int(np.min(q_int)) >= -7 and int(np.max(q_int)) <= 7
    assert np.all(np.isfinite(q4_pack["s4"].astype(np.float32)))

    x = jnp.asarray(rng.standard_normal((5, 256)).astype(np.float32), dtype=jnp.bfloat16)
    w_jax = {"q4": jnp.asarray(q4_pack["q4"]), "s4": jnp.asarray(q4_pack["s4"])}
    y_q4 = linear(x, w_jax)
    assert y_q4.dtype == jnp.bfloat16 and y_q4.shape == (5, 96)
    y_ref = jnp.matmul(x.astype(jnp.float32), jnp.asarray(w, dtype=jnp.float32))
    rel_err = float(jnp.linalg.norm(y_q4.astype(jnp.float32) - y_ref) / jnp.linalg.norm(y_ref))
    assert rel_err < 0.12, f"W4A16 rel_err too high: {rel_err:.4f}"

    # Verify linear() vs exact dequantized bf16 matmul matches tightly
    w_deq = (q4_pack["q4"].astype(np.float32) * q4_pack["s4"].astype(np.float32)[:, None, :]).reshape(256, 96)
    y_deq = jnp.matmul(x.astype(jnp.float32), jnp.asarray(w_deq, dtype=jnp.float32))
    deq_rel = float(jnp.linalg.norm(y_q4.astype(jnp.float32) - y_deq) / jnp.linalg.norm(y_deq))
    assert deq_rel < 1e-2

    # Invalid divisibility rejected
    with pytest.raises(ValueError, match="divisible"):
        quantize_host_w4(np.zeros((130, 32), dtype=np.float32), group_size=128)

    # Chunked quantize_host_1d (> 16384 rows) matches direct single-shot computation bit-exactly
    big_w = (rng.standard_normal((16384 + 19, 32)).astype(np.float32) * 0.2).astype(ml_dtypes.bfloat16)
    q_big_row = quantize_host_1d(big_w, axis=0)
    q_big_col = quantize_host_1d(big_w, axis=1)
    big_f32 = big_w.astype(np.float32)
    ref_s_row = np.maximum(np.max(np.abs(big_f32), axis=1), 1e-12) / 127.0
    ref_q_row = np.clip(np.rint(big_f32 / ref_s_row[:, None]), -127, 127).astype(np.int8)
    ref_s_col = np.maximum(np.max(np.abs(big_f32), axis=0), 1e-12) / 127.0
    ref_q_col = np.clip(np.rint(big_f32 / ref_s_col[None, :]), -127, 127).astype(np.int8)
    np.testing.assert_array_equal(q_big_row["s_row"], ref_s_row.astype(np.float32))
    np.testing.assert_array_equal(q_big_row["q"], ref_q_row)
    np.testing.assert_array_equal(q_big_col["s_col"], ref_s_col.astype(np.float32))
    np.testing.assert_array_equal(q_big_col["q"], ref_q_col)


def test_w4a16_expand_specs_tp1_tp8_and_cfg_validation() -> None:
    """Verify 3D PartitionSpec expansion for q4 in TP=1/TP=8 and Cfg mesh/group validation."""
    cfg_tp8 = _mini_w4_cfg(
        hidden_size=256,
        intermediate_size=256,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=16,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        quant_group_size=32,
    )
    # 256 / 32 = 8 groups -> divisible by TP=8 and TP=1
    cfg_tp8.validate_for_mesh(n_kv=4, n_rep=2)
    cfg_tp8.validate_for_mesh(n_kv=1, n_rep=1)

    # Reject invalid group_size values
    with pytest.raises(ValueError, match="multiple of 8"):
        _mini_w4_cfg(quant_group_size=12)
    with pytest.raises(ValueError, match="divisible"):
        _mini_w4_cfg(hidden_size=96, quant_group_size=128)

    # Reject row-sharded group count not divisible by TP=8
    cfg_bad_mesh = _mini_w4_cfg(intermediate_size=128, quant_group_size=32)  # 128 // 32 = 4 not div by 8
    with pytest.raises(ValueError, match="groups"):
        cfg_bad_mesh.validate_for_mesh(n_kv=4, n_rep=2)

    # Cfg.from_hf_config passes quant_group_size and quant_embed_lm_head cleanly
    hf_d = {
        "hidden_size": 128,
        "intermediate_size": 256,
        "vocab_size": 256,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
    }
    cfg_hf = Cfg.from_hf_config(
        hf_d, weight_dtype="w4a16", quant_group_size=64, quant_embed_lm_head=True, max_len=128
    )
    assert cfg_hf.weight_dtype == "w4a16"
    assert cfg_hf.quant_group_size == 64
    assert cfg_hf.quant_embed_lm_head is True

    # expand_specs for q4 across 2D, 1D, and replicated PartitionSpecs
    q4_node = quantize_host_w4(np.ones((64, 32), dtype=np.float32), group_size=32)
    assert expand_specs(q4_node, P(("kv", "rep"), None)) == {"q4": P(("kv", "rep"), None, None), "s4": P(("kv", "rep"), None)}
    assert expand_specs(q4_node, P(None, ("kv", "rep"))) == {"q4": P(None, None, ("kv", "rep")), "s4": P(None, ("kv", "rep"))}
    assert expand_specs(q4_node, P()) == {"q4": P(None, None, None), "s4": P(None, None)}
    assert expand_specs(q4_node, P("kv")) == {"q4": P("kv", None, None), "s4": P("kv", None)}

    # quantize_tree_host preserves W8A16 default and supports W4A16 + quant_embed_lm_head
    raw_tree = {
        "embed": np.ones((64, 64), dtype=ml_dtypes.bfloat16),
        "lm_head": np.ones((64, 64), dtype=ml_dtypes.bfloat16),
        "proj": np.ones((64, 32), dtype=ml_dtypes.bfloat16),
    }
    sp_tree = {"embed": P(("kv", "rep"), None), "lm_head": P(("kv", "rep"), None), "proj": P(None, ("kv", "rep"))}
    qt, qsp = quantize_tree_host(
        raw_tree, sp_tree, min_size=0, mode="w4a16", group_size=32, quant_embed_lm_head=True
    )
    assert is_q8(qt["embed"]) and "s_row" in qt["embed"]
    assert is_q8(qt["lm_head"]) and "s_row" in qt["lm_head"]
    assert is_q4(qt["proj"])
    assert qsp["proj"] == {"q4": P(None, None, ("kv", "rep")), "s4": P(None, ("kv", "rep"))}
    assert qsp["embed"] == {"q": P(("kv", "rep"), None), "s_row": P(("kv", "rep"),)}

    # TP=8 sharded placement with W4A16 succeeds cleanly when 8 devices exist
    if len(jax.devices()) >= 8:
        mesh8 = make_mesh(devices=jax.devices()[:8], shape=(4, 2))
        p8, s8 = init_random_params(cfg_tp8, seed=9, mesh=mesh8, has_mtp=True)
        assert is_q4(p8["blocks"][0]["full"]["o_proj"])
        assert s8["blocks"][0]["full"]["o_proj"]["q4"] == P(("kv", "rep"), None, None)
        assert is_q8(p8["embed"]) and s8["embed"]["s_row"] == P(("kv", "rep"),)
        delete_cache(p8)


# ---------------------------------------------------------------------------
# 2. P0-2 (exact int4 byte accounting) & P0-5 (SnapStore estimate_entry_bytes)
# ---------------------------------------------------------------------------


def test_p0_2_count_bytes_and_free_gb_chip0_exact_int4(monkeypatch: pytest.MonkeyPatch) -> None:
    """ml_dtypes.int4 / jnp.int4 must count as 0.5 B/elem (NOT 1.0 B/elem)."""
    n_elems = 4 * 128 * 64  # 32768 elements -> 16384 bytes packed
    q4_np = np.zeros((4, 128, 64), dtype=ml_dtypes.int4)
    s4_np = np.zeros((4, 64), dtype=ml_dtypes.bfloat16)  # 512 bytes
    assert count_bytes({"q4": q4_np, "s4": s4_np}) == n_elems // 2 + 512
    assert count_bytes(q4_np) == 16384  # half of q4_np.nbytes (32768)

    # Also test JAX array and odd element count
    q4_jnp = jnp.zeros((4, 128, 64), dtype=jnp.int4)
    assert count_bytes(q4_jnp) == 16384
    assert count_bytes(np.zeros((3,), dtype=ml_dtypes.int4)) == 2

    # Fake chip0 device reporting bytes_limit to test free_gb_chip0 exact accounting
    fake_dev = SimpleNamespace(memory_stats=lambda: {"bytes_limit": 100_000_000})
    fake_shard_int4 = SimpleNamespace(device=fake_dev, data=q4_jnp)
    fake_arr_int4 = SimpleNamespace(is_deleted=lambda: False, addressable_shards=[fake_shard_int4])
    monkeypatch.setattr(jax, "live_arrays", lambda: [fake_arr_int4])
    free_gb = free_gb_chip0(fake_dev)
    expected_gb = (100_000_000 - 16384) / 1e9
    assert abs(free_gb - expected_gb) < 1e-12, f"Expected {expected_gb}, got {free_gb} (2x overcount bug!)"


def test_p0_5_snapstore_estimate_entry_bytes_matches_actual_tp1(tmp_path: Path) -> None:
    """In TP=1 with h_kv_local=4, estimate_entry_bytes() must equal exact host entry nbytes."""
    mesh = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    cfg = _mini_w4_cfg(num_key_value_heads=4, num_attention_heads=8, kv_dtype="int8")
    params, specs = init_random_params(cfg, seed=11, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=64, n_cand_draft=32, topk_chunk_size=64)
    assert eng.loc.h_kv_local == 4

    store = SnapStore(eng, max_bytes=16 * 1024 * 1024)
    c = eng.alloc_cache()
    try:
        pos = 45
        p_arr = np.arange(1, pos + 1, dtype=np.int32)
        _prefill_streaming(eng, c, p_arr, piece=32)
        est = store.estimate_entry_bytes(pos)
        entry = store.park(p_arr.tolist(), c, pos=pos)
        assert entry is not None
        actual = entry.nbytes
        assert actual == est, f"P0-5 mismatch: estimate={est}, actual={actual}"
    finally:
        delete_cache(c)
        delete_cache(params)


# ---------------------------------------------------------------------------
# 3. P0-6 (W8A16 embed/lm_head bf16 activations & fp32 logits, tied & untied)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tied", [False, True])
def test_p0_6_quant_embed_lm_head_bf16_activations_and_fp32_logits(tied: bool, tmp_path: Path) -> None:
    """W8A16 axis=0 s_row embed/lm_head keeps activations bf16 and lm_head dot_t fp32."""
    cfg = _mini_w4_cfg(tie_word_embeddings=tied, quant_embed_lm_head=True)
    mesh = make_mesh(devices=jax.devices()[:1], shape=(1, 1))

    # 1. init_random_params
    params, specs = init_random_params(cfg, seed=31, mesh=mesh, has_mtp=True)
    assert is_q8(params["embed"]) and "s_row" in params["embed"]
    assert is_q8(params["lm_head"]) and "s_row" in params["lm_head"]
    assert specs["embed"] == {"q": P(("kv", "rep"), None), "s_row": P(("kv", "rep"),)}
    assert specs["lm_head"] == {"q": P(("kv", "rep"), None), "s_row": P(("kv", "rep"),)}
    if tied:
        assert params["lm_head"] is params["embed"]

    # 2. embed_lookup returns strictly bfloat16 (NOT float32!) inside shard_map
    toks = jnp.array([0, 3, 17, 255], dtype=jnp.int32)
    emb_fn = jax.shard_map(
        embed_lookup,
        mesh=mesh,
        in_specs=(P(), specs["embed"]),
        out_specs=P(),
        check_vma=False,
    )
    emb_out = emb_fn(toks, params["embed"])
    assert emb_out.dtype == jnp.bfloat16, f"embed_lookup returned {emb_out.dtype}, expected bfloat16"
    emb_ref = (
        jnp.take(params["embed"]["q"], toks, axis=0).astype(jnp.float32)
        * jnp.take(params["embed"]["s_row"], toks, axis=0)[..., None]
    ).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(emb_out), np.asarray(emb_ref))

    # 3. dot_t on quantized lm_head returns exact float32 logits
    x_bf16 = jnp.ones((3, cfg.hidden_size), dtype=jnp.bfloat16) * 0.1
    logits_q8 = dot_t(x_bf16, params["lm_head"])
    assert logits_q8.dtype == jnp.float32, f"dot_t returned {logits_q8.dtype}, expected float32"
    ref_logits = (
        jnp.matmul(x_bf16.astype(jnp.float32), params["lm_head"]["q"].astype(jnp.float32).T)
        * params["lm_head"]["s_row"].astype(jnp.float32)[None, :]
    )
    np.testing.assert_allclose(np.asarray(logits_q8), np.asarray(ref_logits), rtol=2e-2, atol=2e-2)

    # 4. forward_backbone_single_device returns bf16 hidden states and fp32 logits
    loc = cfg.local(n_kv=1, n_rep=1)
    kv_c, gdn_c = init_superblock_caches(loc, dtype=jnp.bfloat16)
    logits, h_out, _, _ = forward_backbone_single_device(
        toks, params, [kv_c], [gdn_c], pos=0, valid_len=4, loc=loc, mode="chunked"
    )
    assert h_out.dtype == jnp.bfloat16, f"h_out promoted to {h_out.dtype}!"
    assert logits.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(logits))
    delete_cache(params)

    # 5. load_weights path from SafeTensors matches tied/untied expectations
    model_dir = tmp_path / f"ckpt_tied_{tied}"
    model_dir.mkdir()
    _write_safetensors(model_dir / "model.safetensors", _build_hf_tensors_for_cfg(cfg, seed=55))
    lp, ls = load_weights(model_dir, cfg, mesh=mesh, load_mtp=True)
    assert is_q8(lp["embed"]) and "s_row" in lp["embed"]
    assert is_q8(lp["lm_head"]) and "s_row" in lp["lm_head"]
    assert ls["lm_head"] == {"q": P(("kv", "rep"), None), "s_row": P(("kv", "rep"),)}
    if tied:
        assert lp["lm_head"] is lp["embed"]
    delete_cache(lp)


# ---------------------------------------------------------------------------
# 4. P0-7 (SafeTensorsMmap skips missing vision-only shards)
# ---------------------------------------------------------------------------


def test_p0_7_safetensors_mmap_skips_missing_vision_only_shards(tmp_path: Path) -> None:
    """Missing shard referenced solely by model.visual.* is skipped; missing text shard raises."""
    cfg = _mini_w4_cfg()
    tensors = _build_hf_tensors_for_cfg(cfg, include_visual=True, seed=21)
    text_tensors = {k: v for k, v in tensors.items() if not k.startswith("model.visual.")}
    visual_tensors = {k: v for k, v in tensors.items() if k.startswith("model.visual.")}

    ok_dir = tmp_path / "vision_missing_ok"
    ok_dir.mkdir()
    _write_safetensors(ok_dir / "model-00001-of-00002.safetensors", text_tensors)
    # Intentionally do NOT write model-00002-of-00002.safetensors (vision-only)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in text_tensors}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in visual_tensors})
    (ok_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    with SafeTensorsMmap(ok_dir) as reader:
        assert "model.language_model.embed_tokens.weight" in reader.keys()
        assert not any(k.startswith("model.visual.") for k in reader.keys())
    mesh = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    params, _ = load_weights(ok_dir, cfg, mesh=mesh, load_mtp=True)
    delete_cache(params)

    # Now make a missing shard referenced by a text key -> MUST raise FileNotFoundError
    bad_dir = tmp_path / "text_missing_fail"
    bad_dir.mkdir()
    _write_safetensors(bad_dir / "model-00001-of-00002.safetensors", text_tensors)
    bad_map = dict(weight_map)
    bad_map["model.language_model.norm.weight"] = "model-00002-of-00002.safetensors"
    (bad_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": bad_map}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="model-00002-of-00002"):
        SafeTensorsMmap(bad_dir)


# ---------------------------------------------------------------------------
# 5. P1-1 (h_kv_local=4 int8 strictly 1D ks/vs) & P1-4 (_libtpu_version)
# ---------------------------------------------------------------------------


def test_p1_1_hkv4_int8_1d_kv_cache_and_snapshot_restore_exact() -> None:
    """Verify h_kv_local=4 int8 keeps ks/vs strictly 1D across update, attend, snapshot, restore."""
    cfg = _mini_w4_cfg(num_key_value_heads=4, num_attention_heads=8, kv_dtype="int8", max_len=128, snap_chunk=32)
    loc = cfg.local(n_kv=1, n_rep=1)
    assert loc.h_kv_local == 4

    rng = np.random.default_rng(88)
    k_pre = rng.standard_normal((50, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v_pre = rng.standard_normal((50, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    q_pre = rng.standard_normal((50, loc.h_q_local, loc.head_dim)).astype(np.float32)

    cache = init_kv_cache(loc, dtype=jnp.float32)
    cache = update_kv_cache(cache, jnp.asarray(k_pre), jnp.asarray(v_pre), pos=0, valid_len=50, kv_dtype="int8")
    assert cache["ks"].ndim == 1 and cache["ks"].shape == (4 * loc.max_len,)
    assert cache["vs"].ndim == 1 and cache["vs"].shape == (4 * loc.max_len,)

    out_pre = full_attn_attend_row(jnp.asarray(q_pre), cache, pos=0, valid_len=50, loc=loc)
    ref_pre = _dense_causal_attention(q_pre, k_pre, v_pre, pos=0, valid_len=50)
    np.testing.assert_allclose(np.asarray(out_pre), ref_pre, rtol=3e-2, atol=3e-2)

    # Incremental dynamic_update_slice decode at pos=50
    k_dec = rng.standard_normal((1, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v_dec = rng.standard_normal((1, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    q_dec = rng.standard_normal((1, loc.h_q_local, loc.head_dim)).astype(np.float32)
    cache = update_kv_cache(
        cache, jnp.asarray(k_dec), jnp.asarray(v_dec), pos=50, valid_len=1, kv_dtype="int8", use_dynamic_slice=True
    )
    assert cache["ks"].ndim == 1 and cache["vs"].ndim == 1
    out_dec = full_attn_attend_row(jnp.asarray(q_dec), cache, pos=50, valid_len=1, loc=loc)
    ref_dec = _dense_causal_attention(
        q_dec, np.concatenate([k_pre, k_dec], axis=0), np.concatenate([v_pre, v_dec], axis=0), pos=50, valid_len=1
    )
    np.testing.assert_allclose(np.asarray(out_dec), ref_dec, rtol=3e-2, atol=3e-2)

    # Verify engine snapshot_chunk / restore_chunk keep 1D ks/vs and restore bit-exactly
    mesh = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    params, specs = init_random_params(cfg, seed=12, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=64, n_cand_draft=32, topk_chunk_size=64)
    c1 = eng.alloc_cache()
    c2 = eng.alloc_cache()
    try:
        prompt = rng.integers(0, cfg.vocab_size, size=(40,), dtype=np.int32)
        _prefill_streaming(eng, c1, prompt, piece=32)
        sl0 = eng.snapshot_chunk(c1, 0)
        assert sl0[0]["ks"].ndim == 1 and sl0[0]["ks"].shape == (4 * 32,)
        assert sl0[0]["vs"].ndim == 1 and sl0[0]["vs"].shape == (4 * 32,)
        eng.restore_chunk(c2, sl0, 0)
        for idx in range(len(c1["kv"])):
            np.testing.assert_array_equal(
                np.asarray(c2["kv"][idx]["ks"]).reshape(4, loc.max_len)[:, :32],
                np.asarray(c1["kv"][idx]["ks"]).reshape(4, loc.max_len)[:, :32],
            )
            np.testing.assert_array_equal(
                np.asarray(c2["kv"][idx]["vs"]).reshape(4, loc.max_len)[:, :32],
                np.asarray(c1["kv"][idx]["vs"]).reshape(4, loc.max_len)[:, :32],
            )
            np.testing.assert_array_equal(
                np.asarray(c2["kv"][idx]["kv"])[:, :32, :],
                np.asarray(c1["kv"][idx]["kv"])[:, :32, :],
            )
        delete_cache(sl0)
    finally:
        delete_cache(c1)
        delete_cache(c2)
        delete_cache(params)


def test_p1_4_libtpu_version_fallback_to_nightly(monkeypatch: pytest.MonkeyPatch) -> None:
    def _nightly_only(pkg: str) -> str:
        if pkg == "libtpu-nightly":
            return "0.0.43.dev20261201"
        raise importlib.metadata.PackageNotFoundError(pkg)

    monkeypatch.setattr(importlib.metadata, "version", _nightly_only)
    assert aot._libtpu_version() == "0.0.43.dev20261201"

    def _none_installed(pkg: str) -> str:
        raise importlib.metadata.PackageNotFoundError(pkg)

    monkeypatch.setattr(importlib.metadata, "version", _none_installed)
    assert aot._libtpu_version() == "none"


# ---------------------------------------------------------------------------
# 6. End-to-End TP=1 Engine Parity (W4A16 + Q8 embed/lm_head + int8 KV + Pallas + MTP + SnapStore + AOT)
# ---------------------------------------------------------------------------


def test_e2e_tp1_w4a16_pallas_mtp_12_of_12_snapstore_and_aot(tmp_path: Path) -> None:
    """Full TP=1 engine gate: 12/12 MTP==decode, SnapStore park/restore, and AOTDiskCache round-trip."""
    pytest.importorskip("flatbuffers")
    mesh = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    cfg = _mini_w4_cfg(gdn_backend="pallas", gdn_rec_prec="f32", kv_dtype="int8")
    params, specs = init_random_params(cfg, seed=2026, mesh=mesh, has_mtp=True)

    # 1. Cold AOTDiskCache export
    exp_dir = tmp_path / "aot_tp1"
    holder: dict[str, Any] = {}
    logs: list[str] = []
    cache_cold = AOTDiskCache(
        write_dir=exp_dir,
        context=lambda: engine_context(holder["eng"]),
        log=logs.append,
        strict_single_signature=True,
    )
    eng = Qwen38Engine(
        cfg, params, specs, mesh, jit_wrapper=cache_cold.jit, n_cand_target=64, n_cand_draft=32, topk_chunk_size=64
    )
    holder["eng"] = eng

    # 12/12 greedy MTP == plain decode across L=1, L=piece, L=piece+1, and multi-chunk lengths
    rng = np.random.default_rng(404)
    lengths = [1, 2, 5, 9, 15, 23, 31, 32, 33, 40, 50, 65]
    ref_outputs: dict[int, list[int]] = {}
    for L in lengths:
        prompt = rng.integers(0, cfg.vocab_size, size=(L,), dtype=np.int32)
        plain = _gen_plain(eng, prompt, n_tokens=10, piece=32)
        mtp = _gen_mtp(eng, prompt, n_tokens=10, piece=32)
        assert mtp == plain, f"TP=1 W4A16 MTP divergence at L={L}: plain={plain} vs mtp={mtp}"
        ref_outputs[L] = plain

    # SnapStore park & restore reproduces exact greedy continuation
    store = SnapStore(eng, max_bytes=16 * 1024 * 1024)
    p33 = rng.integers(0, cfg.vocab_size, size=(33,), dtype=np.int32)
    expected_p33 = _gen_plain(eng, p33, n_tokens=6, piece=32)
    c_src = eng.alloc_cache()
    c_dst = None
    try:
        z_src = _prefill_streaming(eng, c_src, p33, piece=32)
        entry = store.park(p33.tolist(), c_src, pos=33)
        assert entry is not None
        assert entry.nbytes == store.estimate_entry_bytes(33)
        c_dst = store.restore(entry)
        # Verify restored continuation matches direct prefill
        s_g = DeviceSampler(0.0, 1.0, 0, seed=0)
        tok = eng.sample_first_token(z_src, s_g)
        restored_out = [tok]
        for step in range(5):
            tok = int(eng.decode_rows([c_dst], [tok], [33 + step], s_g)[0])
            restored_out.append(tok)
        assert restored_out == expected_p33
    finally:
        delete_cache(c_src)
        if c_dst is not None:
            delete_cache(c_dst)

    assert cache_cold.stats["failed"] == 0, (cache_cold.stats, logs)
    assert cache_cold.stats["traced"] == 0, (cache_cold.stats, logs)
    exported_files = list(exp_dir.glob(f"*{aot.EXT}"))
    assert len(exported_files) == cache_cold.stats["exported"] >= 10

    # 2. Warm read-only AOTDiskCache reload -> 0 traces, 0 exports, identical outputs
    cache_warm = AOTDiskCache(
        write_dir=None,
        read_dirs=[exp_dir],
        context=lambda: engine_context(holder["eng"]),
        log=logs.append,
        strict_single_signature=True,
    )
    eng_warm = Qwen38Engine(
        cfg, params, specs, mesh, jit_wrapper=cache_warm.jit, n_cand_target=64, n_cand_draft=32, topk_chunk_size=64
    )
    holder["eng"] = eng_warm
    prompt_check = np.random.default_rng(404).integers(0, cfg.vocab_size, size=(33,), dtype=np.int32)
    warm_plain = _gen_plain(eng_warm, prompt_check, n_tokens=10, piece=32)
    warm_mtp = _gen_mtp(eng_warm, prompt_check, n_tokens=10, piece=32)
    assert cache_warm.stats["traced"] == 0
    assert cache_warm.stats["exported"] == 0
    assert cache_warm.stats["failed"] == 0
    assert cache_warm.stats["loaded"] >= 10
    assert warm_plain == warm_mtp
    delete_cache(params)


# ---------------------------------------------------------------------------
# 7. Real MLIR TPU Lowering (W4A16 int4 + Pallas GDN interpret=False, hd_gdn=128)
# ---------------------------------------------------------------------------


def test_real_mlir_tpu_lowering_w4a16_and_pallas_gdn_hd128_tp1() -> None:
    """Lower full forward step (W4A16 int4 + Pallas Mosaic GDN hd_gdn=128 + W8A16 embed/lm_head) to TPU MLIR."""
    cfg = Cfg(
        hidden_size=128,
        intermediate_size=256,
        vocab_size=256,
        tie_word_embeddings=False,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        partial_rotary_factor=0.25,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_nextn_predict_layers=1,
        max_len=128,
        kv_block=32,
        snap_chunk=32,
        weight_dtype="w4a16",
        quant_group_size=128,
        quant_embed_lm_head=True,
        quant_min_size=0,
        kv_dtype="int8",
        gdn_backend="pallas",
        gdn_rec_prec="f32",
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    params, _ = init_random_params(cfg, seed=7, mesh=None, has_mtp=False)
    kv_c, gdn_c = init_superblock_caches(loc, dtype=jnp.bfloat16)

    def _step(toks, p, kv, gdn):
        logits, h, kv_n, gdn_n = forward_backbone_single_device(
            toks,
            p,
            kv,
            gdn,
            pos=jnp.int32(0),
            valid_len=jnp.int32(1),
            loc=loc,
            mode="recurrent",
            use_dynamic_slice=True,
            interpret=False,
        )
        return logits, h, kv_n, gdn_n

    toks_spec = jax.ShapeDtypeStruct((1,), jnp.int32)
    p_spec = jax.tree_util.tree_map(lambda a: None if a is None else jax.ShapeDtypeStruct(a.shape, a.dtype), params)
    kv_spec = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), [kv_c])
    gdn_spec = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), [gdn_c])

    exported = jax.export.export(jax.jit(_step), platforms=("tpu",))(toks_spec, p_spec, kv_spec, gdn_spec)
    mlir_text = exported.mlir_module()
    assert "i4" in mlir_text, "Expected lowered MLIR to contain int4 ('i4') W4A16 tensors"
    assert "tpu.custom_call" in mlir_text or "stablehlo.custom_call" in mlir_text
    assert len(exported.serialize()) > 0


# ---------------------------------------------------------------------------
# 8. Colab Runner (`colab/serve_colab.py`) & Notebook (`qwen38_colab_v6e1.ipynb`)
# ---------------------------------------------------------------------------


def test_colab_stdlib_only_imports_and_no_init_py() -> None:
    """`colab/__init__.py` must NOT exist and `colab/serve_colab.py` stays strictly stdlib-only."""
    assert not (REPO_ROOT / "colab" / "__init__.py").exists()
    script_path = REPO_ROOT / "colab" / "serve_colab.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    forbidden = {"jax", "numpy", "ml_dtypes", "torch", "transformers", "engine", "server", "huggingface_hub"}
    assert not (top_imports & forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"


def test_colab_check_hbm_feasibility_matrix() -> None:
    """Verify v6e-1 (33.55 GB) HBM feasibility matrix including 17-layer MTP KV accounting."""
    ok_262k_1, rep_262k_1 = serve_colab.check_hbm_feasibility(
        {"precision": "w4a16", "quant_embed_lm_head": True, "kv_dtype": "int8", "max_len": 262144, "sets": 1, "mtp": 3},
        usable_hbm_gb=33.55,
    )
    assert ok_262k_1 is True and rep_262k_1["total_gb"] < 33.55

    ok_131k_2, rep_131k_2 = serve_colab.check_hbm_feasibility(
        {"precision": "w4a16", "quant_embed_lm_head": True, "kv_dtype": "int8", "max_len": 131072, "sets": 2, "mtp": 3},
        usable_hbm_gb=33.55,
    )
    assert ok_131k_2 is True and rep_131k_2["total_gb"] < 33.55

    ok_262k_2, rep_262k_2 = serve_colab.check_hbm_feasibility(
        {"precision": "w4a16", "quant_embed_lm_head": True, "kv_dtype": "int8", "max_len": 262144, "sets": 2, "mtp": 3},
        usable_hbm_gb=33.55,
    )
    assert ok_262k_2 is False and rep_262k_2["recommendation"]

    ok_w8, _ = serve_colab.check_hbm_feasibility(
        {"precision": "w8a16", "quant_embed_lm_head": True, "kv_dtype": "int8", "max_len": 262144, "sets": 1, "mtp": 3},
        usable_hbm_gb=33.55,
    )
    assert ok_w8 is False

    # mtp=0 saves 1 full-attention KV layer + h_carry compared to mtp=3
    ok_no_mtp, rep_no_mtp = serve_colab.check_hbm_feasibility(
        {"precision": "w4a16", "quant_embed_lm_head": True, "kv_dtype": "int8", "max_len": 262144, "sets": 1, "mtp": 0},
        usable_hbm_gb=33.55,
    )
    assert ok_no_mtp is True and rep_no_mtp["kv_set_gb"] < rep_262k_1["kv_set_gb"]


def test_colab_detect_snap_host_gb_cgroup_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """detect_snap_host_gb takes min(MemAvailable, cgroup_avail) and warns on ~12 GB cgroup bug."""
    monkeypatch.setattr(serve_colab, "_probe_meminfo_avail_gb", lambda: 100.0)
    monkeypatch.setattr(serve_colab, "_probe_cgroup_avail_gb", lambda: (10.5, 12.0))
    gb, warns = serve_colab.detect_snap_host_gb()
    assert gb == 0.0
    assert any("12 GB" in w or "cgroup" in w for w in warns)

    monkeypatch.setattr(serve_colab, "_probe_meminfo_avail_gb", lambda: 80.0)
    monkeypatch.setattr(serve_colab, "_probe_cgroup_avail_gb", lambda: (60.0, 64.0))
    gb_ok, warns_ok = serve_colab.detect_snap_host_gb()
    assert gb_ok == round(min(24.0, 0.35 * 60.0), 2)
    assert warns_ok == []


def test_colab_download_weights_disk_guard_and_vision_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """download_weights_hf enforces disk space and excludes vision-only shards via index.json."""
    low_dest = tmp_path / "low_disk"
    monkeypatch.setattr(
        serve_colab.shutil, "disk_usage", lambda _p: SimpleNamespace(total=100, used=90, free=10 * 10**9)
    )
    with pytest.raises(RuntimeError, match="Insufficient free disk"):
        serve_colab.download_weights_hf("Qwen/Qwen3.8-27B", low_dest)

    # Sufficient disk: mock huggingface_hub and verify vision-only shard lands in ignore_patterns
    ok_dest = tmp_path / "ok_disk"
    monkeypatch.setattr(
        serve_colab.shutil, "disk_usage", lambda _p: SimpleNamespace(total=200 * 10**9, used=0, free=150 * 10**9)
    )
    index_obj = {
        "weight_map": {
            "model.language_model.norm.weight": "model-00001-of-00003.safetensors",
            "model.visual.blocks.0.norm1.weight": "model-00002-of-00003.safetensors",
            "model.language_model.embed_tokens.weight": "model-00003-of-00003.safetensors",
            "model.visual.patch_embed.proj.weight": "model-00003-of-00003.safetensors",  # mixed -> MUST keep!
        }
    }
    captured_ignore: list[str] = []

    def _fake_hf_hub_download(**kwargs: Any) -> str:
        p = Path(kwargs["local_dir"]) / kwargs["filename"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(index_obj), encoding="utf-8")
        return str(p)

    def _fake_snapshot_download(**kwargs: Any) -> str:
        captured_ignore.extend(kwargs.get("ignore_patterns") or [])
        d = Path(kwargs["local_dir"])
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model-00001-of-00003.safetensors").write_bytes(b"ok")
        (d / "model-00003-of-00003.safetensors").write_bytes(b"ok")
        return str(d)

    fake_hf = SimpleNamespace(hf_hub_download=_fake_hf_hub_download, snapshot_download=_fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    serve_colab.download_weights_hf("Qwen/Qwen3.8-27B", ok_dest)
    assert "model-00002-of-00003.safetensors" in captured_ignore
    assert "model-00001-of-00003.safetensors" not in captured_ignore
    assert "model-00003-of-00003.safetensors" not in captured_ignore


def test_colab_cli_parser_and_drive_cache_tar(tmp_path: Path) -> None:
    parser = serve_colab.build_parser()
    args_check = parser.parse_args(["--check-tpu", "--allow-cpu"])
    assert args_check.check_tpu is True and args_check.allow_cpu is True

    cfg_262k = serve_colab.resolve_cfg(parser.parse_args(["--preset", "full-262k"]))
    assert cfg_262k["max_len"] == 262144 and cfg_262k["streams"] == 1 and cfg_262k["sets"] == 1
    assert cfg_262k["n_cand_target"] == 512 and cfg_262k["quant_embed_lm_head"] is True

    cfg_dual = serve_colab.resolve_cfg(parser.parse_args(["--preset", "dual-131k"]))
    assert cfg_dual["max_len"] == 131072 and cfg_dual["streams"] == 2 and cfg_dual["sets"] == 2

    # Atomic save + safe restore
    src_cache = tmp_path / "src_cache"
    (src_cache / "exported").mkdir(parents=True)
    (src_cache / "exported" / "prog.jaxexp").write_bytes(b"payload")
    tar_path = tmp_path / "drive" / "cache.tar.gz"
    sz = serve_colab.save_drive_cache_tar(src_cache, tar_path)
    assert sz > 0 and tar_path.is_file()

    dst_cache = tmp_path / "dst_cache"
    assert serve_colab.restore_drive_cache_tar(tar_path, dst_cache) is True
    assert (dst_cache / "exported" / "prog.jaxexp").read_bytes() == b"payload"

    # Malicious traversal tar rejected
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = 4
        import io

        tf.addfile(ti, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="Unsafe tar member path"):
        serve_colab.restore_drive_cache_tar(evil_tar, tmp_path / "dst_evil")


def test_colab_notebook_valid_json_no_kernel_jax_and_no_secrets() -> None:
    """Validate nbformat 4.x JSON, zero top-level `import jax`, `custom` preset guard, and zero secrets."""
    nb_path = REPO_ROOT / "colab" / "qwen38_colab_v6e1.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 4

    secret_patterns = [
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    ]
    found_subprocess_check = False
    found_custom_preset = False
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        for pat in secret_patterns:
            assert pat.search(src) is None, f"Potential hardcoded secret matched {pat.pattern}"
        if cell["cell_type"] != "code":
            continue
        assert re.search(r"^\s*(?:import\s+jax|from\s+jax\b)", src, flags=re.MULTILINE) is None, (
            "Colab notebook code cell directly imports jax at IPython kernel level (locks /dev/vfio/*)!"
        )
        if "--check-tpu" in src:
            found_subprocess_check = True
        if '"custom"' in src and "--max-len" in src:
            found_custom_preset = True

    assert found_subprocess_check, "Notebook must run --check-tpu via subprocess"
    assert found_custom_preset, "Notebook Cell 5 must guard --max-len/--streams behind preset == 'custom'"
