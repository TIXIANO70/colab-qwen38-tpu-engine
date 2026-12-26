#!/usr/bin/env python3
"""Google Colab TPU v6e-1 runner and benchmark CLI for colab-qwen38-tpu-engine.

Architecture notes:
1. Top-level imports are 100% Python stdlib — NEVER imports `jax`, `numpy`, `engine.*`,
   `server.*`, or `huggingface_hub` at module import time.
2. `--check-tpu` is designed to be invoked as a subprocess from Colab Cell 3 so the
   IPython kernel never opens or locks `/dev/vfio/*`.
3. Analytical HBM feasibility check runs BEFORE downloading weights or loading tensors
   into TPU HBM, failing fast with an actionable recommendation on infeasible configs.
4. AOT/XLA compilation caches always live on local SSD (`/tmp/qwen38_cache`), never
   directly on Google Drive FUSE. Optional `--drive-cache-tar` archives/restores cleanly.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import importlib.util
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TRYCLOUDFLARE_RE = re.compile(
    r"https://(?!api\.|update\.|www\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com(?![/\w.-])"
)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
MAX_CLOUDFLARED_BYTES = 128 * 1024 * 1024
MIN_DISK_FREE_BYTES = 65 * 10**9
MIN_V6E1_HBM_BYTES = 28 * 10**9
DEFAULT_V6E1_HBM_GB = 33.55  # 31.25 GiB ≈ 33.55 GB
_CGROUP_V1_UNLIMITED = 1 << 50

# Approximate Qwen/Qwen3.8-27B text-only weight footprints in decimal GB (total, before TP split).
_WEIGHT_FOOTPRINT_GB: dict[tuple[str, bool], float] = {
    ("bf16", False): 54.60,
    ("bf16", True): 54.60,
    ("w8a16", False): 30.10,
    ("w8a16", True): 30.10,
    ("w4a16", False): 18.21,
    ("w4a16", True): 15.63,
}

# Qwen3.8-27B structural constants used strictly for analytical pre-download HBM checks.
_FULL_LAYERS = 16
_GDN_LAYERS = 48
_FULL_KV_HEADS = 4
_FULL_HEAD_DIM = 256
_GDN_V_HEADS = 48
_GDN_QK_HEADS = 16
_GDN_HD = 128
_GDN_CONV_K = 4

PRESETS: dict[str, dict[str, Any]] = {
    "full-262k": {"max_len": 262144, "streams": 1, "sets": 1},
    "dual-131k": {"max_len": 131072, "streams": 2, "sets": 2},
}

DEFAULTS: dict[str, Any] = {
    "repo_id": "Qwen/Qwen3.8-27B",
    "weights_dir": "/tmp/qwen38_weights",
    "cache_dir": "/tmp/qwen38_cache",
    "drive_cache_tar": "",
    "precision": "w4a16",
    "quant_group_size": 128,
    "quant_embed_lm_head": True,
    "kv_dtype": "int8",
    "gdn_backend": "pallas",
    "gdn_chunk_prec": "highest",
    "gdn_rec_prec": "f32",
    "mtp": 3,
    "max_len": 262144,
    "streams": 1,
    "sets": 1,
    "n_cand_target": 512,
    "max_workers": 2,
    "prefill_buckets": [64, 128, 256, 512, 1024],
    "hbm_margin_gb": 1.50,
    "max_queue": 8,
    "max_wait_s": 90.0,
    "base_min": 512,
    "snap_min": 256,
    "keepalive_s": 15.0,
    "reasoning_effort_default": "xhigh",
    "think_budget_default": 0,
    "served_model_name": "qwen3.8-27b",
    "api_key": "",
    "port": 8000,
    "tunnel": True,
    "cloudflared_url": CLOUDFLARED_URL,
    "cloudflared_sha256": "",
    "allow_multi_chip": False,
    "allow_cpu": False,
}

BENCHMARK_PROMPT = (
    "You are a senior systems engineer. Write a clean, well-typed Python function "
    "`merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
    "that merges overlapping intervals in O(n log n) time, handles empty input, "
    "and includes a brief docstring and two edge-case assertions."
)

T0: float = time.time()


def log(*parts: Any) -> None:
    line = time.strftime("[%H:%M:%S] ") + " ".join(str(p) for p in parts)
    print(line, flush=True)


def elapsed_str(t0: float = T0) -> str:
    dt = max(0, int(time.time() - t0))
    return f"{dt // 60} min {dt % 60:02d} s"


# ---------------------------------------------------------------------------
# Analytical HBM Feasibility & Dynamic Host RAM / Cgroup Detection
# ---------------------------------------------------------------------------


def estimate_hbm_gb(
    precision: str,
    *,
    quant_embed_lm_head: bool = True,
    kv_dtype: str = "int8",
    max_len: int = 262144,
    sets: int = 1,
    mtp: int = 3,
    gdn_rec_prec: str = "f32",
    hbm_margin_gb: float = 1.50,
    tp_size: int = 1,
) -> dict[str, float]:
    """Estimate per-chip HBM footprint in decimal GB for Qwen/Qwen3.8-27B (text-only)."""
    prec = precision.strip().lower()
    if (prec, bool(quant_embed_lm_head)) not in _WEIGHT_FOOTPRINT_GB:
        raise ValueError(f"Unsupported precision={precision!r}")
    if kv_dtype not in ("bf16", "int8"):
        raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}")
    tp = max(1, int(tp_size))
    has_mtp = int(mtp) > 0

    weights_total_gb = _WEIGHT_FOOTPRINT_GB[(prec, bool(quant_embed_lm_head))]
    weights_gb = weights_total_gb / tp

    # Full attention KV cache (K + V) including the MTP layer when mtp > 0 (matches scheduler.estimate_kv_set_gb).
    n_kv_layers = _FULL_LAYERS + (1 if has_mtp else 0)
    elem_bytes = 1 if kv_dtype == "int8" else 2
    kv_heads_local = max(1, _FULL_KV_HEADS // min(tp, _FULL_KV_HEADS))
    full_kv_bytes = n_kv_layers * 2 * kv_heads_local * _FULL_HEAD_DIM * int(max_len) * elem_bytes
    scale_bytes = (
        n_kv_layers * 2 * kv_heads_local * int(max_len) * 4 if kv_dtype == "int8" else 0
    )

    # GDN recurrent + conv state (scales linearly with local value heads).
    rec_bytes = 4 if gdn_rec_prec == "f32" else 2
    gdn_v_local = max(1, _GDN_V_HEADS // tp)
    gdn_qk_local = max(1, _GDN_QK_HEADS // tp)
    gdn_state_bytes = _GDN_LAYERS * gdn_v_local * _GDN_HD * _GDN_HD * rec_bytes
    gdn_conv_bytes = _GDN_LAYERS * (2 * gdn_qk_local + gdn_v_local) * _GDN_HD * (_GDN_CONV_K - 1) * 2
    h_carry_bytes = (5120 * 2) if has_mtp else 0
    kv_set_gb = (full_kv_bytes + scale_bytes + gdn_state_bytes + gdn_conv_bytes + h_carry_bytes) / 1e9

    total_gb = weights_gb + int(sets) * kv_set_gb + float(hbm_margin_gb)
    return {
        "weights_gb": round(weights_gb, 2),
        "kv_set_gb": round(kv_set_gb, 2),
        "sets": int(sets),
        "n_kv_layers": n_kv_layers,
        "margin_gb": round(float(hbm_margin_gb), 2),
        "total_gb": round(total_gb, 2),
    }


def check_hbm_feasibility(
    cfg: Mapping[str, Any],
    *,
    usable_hbm_gb: float = DEFAULT_V6E1_HBM_GB,
    tp_size: int = 1,
) -> tuple[bool, dict[str, Any]]:
    """Fail-fast analytical HBM check BEFORE downloading weights or loading onto TPU."""
    est = estimate_hbm_gb(
        str(cfg["precision"]),
        quant_embed_lm_head=bool(cfg.get("quant_embed_lm_head", True)),
        kv_dtype=str(cfg["kv_dtype"]),
        max_len=int(cfg["max_len"]),
        sets=int(cfg["sets"]),
        mtp=int(cfg.get("mtp", 3)),
        gdn_rec_prec=str(cfg.get("gdn_rec_prec", "f32")),
        hbm_margin_gb=float(cfg.get("hbm_margin_gb", 1.50)),
        tp_size=tp_size,
    )
    ok = est["total_gb"] <= float(usable_hbm_gb)
    headroom_gb = round(float(usable_hbm_gb) - est["total_gb"], 2)
    recommendation = ""
    if not ok:
        if cfg["precision"] != "w4a16" or not cfg.get("quant_embed_lm_head", True):
            recommendation = (
                "Try --precision w4a16 --quant-embed-lm-head --kv-dtype int8 "
                "(~15.63 GB weights on TPU v6e-1)."
            )
        elif cfg["kv_dtype"] != "int8":
            recommendation = "Try --kv-dtype int8 to halve Full Attention KV cache memory."
        elif int(cfg["max_len"]) > 131072:
            recommendation = "Try --preset dual-131k or lower --max-len (e.g. 131072) / --sets 1."
        else:
            recommendation = "Reduce --sets or --max-len to fit within available TPU HBM."

    msg = (
        f"HBM check {'OK' if ok else 'EXCEEDED'}: "
        f"weights={est['weights_gb']:.2f} GB + {est['sets']}x kv={est['kv_set_gb']:.2f} GB "
        f"+ margin={est['margin_gb']:.2f} GB = {est['total_gb']:.2f} GB "
        f"(usable={usable_hbm_gb:.2f} GB, headroom={headroom_gb:+.2f} GB)"
    )
    if recommendation:
        msg = f"{msg}. Recommendation: {recommendation}"
    return ok, {
        **est,
        "usable_hbm_gb": round(float(usable_hbm_gb), 2),
        "headroom_gb": headroom_gb,
        "ok": ok,
        "recommendation": recommendation,
        "message": msg,
    }


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw or raw == "max":
            return None
        val = int(raw)
        return val if val >= 0 else None
    except OSError:
        return None
    except ValueError:
        return None


def _probe_meminfo_avail_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _probe_cgroup_avail_gb() -> tuple[float | None, float | None]:
    """Return `(avail_gb, limit_gb)` from cgroup v2 or v1, or `(None, None)` if unbounded."""
    # cgroup v2
    v2_max = _read_int_file(Path("/sys/fs/cgroup/memory.max"))
    if v2_max is not None and v2_max < _CGROUP_V1_UNLIMITED:
        v2_cur = _read_int_file(Path("/sys/fs/cgroup/memory.current")) or 0
        return max(0.0, (v2_max - v2_cur) / 1e9), v2_max / 1e9

    # cgroup v1 fallback
    v1_max = _read_int_file(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    if v1_max is not None and v1_max < _CGROUP_V1_UNLIMITED:
        v1_cur = _read_int_file(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")) or 0
        return max(0.0, (v1_max - v1_cur) / 1e9), v1_max / 1e9

    return None, None


def detect_snap_host_gb(*, override: float | None = None) -> tuple[float, list[str]]:
    """Safely cap `snap_host_gb` from `min(MemAvailable, cgroup_avail)` (P0-5)."""
    warnings: list[str] = []
    if override is not None:
        return max(0.0, float(override)), warnings

    mem_avail = _probe_meminfo_avail_gb()
    cg_avail, cg_limit = _probe_cgroup_avail_gb()
    candidates = [v for v in (mem_avail, cg_avail) if v is not None]
    if not candidates:
        return 0.0, ["Unable to probe host RAM; defaulting snap_host_gb=0.0 for safety."]

    avail_gb = min(candidates)
    if cg_limit is not None and cg_limit <= 16.0:
        warnings.append(
            f"Detected low cgroup memory limit ({cg_limit:.1f} GB). "
            "Colab may have hit the ~12 GB cgroup quota bug; SnapStore disabled (snap_host_gb=0.0)."
        )
    if avail_gb <= 20.0:
        if not warnings:
            warnings.append(
                f"Available host RAM is {avail_gb:.1f} GB (<= 20 GB); "
                "disabling SnapStore host RAM cache (snap_host_gb=0.0)."
            )
        return 0.0, warnings

    snap_gb = round(min(24.0, 0.35 * avail_gb), 2)
    return snap_gb, warnings


# ---------------------------------------------------------------------------
# TPU v6e-1 Pre-Flight Check (Safe to Run as Subprocess via --check-tpu)
# ---------------------------------------------------------------------------


def check_tpu(*, allow_multi_chip: bool = False, allow_cpu: bool = False) -> tuple[bool, dict[str, Any]]:
    """Verify JAX, TPU v6e-1 device geometry, Pallas Mosaic, and `ml_dtypes.int4`."""
    errors: list[str] = []
    info: dict[str, Any] = {
        "vfio_devices": sorted(str(p) for p in Path("/dev/vfio").glob("*")) if Path("/dev/vfio").is_dir() else [],
        "accel_devices": sorted(str(p) for p in Path("/dev").glob("accel*")),
        "tpu_library_path": os.environ.get("TPU_LIBRARY_PATH", ""),
    }

    try:
        import jax  # noqa: PLC0415

        info["jax_version"] = jax.__version__
    except Exception as exc:  # noqa: BLE001
        return False, {**info, "ok": False, "errors": [f"Failed to import jax: {exc}"]}

    try:
        devices = jax.devices()
    except Exception as exc:  # noqa: BLE001
        return False, {**info, "ok": False, "errors": [f"jax.devices() failed: {exc}"]}

    n_dev = len(devices)
    platform = devices[0].platform if devices else "none"
    if platform != "tpu":
        try:
            jax.devices("tpu")
        except Exception as exc:  # noqa: BLE001
            info["tpu_init_error"] = str(exc)[:400]
    device_kind = str(getattr(devices[0], "device_kind", "")) if devices else ""
    stats = (devices[0].memory_stats() or {}) if devices else {}
    bytes_limit = int(stats.get("bytes_limit", 0))

    info.update(
        {
            "num_devices": n_dev,
            "platform": platform,
            "device_kind": device_kind,
            "bytes_limit": bytes_limit,
            "hbm_gb": round(bytes_limit / 1e9, 2) if bytes_limit > 0 else 0.0,
        }
    )

    valid_counts = (1, 8) if allow_multi_chip else (1,)
    if n_dev not in valid_counts:
        errors.append(
            f"Expected {valid_counts} device(s), got {n_dev} "
            "(pass --allow-multi-chip for 8-chip TPU pods)."
        )
    if platform != "tpu" and not allow_cpu:
        errors.append(f"Expected platform='tpu', got {platform!r} (pass --allow-cpu for local tests).")
    if platform == "tpu":
        min_bytes = 15 * 10**9 if (allow_multi_chip and n_dev == 8) else MIN_V6E1_HBM_BYTES
        if bytes_limit < min_bytes:
            errors.append(
                f"Device HBM bytes_limit={bytes_limit / 1e9:.2f} GB < {min_bytes / 1e9:.2f} GB "
                "(TPU v6e-1 provides 31.25 GiB ≈ 33.55 GB)."
            )

    if not hasattr(jax, "shard_map"):
        errors.append("jax.shard_map is missing (upgrade jax[tpu] >= 0.7).")

    try:
        from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415

        if not hasattr(pltpu, "CompilerParams"):
            errors.append("jax.experimental.pallas.tpu.CompilerParams is missing.")
        else:
            info["pallas_tpu"] = True
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Failed to import jax.experimental.pallas.tpu: {exc}")

    try:
        import ml_dtypes  # noqa: PLC0415

        if not hasattr(ml_dtypes, "int4"):
            errors.append("ml_dtypes.int4 is missing (upgrade ml_dtypes).")
        else:
            info["ml_dtypes_version"] = getattr(ml_dtypes, "__version__", "unknown")
            info["int4_supported"] = True
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Failed to import ml_dtypes: {exc}")

    info["ok"] = len(errors) == 0
    info["errors"] = errors
    return info["ok"], info


# ---------------------------------------------------------------------------
# Smart Hugging Face Hub Downloader (Vision-Shard Skipping, P0-7)
# ---------------------------------------------------------------------------


def _find_vision_only_shards(index_data: Mapping[str, Any]) -> list[str]:
    """Return sorted shard filenames referenced exclusively by `model.visual.*` keys."""
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, Mapping):
        return []
    shard_has_text: dict[str, bool] = {}
    for key, shard in weight_map.items():
        shard_name = str(shard)
        is_visual = str(key).startswith("model.visual.")
        shard_has_text[shard_name] = shard_has_text.get(shard_name, False) or (not is_visual)
    return sorted(shard for shard, has_text in shard_has_text.items() if not has_text)


def _weights_complete(dest: Path) -> bool:
    if not (dest / "config.json").is_file():
        return False
    idx_file = dest / "model.safetensors.index.json"
    if idx_file.is_file():
        try:
            index_data = json.loads(idx_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, Mapping):
            return False
        vision_only = set(_find_vision_only_shards(index_data))
        required = {str(s) for s in weight_map.values()} - vision_only
        return bool(required) and all((dest / s).is_file() for s in required)
    return any(dest.glob("*.safetensors"))


def download_weights_hf(
    repo_id: str,
    dest: Path,
    *,
    token: str | None = None,
    min_free_bytes: int = MIN_DISK_FREE_BYTES,
) -> Path:
    """Download text-only checkpoint shards from Hugging Face Hub without `~/.cache` duplication."""
    if _weights_complete(dest):
        log(f"   weights already present at {dest}; skipping HF download")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(dest).free
    if free_bytes < min_free_bytes:
        raise RuntimeError(
            f"Insufficient free disk at {dest}: {free_bytes / 1e9:.1f} GB < "
            f"{min_free_bytes / 1e9:.1f} GB required before downloading {repo_id}."
        )

    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        log("   hf_transfer detected; enabled HF_HUB_ENABLE_HF_TRANSFER=1")

    hf_token = (token or os.environ.get("HF_TOKEN") or "").strip() or None

    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    ignore_patterns: list[str] = ["*.pt", "*.bin", "*.pth", "original/*", "*.md"]
    try:
        idx_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="model.safetensors.index.json",
                local_dir=str(dest),
                token=hf_token,
            )
        )
        index_data = json.loads(idx_path.read_text(encoding="utf-8"))
        vision_shards = _find_vision_only_shards(index_data)
        if vision_shards:
            ignore_patterns.extend(vision_shards)
            log(f"   skipping {len(vision_shards)} vision-only shard(s): {vision_shards}")
    except Exception as exc:  # noqa: BLE001
        log(f"   note: no model.safetensors.index.json pre-fetched ({type(exc).__name__}: {exc})")

    log(f"   downloading {repo_id} -> {dest} (free={free_bytes / 1e9:.1f} GB)")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        ignore_patterns=ignore_patterns,
        token=hf_token,
    )
    if not _weights_complete(dest):
        raise RuntimeError(f"Downloaded weights in {dest} appear incomplete for {repo_id}")
    return dest


# ---------------------------------------------------------------------------
# Local SSD Cache & Optional Google Drive Archive / Restore (P1-4)
# ---------------------------------------------------------------------------


def _validate_cache_tar_members(tf: tarfile.TarFile, dest_dir: Path) -> None:
    root = os.path.abspath(str(dest_dir))
    for member in tf.getmembers():
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"Unsafe tar member type in cache archive: {member.name!r}")
        if member.name.startswith("/") or ".." in Path(member.name).parts:
            raise ValueError(f"Unsafe tar member path in cache archive: {member.name!r}")
        target = os.path.abspath(os.path.join(root, member.name))
        if os.path.commonpath([root, target]) != root:
            raise ValueError(f"Tar member escapes cache directory: {member.name!r}")


def restore_drive_cache_tar(tar_path: Path, cache_dir: Path) -> bool:
    """Restore AOT/XLA cache tar archive from Drive into local SSD `cache_dir`."""
    if not tar_path.is_file():
        return False
    cache_dir.mkdir(parents=True, exist_ok=True)
    log(f"   restoring cache archive {tar_path} -> local SSD {cache_dir}")
    with tarfile.open(tar_path, mode="r:*") as tf:
        _validate_cache_tar_members(tf, cache_dir)
        if hasattr(tarfile, "data_filter"):
            tf.extractall(cache_dir, filter="data")
        else:
            tf.extractall(cache_dir)
    return True


def save_drive_cache_tar(cache_dir: Path, tar_path: Path) -> int:
    """Atomically archive local SSD `cache_dir` to Drive tar.gz (stages `.tmp` then `os.replace`)."""
    if not cache_dir.is_dir() or not any(cache_dir.iterdir()):
        log(f"   skipping empty cache archive for {cache_dir}")
        return 0
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.parent / f".{tar_path.name}.{secrets.token_hex(4)}.tmp"
    try:
        with tarfile.open(tmp, mode="w:gz") as tf:
            for item in sorted(cache_dir.iterdir()):
                tf.add(item, arcname=item.name)
        size = tmp.stat().st_size
        os.replace(tmp, tar_path)
        log(f"   saved cache archive {tar_path} ({size / 1e6:.1f} MB)")
        return size
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Hardened Cloudflared Downloader & Tunnel Manager
# ---------------------------------------------------------------------------


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTPS -> HTTP downgrade redirects when downloading external binaries."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(f"Refusing non-HTTPS redirect to {parsed.scheme!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_cloudflared_binary(path: Path, *, expected_sha256: str = "") -> bool:
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"\x7fELF":
                return False
        if expected_sha256 and sha256_file(path).lower() != expected_sha256.lower():
            log("   cloudflared SHA-256 mismatch; rejecting binary before execution")
            return False
        r = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=15)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def ensure_cloudflared(
    dest: Path,
    *,
    download_url: str = CLOUDFLARED_URL,
    expected_sha256: str = "",
) -> Path | None:
    """Download and verify `cloudflared` via HTTPS-only bounded stream (128 MiB cap, ELF check)."""
    if dest.is_file():
        if _verify_cloudflared_binary(dest, expected_sha256=expected_sha256):
            return dest
        dest.unlink(missing_ok=True)

    if urllib.parse.urlsplit(download_url).scheme.lower() != "https":
        log("   refusing non-HTTPS cloudflared download URL")
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".cloudflared.{secrets.token_hex(4)}.tmp"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
        total = 0
        with os.fdopen(fd, "wb") as out, opener.open(download_url, timeout=60) as resp:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_CLOUDFLARED_BYTES:
                    raise ValueError(f"cloudflared download exceeded {MAX_CLOUDFLARED_BYTES} bytes")
                out.write(chunk)
        os.chmod(tmp, 0o700)
        if not _verify_cloudflared_binary(tmp, expected_sha256=expected_sha256):
            tmp.unlink(missing_ok=True)
            log("   cloudflared download failed binary/integrity verification")
            return None
        os.replace(tmp, dest)
        log("   cloudflared downloaded and verified")
        return dest
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        log(f"   cloudflared download failed: {exc}")
        return None


class TunnelManager:
    """Thread-safe `cloudflared` quick-tunnel manager with HTTP/2 fallback & clean teardown."""

    def __init__(
        self,
        binary: Path,
        port: int,
        *,
        shutdown_ev: threading.Event | None = None,
        log_fn: Any = log,
    ) -> None:
        self.binary = binary
        self.port = int(port)
        self.log = log_fn
        self._shutdown_ev = shutdown_ev if shutdown_ev is not None else threading.Event()
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._closed = False
        self._proc: subprocess.Popen[str] | None = None
        self._recent_lines: collections.deque[str] = collections.deque(maxlen=200)
        self.url: str | None = None

    def _reap_proc(self, proc: subprocess.Popen[str]) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except ProcessLookupError:
            return
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                return

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self.url = None
        if proc is not None:
            self._reap_proc(proc)

    def stop(self) -> None:
        self._shutdown_ev.set()
        with self._lock:
            self._closed = True
            self._terminate_locked()

    def current_url(self) -> str | None:
        with self._lock:
            return self.url

    def is_alive(self) -> bool:
        with self._lock:
            return not self._closed and self._proc is not None and self._proc.poll() is None

    def _drain_stdout(self, proc: subprocess.Popen[str], ev: threading.Event, holder: list[str]) -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            while True:
                raw = pipe.readline(8192)
                if not raw:
                    break
                ln = raw.rstrip()
                self._recent_lines.append(ln)
                if not holder:
                    m = TRYCLOUDFLARE_RE.search(ln)
                    if m:
                        holder.append(m.group(0))
                        ev.set()
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def _attempt_once(self, idx: int, wait_s: float) -> tuple[subprocess.Popen[str] | None, str | None]:
        cmd = [str(self.binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"]
        if idx >= 1:
            cmd.extend(["--protocol", "http2"])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        found_ev = threading.Event()
        found_url: list[str] = []
        threading.Thread(target=self._drain_stdout, args=(proc, found_ev, found_url), daemon=True).start()

        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and not self._shutdown_ev.is_set():
            if found_ev.wait(timeout=0.5):
                if proc.poll() is None and found_url:
                    return proc, found_url[0]
                break
            if proc.poll() is not None:
                break

        self._reap_proc(proc)
        return None, None

    def start(self, *, attempts: int = 3, wait_s: float = 90.0) -> str | None:
        with self._start_lock:
            for idx in range(attempts):
                if self._closed or self._shutdown_ev.is_set():
                    return None
                proc, url = self._attempt_once(idx, wait_s)
                if proc is not None and url is not None:
                    with self._lock:
                        if self._closed or self._shutdown_ev.is_set():
                            self._reap_proc(proc)
                            return None
                        self._terminate_locked()
                        self._proc = proc
                        self.url = url
                    return url
                self.log(f"   tunnel attempt {idx + 1}/{attempts} failed; retrying")
        return None


# ---------------------------------------------------------------------------
# Engine / Server Runtime Helpers (All Heavy Imports Strictly Lazy)
# ---------------------------------------------------------------------------


def parse_eos_token_ids(weights_dir: Path, tok: Any) -> list[int]:
    """Collect EOS/stop token IDs polymorphically (`int | list[int]`) from HF configs + tokenizer."""
    ids: set[int] = set()
    for fname in ("generation_config.json", "config.json"):
        p = weights_dir / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        sources = [data] + ([data["text_config"]] if isinstance(data.get("text_config"), Mapping) else [])
        for src in sources:
            raw = src.get("eos_token_id")
            if isinstance(raw, int) and not isinstance(raw, bool):
                ids.add(raw)
            elif isinstance(raw, list):
                ids.update(item for item in raw if isinstance(item, int) and not isinstance(item, bool))
    for marker in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.token_to_id(marker)
        if tid is not None:
            ids.add(int(tid))
    return sorted(ids)


def _loopback_self_test(port: int, api_key: str, model_name: str) -> None:
    """Verify `/health`, 401 auth on `/v1/models`, OpenAI chat, and Anthropic messages on loopback."""
    base = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(f"{base}/health", timeout=30) as r:
        health = json.loads(r.read().decode("utf-8"))
        log(f"   self-test /health: status={health.get('status')} hbm_free_gb={health.get('hbm_free_gb')}")

    if api_key:
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=15):
                raise RuntimeError("Expected 401 on unauthenticated /v1/models")
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            if code != 401:
                raise RuntimeError(f"Expected 401 on /v1/models, got {code}") from e

    hdr_oa = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    req_oa = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "enable_thinking": False,
            }
        ).encode("utf-8"),
        headers=hdr_oa,
    )
    t_req = time.perf_counter()
    with urllib.request.urlopen(req_oa, timeout=300) as r:
        res_oa = json.loads(r.read().decode("utf-8"))
    dt = max(1e-3, time.perf_counter() - t_req)
    toks = int(res_oa.get("usage", {}).get("completion_tokens", 0))
    txt = str(res_oa["choices"][0]["message"].get("content", ""))[:80]
    log(f"   self-test openai: {txt!r} ({toks} tok in {dt:.2f}s)")

    hdr_an = {"Content-Type": "application/json", "x-api-key": api_key}
    req_an = urllib.request.Request(
        f"{base}/v1/messages",
        data=json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            }
        ).encode("utf-8"),
        headers=hdr_an,
    )
    with urllib.request.urlopen(req_an, timeout=300) as r:
        res_an = json.loads(r.read().decode("utf-8"))
    log(f"   self-test anthropic: stop_reason={res_an.get('stop_reason')} usage={res_an.get('usage')}")


def _print_ready_banner(cfg: Mapping[str, Any], endpoint: str, t0: float) -> None:
    model = str(cfg["served_model_name"])
    api_key = str(cfg["api_key"])
    max_len = int(cfg["max_len"])
    q_url = shlex.quote(endpoint)
    q_oa_url = shlex.quote(f"{endpoint}/v1")
    q_key = shlex.quote(api_key)
    q_model = shlex.quote(model)

    log("")
    log("#" * 72)
    log(f"#  READY — {model} live ({elapsed_str(t0)} since start)")
    log(f"#  ENDPOINT : {endpoint}")
    log(f"#  API KEY  : {api_key}")
    log("#")
    log("#  Claude Code:")
    log(
        f"#    ANTHROPIC_BASE_URL={q_url} ANTHROPIC_AUTH_TOKEN={q_key} "
        f"ANTHROPIC_MODEL={q_model} ANTHROPIC_SMALL_FAST_MODEL={q_model} "
        f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={max_len} claude"
    )
    log("#")
    log("#  OpenAI / Codex CLI:")
    log(f"#    OPENAI_BASE_URL={q_oa_url} OPENAI_API_KEY={q_key}")
    log("#" * 72)


def _setup_repo_path() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _configure_jax_cache(cache_dir: Path) -> tuple[Path, Path]:
    jax_cache_dir = cache_dir / "jax_cache"
    exported_dir = cache_dir / "exported"
    jax_cache_dir.mkdir(parents=True, exist_ok=True)
    exported_dir.mkdir(parents=True, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(jax_cache_dir)
    os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    return jax_cache_dir, exported_dir


def _build_model_cfg(cfg: Mapping[str, Any], weights_dir: Path, *, gdn_backend: str, has_mtp: bool) -> Any:
    from engine.config import Cfg  # noqa: PLC0415

    return Cfg.from_hf_config(
        weights_dir,
        weight_dtype=str(cfg["precision"]),
        quant_group_size=int(cfg["quant_group_size"]),
        quant_embed_lm_head=bool(cfg["quant_embed_lm_head"]),
        kv_dtype=str(cfg["kv_dtype"]),
        max_len=int(cfg["max_len"]),
        gdn_backend=gdn_backend,
        gdn_chunk_prec=str(cfg["gdn_chunk_prec"]),
        gdn_rec_prec=str(cfg["gdn_rec_prec"]),
        num_nextn_predict_layers=1 if has_mtp else 0,
    )


def _run_benchmark(cfg: Mapping[str, Any], weights_dir: Path, *, mesh_shape: tuple[int, int]) -> int:
    """Benchmark `pallas` vs `xla` and `mtp=0` vs `mtp=3` reusing already-loaded `params`/`specs`."""
    import jax  # noqa: PLC0415

    from engine.engine import Qwen38Engine, delete_cache, make_mesh  # noqa: PLC0415
    from engine.scheduler import MtpPolicy, Request, Scheduler, make_system_end_fn  # noqa: PLC0415
    from engine.weights import load_weights  # noqa: PLC0415
    from server.parsers import TokenizerAdapter  # noqa: PLC0415

    tok = TokenizerAdapter.from_file(weights_dir)
    stop_ids = parse_eos_token_ids(weights_dir, tok)
    prompt_ids = tok.encode_ids(BENCHMARK_PROMPT)
    if not prompt_ids:
        raise RuntimeError("Failed to tokenize benchmark prompt")
    log(f"   benchmark prompt length: {len(prompt_ids)} tokens")

    base_cfg = _build_model_cfg(cfg, weights_dir, gdn_backend=str(cfg["gdn_backend"]), has_mtp=True)
    mesh = make_mesh(shape=mesh_shape)
    t_load = time.perf_counter()
    params, specs = load_weights(
        weights_dir,
        base_cfg,
        mesh=mesh,
        max_workers=int(cfg["max_workers"]),
        load_mtp=True,
    )
    log(f"   loaded shared weights in {time.perf_counter() - t_load:.1f}s")

    has_mtp_weights = params.get("mtp") is not None
    variants = [
        ("pallas", 0),
        ("pallas", 3),
        ("xla", 0),
        ("xla", 3),
    ]
    max_new_tokens = 64
    results: list[dict[str, Any]] = []

    for backend, mtp_k in variants:
        if mtp_k > 0 and not has_mtp_weights:
            log(f"   skipping ({backend}, mtp={mtp_k}): checkpoint has no MTP head")
            continue

        var_cfg = _build_model_cfg(cfg, weights_dir, gdn_backend=backend, has_mtp=(mtp_k > 0))
        eng = Qwen38Engine(
            var_cfg,
            params,
            specs,
            mesh,
            n_cand_target=int(cfg["n_cand_target"]),
        )
        policy = MtpPolicy() if mtp_k > 0 else None
        sched = Scheduler(
            eng,
            stop_ids=stop_ids,
            max_streams=1,
            max_sets=1,
            max_queue=2,
            max_wait_s=60.0,
            hbm_margin_gb=float(cfg["hbm_margin_gb"]),
            prefill_buckets=tuple(int(b) for b in cfg["prefill_buckets"]),
            system_end=make_system_end_fn(tok.encode_ids, base_min=int(cfg["base_min"])),
            snap_host_gb=0.0,
            spec=policy,
            log=log,
        )

        # Warmup and run real generation through the Scheduler.
        t_warm = time.perf_counter()
        sched.warmup(batch_sizes=(1,), with_snapstore=False, calibrate_mtp=(mtp_k > 0))
        warm_s = time.perf_counter() - t_warm

        sched.start()
        try:
            t_gen = time.perf_counter()
            req = Request(prompt_ids, max_new_tokens, temperature=0.0)
            sched.submit(req)
            if not req.done.wait(timeout=300.0):
                req.cancel()
                raise TimeoutError(f"Benchmark request timed out after 300s ({backend}, mtp={mtp_k})")
            if req.error is not None:
                raise req.error
            emitted = len(req.out)
            gen_s = max(1e-6, req.decode_s if req.decode_s > 0.0 else (time.perf_counter() - t_gen))
            tok_s = emitted / gen_s
            results.append(
                {
                    "backend": backend,
                    "mtp": mtp_k,
                    "tokens": emitted,
                    "gen_s": round(gen_s, 3),
                    "tok_s": round(tok_s, 2),
                    "warm_s": round(warm_s, 2),
                }
            )
            log(f"   [{backend:6s} | mtp={mtp_k}] {emitted} tok in {gen_s:.2f}s -> {tok_s:.2f} tok/s (warm={warm_s:.1f}s)")
        finally:
            sched.stop(timeout=30.0)
            delete_cache(getattr(eng, "_programs", None))
            del sched, eng, policy
            jax.clear_caches()
            gc.collect()

    log("")
    log("=== Benchmark Summary ===")
    log(f"{'Backend':<10} {'MTP':<5} {'Tokens':<8} {'Time (s)':<10} {'tok/s':<10} {'Warm (s)':<10}")
    log("-" * 55)
    for row in results:
        log(
            f"{row['backend']:<10} {row['mtp']:<5} {row['tokens']:<8} "
            f"{row['gen_s']:<10.3f} {row['tok_s']:<10.2f} {row['warm_s']:<10.2f}"
        )
    return 0


def run_serve(cfg: dict[str, Any]) -> int:
    """Run full pre-flight, cache restore, HF download, warmup, tunnel & HTTP server."""
    _setup_repo_path()
    ok, tpu_info = check_tpu(
        allow_multi_chip=bool(cfg.get("allow_multi_chip")),
        allow_cpu=bool(cfg.get("allow_cpu")),
    )
    if not ok:
        log("FATAL [preflight]: TPU compatibility check failed:")
        for err in tpu_info.get("errors", []):
            log(f"   - {err}")
        return 1

    n_dev = int(tpu_info["num_devices"])
    mesh_shape = (4, 2) if n_dev == 8 else (1, 1)
    tp_size = n_dev
    usable_hbm_gb = (
        float(tpu_info["hbm_gb"]) if tpu_info.get("hbm_gb", 0.0) > 0 else DEFAULT_V6E1_HBM_GB
    )
    log(
        f"   TPU OK: {n_dev}x {tpu_info.get('device_kind') or tpu_info['platform']} "
        f"({usable_hbm_gb:.2f} GB HBM/chip, mesh={mesh_shape})"
    )

    hbm_ok, hbm_report = check_hbm_feasibility(cfg, usable_hbm_gb=usable_hbm_gb, tp_size=tp_size)
    log(f"   {hbm_report['message']}")
    if not hbm_ok:
        return 1

    snap_override = cfg.get("snap_host_gb")
    snap_host_gb, ram_warnings = detect_snap_host_gb(
        override=float(snap_override) if snap_override is not None else None
    )
    for w in ram_warnings:
        log(f"   WARNING [ram]: {w}")
    log(f"   SnapStore host RAM cap: snap_host_gb={snap_host_gb:.2f}")

    cache_dir = Path(str(cfg["cache_dir"]))
    drive_tar = Path(str(cfg["drive_cache_tar"])) if cfg.get("drive_cache_tar") else None
    if drive_tar is not None:
        restore_drive_cache_tar(drive_tar, cache_dir)
    jax_cache_dir, exported_dir = _configure_jax_cache(cache_dir)
    log(f"   local SSD caches: jax_cache={jax_cache_dir}, exported={exported_dir}")

    weights_dir = Path(str(cfg["weights_dir"]))
    download_weights_hf(str(cfg["repo_id"]), weights_dir)

    if cfg.get("benchmark"):
        return _run_benchmark(cfg, weights_dir, mesh_shape=mesh_shape)

    if not cfg.get("api_key"):
        cfg["api_key"] = "sk-q38-" + secrets.token_hex(16)

    import engine.aot as aot  # noqa: PLC0415
    from engine.engine import Qwen38Engine, make_mesh  # noqa: PLC0415
    from engine.scheduler import MtpPolicy, Scheduler, free_gb_chip0, make_system_end_fn  # noqa: PLC0415
    from engine.weights import load_weights  # noqa: PLC0415
    from server.api import ServerContext, create_server  # noqa: PLC0415
    from server.parsers import ChatTemplateRenderer, TokenizerAdapter  # noqa: PLC0415
    import jax  # noqa: PLC0415

    eng_holder: dict[str, Any] = {}
    aot.configure(
        write_dir=exported_dir,
        read_dirs=(exported_dir,),
        context=lambda: aot.engine_context(eng_holder["eng"]),
        log=log,
    )

    has_mtp = int(cfg["mtp"]) > 0
    model_cfg = _build_model_cfg(cfg, weights_dir, gdn_backend=str(cfg["gdn_backend"]), has_mtp=has_mtp)
    mesh = make_mesh(shape=mesh_shape)
    t_load = time.time()
    params, specs = load_weights(
        weights_dir,
        model_cfg,
        mesh=mesh,
        max_workers=int(cfg["max_workers"]),
        load_mtp=has_mtp,
    )
    eng = Qwen38Engine(
        model_cfg,
        params,
        specs,
        mesh,
        jit_wrapper=aot.jit,
        n_cand_target=int(cfg["n_cand_target"]),
    )
    eng_holder["eng"] = eng
    d0 = jax.devices()[0]
    log(f"   weights loaded in {(time.time() - t_load) / 60:.1f} min; free HBM={free_gb_chip0(d0):.2f} GB")

    tok = TokenizerAdapter.from_file(weights_dir)
    renderer = ChatTemplateRenderer.from_model_dir(
        weights_dir, reasoning_effort_default=str(cfg["reasoning_effort_default"])
    )
    stop_ids = parse_eos_token_ids(weights_dir, tok)
    policy = MtpPolicy() if has_mtp else None

    sched = Scheduler(
        eng,
        stop_ids=stop_ids,
        max_streams=int(cfg["streams"]),
        max_sets=int(cfg["sets"]),
        max_queue=int(cfg["max_queue"]),
        max_wait_s=float(cfg["max_wait_s"]),
        hbm_margin_gb=float(cfg["hbm_margin_gb"]),
        prefill_buckets=tuple(int(b) for b in cfg["prefill_buckets"]),
        system_end=make_system_end_fn(tok.encode_ids, base_min=int(cfg["base_min"])),
        snap_host_gb=snap_host_gb,
        base_min=int(cfg["base_min"]),
        snap_min=int(cfg["snap_min"]),
        spec=policy,
        log=log,
    )

    t_warm = time.time()
    sched.warmup(
        batch_sizes=tuple(range(1, int(cfg["streams"]) + 1)),
        with_snapstore=(snap_host_gb > 0.0),
        calibrate_mtp=has_mtp,
    )
    log(f"   warm-up complete in {(time.time() - t_warm) / 60:.1f} min | AOT: {aot.summary()}")

    if drive_tar is not None:
        save_drive_cache_tar(cache_dir, drive_tar)

    default_budget = int(cfg.get("think_budget_default") or 0) or None
    ctx = ServerContext(
        sched,
        tok,
        renderer,
        model_name=str(cfg["served_model_name"]),
        api_key=str(cfg["api_key"]),
        stop_ids=stop_ids,
        default_think_budget=default_budget,
        keepalive_s=float(cfg["keepalive_s"]),
        log=log,
    )
    sched.start()
    srv = create_server(ctx, host="127.0.0.1", port=int(cfg["port"]))
    srv_th = threading.Thread(target=srv.serve_forever, daemon=True, name="qwen38-http")
    srv_th.start()

    tunnel: TunnelManager | None = None
    shutdown_ev = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        shutdown_ev.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        _loopback_self_test(int(cfg["port"]), str(cfg["api_key"]), str(cfg["served_model_name"]))
        endpoint = f"http://127.0.0.1:{cfg['port']}"
        if cfg.get("tunnel"):
            cf_bin = Path("/tmp/cloudflared")
            ensure_cloudflared(
                cf_bin,
                download_url=str(cfg.get("cloudflared_url", CLOUDFLARED_URL)),
                expected_sha256=str(cfg.get("cloudflared_sha256") or ""),
            )
            if not cf_bin.is_file():
                log("   WARNING: cloudflared unavailable; serving on loopback only")
            else:
                tunnel = TunnelManager(cf_bin, int(cfg["port"]), shutdown_ev=shutdown_ev, log_fn=log)
                url = tunnel.start(attempts=3, wait_s=90.0)
                if url:
                    endpoint = url
                else:
                    log("   WARNING: tunnel failed after 3 attempts; serving on loopback only")

        _print_ready_banner(cfg, endpoint, T0)
        while not shutdown_ev.is_set():
            shutdown_ev.wait(timeout=5.0)
            if sched.thread is not None and not sched.thread.is_alive():
                log("FATAL: scheduler thread exited unexpectedly")
                return 1
            if tunnel is not None and not tunnel.is_alive() and not shutdown_ev.is_set():
                log("   cloudflared exited unexpectedly; restarting tunnel")
                new_url = tunnel.start(attempts=2, wait_s=60.0)
                if new_url:
                    _print_ready_banner(cfg, new_url, T0)
        return 0
    finally:
        if tunnel is not None:
            tunnel.stop()
        srv.shutdown()
        srv.server_close()
        srv_th.join(timeout=5.0)
        sched.stop(timeout=30.0)


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Google Colab TPU v6e-1 runner & benchmark CLI for colab-qwen38-tpu-engine"
    )
    p.add_argument("--check-tpu", action="store_true", help="Run TPU v6e-1 / JAX pre-flight check and exit.")
    p.add_argument("--benchmark", action="store_true", help="Run pallas vs xla and mtp=0 vs mtp=3 benchmark.")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None, help="Context/stream preset.")
    p.add_argument("--repo-id", default=DEFAULTS["repo_id"], help="Hugging Face model repo ID.")
    p.add_argument("--weights-dir", default=DEFAULTS["weights_dir"], help="Local SSD directory for weights.")
    p.add_argument("--cache-dir", default=DEFAULTS["cache_dir"], help="Local SSD directory for AOT/XLA caches.")
    p.add_argument(
        "--drive-cache-tar",
        default=DEFAULTS["drive_cache_tar"],
        help="Optional Google Drive tar.gz archive path to persist AOT/XLA cache.",
    )
    p.add_argument("--precision", choices=("w4a16", "w8a16", "bf16"), default=DEFAULTS["precision"])
    p.add_argument("--quant-group-size", type=int, default=DEFAULTS["quant_group_size"])
    p.add_argument(
        "--quant-embed-lm-head",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS["quant_embed_lm_head"],
        help="Quantize embed/lm_head to W8A16 per-row (saves ~2.58 GB on v6e-1).",
    )
    p.add_argument("--kv-dtype", choices=("int8", "bf16"), default=DEFAULTS["kv_dtype"])
    p.add_argument("--gdn-backend", choices=("pallas", "xla"), default=DEFAULTS["gdn_backend"])
    p.add_argument("--gdn-chunk-prec", choices=("highest", "default"), default=DEFAULTS["gdn_chunk_prec"])
    p.add_argument("--gdn-rec-prec", choices=("f32", "bf16"), default=DEFAULTS["gdn_rec_prec"])
    p.add_argument("--mtp", type=int, choices=(0, 3), default=DEFAULTS["mtp"])
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--streams", type=int, default=None)
    p.add_argument("--sets", type=int, default=None)
    p.add_argument("--n-cand-target", type=int, default=DEFAULTS["n_cand_target"])
    p.add_argument("--max-workers", type=int, default=DEFAULTS["max_workers"])
    p.add_argument("--hbm-margin-gb", type=float, default=DEFAULTS["hbm_margin_gb"])
    p.add_argument("--snap-host-gb", type=float, default=None, help="Override auto-detected SnapStore host RAM.")
    p.add_argument("--served-model-name", default=DEFAULTS["served_model_name"])
    p.add_argument("--api-key", default=os.environ.get("QWEN38_API_KEY", ""))
    p.add_argument("--port", type=int, default=DEFAULTS["port"])
    p.add_argument("--tunnel", action=argparse.BooleanOptionalAction, default=DEFAULTS["tunnel"])
    p.add_argument("--cloudflared-sha256", default=DEFAULTS["cloudflared_sha256"])
    p.add_argument("--allow-multi-chip", action="store_true", help="Allow 8-chip TPU pods (e.g. v5e-8).")
    p.add_argument("--allow-cpu", action="store_true", help="Allow CPU backend for local testing.")
    return p


def resolve_cfg(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(DEFAULTS)
    if args.preset is not None:
        cfg.update(PRESETS[args.preset])
    for key in (
        "repo_id",
        "weights_dir",
        "cache_dir",
        "drive_cache_tar",
        "precision",
        "quant_group_size",
        "quant_embed_lm_head",
        "kv_dtype",
        "gdn_backend",
        "gdn_chunk_prec",
        "gdn_rec_prec",
        "mtp",
        "n_cand_target",
        "max_workers",
        "hbm_margin_gb",
        "served_model_name",
        "api_key",
        "port",
        "tunnel",
        "cloudflared_sha256",
        "allow_multi_chip",
        "allow_cpu",
        "benchmark",
    ):
        cfg[key] = getattr(args, key)

    if args.max_len is not None:
        cfg["max_len"] = int(args.max_len)
    if args.streams is not None:
        cfg["streams"] = int(args.streams)
    if args.sets is not None:
        cfg["sets"] = int(args.sets)
    else:
        cfg["sets"] = max(int(cfg["sets"]), int(cfg["streams"]))

    sha = str(cfg.get("cloudflared_sha256") or "").strip()
    if sha and not _SHA256_RE.fullmatch(sha):
        raise ValueError(f"cloudflared_sha256 must be 64 hex chars, got {sha!r}")
    cfg["cloudflared_sha256"] = sha.lower()

    if args.snap_host_gb is not None:
        cfg["snap_host_gb"] = float(args.snap_host_gb)
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_tpu:
        ok, info = check_tpu(allow_multi_chip=args.allow_multi_chip, allow_cpu=args.allow_cpu)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0 if ok else 1
    cfg = resolve_cfg(args)
    return run_serve(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
