# colab-qwen38-tpu-engine

> Pure-text **JAX + Pallas/Mosaic** inference engine for **`Qwen/Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`) targeting **Google Colab TPU `v6e-1`** (`1 chip × 31.25 GiB HBM`) with symmetric group-wise **`W4A16`** + **`W8A16` embed/lm_head** + **`int8` KV cache** at up to **262,144 tokens**, while retaining full compatibility with **Kaggle TPU VM `v5e-8`** (`8 chips × 16.90 GB HBM`). Derived from [`TIXIANO70/qwen38-tpu-engine`](https://github.com/TIXIANO70/qwen38-tpu-engine).

---

## English

### Overview & Architecture
`colab-qwen38-tpu-engine` adapts the pure-JAX `Qwen/Qwen3.8-27B` engine (hybrid **Gated DeltaNet `48` layers + Full Gated Attention `16` layers** and native **Multi-Token Prediction `k = 3`**) for single-chip **Google Colab TPU `v6e-1` (`31.25 GiB ≈ 33.55 GB HBM`)** without PyTorch or `transformers` in production:

```text
Client (Claude Code / Codex CLI / curl)
  └─ HTTPS + SSE (15s ping) ──► Cloudflare Tunnel
       └─ 127.0.0.1:8000 (HTTP/1.0 + chunked) ──► server/api.py + server/parsers.py
            └─ Request + Bounded Queue ──► engine/scheduler.py (Single JAX thread + SnapStore + MtpPolicy)
                 └─ AOT .jaxexp + XLA Cache (local SSD /tmp/qwen38_cache) ──► engine/aot.py
                      ├─ Colab TPU v6e-1: Mesh ("kv","rep") 1x1 (W4A16 g128 + W8A16 embed/lm_head, int8 KV)
                      └─ Kaggle TPU v5e-8: Mesh ("kv","rep") 4x2 (W8A16 / bf16, bf16 / int8 KV)
                           ├─ 48x GDN: engine/model.py + engine/pallas_gdn.py (Mosaic TPU / XLA fallback)
                           ├─ 16x Full Attn: chunked while_loop + 1D int8 KV cache (up to 262k)
                           └─ 3-Phase MTP (k=3): engine/mtp.py (verify -> accept + kin GDN replay -> propose)
```

### TPU `v6e-1` Memory Budget (Analytical Pre-Flight)
| Preset | Precision | KV Cache | `max_len` | `streams` / `sets` | Weights | KV + GDN | Margin | Est. Total (vs `33.55 GB`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `full-262k` | `w4a16` (g128) + `W8A16` embed/lm_head | `int8` | `262144` | `1 / 1` | `15.63 GB` | `9.42 GB` | `1.50 GB` | **`26.55 GB`** (fits) |
| `dual-131k` | `w4a16` (g128) + `W8A16` embed/lm_head | `int8` | `131072` | `2 / 2` | `15.63 GB` | `2 × 4.79 GB` | `1.50 GB` | **`26.71 GB`** (fits) |
| *(blocked)* | `w8a16` | `int8` | `262144` | `1 / 1` | `30.10 GB` | `9.42 GB` | `1.50 GB` | `41.02 GB` (fails fast) |

### Key Additions for Google Colab TPU `v6e-1`
- **`colab/serve_colab.py`** (strictly stdlib-only top-level imports):
  - **Subprocess TPU pre-flight (`--check-tpu`)**: validates `jax.devices()`, `bytes_limit >= 28e9`, `jax.shard_map`, `pltpu.CompilerParams`, and `ml_dtypes.int4` without letting the IPython kernel lock `/dev/vfio/*`.
  - **Analytical HBM feasibility guard (`check_hbm_feasibility`)**: computes weight + KV/GDN + margin footprint BEFORE downloading weights or loading onto TPU.
  - **Dynamic host RAM & cgroup detection (`detect_snap_host_gb`)**: probes `min(/proc/meminfo MemAvailable, cgroup v2/v1)` to cap `SnapStore` safely (`0.0` if `<= 20 GB`, warning on Colab's ~12 GB cgroup quota bug).
  - **Smart HF Hub downloader (`download_weights_hf`)**: checks `>= 65 GB` free disk, enables `hf_transfer` when installed, reads `model.safetensors.index.json` first to skip vision-only (`model.visual.*`) shards, and downloads straight into `local_dir` (no duplicate `~/.cache`).
  - **Local SSD AOT/XLA cache + optional Drive tar archive (`--drive-cache-tar`)**: always compiles on `/tmp/qwen38_cache` (never directly on Drive FUSE) with atomic staging save/restore.
  - **Safe `v6e-1` defaults**: `w4a16`, `quant_group_size=128`, `quant_embed_lm_head=True`, `kv_dtype="int8"`, `gdn_backend="pallas"`, `gdn_rec_prec="f32"`, `mtp=3`, `n_cand_target=512`, `max_workers=2`, presets `--preset full-262k` / `--preset dual-131k`.
  - **Built-in `--benchmark` mode**: reuses loaded weights across `pallas` vs `xla` and `mtp=0` vs `mtp=3` on a real tokenized coding prompt, calling `delete_cache()`, `jax.clear_caches()`, and `gc.collect()` between variants.
  - **Hardened Cloudflare quick tunnel & clean teardown**: HTTPS-only redirect guard, `128 MiB` cap, ELF check, HTTP/2 fallback, zero zombie processes, `SIGINT`/`SIGTERM` cleanup, and `shlex.quote`d client export commands.
- **`colab/qwen38_colab_v6e1.ipynb`**: valid `nbformat 4.5` Colab notebook with `#@param` forms, lightweight dependency install (never overwrites Colab's `jax[tpu]`), subprocess `--check-tpu` pre-flight, optional Drive cache mount, and `google.colab.userdata.get("HF_TOKEN")` secret lookup.

### Google Colab Quick Start
1. Open [`colab/qwen38_colab_v6e1.ipynb`](colab/qwen38_colab_v6e1.ipynb) in Google Colab and choose **Runtime -> Change runtime type -> v6e-1 TPU**.
2. Run Cells 1–2 (clone repo, install lightweight deps, run subprocess TPU check).
3. *(Optional)* Mount Google Drive in Cell 3 to persist `/content/drive/MyDrive/qwen38_v6e1_cache.tar.gz`.
4. Configure preset/options in Cell 4 and run.

Or directly via CLI on a Colab / TPU VM:
```bash
# Pre-flight hardware & JAX check (subprocess-safe)
python3 colab/serve_colab.py --check-tpu

# Serve full 262k context on TPU v6e-1 with W4A16 + int8 KV + Pallas + MTP=3
python3 colab/serve_colab.py --preset full-262k --precision w4a16 --kv-dtype int8 --gdn-backend pallas --mtp 3

# Serve 2x 131k streams concurrently with optional Drive cache persistence
python3 colab/serve_colab.py --preset dual-131k --drive-cache-tar /content/drive/MyDrive/qwen38_v6e1_cache.tar.gz

# Benchmark pallas vs xla and mtp=0 vs mtp=3 (reuses loaded weights)
python3 colab/serve_colab.py --preset full-262k --benchmark
```

### Connecting Coding Clients
Once `READY` is printed with your tunnel URL and generated API key:
```bash
# Claude Code (Anthropic Messages API + count_tokens + adaptive thinking)
ANTHROPIC_BASE_URL=https://<your-tunnel>.trycloudflare.com \
ANTHROPIC_AUTH_TOKEN=<your-api-key> \
ANTHROPIC_MODEL=qwen3.8-27b \
ANTHROPIC_SMALL_FAST_MODEL=qwen3.8-27b \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144 \
claude

# OpenAI-compatible clients (Codex CLI / opencode / curl)
OPENAI_BASE_URL=https://<your-tunnel>.trycloudflare.com/v1 \
OPENAI_API_KEY=<your-api-key>
```

### Local Development & Verification (`uv`)
```bash
# Install dev + parity groups
uv sync

# Run full virtual 8-chip CPU test suite
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest -v

# Run standalone E2E smoke harness (< 60 s on CPU TP=8)
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python tests/harness_serve.py

# Syntax & stdlib-only check on Colab runner
python3 -m py_compile colab/serve_colab.py

# Verify pure-JAX production runtime (zero torch, zero transformers, JAX-free parsers)
uv run --isolated --no-default-groups python -c \
  "import sys, importlib.util, server.parsers; assert 'jax' not in sys.modules; import engine, server, server.api; assert importlib.util.find_spec('torch') is None and importlib.util.find_spec('transformers') is None; print('PROD PURE OK')"
```

### Kaggle TPU `v5e-8` Compatibility
The original multi-chip Kaggle workflow remains fully intact (`Mesh(4, 2)`):
```bash
python3 kaggle/launch.py serve --user <user> --precision w8a16 --kv-dtype bf16 --streams 3 --mtp 3 \
  --cache-dataset <user>/qwen38-cache-bundle
python3 kaggle/launch.py status --follow
python3 kaggle/launch.py stop
```

---

## Español

### Resumen y Arquitectura
`colab-qwen38-tpu-engine` es la variante optimizada para **Google Colab TPU `v6e-1`** (`1 chip × 31.25 GiB HBM`) derivada de [`TIXIANO70/qwen38-tpu-engine`](https://github.com/TIXIANO70/qwen38-tpu-engine). Ejecuta **`Qwen/Qwen3.8-27B`** (texto puro, **48 capas Gated DeltaNet + 16 capas Full Gated Attention + MTP nativo `k = 3`**) en **JAX + Pallas/Mosaic** sin PyTorch ni `transformers` en producción:

- **Cuantización `W4A16` (grupo 128) + `W8A16` en `embed`/`lm_head`:** reduce el peso total a **`15.63 GB`** en un solo chip `v6e-1`, dejando margen suficiente para **262,144 tokens** con caché KV `int8` (**`26.55 GB`** estimados sobre `33.55 GB` útiles) o **2 streams concurrentes de 131k** (`--preset dual-131k`, `26.71 GB`).
- **Kernel Pallas Mosaic (`gdn_backend="pallas"`):** activado por defecto en TPU `v6e-1` con `gdn_rec_prec="f32"`, más `n_cand_target=512` para evitar overhead de ordenamiento en VPU en `TP=1`.
- **Pre-flight y descarga inteligente:** `colab/serve_colab.py` (100% stdlib a nivel superior) valida `v6e-1` en subproceso (`--check-tpu`, sin bloquear `/dev/vfio/*` en IPython), verifica factibilidad analítica de HBM antes de descargar, detecta RAM real y límites cgroup v2/v1, omite shards exclusivos de visión (`model.visual.*`) y mantiene caché AOT/XLA en SSD local (`/tmp/qwen38_cache`) con respaldo opcional en Google Drive (`--drive-cache-tar`).
- **Compatibilidad total con Kaggle `v5e-8`:** conserva el pipeline multi-chip `Mesh(4, 2)` en `kaggle/launch.py` y `kaggle/serve_kaggle.py`.

### Inicio Rápido en Google Colab
1. Abrí [`colab/qwen38_colab_v6e1.ipynb`](colab/qwen38_colab_v6e1.ipynb) en Colab y seleccioná **Runtime -> Change runtime type -> v6e-1 TPU**.
2. Ejecutá las celdas 1 y 2 (clonado, dependencias ligeras sin pisar `jax[tpu]` y pre-flight en subproceso).
3. *(Opcional)* Montá Google Drive en la celda 3 para persistir el archivo tar de caché AOT/XLA.
4. Elegí el preset (`full-262k` o `dual-131k`) en la celda 4 y ejecutá el servidor o `--benchmark`.

```bash
# Pre-flight TPU v6e-1
python3 colab/serve_colab.py --check-tpu

# Servidor en TPU v6e-1 (262k, W4A16, KV int8, Pallas, MTP=3)
python3 colab/serve_colab.py --preset full-262k --precision w4a16 --kv-dtype int8 --gdn-backend pallas --mtp 3

# Benchmark pallas vs xla y mtp=0 vs mtp=3
python3 colab/serve_colab.py --preset full-262k --benchmark
```

### Compatibilidad con Kaggle TPU `v5e-8`
```bash
python3 kaggle/launch.py serve --user <usuario> --precision w8a16 --kv-dtype bf16 --streams 3 --mtp 3 \
  --cache-dataset <usuario>/qwen38-cache-bundle
python3 kaggle/launch.py status --follow
python3 kaggle/launch.py stop
```
