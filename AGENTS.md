# AGENTS.md — `colab-qwen38-tpu-engine`

Local engineering constitution for `/home/tixiano/Projects/agy-projects/colab-qwen38-tpu-engine/` (derived from `TIXIANO70/qwen38-tpu-engine`).
These rules take precedence over workspace defaults when working inside this repository.

## 1. Closed Module Architecture
Do **not** create additional runtime `.py` files inside `engine/`, `server/`, `kaggle/`, or `colab/` outside this map (keeps deterministic AOT source hashing in `engine/aot.py` and Kaggle `< 500 KB` script packaging clean):
- `engine/`: `__init__.py` (lazy), `config.py`, `quant8.py`, `weights.py`, `model.py`, `pallas_gdn.py`, `mtp.py`, `engine.py`, `aot.py`, `scheduler.py`
- `server/`: `__init__.py` (lazy), `parsers.py`, `api.py`
- `kaggle/`: `serve_kaggle.py`, `launch.py` (**NEVER** add `kaggle/__init__.py` — it shadows `python -m kaggle`!)
- `colab/`: `serve_colab.py`, `qwen38_colab_v6e1.ipynb` (**NEVER** add `colab/__init__.py`!)

## 2. Hard Production, TPU `v6e-1` & Kaggle `v5e-8` Invariants
- **Pure-JAX Production Runtime:** `[project].dependencies` and cloud runtimes MUST contain **zero** `torch` and **zero** `transformers`. Keep parity tools isolated in `[dependency-groups] parity` (CPU-only PyTorch wheels via explicit `pytorch-cpu` index). Preserve `flatbuffers`, `tokenizers`, and `jinja2>=3.1.6,<4`.
- **JAX-Free Parsers & Runners:**
  - `server/parsers.py` must remain importable without `jax` (shared pure-stdlib helpers live in `engine/config.py`, with lazy `__getattr__` in `engine/__init__.py` and `server/__init__.py`).
  - `colab/serve_colab.py`, `kaggle/serve_kaggle.py`, and `kaggle/launch.py` MUST remain strictly stdlib-only at top level (lazy-import `jax`, `engine.*`, `server.*`, `huggingface_hub` inside functions).
  - Never `import jax` directly inside IPython cells of `colab/qwen38_colab_v6e1.ipynb` (always invoke `colab/serve_colab.py --check-tpu` as a subprocess so `/dev/vfio/*` is never locked by the notebook kernel).
- **TPU `v6e-1` (`31.25 GiB`) Defaults & Memory Safety:**
  - Default to `precision="w4a16"`, `quant_group_size=128`, `quant_embed_lm_head=True`, `kv_dtype="int8"`, `gdn_backend="pallas"`, `gdn_rec_prec="f32"`, `mtp=3`, `n_cand_target=512`, `max_workers=2`.
  - Run analytical HBM feasibility checks (`check_hbm_feasibility`) BEFORE downloading weights or loading tensors onto TPU.
  - Keep `JAX_COMPILATION_CACHE_DIR` and `AOTDiskCache.write_dir` strictly on local SSD (`/tmp/qwen38_cache`), never directly on Google Drive FUSE; use `--drive-cache-tar` for atomic archive/restore.
  - Probe `min(/proc/meminfo MemAvailable, cgroup v2/v1)` before enabling `SnapStore` host RAM caching.
- **AOT Single-Signature & `donate_argnums`:**
  - Never replace the 16× Python super-block loop with `lax.scan` stacking 3D weights.
  - Never wrap `dynamic_update_slice` in `jnp.where` over an entire cache or `jnp.stack` over `B` in `spec_accept_and_replay_local` (breaks HBM buffer donation).
  - Keep `ks`/`vs` `int8` KV caches strictly 1D per head without full-cache 2D reshapes when `h_kv > 1` (TP=1 donation safety).
  - Always wire `aot.configure(..., context=lambda: aot.engine_context(eng_holder["eng"]))` + `Qwen38Engine(..., jit_wrapper=aot.jit)` before `warmup()`.
  - Keep `stop_ids` runtime (`int32[16]` padded with `-1`), unique bucket names `prefill_*_t{T}`, and `warmup(pos=[1]*B)`.
- **Security & Runtime Hygiene:**
  - Never hardcode `HF_TOKEN` or `api_key` in code, notebooks, manifests, or logs; pass secrets via environment variables or `0o600` files.
  - Keep lexical path confinement (`os.path.abspath` + `commonpath`) on mount/cache paths and reject unsafe tar members.
  - Never send `api_key` over `ntfy.sh`, never write `api_key` into `manifest.json` or `/kaggle/working/*`, and store `~/.qwen38-tpu-engine.json` and `runtime_cfg.json` atomically with mode `0o600`.

## 3. Verification Commands
```bash
# Full virtual 8-chip CPU test suite
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest -v

# Standalone E2E smoke harness (< 60 s on CPU TP=8)
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python tests/harness_serve.py

# Colab runner compile & notebook JSON checks
python3 -m py_compile colab/serve_colab.py
python3 -c "import json; json.load(open('colab/qwen38_colab_v6e1.ipynb')); print('NOTEBOOK OK')"

# Pure-JAX isolated test pass (zero PyTorch / transformers)
uv run --isolated --no-group parity pytest -v tests/test_parsers.py tests/test_kaggle_deploy.py -m "not parity"

# Production runtime purity check
uv run --isolated --no-default-groups python -c "import sys, importlib.util, server.parsers; assert 'jax' not in sys.modules; import engine, server, server.api; assert importlib.util.find_spec('torch') is None and importlib.util.find_spec('transformers') is None; print('PROD PURE OK')"

# Dry-run Kaggle launcher packaging (< 500 KB + ast.parse)
python3 kaggle/launch.py serve --dry-run /tmp/qwen38_dry_serve
python3 kaggle/launch.py build-cache --dry-run /tmp/qwen38_dry_cache
```

## 4. Style & Git Conventions
- Code, docstrings, tests, and git commits strictly in **English** (concise commits, **no emojis**).
- `README.md` maintained bilingual (**English / Español**).
- Python PEP 8 (`snake_case` functions/vars, `PascalCase` classes, `UPPER_SNAKE_CASE` constants); keep function cyclomatic complexity low via cohesive internal helpers/collaborators within existing modules.
