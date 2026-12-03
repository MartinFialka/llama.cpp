# llama.cpp · Inkling fork

Faster **Inkling-2-Mini** on Apple Silicon, built directly on upstream **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (`b12845`, zero Unsloth dependency). Adds Metal kernels, graph fusions, and fused ggml ops for Inkling 2's looped architecture (`inkling2_loop`).

Same weights, same quality, **+88% decode and +36–74% prefill on an M1 Max**. Includes a self-sovereign pipeline: convert Hugging Face safetensors to native GGUF locally, follow `ggml-org/llama.cpp` directly, and run `llama-server` in Router Mode with the built-in MIT WebUI (`ui/apps/chat`) and OpenAI-compatible API.

| M1 Max 64 GB, AC power, `Inkling-2-Mini-NVFP4-Q8_0.gguf` (`-fa 1`) | stock `ggml-org b12845` | `inkling` | speedup |
|---|---:|---:|---:|
| `llama-bench` decode `tg64` (alternating 2×3) | 23.90 tok/s | **45.04 tok/s** | **+88.5%** |
| `llama-bench` prefill `pp512` | 242.22 tok/s | **329.85 tok/s** | **+36.2%** |
| `llama-bench` decode `tg64 @ d1024` | 24.30 tok/s | **41.40 tok/s** | **+70.4%** |
| `llama-bench` prefill `pp512 @ d1024` | 186.39 tok/s | **301.19 tok/s** | **+61.6%** |
| `llama-bench` decode `tg64 @ d4096` | 23.53 tok/s | **40.82 tok/s** | **+73.5%** |
| `llama-bench` prefill `pp512 @ d4096` | 169.41 tok/s | **294.54 tok/s** | **+73.9%** |
| KLD vs CPU reference (32 chunks, `-c 512`, lower is better) | 0.002050 ± 0.000062 | **0.002144 ± 0.000061** | +0.000094 (1.08σ) |
| Same top-p vs CPU reference (32 chunks) | 98.627 ± 0.129% | **98.652 ± 0.128%** | within noise |
| Decode KLD vs CPU reference (`-ub 1`, 8 chunks, `-c 512`) | — | **0.001563 ± 0.000110** | Same top-p 98.922% |

Unit tests on `MTL0` (0 failures): `INK_EVAL=1` 149/149 (+240 `fa_vec`), `n_bins=` 56/56, `MUL_MAT`/`MUL_MAT_ID` (`nvfp4|q8_0`) 372/372. Greedy decode (`llama-cli -fa 1 --temp 0 -n 128`) produces coherent CoT and exact arithmetic at 43.8 tok/s.

### Community run: M2 Max 32 GB

MacBook Pro M2 Max (38-core GPU, 32 GB), `b12879-611fd4017`, `-fa on`, 32k context per slot; GGUFs with NVFP4 experts and every other weight Q8_0 (5.41 BPW).

| | Inkling-2-Mini | Caveling-2-Mini |
|---|---:|---:|
| Decode, 1 slot | 49 tok/s | 50 tok/s |
| Decode, 2 slots (per slot / total) | — | 32 / 62 tok/s |
| MMLU-Pro, 140-question stratified pilot, zero-shot CoT, effort `high` | 82.5% ± 3.1 | 79.9% ± 3.1 |
| Output tokens per answer (mean) / answers cut off at 32k | 3,587 / 4 | 1,895 / 1 |

Memory (system total minus idle): 1 slot ≈ 20 GB, 2 slots ≈ 21 GB, 4 slots ≈ 23 GB idle. The score gap is not significant (McNemar p = 0.34).

## Build the GGUF locally (self-sovereign)

Native `inkling2_loop` support is in upstream `ggml-org/llama.cpp` `b12845`. You can convert the official Hugging Face safetensors (`thinkingmachines/Inkling-2-Mini`) directly without third-party quant repos:

```bash
# 1. Build llama-quantize
cmake --build build-inkling --target llama-quantize -j "$(sysctl -n hw.ncpu)"

# 2. Convert HF safetensors -> intermediate auto GGUF (preserves all 40 NVFP4 experts verbatim)
PYTHONPATH=gguf-py python3 convert_hf_to_gguf.py \
  /path/to/Inkling-2-Mini \
  --outtype auto \
  --outfile ~/models/Inkling-2-Mini-auto.gguf

# 3. Quantize BF16 weights to Q8_0 while keeping NVFP4 experts verbatim + sink/conv_proj in BF16
./build-inkling/bin/llama-quantize \
  --tensor-type "blk\.([0-9]|1[0-9])\.ffn_(down|gate_up)_exps\.weight=nvfp4" \
  --tensor-type "attn_sink_proj\.weight=bf16" \
  --tensor-type "attn_[kv]_conv_proj\.weight=bf16" \
  ~/models/Inkling-2-Mini-auto.gguf \
  ~/models/Inkling-2-Mini-NVFP4-Q8_0.gguf \
  Q8_0 8

# 4. Remove temporary intermediate
rm -f ~/models/Inkling-2-Mini-auto.gguf
```

Output: `16.419 GiB` (5.41 BPW, 744 tensors: 40 NVFP4 experts verbatim, 154 Q8_0 attention/coda/embed/output, 32 BF16 sink/conv_proj, 518 F32 norms/routers/controllers).

## Install & Run (Router Mode + Built-in MIT WebUI)

Needs macOS on Apple Silicon, Xcode Command Line Tools, and `cmake` (`brew install cmake`).

```bash
git clone https://github.com/GlebRadchenko/llama.cpp && cd llama.cpp

# Router Mode: auto-discovers every GGUF in MODELS_DIR, loads on demand, serves MIT WebUI + /v1 API
MODELS_DIR=/path/to/models inkling/inkling.sh install server

# Optional: expose on your LAN over HTTPS (self-signed cert + API key)
MODELS_DIR=/path/to/models HOST=0.0.0.0 inkling/inkling.sh install server

# Single-model mode
MODEL=/path/to/Inkling-2-Mini-NVFP4-Q8_0.gguf inkling/inkling.sh install server
```

| command | what it does |
|---|---|
| `inkling/inkling.sh build` | Static Metal build (`llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`, `test-backend-ops`) in `build-inkling/bin` (atomic rename, safe while server is running). |
| `inkling/inkling.sh install server` | Installs `llama-server` as a `launchd` login agent with `-fa on`, 64k context (`CTX=65536`), 4 slots, `--kv-unified`, `--jinja`, `reasoning_effort: high`, built-in MIT WebUI (`ui/apps/chat`) at `/`, and OpenAI API at `/v1`. Always protected by an owner-only random API key in `~/.config/llama.cpp-inkling/api-key`. `MODELS_DIR=<dir>` enables Router Mode (`--models-dir`, `--models-max ${MODELS_MAX:-1}`, optional `IDLE_SLEEP=<sec>`). `HOST=0.0.0.0` enables HTTPS with a self-signed cert in `~/.config/llama.cpp-inkling/tls.pem`. Override defaults with `PORT`, `CTX`, `EFFORT`, `MODELS_MAX`, `IDLE_SLEEP`. |
| `inkling/inkling.sh uninstall server` | Stops and removes the `launchd` service. |

Any OpenAI-compatible client (Zed, OpenCode, Jan, Open WebUI, Continue, Cursor, scripts) works against `http://127.0.0.1:8080/v1` (or `https://<host>:8080/v1`) with the bearer token from `~/.config/llama.cpp-inkling/api-key`.

## Follow upstream `ggml-org/llama.cpp`

```bash
inkling/inkling.sh sync            # fetch ggml-org/llama.cpp and merge ggml/master (or pass a bXXXXX tag)
inkling/inkling.sh check           # Metal vs CPU op tests (INK_EVAL=1)
MODEL=/path/to/model.gguf inkling/inkling.sh check   # + stock vs patched 32-chunk KLD & alternating tg64
```

`inkling/UPSTREAM` records the current upstream tag (`b12845`). `check` builds stock `ggml-org` at that exact tag in `build-inkling/stock` and compares KLD against a CPU-only reference and alternating `llama-bench` speed.

## What changed

Inkling 2 runs its middle layers in a loop (48 layer visits of many small ops), originally producing ~5.7k serial Metal dispatches per token (3,670 dispatches in stock `b12845`). The fork reduces decode to **1,044 dispatches/tok (850 barriers/tok)** by eliminating both kernel bottlenecks and graph dispatch/barrier overhead:

- **NVFP4 `mul_mv` (Metal)**: word loads, LUT-free E2M1 decode, 1 sub-block per thread (`NR0=8`), single-base-pointer clamped row offsets.
- **Q8_0 `mul_mv` (Metal)**: vectorized independent simdgroups (`NR0=4`), `packed_float4` loads, row clamping, multi-output same-input `Q8_0` fusion (2–5 consecutive `MUL_MAT` dispatches in a single grid), and `MUL_MAT + CONV_STATE(+ADD)` epilogue fusion for decode.
- **Short-KV `flash_attn_ext_vec`, inline indexed bias & gated epilogue (Metal)**: single-workgroup direct store (`nwg=1`) with zero-regression `kv_lim` heuristic, native banded/relative bias lookup, inline 16-dim indexed-bias projection (`MUL_MAT + FLASH_ATTN_EXT`), direct decode sink passing, and fused sigmoid gate multiply (`FA + SIGMOID + MUL`) in both `fa_vec` and `fa_vec_reduce`.
- **Metal graph reorderer**: view-level memory range tracking and expanded `h_safe` op set for better concurrency.
- **Kernel fusions (Metal)**: `SIGMOID + MUL`, `MUL + L2_NORM (+ MUL)`, `CONCAT + CPY + SSM_CONV` (`CONV_STATE` with dynamic taps, residual add, and fused K/V head `L2_NORM`/`RMS_NORM` + KV-cache `SET_ROWS`), `GET_ROWS + GLU(SITU)` and `GET_ROWS + MUL + MOE_REDUCE (+ CONV_STATE + ADD)` (inlining NVFP4 MoE scale lookup into SITU and MoE output reduction), channel-parallel `ctrl_fg MUL_MAT + LOOP_GATE`, 2-input `ctrl_down` (`[REPEAT +] CONCAT + MUL_MAT`), and dual-output `DEPTH_MIX + RMS_NORM (+ MUL)`.
- **Fused Inkling 2 ops (CPU + Metal)**: `GGML_OP_DEPTH_MIX`, `GGML_OP_LOOP_GATE`, `GGML_GLU_OP_SITU` (softcapped SwiGLU with deferred `scale_weight` in `mul_mat_id_ext`).
- **Load-time derived weights**: `post_load_data` hook folds static router/norm/clip scales once at model load.

## Limits & Upstream

- Tuned and verified on Apple Silicon (Metal). The new ops include CPU reference implementations; CUDA and Vulkan are not targeted.
- Generic Metal improvements are kept cleanly separated locally for human review and manual submission to `ggml-org/llama.cpp` per its contribution policy.

## License

MIT, same as llama.cpp.
