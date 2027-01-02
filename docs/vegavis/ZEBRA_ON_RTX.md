# Vegavis + SOMA + Zebra on the RTX (`P11`)

Vegavis (`apps/vegavis`) builds directly on `#1601`'s `zebra serve` RTX integration (`apps/zebra` + `crates/zebra-satin` + `sexgpu-nv`, zero `llama.cpp`) with local SOMA model discovery, fail-closed header inspection, RTX backend configuration, and measured inference telemetry.

## Architecture

1. **SOMA Model Discovery & Quantization Picker (`apps/vegavis/src/soma_models.rs`)**:
   - Scans `settings.soma_dir` (`--soma-dir=`), `SEXOS_SOMA_DIR`, `~/.soma/models`, `~/.soma`, `/models`, `@/models`, `@/system/soma/models`, and local `models/`.
   - Parses GGUF v2/v3 headers (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_XS`), Safetensors JSON headers (+ sibling `config.json`), and Zebra weight manifests (`.zebra.json` / `.zebra.toml`).
   - Bounded header-only reads (`<= 16 MiB`) extract architecture, context length, layer count, quantization, and estimated RTX VRAM budget (weights + f16 KV cache + 64 MiB runtime overhead) without loading multi-GiB tensor weight blobs into CPU RAM.
   - Fail-closed validation rejects `..` path traversal, NUL bytes, symlinks escaping scan roots, invalid magic/versions, and oversized headers/KV/tensor counts.

2. **Direct `#1601` Zebra Serve & RTX Wiring (`apps/vegavis/src/app.rs`, `platform.rs`)**:
   - Uses `#1601`'s real OpenAI-compatible HTTP/SSE client (`apps/vegavis/src/net.rs`: `Job::Models`, `Job::Chat` against `http://127.0.0.1:8080/v1`) with zero duplicate IPC.
   - Probes live SexOS RTX readiness via `sexgpu-nv`'s existing `NVK_CAPABILITY_OP` / `NVK_CAP_SERVICE_EPOCH` (`SWEEP_SLOT`), without introducing new PDX opcodes.
   - `spec/allocations/config/0096.toml` (`sex_config::id::ZEBRA_RTX_BACKEND`, key `zebra.rtx_backend`: `auto`, `rtx`, `cpu`) provides the persistent system-wide backend preference read by Vegavis on SexOS.
   - Toolbar exposes discovered SOMA models with `[QUANT]` badges and VRAM fit tooltips, an `RTX ON` / `RTX` / `CPU` pill, Settings overrides (`Zebra RTX`, `SOMA models`), and CLI flags (`--soma-dir=`, `--quant=`, `--rtx`, `--cpu`) alongside `#1601`'s `--server=` and `--ask=`.

3. **Measured Performance & Hardware Telemetry (`apps/vegavis/src/bench_log.rs`)**:
   - Wall-clock `LatencyTimer` hooks directly into `#1601`'s `App::ask` -> `Reply::Event` -> `App::finish` lifecycle to measure `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `total_ms`, `prompt_tokens`, `completion_tokens`, and `cached_tokens` (`usage.prompt_tokens_details.cached_tokens`).
   - Preserves `#1601`'s `[vegavis.answer]` serial line unchanged while emitting structured `[vegavis.zebra]` telemetry (`hw_verified=true` only when `sexgpu-nv` reports RTX live and RTX is active) and persisting `zebra_bench.jsonl` + `zebra_bench_summary.json`.
