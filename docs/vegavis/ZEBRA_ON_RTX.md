# Vegavis + SOMA + Zebra on the RTX (`P11`)

Vegavis (`apps/vegavis`) integrates directly with local SOMA model collections (`~/.soma/models`) and `#1574`'s Zebra inference engine (`apps/zebra` + `sexgpu-nv` Satin/Bobbin RTX 3070 backend) with **zero `llama.cpp`**.

## Architecture

1. **SOMA Model Discovery & Quantization Picker (`apps/vegavis/src/soma_models.rs`)**:
   - Scans `SEXOS_SOMA_DIR`, `~/.soma/models`, `~/.soma`, `/models`, `@/models`, and local `models/`.
   - Parses GGUF v2/v3 headers (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_XS`), Safetensors JSON headers (+ sibling `config.json`), and Zebra weight manifests (`.zebra.json` / `.zebra.toml`).
   - Bounded header reads (`<= 16 MiB`) extract architecture, context length, layer count, quantization, and estimated RTX VRAM budget (weights + f16 KV cache + 64 MiB runtime overhead) without loading tensor blobs into CPU RAM.
   - Fail-closed validation rejects `..` path traversal, NUL bytes, symlinks escaping scan roots, and oversized headers.

2. **Vegavis <-> Zebra IPC Client (`apps/vegavis/src/zebra_client.rs`)**:
   - **PDX & Config Allocations**:
     - `spec/allocations/config/0096.toml`: `ZEBRA_RTX_BACKEND` (`zebra.rtx_backend`: `auto`, `rtx`, `cpu`).
     - `crates/sex-pdx/src/nvidia_gpu.rs`: `ZEBRA_RTX_OP_QUERY` (`0x352`), `ZEBRA_RTX_OP_SUBMIT` (`0x353`), `ZEBRA_RTX_OP_POLL` (`0x354`) plus `ZebraRtxQueryReply` / `ZebraRtxPollReply`.
   - **Transport Seam (`ZebraTransport`)**:
     - `ZebraHttpTransport`: connects to Zebra's OpenAI-compatible HTTP/SSE service (`http://127.0.0.1:8080/v1`) and probes `sexgpu-nv` RTX readiness on SexOS (with `zebra run` fallback when `zebra serve` is not listening on SexOS).
     - `MockZebraTransport`: host unit/integration test transport (`--mock-zebra`) that streams incremental chunks and simulates offline/RTX-unavailable errors. Always records `backend=host-test-mock` and `hw_verified=false` (never fakes hardware execution).
   - **GUI & CLI Controls**:
     - Toolbar SOMA model & quantization selector, `RTX` / `CPU` toggle pill, refresh button, Settings RTX/SOMA overrides, and CLI flags (`--soma-dir=`, `--model=`, `--quant=`, `--rtx`, `--cpu`, `--prompt=`, `--max-tokens=`).

3. **Measured Performance & Hardware Telemetry (`apps/vegavis/src/bench_log.rs`)**:
   - Wall-clock `LatencyTimer` captures `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `total_ms`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `quant`, and `backend`.
   - Logs structured `[vegavis.zebra]` lines to the SexOS serial record (`hw vegavis.zebra` in Spindle) and persists `zebra_bench.jsonl` + `zebra_bench_summary.json`.
