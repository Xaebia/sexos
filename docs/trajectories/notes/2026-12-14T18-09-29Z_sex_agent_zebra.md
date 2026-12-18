# 2026-12-14T18-09-29Z_sex_agent_zebra

- **Timestamp:** `2026-12-14T18:09:29Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=n/a`)
- **Domain:** `sexos-agent-runtime`
- **Verifier:** `PASS` via `cargo test --offline --locked -p sex-agent -p tailor-core -p vegavis > /tmp/sex-agent-tests.log 2>&1` (repaired=True)

## Task
Build the shared Rust agent runtime for Vegavis and Tailor, wire in Soma and Zebra, and benchmark against Hermes.

## Context
SexOS workspace, host Vegavis and no_std Tailor. First-response comparison only.

## Trajectory
### Turn 1
**Action:**
```
git clone --depth 1 https://github.com/NousResearch/hermes-agent.git /tmp/sexos-hermes-bench
```
**Observation:**
```
48bc1200557b2cc8d043319b43e4bb227e1a468d
```

### Turn 2
**Action:**
```
uv sync --directory /tmp/sexos-hermes-bench --python 3.14 --frozen --no-dev --no-install-project
```
**Observation:**
```
Installed 76 packages in 84ms
```

### Turn 3
**Action:**
```
Initialize AIAgent against Zebra with -c 8192
```
**Observation:**
```
ValueError: Model llama32-3b-mlx4 has a context window of 8,192 tokens, which is below the minimum 64,000 required by Hermes Agent.
```

### Turn 4
**Action:**
```
sexwork/zebra-lora/target/release/zebra serve models/llama32-3b-mlx4.gguf --host 127.0.0.1 --port 18440 -c 65536 -t 6 --no-cache
```
**Observation:**
```
GET /v1/models returned context_length 65536. Hermes answered 25.
```

### Turn 5
**Action:**
```
Added crates/sex-agent, app run tracking, /quick, Tailor Zebra transport, Soma mounts and benchmark tools.
```
**Observation:**
```
Shared bounded request journal and server usage capture. Host and target checks below.
```

### Turn 6
**Action:**
```
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_zebra_bench.py /tmp/sexos-hermes-bench docs/agent-zebra-results.json
```
**Observation:**
```
HTTP 400 — Error response. AssertionError: No Zebra response
```

### Turn 7
**Action:**
```
Reframe the normalized Zebra result as SSE when requested by Hermes. Run /tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_zebra_bench.py /tmp/sexos-hermes-bench docs/agent-zebra-results.json
```
**Observation:**
```
24 first-response trials saved in docs/agent-zebra-results.json.
```

### Turn 8
**Action:**
```
python3 scripts/agent_bench_summary.py docs/agent-zebra-results.json
```
**Observation:**
```
Quick vs Hermes: 92.62% fewer prompt tokens, 78.67% less Zebra time
```

### Turn 9
**Action:**
```
cargo build --offline -p vegavis -p tailor-core --bin vegavis --example bench_body > /tmp/sex-agent-build.log 2>&1
```
**Observation:**
```
Exit 0
```

### Turn 10
**Action:**
```
python3 scripts/agent_craft_smoke.py ../soma/sleep-demo/demo.soma 18441
```
**Observation:**
```
Both streamed 34 prompt tokens and 1 completion token using blake3:75dcc57d0211c1497ac63a7e91a610f2ec82419d330a0f1c6579555d2d390308
```

### Turn 11
**Action:**
```
target/debug/vegavis /tmp/sex-agent-live.png live http://127.0.0.1:18440/v1 '/quick Reply with just the number 42.'
```
**Observation:**
```
Assistant returned 42. Receipt Complete, usage Some((34, 1)).
```

### Turn 12
**Action:**
```
cargo check --offline --locked -p tailor --target x86_64-sex-app.json -Zbuild-std=core,alloc --release > /tmp/sex-agent-tailor.log 2>&1
```
**Observation:**
```
Finished release profile in 2.23s
```

### Turn 13
**Action:**
```
cargo test --offline --locked -p sex-agent -p tailor-core -p vegavis > /tmp/sex-agent-tests.log 2>&1
```
**Observation:**
```
2 + 35 + 55 passed, 0 failed.
```

## Verifier Notes
92 tests passed. Tailor target checked only. Six exact-match prompts per profile. No downstream tool execution timed.
