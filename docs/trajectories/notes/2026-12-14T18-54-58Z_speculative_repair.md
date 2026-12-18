# 2026-12-14T18-54-58Z_speculative_repair

- **Timestamp:** `2026-12-14T18:54:58Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=n/a`)
- **Domain:** `sexos-agent-runtime`
- **Verifier:** `PASS` via `/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py docs/agent-repair-fresh.json --remaining docs/agent-repair-remaining.json --verify /tmp/sexos-quix-v2` (repaired=True)

## Task
Build a shared speculative repair engine, verify six development cases and benchmark on fresh coding tasks against Hermes.

## Context
QuixBugs under sandbox-exec, Zebra llama32-3b-mlx4, Vegavis and Tailor host adapters.

## Trajectory
### Turn 1
**Action:**
```
Implement bounded Rust patch search and connect the two host adapters
```
**Observation:**
```
Shared no_std repair module, isolated workspace, deduplication, public pass stop and model fallback.
```

### Turn 2
**Action:**
```
cargo build --offline --locked -p vegavis -p tailor-core --bin vegavis --example bench_body >/tmp/v3build 2>&1
```
**Observation:**
```
Finished dev profile.
```

### Turn 3
**Action:**
```
cargo test --offline --locked -p sex-agent -p tailor-core -p vegavis >/tmp/v3tests 2>&1
```
**Observation:**
```
8 + 36 + 56 tests passed, 0 failed.
```

### Turn 4
**Action:**
```
CARGO_TARGET_DIR=/tmp/sex-route-target cargo check --offline --locked -p tailor --target x86_64-sex-app.json -Zbuild-std=core,alloc --release >/tmp/v3target 2>&1
```
**Observation:**
```
Finished release profile with one Tailor warning.
```

### Turn 5
**Action:**
```
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 docs/agent-repair-dev.json --suite development >/tmp/v3dev 2>&1
```
**Observation:**
```
Both apps passed 6/6 with no inference. SHA-256 hashes frozen before fresh selection.
```

### Turn 6
**Action:**
```
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 docs/agent-repair-fresh.json --suite fresh >/tmp/v3fresh 2>&1
```
**Observation:**
```
Tailor 2/6, Vegavis 0/6, Hermes 0/6. Both native proposals for max_sublist_sum passed public tests but failed hidden tests.
```

### Turn 7
**Action:**
```
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 docs/agent-repair-remaining.json --suite remaining >/tmp/v3remaining 2>&1
```
**Observation:**
```
Extended to the remaining compatible tasks with no repair policy changes. See docs/agent-repair-remaining.json.
```

### Turn 8
**Action:**
```
python3 scripts/agent_repair.py example.py below examples.jsonl --app vegavis
```
**Observation:**
```
Framework launcher failed realpath inside the sandbox. Starting the framework interpreter directly fixed the preview. Both adapters returned an isolated comparison diff with the original preserved.
```

### Turn 9
**Action:**
```
python3 scripts/test_agent_repair.py
```
**Observation:**
```
Ran 2 tests. OK.
```

### Turn 10
**Action:**
```
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py docs/agent-repair-fresh.json --remaining docs/agent-repair-remaining.json --verify /tmp/sexos-quix-v2
```
**Observation:**
```
Tasks per profile 12
Verified all outcomes against pinned source and tests
profile edits explicit_tests passed calls input cached output tokens/pass uncached+output/pass Zebra_s/pass wall_s/pass incl_verify_s/pass 
hermes 11 11 2 30 46739 27473 3842 25290.5 11554.0 54.69 59.91 60.944 
vegavis 5 5 2 16 15380 5726 3052 9216.0 6353.0 35.41 38.85 39.249 
tailor 11 8 4 35 28175 20232 3477 7913.0 2855.0 16.66 18.9 19.423 
profile total_tokens total_verified_s local_trials local_passes verified_local blocked_duplicates
hermes 50581 121.889 0 0 0 0
vegavis 18432 78.497 52 2 1 0
tailor 31652 77.693 52 2 1 5
```

## Verifier Notes
Independent replay checks successful and unsuccessful outcomes. The six development cases informed the mutation rules.
