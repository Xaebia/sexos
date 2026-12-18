# Shared agent runtime and Zebra benchmark

The dependency-free `sex-agent` crate uses Rust core and alloc. Vegavis and Tailor each own one inference lane. Each lane assigns run IDs, refuses overlapping requests and ignores stale completions. It keeps the last 64 receipts in RAM with the session, route, JSON body size, requested craft count, outcome and server token counts when available. Missing usage stays unknown. These receipts cover primary model requests. Background helpers, model discovery and warm-up are outside this journal. The apps still own their tool loops, approval policy, transport and history. There is no persistent cross-app session service yet.

See the [shared repair engine and fresh coding results](agent-speculative-repair.md) for isolated patch preview and verification.

## Use

- In Vegavis select the default OpenAI-compatible server, then ask `What is 17 + 8?`. The default server can be on another computer. Select crafts in the Soma window.
- In SexOS Tailor with network access use `/zebra 8080` for a Zebra server listening on loopback. Add one loaded Soma hash after the port to mount it at strength 1. Set `/model` to the served model name if needed. Use `/runs` for recent receipts and `/zebra off` to restore the session's provider. The local request skips provider keys, proxies and OAuth refresh.
- Both quick paths send one question and a short system instruction, retain selected mounts and suppress tool execution. The exchange remains in chat history for subsequent normal turns. Use ordinary chat for follow-up questions or work requiring tools. Vegavis emits receipts under `[vegavis.run]`.

Soma verifies its bundle in Vegavis. The shared serializer validates hash format and scale. Tailor trusts the operator's hash-to-adapter mapping on the server. Zebra must already have the matching adapter loaded.

## Automatic Zebra routing

Ask normally in either app. The shared Rust router uses the latest user message and keeps its scope through tool results. It does no model inference. Short arithmetic and inline text transformations can skip tools. A request such as “Read settings.ini and defaults.ini and return the difference” selects just the file reader. The runtime can immediately queue up to four literal leaf filenames through each app’s existing tool loop. Other filenames, including references found in file contents, still need model calls. A filename in the latest result can guide the next read when the person explicitly asks to follow references. When the router estimates it has the requested inputs, it removes tool schemas and adds a final-answer instruction to the wire request only. Mixed requests and unrecognized phrasing generally keep the full agent. This is a conservative English heuristic and can misclassify intent.

Automatic routes keep conversation history and custom instructions. Default system text is shortened and Vegavis skips building the skill and MCP catalogs on compact routes. Explicit `/quick` still isolates a single question. Named providers retain their existing behavior. Compact routes reject out-of-scope calls. Scope is additional to the app's workspace and approval checks.

## Read regression after the four fixes

Both apps passed 9/9 with the same fixtures and scoring code in [the new run](agent-read-results.json). Vegavis used 2,796 tokens in total and Tailor used 3,048, or 310.7 and 338.7 per verified result. These are development cases. See the separate [QuixBugs repair benchmark](agent-code-benchmark.md) for performance on tasks outside this tuning set.

- The runtime computes checked integer sums when all successful inputs are single fields with a shared key. Different keys, overflow, and ambiguous records do not produce a computed hint.
- For a requested reference in a simple assignment, the router names the literal leaf in its next-read instruction. The model must still call the tool through normal gates.
- For reports based on a single field it asks for the verbatim value, preventing the two invented excerpts in this run. The model still generates the answer. The runtime does not guarantee factuality for arbitrary reports.

Run the two clients against a running Zebra server or rescore offline.

```sh
python3 scripts/agent_task_bench.py --native-only /tmp/read-regression.json
python3 scripts/agent_task_summary.py docs/agent-read-results.json
```

## Historical multi-step benchmark

Use the build, Hermes checkout and Zebra commands below. Then run

```sh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_task_bench.py /tmp/sexos-hermes-bench /tmp/tasks.json
python3 scripts/agent_task_summary.py /tmp/tasks.json
```

Nine temporary workspace tasks per client exercise real reads, linked manifests, three-hop lookup, comparison and arithmetic. The host Vegavis adapter uses its request builder, assembler, turn gates and executor. Tailor uses its real provider parser and agent with a read-only host filesystem implementation. Hermes uses AIAgent and its registered file tool in an isolated home. The clients share a local Zebra instance and rotate order. Each gets only `read_file`, five model requests at most, seed 42, temperature zero and 96 generated tokens per request. A proxy limits model calls to fixture paths, rejects malformed tool requests and reframes completed responses for streaming parsers. The benchmark exercises agent logic outside the GUI and excludes network variability from remote providers.

Every success requires tool results matching the fixture contents and call IDs, plus a normal model stop. Six prompts demand exact text after trimming. The three open reports accept a terminal identifier with optional punctuation or Markdown. The secondary terminal-value diagnostic relaxes formatting for all nine. After inspecting the first scores we added a check that every fenced excerpt appears in an actual input file. We rescored all saved responses with this check. It cannot rule out unsupported claims elsewhere in prose. Raw totals include failed attempts. Divide summed prompt and output tokens by successes for nominal token cost. Subtract cached input tokens before division for a second measure of uncached work. Zebra time sums HTTP inference durations. Host startup, app initialization and tool execution have different overheads, so the wall timestamps are diagnostic only. Prefix reuse occurs even with Zebra's disk cache disabled. A single run under shared workstation load cannot establish stable latency, power consumption or dollar savings. There are no file edits, shell commands, mounted crafts or external services in this suite.

### Observed results

The checked-in [report](agent-task-results.json) contains all 27 attempts on llama32-3b-mlx4. The scorer can be rerun without a model. Append `--per-million INPUT CACHED OUTPUT` to the summary command with three numeric prices in the same currency for a hypothetical bill.

| Client | Verified | Correct value with excerpt check | Model calls | Prompt + output | Tokens per verified success | Tokens per correct value |
|---|---:|---:|---:|---:|---:|---:|
| Hermes | 0/9 | 4/9 | 19 | 27,062 | undefined | 6,765.5 |
| Vegavis | 5/9 | 5/9 | 15 | 2,781 | 556.2 | 556.2 |
| Tailor | 5/9 | 5/9 | 15 | 3,033 | 606.6 | 606.6 |

Hermes returned four correct values wrapped in prose on exact-output tasks. No relative cost per strict success exists against a zero denominator. Relaxing formatting while retaining the read and excerpt checks gives 91.8% and 91.0% lower nominal token cost per correct value respectively. Counting only uncached input plus output gives 447.4 tokens per verified success for Vegavis and 429 for Tailor. The apps sometimes share a cached prefix, so this ranking can depend on order.

Both Rust clients missed the port sum and the manifest reference. They also produced correct final identifiers with fabricated excerpts on the ticket and database tasks. Those two failures explain the gap between seven terminal matches and five verified successes. Three tasks had all input filenames in the request. The Rust clients executed those reads before inference and sent no tool schema for synthesis. The other six required the model to select subsequent files. Hermes received its native reader schema throughout. The clients use the same fixtures and budgets but different prompts and execution strategies. This is a small development suite used while tuning the router. It does not establish performance on unseen repositories or general agent workloads.

For an offline check of both compiled host adapters, run `python3 scripts/agent_route_smoke.py`. It uses real temporary files with scripted responses and contributes no benchmark measurements.

## Historical first responses before automatic routing

The [raw report](agent-zebra-results.json) contains six questions per profile. On this Mac's Apple M5, Zebra served llama32-3b-mlx4 with a 65,536-token window. The Hermes checkout was 48bc1200557b2cc8d043319b43e4bb227e1a468d. The local Zebra checkout was b0ae115d7d21a4a58d36f1fbd2ffc40002c4194f. The test used the existing release binary. No craft was mounted during timing.

| Profile | Exact answers | Prompt tokens | Cached | Generated | Total Zebra time | Median time |
|---|---:|---:|---:|---:|---:|---:|
| Hermes with tools disabled | 4/6 | 3388 | 1524 | 7 | 3632.76 ms | 586.65 ms |
| Shared quick mode | 5/6 | 250 | 30 | 7 | 775.02 ms | 135.26 ms |
| Vegavis ordinary | 1/6 | 6034 | 38 | 99 | 12466.40 ms | 2012.41 ms |
| Tailor ordinary | 1/6 | 7222 | 42 | 90 | 14458.24 ms | 2438.38 ms |

Hermes ran AIAgent with empty conversation history, disabled tools, project context, memory and background review. The native profiles use the production Rust request builders. Quick mode checks both apps emit identical messages and no tools, then measures one request. The harness normalizes sampling, model, stream mode and output limit for all profiles. Hermes receives the measured response reframed as SSE when requested. Timings cover the local Zebra HTTP round trip only. Startup, UI, prompt construction and tool execution are excluded. Prefix reuse remains enabled and cached tokens are reported. Each question ran once per profile in rotating order.

The strict check strips surrounding whitespace and requires an exact answer and stop finish. Quick mode answered Silver instead of silver. Each ordinary profile requested tools on five questions. Those turns stop at the first tool request, so the ordinary rows measure overhead and direct answers only. They cannot establish completed coding task quality. The sample measures a compact prompt strategy, not Rust versus Python execution speed, energy, financial savings or model training quality.

## Reproduce

Run from the SexOS workspace with the indicated model, Zebra executable, Python 3.14 and uv. Use an empty destination for the Hermes checkout.

```sh
cargo build --locked -p vegavis -p tailor-core --bin vegavis --example bench_body
git clone https://github.com/NousResearch/hermes-agent.git /tmp/sexos-hermes-bench
git -C /tmp/sexos-hermes-bench checkout 48bc1200557b2cc8d043319b43e4bb227e1a468d
uv sync --directory /tmp/sexos-hermes-bench --python 3.14 --frozen --no-dev --no-install-project
sexwork/zebra-lora/target/release/zebra serve models/llama32-3b-mlx4.gguf --host 127.0.0.1 --port 18440 -c 65536 -t 6 --no-cache
```

In a second terminal run the following commands. The summary can also read the checked-in JSON without Hermes or Zebra.

```sh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_zebra_bench.py /tmp/sexos-hermes-bench /tmp/agent-results.json
python3 scripts/agent_bench_summary.py docs/agent-zebra-results.json
cargo test --locked -p sex-agent -p tailor-core -p vegavis
cargo check --locked -p tailor --target x86_64-sex-app.json -Zbuild-std=core,alloc --release
```

For the separate craft smoke test, start Zebra with the matching model and `--port 18441 --craft blake3:HASH=/path/to/adapter`, substituting the full hash and adapter folder from the active epoch. Run `python3 scripts/agent_craft_smoke.py /path/to/bundle.soma 18441`. The script requires a single active craft. It checks the verified bundle, both serialized mounts, streamed completion and usage. It does not evaluate the craft's accuracy.
