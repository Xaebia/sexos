# Verified repairs on QuixBugs

This page records the original baseline. See [speculative repair](agent-speculative-repair.md) for the new engine, development and fresh suites, and updated reproduction commands.

## First run

| Client | Edited tasks | Explicit test runs by task | Verified | Model calls | Tokens per verified repair | Uncached input + output per repair | Zebra seconds per repair |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hermes | 6 | 6 | 4/6 | 12 | 4,536.5 | 2,629.75 | 13.44 |
| Vegavis | 3 | 4 | 3/6 | 10 | 3,733.0 | 2,590.33 | 15.57 |
| Tailor | 6 | 6 | 4/6 | 20 | 4,923.75 | 1,929.75 | 15.94 |

| Task | Hermes | Vegavis | Tailor |
|---|---|---|---|
| bitcount | Pass | Pass | Pass |
| bucketsort | Pass | No edit | Fail |
| find_first_in_sorted | Fail | No edit | Fail |
| find_in_sorted | Pass | Pass | Pass |
| flatten | Fail | No edit | Pass |
| gcd | Pass | Pass | Pass |

Vegavis used 17.7% fewer nominal tokens per verified repair than Hermes and solved one fewer task. Two unedited attempts hit the generation limit. Tailor tied Hermes on verified repairs and used 8.5% more nominal tokens per repair. Excluding cache hits lowers Tailor's count to 26.6% below Hermes. Hermes was fastest by measured inference seconds per success. With only six tasks these differences are descriptive.

The per-repair cost comparison depends on pricing. For example, let I, C and O be prices per million uncached input, cached input and output tokens. Tailor costs less than Hermes in this run when `1028 I > 1087.25 C + 328 O`. This accounts for Tailor generating more output per repair. It does not assume cache hits are free.

### Where the budget went

Failed attempts consumed 6,221 tokens for Hermes, 4,838 for Vegavis and 14,529 for Tailor. Four Tailor inference requests resubmitted byte-identical edits within a task. Those requests account for 5,572 tokens, 28.3% of its total. This is the cost of whole requests containing repeated edits. The savings from stopping earlier have not been measured. A useful next experiment is to reject a repeated edit with unchanged test failures and switch strategies before retrying. For Vegavis the larger issue is reaching a first valid write.

## What counts

Each agent gets one fresh copy of each buggy Python program as `solution.py`. The answer is the final file. A success requires a real edit and all public and held-out tests passing when independently rerun. A claim in chat earns no credit. Every request for every attempt contributes to cost, including failed edits, repeated calls and truncated outputs.

The six tasks are the first six alphabetically with JSON tests at [QuixBugs revision 4257f44](https://github.com/jkoppel/QuixBugs/tree/4257f44b0ff1181dedaedee6a447e133219fcebf). The first two upstream examples per task are public. The other 31 examples are held out. The runner checks that the original fails a visible case and the upstream reference passes both groups. It passes inputs to the isolated candidate process and compares results with the expected values in the parent. Test files and reference solutions stay outside the workspace. The candidate has no import or filesystem API and runs under macOS sandbox-exec with a CPU limit and wall timeout. The language subset is intended for these small pure-Python functions.

We froze the shared router and request builders after fixing the original read suite and before selecting these tasks. The [report](agent-code-results.json) includes their SHA-256 hashes, each attempt's final edit, public and hidden status, executed tool events, per-call counts and timings. The tasks are public and may be present in model training. This is a small single-function repair benchmark with one attempt per client and task. It does not establish general repository-scale performance. [QuixBugs license](agent-code-QuixBugs-LICENSE.txt).

## Comparison conditions

- All three clients use Zebra serving `llama32-3b-mlx4`, seed 42, temperature zero, up to six inference requests per task and 384 generated tokens per request. The order rotates across tasks. A single local server can reuse prefixes between requests.
- A common host adapter offers exactly `read_file`, `write_file` and `run_command` with identical schemas and paths. Only the literal program `tests` is accepted. Writes run the public tests automatically. Explicit test calls are tracked separately. The same initial prompt includes the observed public failure for all three clients.
- Hermes runs AIAgent with registered benchmark handlers. Vegavis runs its host chat builder, assembler and turn gates. Tailor runs its provider parser and agent loop with a host workspace and tool runner. The harness grants benchmark writes and tests only in temporary workspaces. The apps keep their own system prompts and message serialization. Tool schemas are normalized at the inference boundary. This measures the three agent loops under a common tool contract, outside their production GUIs and normal approval latency.
- Count nominal tokens as prompt plus completion. Subtract cached input for a second measure of uncached work. For prices per million tokens, multiply uncached input, cached input and output by their respective rates, sum across all attempts and divide by one million times the number of successes. No price or power draw is assumed. Timings include shared workstation load.

## Reproduce

Use the [host build, pinned Hermes checkout and Zebra startup instructions](agent-runtime.md#reproduce). On macOS, with Zebra running, use an empty directory for the QuixBugs checkout.

```sh
git clone https://github.com/jkoppel/QuixBugs.git /tmp/sexos-quix-v2
git -C /tmp/sexos-quix-v2 checkout 4257f44b0ff1181dedaedee6a447e133219fcebf
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_tests.py /tmp/sexos-quix-v2
/tmp/sexos-hermes-bench/.venv/bin/python scripts/test_agent_code.py
```

Replay the saved edits without inference or running Hermes. Omit `--verify` for accounting only. Add `--per-million INPUT CACHED OUTPUT` with numeric rates for cost in the same currency.

```sh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py docs/agent-code-results.json --verify /tmp/sexos-quix-v2
```
