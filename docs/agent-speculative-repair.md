# Speculative repair for Vegavis and Tailor

The [shared Rust engine](../crates/sex-agent/src/repair.rs) tries up to ten distinct single edits on a small Python function. It can change a comparison, arithmetic or bitwise operator, adjust a recursive range, reorder arguments, unwrap a yielded call or switch an iteration source. This is a limited line-based search. It does not parse arbitrary Python syntax. Candidate tests run sequentially and stop at the first public pass.

The engine takes a callback for testing and leaves file access to its caller. Both host adapters use the same [single-file workspace](../scripts/agent_repair_workspace.py). It tests proposals without changing the working file, remembers results by source hash within an attempt and rejects previously failed writes. The host checks the original content before committing a locally tested candidate. If search fails, the coding benchmark falls back to the app's model loop. A successful write ends the attempt without an extra model call. Two repeated failed writes end an unproductive loop. Final scoring always runs the tests again from the saved edit.

This integration is available through the host adapters. The interactive SexOS apps do not have a Python sandbox or automatic permission to edit user files.

## Try it without a model

Build the host binaries as described in [agent runtime](agent-runtime.md#reproduce). The preview command needs macOS sandbox-exec and Python. It operates on a temporary copy, prints a diff on success and leaves the original alone. Use JSON lines with one pair of positional arguments and expected result per line, for example `[[3, 4], true]` for a two-argument comparison. Only small, single-file Python functions using the restricted builtins in [the runner](../scripts/agent_code_tests.py) are supported.

```sh
python3 scripts/agent_repair.py example.py below cases.jsonl --app vegavis
python3 scripts/agent_repair.py example.py below cases.jsonl --app tailor
```

## Evaluation

Both apps passed 6/6 on the [development set](agent-repair-dev.json) with one local candidate each and zero model tokens. These six failures informed the mutation rules. This result measures regression coverage. It does not estimate performance on other tasks.

The [fresh run](agent-repair-fresh.json) used the next six eligible tasks in alphabetical order from the same [pinned QuixBugs revision](https://github.com/jkoppel/QuixBugs/tree/4257f44b0ff1181dedaedee6a447e133219fcebf). Engine, workspace, adapters, benchmark and fixture code hashes are in both reports. Task selection took place after freezing these files. A task needs at least four JSON cases, a reference that passes this sandbox and a buggy version that fails at least one of the first two cases. The report records exclusions. No reference code or hidden examples are sent to the agents. These are public tasks, so prior model exposure is possible. See the [upstream license](agent-code-QuixBugs-LICENSE.txt).

One attempt per task and client, rotating order, fresh disposable workspace, same local Zebra model, seed 42, temperature zero, six model requests at most and 384 output tokens per request. Each client gets the same visible prompt, file tools, tests and 30-event ceiling. The native engine uses part of that allowance for internal candidate tests and can skip inference. Hermes runs its ordinary AIAgent loop with the same public test-on-save service. The model cannot call the internal staging operation. The comparison includes differences in orchestration and system prompts. It does not isolate the Rust implementation from the prompt design.

A verified repair must change the file and pass both visible and held-out tests in independent reruns. The first two examples are public. All remaining examples are held out. A correct-looking answer without a saved edit earns no credit. Totals charge all attempts, including failures, divided by verified successes. Wall time includes candidate generation, tests, model calls and final verification. It excludes fixture preflight, server startup and Hermes agent construction. Native adapter subprocess startup is included. The machine and prefix cache are shared, so one run does not establish stable latency. Token counts measure inference demand. They do not include CPU energy or establish a dollar price.

### First six fresh tasks

| Client | Verified | Model calls | Total tokens | Total seconds | Tokens per success | Seconds per success |
|---|---:|---:|---:|---:|---:|---:|
| Hermes | 0/6 | 14 | 23,945 | 65.11 | undefined | undefined |
| Vegavis | 0/6 | 7 | 7,836 | 39.17 | undefined | undefined |
| Tailor | 2/6 | 16 | 15,534 | 47.48 | 7,767 | 23.74 |

Tailor solved `get_factors` and `kth` through model fallback. Each native client tried 35 local candidates. Only one passed the public examples, and it failed the hidden cases on `max_sublist_sum`. The first fresh run therefore shows no verified wins attributable to the local proposals. The sandbox disallowed `float` in the Hermes repair for that task. A separate diagnostic with `float` available still failed the all-negative input.

### Extension

After observing sparse successes on the first fresh tasks, we ran [all remaining compatible cases](agent-repair-remaining.json) under the same rules. The draw excludes the first six development cases and the entire first fresh draw, including its exclusions. Only the suite selection and reporting options were extended. This extension was decided during evaluation and is reported separately. The combined result is exploratory.

| Extension only | Verified | Tokens per success | Seconds per success |
|---|---:|---:|---:|
| Hermes | 2/6 | 13,318 | 28.39 |
| Vegavis | 2/6 | 5,298 | 19.66 |
| Tailor | 2/6 | 8,059 | 15.11 |

All three clients repaired `quicksort` and `sieve` in the extension. None solved `pascal`, `possible_change`, `powerset` or `subsequences`. Both native clients solved `quicksort` with one local comparison edit and no inference.

### Combined results across 12 fresh tasks

| Client | Verified | Model calls | Total tokens | Total wall seconds | Tokens per success | Wall seconds per success |
|---|---:|---:|---:|---:|---:|---:|
| Hermes | 2/12 | 30 | 50,581 | 121.89 | 25,290.5 | 60.94 |
| Vegavis | 2/12 | 16 | 18,432 | 78.50 | 9,216 | 39.25 |
| Tailor | 4/12 | 35 | 31,652 | 77.69 | 7,913 | 19.42 |

Tailor used 68.1% less measured time and 68.7% fewer nominal tokens per success than Hermes. Vegavis used 35.6% less time and 63.6% fewer tokens. Token pricing also depends on the mix. Per verified repair the respective uncached input, cached input and output counts are 9,633 / 13,736.5 / 1,921 for Hermes, 4,827 / 2,863 / 1,526 for Vegavis and 1,985.75 / 5,058 / 869.25 for Tailor. Each app used less of every category than Hermes. This would lower token charges at the same positive rates. The local run did not measure dollar spend or energy.

The win cannot be attributed to speculation alone. Each native client tested 52 local candidates. Two passed visible cases and only one survived hidden verification. Most verified fixes required the model. Tailor rejected five repeated failed writes. Vegavis saved edits on only five of 12 tasks. Two public examples were insufficient to certify the local patch on `max_sublist_sum`. Keep the preview under review and measure a larger suite before enabling automatic edits. Further changes should be evaluated on a new holdout.

The reports retain the engine and adapter hashes used for each draw. After starting the extension we added compatibility for the Homebrew Python framework launcher and a class-level type annotation. The benchmark and independent replay used the same standalone Python 3.14 interpreter. These maintenance edits do not change the measured Rust engine or the test cases.

## Reproduce

Use the [host build and Zebra setup](agent-runtime.md#reproduce) and [QuixBugs checkout](agent-code-benchmark.md#reproduce). Run from the workspace root. Historical results are preserved by writing new runs to temporary files.

```sh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 /tmp/dev.json --suite development
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 /tmp/fresh.json --suite fresh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 /tmp/remaining.json --suite remaining
```

Replay the archived edits without a model. Omit `--verify` for accounting only. Use `--per-million INPUT CACHED OUTPUT` with three prices to compute monetary inference cost per pass at those rates.

```sh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py docs/agent-repair-dev.json --verify /tmp/sexos-quix-v2
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py docs/agent-repair-fresh.json --verify /tmp/sexos-quix-v2
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py docs/agent-repair-fresh.json --remaining docs/agent-repair-remaining.json --verify /tmp/sexos-quix-v2
```

## Interactive SexOS

Open a writable project in Loom for Vegavis or select the project workspace in Tailor. Install the SexOS Python program with CPython support. From either app's composer, run:

```text
/repair calc.py calc-tests.json
/repair-apply
```

The paths are relative to the project. The first command previews a diff. The second applies that preview if the project, source and test manifest still match. The verifier runs in a hidden Python child with the staged input file grant and without network access. Candidate evaluation runs synchronously in the preview command.

The manifest contains a function name and two nonempty arrays of pairs. Each pair contains positional arguments and the expected result. The original must fail an example. Each proposed edit must pass every example and counterexample. Derive counterexample outputs from the specification or an independent reference, especially at boundaries where a plausible edit could give the wrong result.

```json
{
  "function": "below",
  "examples": [[[4, 4], false]],
  "counterexamples": [[[3, 4], true], [[5, 4], false]]
}
```

The preview supports the same bounded single-file Python repair search as the host adapters. A project path must fit in SexOS's launch arguments. The verifier allows a restricted subset of Python and stops a child that exceeds its runtime limit.

## Counterexample holdout

The new holdout has six authored Python functions covering budget boundaries, runs of repeated values, rotation, indexed pairs, aggregation and trimming. It was authored after freezing the repair search and benchmark acceptance policy. The new cases extend beyond the previous QuixBugs tasks. Each client received the same examples and targeted edge checks through its test tool. Final scoring replayed additional withheld inputs. The recorded comparison uses the host adapters and the same Zebra model, token budgets and rotating order as the previous runs. The fixture file includes reference functions so the expected values can be inspected.

```sh
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_bench.py /tmp/sexos-hermes-bench /tmp/sexos-quix-v2 /tmp/counterexample-results.json --holdout docs/agent-counterexample-holdout.json
/tmp/sexos-hermes-bench/.venv/bin/python scripts/agent_code_summary.py /tmp/counterexample-results.json --verify docs/agent-counterexample-holdout.json
/tmp/sexos-hermes-bench/.venv/bin/python scripts/test_repair_counterexamples.py --holdout docs/agent-counterexample-holdout.json
```

A regression replay of the previous `max_sublist_sum` result passed the two original examples and returned 13 for `[3, 4, 5]`, whose expected result is 12. Adding that case rejected the edit. The bounded local search found no replacement. On the six new tasks, the local search alone found the same three verified patches with and without the extra cases. This suite therefore tests the end-to-end acceptance policy and does not show an increase in local search coverage caused by counterexamples.

| Agent | Verified repairs | Total model tokens | Total seconds | Tokens per verified repair | Seconds per verified repair |
|---|---:|---:|---:|---:|---:|
| Hermes | 0/6 | 27,926 | 52.07 | Undefined | Undefined |
| Vegavis | 3/6 | 5,199 | 24.24 | 1,733 | 8.08 |
| Tailor | 3/6 | 2,959 | 16.85 | 986.33 | 5.62 |

Each native client tested 15 distinct local candidates across the six tasks. The three verified repairs all used local candidates. The apps spent inference on attempts that did not produce a verified repair. Hermes made edits on all six tasks, but none passed all required tests. Relative to Hermes, Vegavis used 81.4% fewer total tokens and Tailor used 89.4% fewer. Those percentages compare the full runs. The sample is six small, authored tasks. The new acceptance tests catch the historical false pass, and the holdout's examples-only replay found the same three local successes. A larger study would be needed to estimate a change in pass rate across tasks.

[Holdout fixtures](agent-counterexample-holdout.json) · [Raw results](agent-counterexample-results.json)
