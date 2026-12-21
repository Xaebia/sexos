# moonshot-just-enough — a host-side closure calculator

A small, stdlib-only Python model that answers: *what does a workload actually need
from SexOS's BOOT graph, and how does that compare with the full boot set?*

It is research output for Moonshot #6; the narrative and the falsifier are in
`sexwork/moonshots/just-enough/RESULT.md` (main checkout, not tracked here). Nothing in
here builds or boots SexOS.

## Try it

```sh
python3 tools/moonshot-just-enough/closure.py facts
python3 tools/moonshot-just-enough/closure.py closure --workload nvk_rayquery
python3 tools/moonshot-just-enough/closure.py check-evidence
python3 -m unittest discover -s tools/moonshot-just-enough -v
```

`--json` on `facts` / `closure` gives machine-readable output; `--root` selects another
checkout.

## What is parsed from real source (no guesses)

| fact | source |
|---|---|
| 61 catalog rows, their targets/slots/program rows | `crates/sex-pdx/src/app_catalog.rs` (`INCARNATIONS`) |
| 15 base PDs in spawn order | `kernel/src/init.rs` `let module_paths = [...]` |
| 58 successor PDs, created in catalog order | `kernel/src/init.rs` successor loop + `INCARNATIONS` |
| 6 optional PDs, created sexacpi → denim → cufflinks → sexuvc → saddle → sexgpu-nv | `kernel/src/init.rs` (sexacpi block + 5 `spawn_opt` calls) + `BOOT`/`DRIVERS` arrays |
| 48 route rows (EARLY 12, LATE 23, PAGING 7, CLOSE 3, SEALED 3), flags and `.needs()` | `crates/sex-pdx/src/boot_routes.rs` (SLOT expressions kept raw) |
| the 42 `[bootgraph.cap.grant` lines a full boot emits | computed from the route rows and compared with the live v524 log |
| Limine module list per menu entry | `limine.cfg` |
| installed file names / build inventory | `sexos_build_spec.toml` |
| real bytes per file | `measurements-2026-12-20.json`, from the official 2026-12-20 asset ISO |

The ISO snapshot: `sexos-1.0.0-daily-2026-12-20-x86_64.iso`,
sha256 `a4a779114bb120420a6222c1020adedec322043eba8831d5735fcbaacd06db8f`, 144 regular
files, 680,980,377 bytes of file payload. `RELEASE_NOTES.md` says that build is
`73acfafcb6a5dd554e1c59cd64e7dfa9647b241b`; `limine.cfg` inside it is byte-identical to
the checkout's. The bytes in that asset ISO are not from a rebuild here.

## The workload declaration

`nvk_rayquery_workload()` in `closure.py` is hand-written because the tree has no
machine-readable workload manifest. Every seed, capability edge and note has an
`Evidence(file, needle)`: an exact substring that must still occur in that file.
`check-evidence` and the test suite fail when a claim's source drifts. A statement
like "sexacpi is needed for WAKE" therefore cannot quietly remain true after the code
changes — but "it is needed" is still a modelled claim, not a theorem.

Three closure numbers come out:

* **functional** — seeds + holders/targets of declared capability edges (13 PDs for
  nvk_rayquery);
* **boot-safe** — functional ∪ the 11 base services kernel init asserts/unwraps ∪ all
  58 successor PDs the INCARNATIONS loop allocates unconditionally (75 PDs);
* **full boot** — every PD created with all six optional modules present (79 PDs,
  the "SexOS with NVIDIA GPU" entry).

"boot-safe" is an **on-paper hypothesis**: its removals rely on zero-id guards checked
in the tests (`service_memory::reserve`, `service_restart::capture`, `boot_memory::
init_bluetooth`, `init_usb_uvc`, `spawn_opt`), and it has not been booted. Only the
proposed x17 experiment can promote it to measured fact.

## Limits

* Parsing is regex/token based on a handful of hand-picked tables; source drift is
  caught only for strings that were anchored on purpose.
* No compiled binary is inspected, no compiler is run, no boot is run.
* GPU hardware presence, PCI lease details, ACPI/Wake state, firmware content, the
  Mesa/NVK runtime and the ray-query check binary itself are outside the model.
* The ISO bytes are a one-day-old daily build of the same commit, not a fresh build.
