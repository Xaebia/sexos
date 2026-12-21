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

## Variants for the x17: compose_variant.py (E1–E3)

`compose_variant.py` cuts a `nvk_rayquery` image out of a **finished build's** `iso_root`
(never edits the build). It hard-links files (use `--copy` for real copies), writes
`OUT/iso_root` and `OUT/variant.json`, and validates the result against the model above.

```sh
# E1 control: full 79-PD image + the Mesa CI check, nothing else
python3 tools/moonshot-just-enough/compose_variant.py e1 \
    --root iso_root --check /path/to/nvk_sexos_rayquery_check --out /tmp/je-e1

# E2: the NVIDIA limine entry alone loses the 4 optional driver MODULE_PATH lines
python3 tools/moonshot-just-enough/compose_variant.py e2 \
    --root iso_root --check /path/to/nvk_sexos_rayquery_check --out /tmp/je-e2

# E3: programs/ = the check only (~134 MB image); E2+E3 both
python3 tools/moonshot-just-enough/compose_variant.py e2e3 \
    --root iso_root --check /path/to/nvk_sexos_rayquery_check --out /tmp/je-e2e3 \
    --iso --limine limine/limine
```

* **e1** keeps `limine.cfg` byte-identical: 28 MODULE_PATHs, 79 PDs, 19 predicted handoffs.
* **e2** removes, inside `:SexOS with NVIDIA GPU` only, `MODULE_PATH` lines for `denim`,
  `cufflinks`, `sexuvc`, `saddle`: 24 MODULE_PATHs, **75 PDs**, **15 handoffs**, 18 images.
  The four server files stay on disk (other menu entries still reference them), so the
  config text is the only byte saved here. The repo's own `limine.cfg` is untouched.
* **e3** leaves the config alone and replaces `programs/` with the one check binary
  (110 programs -> 1): 134,171,009 + check bytes (minus the 158-byte E2 config delta when
  combined). `--iso` packs with the build's own `xorriso` + `limine bios-install` lines;
  `--boot-img` rebuilds `OUT/iso_root/boot.img` via `scripts/make_boot_image.py` (mtools).
* It refuses an existing `--out`, a missing check, a second E2 edit, or a configured PD set
  that does not equal the model's 79 (e1/e3) / 75 (e2/e2e3).

The check binary is the Mesa CI artifact `bin/nvk_sexos_rayquery_check` (ledger
2026-12-17), not something this repo builds. Run it from Spindle with the path form
`run /bin/nvk_sexos_rayquery_check` (24 chars > `program_store::NAME_BYTES = 16`),
after the x17 release helper has written the variant's `programs/` into /bin. A live
ISO boot does not mount `iso_root/programs` at `/programs`; using that path gives
`not found` (QEMU live-boot 2026-12-21).
Expected markers and the full sequence are in the main-checkout RESULT.md.

## W3 measured lean target (2026-12-21, a20866)

`python3 scripts/lean_image.py VARIANT --check <real 13,545,176-byte check> [--iso]`
runs the same composition and rebuilds `boot.img` from the composed `limine.cfg`;
`--build` runs the sealed normal build first. Measured on the real run 50780602998
iso_root: E1 144 files / 694,523,665 payload bytes; E2 144 / 694,523,507; E3 34 /
147,714,233; E2E3 34 / 147,714,075, packed ISO **148,164,608 B**. (The earlier
134,619,136 B figure was with a 1,800-byte stand-in check, not the real binary.)

On installed x17 the check is at **/bin/nvk_sexos_rayquery_check** (written by
`tools/x17_release.py`); a live QEMU ISO boot has no `/programs` mount — typing
`run /programs/nvk_sexos_rayquery_check` there says "not found". Use
`run /bin/nvk_sexos_rayquery_check` after staging the composed image.

For an x17 test that needs remote typing after reboot, compose e2e3 with
`--keep-program tether`: the default quiet startup (`DEFAULT_STARTUP_MASK`) starts
Tether, so pruning all `/bin` programs without it loses the Tether connection.
The packed ISO with check+tether is 149,258,240 B (vs 148,164,608 B check-only).
