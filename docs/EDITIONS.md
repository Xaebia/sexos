# SexOS editions

SexOS ships as editions cut from **one build and one kernel**. An edition is a list in
[`spec/editions.toml`](../spec/editions.toml): which boot services start, which programs go in the
program store, which firmware packs ship, which update channel the machine follows, and
a size budget. `scripts/compose_edition.py` copies the build's own files into each
edition's `iso_root`, byte for byte, and rewrites `limine.cfg` to match.

| Id | Shown as | What it is |
|---|---|---|
| `flagship` | SexOS Deluxe | The full desktop with every app |
| `ultralight` | SexOS Lite | The same desktop with a small app set, for old and low-memory machines |
| `lean` | SexOS NVK Lean | The Lite desktop plus the NVIDIA GPU entry, without the four optional legacy drivers |
| `server` | SexOS Server Desktop | Storage, network, remote admin, VMs, model serving, X9 services; boots to a Spindle console. Server Headless (no desktop services) follows |
| (later) | SexOS Nano | One workload on the bare kernel, under 2 MiB |

Ids never change; names can (Andreas chose these on 2026-12-06).

The launcher shows a tile only for a program the machine has: Files tells the Shell
which catalog programs are missing (`sex_pdx::config::PRESENT`) and both the Shell and
Display leave those tiles out. Files notes what the machine has at the end of each
program start, so a grafted app's tile is back after the next program start.

## Why not build profiles

`sexos_build_spec.toml` forbids `SEXOS_BUILD_PROFILE` and `CARGO_FEATURE_*` so a build
always means one thing, and per-edition kernel features would mean a kernel per edition
to prove on hardware. Composing after the build keeps one kernel and costs seconds, not a rebuild.

## Use

```sh
scripts/compose_edition.py --report                      # sizes of every edition
scripts/compose_edition.py ultralight --out out/ultralight --iso
scripts/compose_edition.py lean --out out/lean --iso       # NVK Lean
```

`--boot-img` remakes `boot.img` for the edition, `--iso` also packs
`out/<edition>/sexos-<edition>.iso`. A bootable edition may not drop a boot service its
menu entries start, unless it names that service in `optional_boot_services`: those
are drivers the kernel does not need, and `compose_edition.py` removes their
`MODULE_PATH` lines from the menu entries that name them (it does not edit the build).

## NVK Lean

`lean` is the Lite app set (85.4 MiB of programs instead of 521.5) plus the NVIDIA GPU
boot entry (including `NVGSP.PAK`).  It drops four optional legacy hardware drivers —
`denim`, `cufflinks`, `sexuvc`, `saddle` — so a quiet-desktop boot has **75 of the 79 PDs** and
**15 handoffs** instead of 19.  On x17 this was measured as 75 PDs and 15 handoffs
with NVIDIA up; `nvk_sexos_rayquery_check` passes
136/136, 152/152, 152/152 and completes.  The measured edition is 166.8 MiB (budget
200).

The Mesa CI `nvk_sexos_rayquery_check` is **not** a program the build makes, so it is
not in this shipped edition.  The `e1`/`e2`/`e3`/`e2e3` ray-query test images with the
external check are the `scripts/lean_image.py` overlay; they use the same underlying
Lite/NVIDIA decisions.  `scripts/compose_edition.py lean` is the first-class edition.

## Server v1 and v2

Programs are started and tracked through the Shell today (program records, windows,
close routes), so a machine without the Shell could run boot services but no programs.
**Server v1** therefore keeps the desktop's boot services, ships no desktop apps or
firmware packs, and comes up in Spindle; CI boots it with 1 GiB. **Server v2** leaves
out the display, Shell and sound services once the pod supervisor (`sexpod`) starts and
tracks programs, which is the kernel-half plan's program-lifecycle stage; BOOT's rows
then become data with an all-or-nothing desktop group.

## Stages

E1 manifest and composer · E2 Ultralight image + CI `editions` job · E4 Server v1
console image · E3 BOOT without desktop modules (Server v2) · E5 sshd and remote admin over X9 · E6 update
channels per edition · E7 Patchwork collections move a machine between editions · E8
tuning and benchmarks. Plan with sizes, server design and the Rust server app order:
https://claude.ai/artifact/TDReyK94C4JqEWxHeCqspX
