# App gate jobs skip when their apps did not change (2026-12-06)

Mega wave lane L03, part 2. `scripts/ci/gate_programs.py` reads each gate job's `run:`
steps in `.github/workflows/ci.yml`, follows every gate script they name or import (and
the host checks `spec/*.sexspec` lists, for truth), and collects the programs launched
(`run NAME`, `/bin/NAME`, `programs/NAME`, `apps/NAME`, `--programs`, `-p NAME`, quoted
names). Names map to app folders through `sexos_build_spec.toml` and Cargo bin/package
names; app path dependencies, apps servers start by themselves (`pack_name(b"...")`:
Spindle, Loom, Record, moanplug) and crates outside apps/ that use an app (fuzz/) are added.

`--write` regenerates the block in `scripts/ci_paths.conf`; `--check` (run by
`test_ci_paths.py`) fails when it is stale. 20 jobs are scoped now; 12 more (boot, web,
media, editor, programs, reading, places, desktop, recording, productivity,
terminal-editor, documents-pictures) read the skip list in ci.yml. Example: a change only
to apps/gossip runs reading but skips web, media, editor, places, productivity and the
rest.

Fixed on the way: truth carried `-apps/*`, but its host checks read apps/sexdrive,
apps/kaleidoscope and apps/spindle sources; the generated lines now run it for those.
