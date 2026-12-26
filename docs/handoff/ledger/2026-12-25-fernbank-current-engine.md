# Fernbank runs on today's Foreplay

- `apps/fernbank` takes Foreplay's master (rev in its `Cargo.toml`) instead of the branch it was
  first ported on: the harbour, beach, white village and roads built from real pieces, Flora's
  trees, and people whose poses, skin and clothes are shared between threads.
- `crates/sex-std`: a program that starts more threads than a run has workers waits for one to end
  (up to 20 s) instead of getting a refusal, which Rust's std turns into a panic. A refusal is one
  record line, `[std.thread.refused]`.
- `scripts/build_fernbank.sh` builds with our own std sources (`scripts/sex_std_source.py`), so
  renaming, listing and removing files work, and tries up to 400 layouts until the program holds no
  WRPKRU or XRSTOR bytes. The larger the program, the more often such bytes turn up by chance.
- What takes long to build (cliffs, cave, clusters) and the compiled GPU programs stay in the
  program's own folder (`cache/`), so only the first start makes them. `vendor/wgpu-sexos` reads and
  writes the pipeline file that `WGPU_PIPELINE_FILE` names.
- New record lines: `[fpkit.load]` (what the start did), `[fpkit.vram]` (the memory on the card, by name), `[fpkit.freeze]` (which step a frame that
  stands still is in, and what every core runs), and with `--env FP_GPU_TIMES=1` `[fpkit.core]`
  (the speed of the core the frame is on).

Proof on the x17:

- v661, kit fernbank-18 (Foreplay 83247d11 with its PR 774; the rev here adds one small change to how
  the player breathes), full screen, late look off, everybody in sewn clothes: 2,400 frames in 128 s,
  1,200 frames on the plaza in 72 s (36 to 40 ms a frame once settled), 600 at the harbour (72 ms a
  frame, while clothes were still being made). No panic, no lane fault, every run closed.
- Graphics memory stays level: 4,684 to 4,748 MiB over 2,400 frames, of the 6 GiB a program may have.
  Kit fernbank-17 ran out of it after 720 to 1,170 frames.
- In the long run a frame went from 40 to 48 to 51 ms with the processor at 100 C. Heat is the likely
  cause, not a proven one.
- The first start after a new version takes about 5 minutes.
