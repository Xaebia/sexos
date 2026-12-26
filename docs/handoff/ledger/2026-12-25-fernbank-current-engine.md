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
