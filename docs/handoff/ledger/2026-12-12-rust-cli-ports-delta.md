# delta (git-delta 0.23.0) on SexOS (lane L20)

- vendor/git-delta-0.23.0 (`src`, licence), apps/delta/Cargo.toml; Patchwork entry
  sex-packages/patchwork/delta.manifest; build stage `build_delta`.
- No C: bat and syntect use fancy-regex instead of Oniguruma; `git2` (libgit2) is replaced
  for delta only by apps/delta/git2-gix (package `delta-git2`, lib name `git2`): the part
  of git2's API delta uses (config get/entries, repository discovery, origin URL) on
  gitoxide's config parser. Config `include`s are not followed. The `gitu` subcommand is off.
- Hermit fixes (marked `SexOS:`): console 0.15.11 vendored with the same stand-in terminal as
  console 0.16.6 (patched as `console015`); delta's less-history path uses `dirs` (no xdg
  crate on Hermit); bat's pager lookup (`get_pager_executable`, only in bat's
  `minimal-application`, which needs Oniguruma) is copied into src/env.rs.
- `delta file_A file_B`: SexOS has no `diff` and SexOS's git has no `diff --no-index`, so on
  Hermit delta makes the unified diff itself with `similar` (context from `--diff-args -U<n>`,
  else 3) and exits as `diff` does (0 same, 1 different, 2 trouble).
- Gate: scripts/cli_ports_gate.py grafts delta and diffs two files Spindle wrote.
- Not yet: reading a diff from standard input in Spindle (no pipes there yet), `git` using delta
  as its pager (SexOS's git has no `diff` or pager), terminal colour-scheme detection
  (terminal-colorsaurus has no Hermit backend: delta assumes dark).
