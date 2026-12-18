# Rust command-line ports, pack 1: jaq, eza, dust, tokei, hyperfine (lane L20)

Five upstream tools run on SexOS as ordinary std programs, built like rg/fd/bat: the
crates.io source is vendored (`vendor/<crate>-<version>/`: `src`, licences, build script and
data), `apps/<tool>/Cargo.toml` points its `[[bin]]` there and keeps upstream's dependency
list, and every SexOS change is marked `SexOS:`.

| Program | Version | Size | SexOS changes in the tool |
|---|---|---|---|
| jaq | 3.2.0 | 5.3 MB | `line_editor.rs` stands in for rustyline (the REPL reads plain lines); no mimalloc |
| eza | 0.23.5 | 2.6 MB | Hermit takes eza's Windows paths (no Unix modes, users or inodes); attributes from std (directory, read-only); width from terminal_size; no git column |
| dust | 1.2.8 | 3.9 MB | `platform.rs`: sizes from std metadata, disk size rounded to 4 KiB, no inode pair (no hard links); own build script (upstream's writes completions) |
| tokei | 15.0.0 | 5.5 MB | build script runs in the vendored folder; generated tests left out |
| hyperfine | 2.0.0 | 2.1 MB | `timer/hermit_timer.rs`: no wait4/rusage, so user/system time read 0 and memory is not shown (wall clock is the number); indicatif 0.18 (console 0.16) instead of the pinned 0.17.4; clap `std` named |

Every tool links sex-std through `use sex_std as _;` (without it lld finds no `_start`) and
gets the 8 MiB stack from its build script.

**Shared Hermit fixes** (vendored, `[patch.crates-io]`, listed as reviewed in
`scripts/check_tls_platform.py` and `tools/sexbuild/src/checks.rs`; none does TLS):
- `dirs-sys 0.5.0`: `home_dir` is `$HOME`, else `/` (the program's own folder); XDG dirs as on Linux.
- `home 0.5.12`: the same home folder.
- `terminal_size 0.4.4`: the console's size through sex-std's `sys_ioctl(TIOCGWINSZ)`. clap's
  wrapped help in rg/fd/bat now fits the window too.
- `ctrlc 3.5.2`: a handler thread waits on `sex_std::terminal::interrupted()` and runs the
  handler instead of SIGINT.
- `Cargo.lock`: `palette_derive` held at 0.7.6 (eza pins palette =0.7.5; 0.7.7's derive
  output does not build against it). One existing version moved: `syn` 3.0.3 to 3.0.10
  (gix-macros needs it; same major line).

**Patchwork**: `sex-packages/patchwork/<tool>.manifest` (sex-pkg manifest lines) and
`scripts/patchwork_pack.py --key KEY --out DIR` make one signed `.sexpkg` per tool
(`bin/<tool>`) and the signed catalog, so each tool grafts on its own. The programs are
also in the Deluxe program store (`sexos_build_spec.toml` stages `build_<tool>`).

**Gate** `scripts/cli_ports_gate.py` (CI programs job, after bat): packs the five with the
test key, serves the catalog, and in Spindle `pkg trust`, `pkg refresh`, `pkg get` each tool,
then runs `--version` for each and one real job per tool (jaq map and object addition, eza
listing and `-D`, dust tree, tokei count, hyperfine timing two jaq runs).

**Not done yet in this pack**: delta (needs git: libgit2 is C; waits for the gitoxide git
port), bottom/yazi/helix (full-screen TUIs: need crossterm on SexOS), git itself.

## git on gitoxide (apps/git)

`git` is our own front end on the `gix` 0.91 library (pure Rust: no libgit2, no curl):
`init`, `clone URL [DIR]`, `fetch [REMOTE]`, `status [-s]`, `add PATH...`, `commit -m MSG [-a]`,
`log [--oneline] [-n N] [REV]`, `branch`, `config KEY [VALUE]`, `rev-parse REV`, `-C PATH`.
8.2 MB. Commits are real git objects (host `git fsck` passes on a repository it wrote).

- HTTP(S): `vendor/gix-transport-0.63.0` gains `http-client-sexos`, a blocking HTTP/1.1
  client on std sockets; `https://` goes through sex-std's `sys_tls_start` (SexOS's network
  service does TLS and checks certificates). Proven on the host against `git http-backend`
  with Content-Length and chunked bodies (clone, fetch).
- `memmap2 0.9.12` vendored: on SexOS a map is a copy into the program's own pages (the
  stub failed every map; gix maps packs, the index and the commit graph). Workspace-wide
  patch: rg's searcher and jaq's reader now get the copy instead of falling back.
  crates/sex-memmap2 (0.9.900) cannot share the workspace with crates.io memmap2 0.9.
- `gix-config-value`, `gix-sec`, `io-close`: small Hermit cfgs.
- Not yet: push (needs receive-pack POST of a pack we write), merge/rebase/checkout of
  other branches, diff output, credentials prompts (a 401 fails; a token in the URL works).
- Gate `scripts/git_gate.py`: host serves a repository through `git http-backend`
  (scripts/git_smart_http.py, chunked), git grafts from Patchwork (`grant=network`), clones,
  checks the log ids, adds and commits on SexOS, then fetches a host commit.
- One refused byte pattern (`e8 0f ae 28 ..`, a call displacement) shows at some layouts;
  sexbuild's layout seeds handle it (seed 2 is clean locally).
- Merge-queue fixes (2026-12-07): a plain `eza` waited for file names on the console
  because std's Hermit `is_terminal` is always false (hermit-abi); eza now asks sex-std's
  `sys_isatty` for standard input. The Server edition went just over 60 MiB: the shared
  Hermit patches made rg 42 KB (memmap2 maps by copying, so its slice search is live) and
  fd and bat 7 KB each bigger (measured locally, master vs branch). spec/editions.toml
  master has since raised the server budget to 64 MiB (#1376), so this PR no longer changes it.
- hyperfine: default metrics on SexOS are wall clock only (no peak-memory reading for a finished program); asking for memory_peak_resident says it is unavailable on SexOS. Found by the first queue run that reached the hyperfine step.
- git: queue run 50140437579 passed every cli_ports step; git_gate's `clone` never exited on SexOS (the same clone works on Linux against scripts/git_smart_http.py). `git --trace` now writes each clone/fetch step and each HTTP request step to stderr; git_gate uses it, waits for the typed program's own exit, and prints the program's output and system lines when a step stops.
- git clone cause found: gix::prepare_clone asks the git program for its installation config (`git config -lz --show-origin`); on SexOS that program is our git, which asks itself again without end. clone now opens with the same options minus the git binary (no program starts; strace on Linux shows no execve for clone, status, add, config, commit, fetch, log).
- git clone, second queue run (50170254649): network fine (--trace shows all three requests answered), then 'Failed to consume the pack sent by the remote': tempfile 3.27 refuses every call on std's Hermit target (other.rs). vendor/tempfile-3.27.0 adds hermit.rs on plain std::fs. git now prints the error's causes (`caused by:`).
- git clone, third queue run (50197908458): fetch and checkout worked on SexOS, then "failed to fill whole buffer" opening the index. memmap2's SexOS copy read through a clone of the File, and sex-std duplicates share one position, so the map left the file at its end; gix-index then hashed the index from there. The map now puts the position back (also in flush). tokei and eza build.rs now honour SEX_LAYOUT_SEED (needed in a group with #1504).
