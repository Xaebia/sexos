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
  output does not build against it). No existing package version moved.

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
