# Patchwork entries for ported programs

One `NAME.manifest` per program that grafts on its own from Patchwork (the store). The
lines are sex-pkg's manifest (crates/sex-pkg/src/lib.rs `Manifest::parse`): `name`,
`program`, `version`, `summary`, `license`, and `grant=` lines for anything beyond the
program's own folder (none of these need one).

`scripts/patchwork_pack.py` turns them into signed `.sexpkg` files (the program file as
`bin/PROGRAM`, taken from a build's `iso_root/programs`) and a signed `sexos-store.txt`
catalog. `scripts/cli_ports_gate.py` grafts each one through `pkg get` in QEMU.

Pack 1 of the Rust command-line ports (mega wave lane L20): jaq, eza, dust, tokei,
hyperfine. The same programs are also in the Deluxe image's program store.

TUI ports (lane L20): btm (bottom), on crossterm's and sysinfo's SexOS backends
(vendor/crossterm-0.29.0, vendor/sysinfo-0.39.6); `scripts/tui_ports_gate.py` grafts it
and runs it full screen in Term.

yazi (`^yazi` in Term) on the same backends plus Lua 5.5 through mlua.

delta (git-delta 0.23.0), the git pager: `scripts/cli_ports_gate.py` grafts it and diffs two
files with it (delta makes the unified diff itself while SexOS has no `diff` program).
