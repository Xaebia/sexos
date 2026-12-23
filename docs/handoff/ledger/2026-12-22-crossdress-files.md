# Crossdress: files for Windows programs in a cell (megawave 6 lane P12)

Date: 2026-12-22. Issue #1557, lane P12 (Windows games on NVK through Crossdress).

## What changed

A Windows program in a cell could only have files handed to its loader (its DLLs).
Games read their data, list folders, write saves and map files, so the process now
keeps a small file tree of its own and serves the NT file calls from it.

- `crates/sex-crossdress/src/files.rs` (new): `NtCreateFile` with all dispositions
  (open, create, open-if, overwrite, overwrite-if, supersede), folders, and
  delete-on-close; `NtReadFile` and `NtWriteFile` on files with their position;
  `NtQueryInformationFile` (basic, standard, internal, EA, access, position, mode,
  alignment, all, network open, attribute tag); `NtSetInformationFile` (position,
  end of file, allocation, basic, disposition); `NtQueryDirectoryFile` (directory,
  full, both, names, id-both, id-full) with `*` and `?` patterns;
  `NtFlushBuffersFile`; a data file mapped into memory as a copy of its bytes.
- `crates/sex-crossdress/src/nt.rs`: the hook into the call table, `NtClose` ends
  listings and delete-on-close files, section views of data files, and the new
  state: `dirs`, `changed` (files the program created or wrote), `deleted`.
- `apps/crossdress-vk`: `--game <folder>`: the folder is read whole before the
  start and shown to the program as `C:\games\<name>`; when the program stops, the
  files it created or changed are written back and the ones it deleted are removed.
  Lines `[crossdress.vk.game]` and `[crossdress.vk.saved]`.

## Limits, named

- The whole game folder sits in memory (limit 3 GiB). A game that is larger needs
  reads served from the disk on demand: not done.
- Saves reach the disk when the program stops, not when it writes them. A crash of
  the cell program itself loses them.
- A mapped file is a copy: writes to the view do not reach the file.
- File times are all zero. Sharing modes and access rights are not checked.
- ULONG arguments are masked to 32 bits (Wine leaves the high halves of stack slots
  as they were; the first run failed every create for that reason).

## Checks

- `crates/sex-crossdress/test/wine_files.c` (built by `build_wine_files.sh`, kept
  byte-equal by `scripts/drag_host_gate.sh`): 24 checks through Wine's kernel32 in
  a cell: whole and piecewise reads, seeks, sizes, attributes, missing file and
  missing path errors, four listings, make a folder, create, write, read back,
  create-new on an existing file, delete, map.
- `cargo test --locked -p sex-crossdress -p sex-crossdress-vk`: all pass
  (23 unit, 9 native including the new one, 3 DXVK, bridge tests).
- `apps/crossdress-vk/build.sh` builds; `cargo check -p crossdress -p drag` for the
  app target passes.
- Not run on the x17 yet.
