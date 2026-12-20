# memmap2 0.9.12 on SexOS

Vendored for git (gitoxide maps pack, index and commit-graph files; lane L20). On std's
Hermit target memmap2 used its stub, which fails every map, so gix could not read a
repository. `src/hermit.rs` copies the mapped range into page-aligned memory of the
program's own; `map_mut` writes back on `flush` and drop; `map_exec` stays unsupported
(executable memory is `sex_app::code`). `src/lib.rs` picks it for `target_os = "hermit"`.
Every other target is unchanged. Programs that already mapped through memmap2 on SexOS
(ripgrep's searcher, jaq's file reader) got an error and fell back to reading; they now get
the copy.

crates/sex-memmap2 (0.9.900) stays for separate builds such as rustc and cargo that patch
memmap2 by path; it cannot share a workspace with crates.io memmap2 0.9.

Copying (and writing back) goes through a clone of the `File`, which shares its position
the way dup does; the position is put back afterwards, because a real map leaves it alone
and callers read the same file after mapping it (gix-index hashes the index from the start
right after mapping it: without this git clone failed with "failed to fill whole buffer").
