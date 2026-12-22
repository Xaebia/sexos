# coreutils (uutils 0.13.0) for Spindle's file commands (lane L20)

The x17 showed Spindle had no `cp` (copying from a btrfs SD card, PR 1606). Spindle now
runs uutils coreutils, one program `coreutils` in the image (apps/coreutils, Patchwork
entry sex-packages/patchwork/coreutils.manifest), for 44 utilities it has no command of
its own for: cp, head, tail, sort, wc, cut, tr, uniq, tee, rmdir, seq, od, base64 and
the rest. Spindle's own commands of the same name (cat, mkdir, rm, mv, pwd, sum) still
win.

How the run reaches the person's files: a SexOS program sees its own folder as `/`, and
other files only through `@/path` grants its starter puts in its argument line. Spindle
types `coreutils --sexos-shell @/ @. UTIL ARGS`: `@/` is the filesystem Spindle's own
commands reach, `@.` its working folder (joined like any `@` word). The program makes
that folder its working folder and spells every typed absolute path, and `--opt=/path`,
as a grant (`/media/sd/a` becomes `@/media/sd/a`). Utilities whose words are text
(echo, tr, seq, printf, basename...) get their words unchanged. Error messages show the
`@/` spelling.

Left out (SexOS lacks what they need): ln and symbolic links, ls (eza and Spindle's
ls), df (mount tables; Spindle's df), du (inode numbers; dust), touch, split, env.

Vendored with `SexOS:` changes: uucore (hermit file identity by canonical path,
platform gates, util name set by the multicall program, build.rs also embeds the
locales of uu_* crates in Cargo's registry), uu_cp/uu_mv (no symlinks), uu_cat,
uu_tail, uu_rm (hermit takes WASI's portable branches). Gate: scripts/coreutils_gate.py.
Server edition does not list it yet (10 MiB; its 68 MiB budget is nearly spent).

## x17 v540 finding: `cp -r` refused granted paths

`cp -r d e` and `cp -r /data/cu/d /data/cu/e3` printed `cp: File name too long
(os error 36)` on the x17. uucore's `canonicalize` (cp's "into itself" check) looked
at each prefix of `@/data/cu/...` for a symlink, starting with `@` alone, and Files
`confine` answers a bare `@` with NAME (ENAMETOOLONG). `Path::is_absolute` also calls
`@/...` relative, so canonicalize and cp's copydir joined the working folder in front
(`@/data/cu/@/data/cu/d`). Fix: uucore `fs::is_absolute_here` (granted paths count as
absolute on SexOS), canonicalize skips the bare `@` part, copydir uses
`is_absolute_here`. The gate now also copies a folder by absolute paths.
