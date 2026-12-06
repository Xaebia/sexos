# dirs-sys 0.5.0 on SexOS

Vendored from crates.io for the Rust command-line ports (lane L20: jaq, eza, bottom, delta...).
std's Hermit target (SexOS's `x86_64-sex-std.json`) is not `unix`, so `dirs` (which treats
every non-Windows, non-Apple target as Linux) found no `home_dir`/`user_dir`.

- `home_dir()` on Hermit: `$HOME` when set, else `/` (a program sees its own folder as `/`).
- The XDG user-dirs code (`user_dir`, `user_dirs`, `xdg_user_dirs`) also builds on Hermit, so
  `dirs::config_dir()` is `$XDG_CONFIG_HOME` or `<home>/.config`, as on Linux.

Every change is marked `SexOS` in `src/lib.rs` and `src/xdg_user_dirs.rs`.
