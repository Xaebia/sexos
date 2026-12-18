# home 0.5.12 on SexOS

Vendored for the Rust command-line ports (lane L20: tokei via etcetera). On std's Hermit
target `home_dir_inner` did not exist; it answers `/` (the root of the program's own
folder), after `$HOME`, as vendor/dirs-sys-0.5.0 does. Marked `SexOS:` in `src/lib.rs`.
