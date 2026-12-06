# terminal_size 0.4.4 on SexOS

Vendored for the Rust command-line ports (lane L20: eza, dust, hyperfine). On std's Hermit
target the crate had only a `terminal_size()` that answered `None`. `src/hermit.rs` asks
sex-std's `sys_ioctl(fd, TIOCGWINSZ)` (every SexOS std program links sex-std), so tools
size their output to the Spindle window. Changes are marked `SexOS:`.
