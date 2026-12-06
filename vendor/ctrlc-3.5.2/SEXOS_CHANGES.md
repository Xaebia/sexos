# ctrlc 3.5.2 on SexOS

Vendored for the Rust command-line ports (lane L20: dust, hyperfine, bottom, delta). The
crate had back ends for Unix and Windows only. `src/platform/hermit.rs` waits for Ctrl+C
through sex-std's console relay (`sex_std::terminal::interrupted`) and then runs the
handler, as SIGINT's would. `src/error.rs`: the EEXIST check is Unix-only. Changes are
marked `SexOS:`.
