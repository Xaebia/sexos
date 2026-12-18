// SPDX-License-Identifier: GPL-3.0-only
//! Zebra on SexOS: the same runner as on any other system (`zebra info|run|serve|bench`),
//! built on SexOS's standard library. `run +net zebra serve MODEL.gguf` answers the
//! OpenAI-compatible API on 127.0.0.1:8080 for Vegavis and other local programs.
mod satin;

fn main() {
    sex_std::name_window(b"Zebra");
    // `zebra run` on the RTX 3070 through Satin when the GPU service has a lane free
    // (--cpu keeps the CPU). Not `serve` yet: the GPU calls wait on this program's one
    // inbox and would drop the network's messages meanwhile.
    if std::env::args().nth(1).as_deref() == Some("run") {
        zebra_cli::set_gpu_factory(satin::SatinModel::new);
    }
    zebra_cli::main()
}
