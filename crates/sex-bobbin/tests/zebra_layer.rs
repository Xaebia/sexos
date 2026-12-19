// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Every kernel of Zebra's decoder layer (xirtus/zebra kernels/vulkan, glslang 15.1)
//! goes through Bobbin, with a schedule that verifies. Outputs are checked against
//! Zebra's CPU code in sex-satin's simulator tests and on the RTX by bobbinsuite.
use sex_bobbin::spirv::words_from_bytes;

fn build(name: &str, bytes: &[u8]) -> sex_bobbin::Kernel {
    let k = sex_bobbin::compile(&words_from_bytes(bytes).unwrap()).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    sex_bobbin::sched::verify(&k.code).unwrap_or_else(|e| panic!("{name}: unsafe schedule: {e}"));
    if let Ok(dir) = std::env::var("BOBBIN_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/zebra_{name}.bin"), &k.bytes).unwrap();
        std::fs::write(format!("{dir}/zebra_{name}.sass"), sex_bobbin::sm86::listing(&k.code)).unwrap();
    }
    eprintln!("{name}: bytes={} regs={} shared={} local={}", k.bytes.len(), k.regs, k.shared_bytes, k.local_bytes);
    k
}

macro_rules! kernel {
    ($t:ident, $n:literal) => {
        #[test]
        fn $t() {
            build($n, include_bytes!(concat!("../../sex-satin/tests/zebra/", $n, ".spv")));
        }
    };
}

kernel!(matvec_q6k_compiles, "matvec_q6k");
kernel!(matvec_a4_compiles, "matvec_a4");
kernel!(matvec_affine_compiles, "matvec_affine");
kernel!(kv_store_compiles, "kv_store");
kernel!(attention_compiles, "attention");
kernel!(silu_mul_compiles, "silu_mul");
kernel!(add_compiles, "add");
