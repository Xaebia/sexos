// SPDX-License-Identifier: GPL-3.0-only
//! Says which compiler builds this crate. The one that runs on SexOS (its host is a
//! SexOS target) has only the Cranelift backend, which cannot define or read C
//! variable arguments: `sex_plain_va` switches src/va.rs to assembly entry points and
//! a hand-written reader. SEX_LIBC_PLAIN_VA=1 asks for the same on any machine (tests).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(sex_plain_va)");
    println!("cargo::rerun-if-env-changed=SEX_LIBC_PLAIN_VA");
    let host = std::env::var("HOST").unwrap_or_default();
    let asked = std::env::var("SEX_LIBC_PLAIN_VA").is_ok_and(|value| value == "1");
    if asked || host.starts_with("x86_64-sex") {
        println!("cargo::rustc-cfg=sex_plain_va");
    }
}
