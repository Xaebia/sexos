// SPDX-License-Identifier: Apache-2.0 OR MIT
//! `soma-bench-gate`: Zero-dependency pure-Rust gate verifying:
//! 1. Anti-benchmark-theater rules & numeric kill criteria (`check-report`)
//! 2. Bidirectional Ursula <-> PMS clean-room IP firewall (`check-ip-firewall`)
//! 3. `JepaDomain`, `VERIFY_*`, and struct-size ABI parity (`check-abi-parity`)

#![forbid(unsafe_code)]

pub mod abi_parity;
pub mod firewall;
pub mod json;
pub mod report;

/// Run built-in invariant self-tests across all modules.
pub fn run_self_tests() -> Result<usize, String> {
    let mut checks = 0usize;

    // 1. JSON parser valid + adversarial cases.
    let v = json::parse(
        r#"{"host_arch":"aarch64","opt_level":"3","p50":42.5,"black_box":true,"msg":"a\nb\"c\uD83D\uDE00"}"#,
    )?;
    if v.get("host_arch").and_then(|x| x.as_str()) != Some("aarch64") {
        return Err("self-test: json string field mismatch".into());
    }
    if v.get("msg").and_then(|x| x.as_str()) != Some("a\nb\"c\u{1F600}") {
        return Err("self-test: json escape/surrogate decode mismatch".into());
    }
    checks += 1;

    for bad in ["", "{", r#"{"a":1,"a":2}"#, r#"{"a":01}"#, r#"{"a":1e500}"#, r#"{"a":"\uD800"}"#] {
        if json::parse(bad).is_ok() {
            return Err(format!("self-test: bad json unexpectedly parsed: {bad}"));
        }
    }
    checks += 1;

    // 2. Anti-theater gate.
    let r = report::check_report_json(
        r#"{"host_arch":"aarch64","target_arch":"x86_64","opt_level":"3","p50_ns":120,"p99_ns":240,"black_box":true}"#,
        &report::ReportCriteria {
            require_target: None,
            max_p99_ns: Some(500.0),
            min_psnr_db: None,
            max_energy_mj: None,
            min_surprise_per_mj: None,
        },
    )?;
    if !r.passed || !r.warnings.iter().any(|w| w.contains("HOST_PROTOTYPE_ONLY")) {
        return Err("self-test: expected HOST_PROTOTYPE_ONLY pass on host/target mismatch".into());
    }
    checks += 1;

    let r_bad = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"3","p50":10,"black_box":false}"#,
        &report::ReportCriteria::default(),
    )?;
    if r_bad.passed {
        return Err("self-test: black_box=false must fail".into());
    }
    checks += 1;

    // 3. Firewall comment-vs-code classification.
    let (leaks, infos) = firewall::scan_source_text(
        "lib.rs",
        "// Strictly isolated from pms-education\nlet u = \"https://x.test\"; use pms_education::x;\n",
        firewall::ScanSide::Ursula,
    );
    if leaks.len() != 1 || leaks[0].line != 2 || infos.len() != 1 || infos[0].line != 1 {
        return Err(format!(
            "self-test: firewall classification wrong (leaks={}, infos={})",
            leaks.len(),
            infos.len()
        ));
    }
    checks += 1;

    // 4. ABI constant expression evaluation.
    if abi_parity::eval_u32_expr("(1u << 5)") != Some(32)
        || abi_parity::eval_u32_expr("0x10") != Some(16)
        || abi_parity::eval_u32_expr("0u") != Some(0)
        || abi_parity::eval_u32_expr("(1u << 0) | (1u << 2) + 1") != Some(5)
        || abi_parity::eval_u32_expr("1 << 1 + 1") != Some(4)
    {
        return Err("self-test: abi_parity constant expression eval mismatch".into());
    }
    checks += 1;

    Ok(checks)
}
