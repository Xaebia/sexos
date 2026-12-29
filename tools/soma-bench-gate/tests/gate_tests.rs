// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Comprehensive integration & adversarial self-probe tests for `soma-bench-gate`.

use soma_bench_gate::{abi_parity, firewall, json, report};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_soma-bench-gate")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "soma-bench-gate-test-{}-{}-{id}",
            std::process::id(),
            tag
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, content).expect("write fixture");
        p
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn json_parser_handles_valid_and_adversarial_inputs() {
    // Nested object, escaped chars, surrogate pair, unicode.
    let ok = json::parse(
        r#"{"a":[1,2.5e-2,true,false,null],"s":"line1\n\t\"\\\/\b\f\u0041\uD83D\uDE80é","neg":-42}"#,
    )
    .expect("valid json");
    assert_eq!(
        ok.get("s").and_then(|v| v.as_str()),
        Some("line1\n\t\"\\/\u{08}\u{0C}A\u{1F680}é")
    );
    assert_eq!(ok.get("neg").and_then(|v| v.as_f64()), Some(-42.0));

    // O(k) duplicate-key detection over a wide object.
    let mut wide_ok = String::from("{");
    for i in 0..4000 {
        if i > 0 {
            wide_ok.push(',');
        }
        wide_ok.push_str(&format!("\"k{i}\":{i}"));
    }
    wide_ok.push('}');
    assert!(json::parse(&wide_ok).is_ok());

    let mut wide_dup = wide_ok[..wide_ok.len() - 1].to_string();
    wide_dup.push_str(",\"k0\":999}");
    assert!(json::parse(&wide_dup).is_err());

    let deep_ok = format!("{}{}{}", "[".repeat(64), "0", "]".repeat(64));
    assert!(json::parse(&deep_ok).is_ok());

    let deep_bad = format!("{}{}{}", "[".repeat(66), "0", "]".repeat(66));
    let bad_cases = [
        "",
        "   \n\t ",
        "{",
        "[1, 2",
        r#"{"a":1,"a":2}"#,
        r#"{"a":1} trailing"#,
        r#"{"a":}"#,
        r#"{"a":01}"#,
        r#"{"a":-}"#,
        r#"{"a":1.}"#,
        r#"{"a":1e}"#,
        r#"{"a":1e500}"#,
        r#"{"a":18446744073709551616}"#, // u64::MAX + 1
        r#"{"a":-9223372036854775809}"#, // i64::MIN - 1
        r#"{"a":NaN}"#,
        r#"{"a":Infinity}"#,
        "{\"a\":\"raw\nnewline\"}",
        r#"{"a":"\x20"}"#,
        r#"{"a":"\uD800"}"#,
        r#"{"a":"\uD800\u0041"}"#,
        r#"{"a":"\uDC00"}"#,
        r#"{"a":"\u12"}"#,
        r#"{"a":"\uZZZZ"}"#,
        r#"{a:1}"#,
        r#"[1,]"#,
        r#"{"a":1,}"#,
        deep_bad.as_str(),
    ];
    for case in bad_cases {
        assert!(
            json::parse(case).is_err(),
            "expected error for malformed JSON: {case:?}"
        );
    }
}

#[test]
fn check_report_anti_theater_and_kill_criteria() {
    // Valid nested report with host!=target mismatch emits HOST_PROTOTYPE_ONLY and passes.
    let nested = r#"{
        "name": "ray-jepa-frame",
        "env": { "host_arch": "aarch64", "target_arch": "x86_64" },
        "build": { "opt_level": 3 },
        "harness": { "black_box": true },
        "frame": { "ms_per_frame": 1.25 },
        "latency": { "p99_us": 1.8 },
        "quality": { "psnr_db": 36.4 },
        "energy": { "mj": 4.2 }
    }"#;
    let r = report::check_report_json(
        nested,
        &report::ReportCriteria {
            require_target: None,
            max_p99_ns: Some(2000.0),
            min_psnr_db: Some(35.0),
            max_energy_mj: Some(5.0),
            min_surprise_per_mj: None,
        },
    )
    .expect("parse report");
    assert!(r.passed, "unexpected failures: {:?}", r.failures);
    assert!(r.host_prototype_only);
    assert!(r.warnings.iter().any(|w| w.contains("HOST_PROTOTYPE_ONLY")));

    // host_prototype_only=true MUST warn even when target_arch is omitted!
    let proto_no_target = report::check_report_json(
        r#"{"host_arch":"aarch64","host_prototype_only":true,"opt_level":"release","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("parse");
    assert!(proto_no_target.passed, "failures: {:?}", proto_no_target.failures);
    assert!(proto_no_target.host_prototype_only);
    assert!(proto_no_target
        .warnings
        .iter()
        .any(|w| w.contains("HOST_PROTOTYPE_ONLY")));

    // Output JSON round-trips strictly through our own parser.
    let out_json = report::format_json(&r);
    let reparsed = json::parse(&out_json).expect("formatted json must parse");
    assert_eq!(reparsed.get("passed").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        reparsed.get("host_prototype_only").and_then(|v| v.as_bool()),
        Some(true)
    );

    // Arch alias normalization (arm64 == aarch64) does NOT warn.
    let same = report::check_report_json(
        r#"{"host_arch":"arm64","target_arch":"aarch64","opt_level":"3","p50":10,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("parse");
    assert!(same.passed);
    assert!(!same.host_prototype_only);
    assert!(same.warnings.is_empty());

    // opt_level allowlist accepts 1|2|3|s|z|release.
    for lvl in ["\"1\"", "1", "\"2\"", "2", "\"3\"", "3", "\"s\"", "\"z\"", "\"release\""] {
        let j = format!(
            r#"{{"host_arch":"x86_64","opt_level":{lvl},"p50_ns":10,"black_box":true}}"#
        );
        let ok = report::check_report_json(&j, &report::ReportCriteria::default()).expect("parse");
        assert!(ok.passed, "opt_level={lvl} must pass: {:?}", ok.failures);
    }

    // Anti-theater rejections (including non-allowlisted opt_level).
    let theater_cases = [
        r#"{"opt_level":"3","p50":10,"black_box":true}"#,                          // missing host_arch
        r#"{"host_arch":"x86_64","p50":10,"black_box":true}"#,                     // missing opt_level
        r#"{"host_arch":"x86_64","opt_level":"0","p50":10,"black_box":true}"#,     // opt_level=0
        r#"{"host_arch":"x86_64","opt_level":0,"p50":10,"black_box":true}"#,       // numeric 0
        r#"{"host_arch":"x86_64","opt_level":"debug","p50":10,"black_box":true}"#, // debug
        r#"{"host_arch":"x86_64","opt_level":"fast","p50":10,"black_box":true}"#,  // not in allowlist
        r#"{"host_arch":"x86_64","opt_level":"O3","p50":10,"black_box":true}"#,    // not in allowlist
        r#"{"host_arch":"x86_64","opt_level":4,"p50":10,"black_box":true}"#,       // not in allowlist
        r#"{"host_arch":"x86_64","opt_level":"3","black_box":true}"#,              // missing p50/ms_per_frame
        r#"{"host_arch":"x86_64","opt_level":"3","p50":10}"#,                      // missing black_box
        r#"{"host_arch":"x86_64","opt_level":"3","p50":10,"black_box":false}"#,    // black_box false
        r#"{"host_arch":"x86_64","opt_level":"3","p50":10,"black_box":"true"}"#,   // black_box string
        r#"{"host_arch":"x86_64","opt_level":"3","p50":-1,"black_box":true}"#,     // negative p50
        r#"{"host_arch":"x86_64","opt_level":"3","p50":1,"black_box":true,"host_prototype_only":"yes"}"#,
        "[]",                                                                      // non-object root
    ];
    for case in theater_cases {
        let res = report::check_report_json(case, &report::ReportCriteria::default());
        let failed = match res {
            Ok(rc) => !rc.passed,
            Err(_) => true,
        };
        assert!(failed, "anti-theater case must fail: {case}");
    }

    // Bare unitless `p99` MUST be rejected for --max-p99-ns!
    let bare_p99 = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"3","p50_ns":10,"p99":50,"black_box":true}"#,
        &report::ReportCriteria {
            max_p99_ns: Some(100.0),
            ..Default::default()
        },
    )
    .expect("parse");
    assert!(!bare_p99.passed);
    assert!(bare_p99.failures.iter().any(|f| f.contains("unitless `p99`")));

    // Unit-suffixed p99_ms passes conversion to ns.
    let p99_ms_ok = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"s","p50_ms":0.2,"p99_ms":0.4,"black_box":true}"#,
        &report::ReportCriteria {
            max_p99_ns: Some(500_000.0),
            ..Default::default()
        },
    )
    .expect("parse");
    assert!(p99_ms_ok.passed, "failures: {:?}", p99_ms_ok.failures);
    assert_eq!(p99_ms_ok.p99_ns, Some(400_000.0));

    // Energy fields: energy_uj, j_per_token, mj_per_token, and 150% Gold surprise_per_mj.
    let efficiency = report::check_report_json(
        r#"{
            "name": "soma-jepa-eff",
            "host_arch": "aarch64",
            "opt_level": "z",
            "black_box": true,
            "p50_ns": 80,
            "p99_ns": 160,
            "energy_uj": 2500.0,
            "j_per_token": 0.0012,
            "surprise": 5.0
        }"#,
        &report::ReportCriteria {
            max_p99_ns: Some(200.0),
            max_energy_mj: Some(3.0),
            min_surprise_per_mj: Some(1.5),
            ..Default::default()
        },
    )
    .expect("parse efficiency");
    assert!(efficiency.passed, "failures: {:?}", efficiency.failures);
    assert_eq!(efficiency.energy_uj, Some(2500.0));
    assert_eq!(efficiency.energy_mj, Some(2.5));
    assert_eq!(efficiency.j_per_token, Some(0.0012));
    assert!((efficiency.mj_per_token.unwrap() - 1.2).abs() < 1e-9);
    assert!((efficiency.surprise_per_mj.unwrap() - 2.0).abs() < 1e-9);

    // Direct surprise_per_mj and mj_per_token via CLI --min-surprise-per-mj.
    let tmp = TempDir::new("report-cli");
    let rp = tmp.write(
        "bench.json",
        r#"{"name":"gate","host_arch":"aarch64","opt_level":"3","p50_ns":100,"p99_ns":950,"psnr_db":28.0,"energy_mj":9.5,"mj_per_token":0.5,"surprise_per_mj":0.25,"black_box":true}"#,
    );
    let out = Command::new(bin())
        .args([
            "check-report",
            rp.to_str().unwrap(),
            "--require-target",
            "x86_64",
            "--max-p99-ns",
            "500",
            "--min-psnr-db",
            "32.0",
            "--max-energy-mj",
            "5.0",
            "--min-surprise-per-mj",
            "1.0",
            "--json",
        ])
        .output()
        .expect("run cli");
    assert_eq!(out.status.code(), Some(1));
    let parsed = json::parse(std::str::from_utf8(&out.stdout).unwrap()).expect("valid cli json");
    assert_eq!(parsed.get("passed").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(
        parsed.get("surprise_per_mj").and_then(|v| v.as_f64()),
        Some(0.25)
    );
    assert_eq!(
        parsed.get("mj_per_token").and_then(|v| v.as_f64()),
        Some(0.5)
    );
    assert!(parsed.get("warnings").is_some());

    // Omitting p99 while passing --max-p99-ns must FAIL.
    let no_p99 = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"3","p50":10,"black_box":true}"#,
        &report::ReportCriteria {
            max_p99_ns: Some(100.0),
            ..Default::default()
        },
    )
    .expect("parse");
    assert!(!no_p99.passed);

    // Missing file returns exit 2.
    let miss = Command::new(bin())
        .args(["check-report", tmp.path().join("nope.json").to_str().unwrap()])
        .output()
        .expect("run cli");
    assert_eq!(miss.status.code(), Some(2));
}

#[test]
fn ip_firewall_raw_strings_extensions_scopes_and_pms_imports() {
    // Regression: raw string containing `"` and `// pms-education` MUST be caught as a LEAK!
    let (leaks, infos) = firewall::scan_source_text(
        "raw.rs",
        "let s = r#\"foo\" bar // pms-education\"#;\n",
        firewall::ScanSide::Ursula,
    );
    assert_eq!(leaks.len(), 1, "expected raw string leak, got leaks={leaks:?} infos={infos:?}");
    assert_eq!(leaks[0].token, "pms-education");
    assert_eq!(leaks[0].line, 1);

    // Byte strings, raw byte strings, multi-hash raw strings, byte-char literals, and nested comments.
    let (leaks2, infos2) = firewall::scan_source_text(
        "edge.rs",
        concat!(
            "let b = b\"pms_crate\";\n",
            "let br = br#\"foo\" // use pms::secret\"#;\n",
            "let r2 = r##\"x\"# // symp_chimera\"##;\n",
            "let q = b'\"'; // pms-education\n",
            "let q2 = b'\"'; use pms::leak;\n",
            "let e = '\\''; use my_pms::ok;\n",
            "/* outer /* inner */ still comment pms_crate */ let ok = 1;\n",
            "let raw_end = r\"a\\\"; // pms-education\n",
        ),
        firewall::ScanSide::Ursula,
    );
    assert!(leaks2.iter().any(|f| f.line == 1 && f.token == "pms_crate"), "{leaks2:?}");
    assert!(leaks2.iter().any(|f| f.line == 2 && f.token == "pms::"), "{leaks2:?}");
    assert!(leaks2.iter().any(|f| f.line == 3 && f.token == "symp_chimera"), "{leaks2:?}");
    assert!(!leaks2.iter().any(|f| f.line == 4), "byte-char literal broke comment: {leaks2:?}");
    assert!(infos2.iter().any(|f| f.line == 4 && f.token == "pms-education"), "{infos2:?}");
    assert!(leaks2.iter().any(|f| f.line == 5 && f.token == "pms::"), "{leaks2:?}");
    assert!(!leaks2.iter().any(|f| f.line == 6), "my_pms:: must not false-positive: {leaks2:?}");
    assert!(!leaks2.iter().any(|f| f.line == 7), "nested block comment leaked: {leaks2:?}");
    assert!(infos2.iter().any(|f| f.line == 7 && f.token == "pms_crate"), "{infos2:?}");
    assert!(!leaks2.iter().any(|f| f.line == 8), "raw string backslash escape rule broken: {leaks2:?}");
    assert!(infos2.iter().any(|f| f.line == 8 && f.token == "pms-education"), "{infos2:?}");

    let tmp = TempDir::new("fw");
    let u = tmp.path().join("ursula");
    let p = tmp.path().join("pms");
    fs::create_dir_all(&u).unwrap();
    fs::create_dir_all(&p).unwrap();

    // Comments, docs/, target/, .worktrees/, .git/, and *.md must NOT be flagged as leaks.
    tmp.write(
        "ursula/src/lib.rs",
        "//! Isolated from pms-education and Moan and pms::foo and pms_crate.\n/* symp_chimera singer.wasm */\nlet word = \"moaning\";\nlet url = \"https://example.com\";\n",
    );
    tmp.write("ursula/docs/notes.rs", "use pms_education::bad;\n");
    tmp.write("ursula/target/gen.rs", "use symp_chimera::bad;\n");
    tmp.write("ursula/.worktrees/wt/a.rs", "use pms_education::bad;\n");
    tmp.write("ursula/.git/hook.py", "import moan\n");
    tmp.write("ursula/README.md", "Compares against pms-education and Moan.\n");
    tmp.write("ursula/Cargo.toml", "[package]\nname = \"ursula-core\"\n# no pms-education here\n");
    tmp.write("ursula/shader.wgsl", "// pms_crate mention only\nfn main() {}\n");
    tmp.write("ursula/bridge.c", "/* pms-education note */\nint ok(void) { return 0; }\n");
    tmp.write("ursula/bridge.h", "// use pms::hdr\n#pragma once\n");
    tmp.write(
        "ursula/python/clean_doc.py",
        "HTML = \"\"\"<div>it's clean</div>\"\"\"\n# Mirror note for pms-education only\n",
    );
    tmp.write("pms/src/lib.rs", "// isolated from ursula\npub fn ok() {}\n");

    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&u, u.join("self_loop"));
        let _ = std::os::unix::fs::symlink(u.join("missing.rs"), u.join("dangling.rs"));
    }

    let clean = firewall::check_firewall(&u, &p).expect("clean firewall");
    assert!(clean.passed, "unexpected leaks: {:?}", clean.leaks);
    assert!(!clean.info_mentions.is_empty(), "expected INFO mentions for comments/docs");

    // Inject Python tooling leak: --scope runtime skips it, --scope all catches it!
    tmp.write("ursula/python/synth.py", "import os\nMODEL = 'assets/singer.wasm'\n");
    tmp.write("ursula/scripts/run.sh", "#!/bin/sh\necho foo#pms_crate\n");
    tmp.write("ursula/config/app.yaml", "ref: \"pms-education\"\n");
    tmp.write("ursula/config/meta.yml", "ref: pms::mod\n");
    tmp.write("ursula/config/data.json", "{\"note\": \"// pms-education\"}\n");

    let rt_clean = firewall::check_firewall_with_scope(&u, &p, firewall::ScanScope::Runtime)
        .expect("runtime firewall");
    assert!(rt_clean.passed, "runtime scope should skip tooling files: {:?}", rt_clean.leaks);

    let all_leaky = firewall::check_firewall_with_scope(&u, &p, firewall::ScanScope::All)
        .expect("all firewall");
    assert!(!all_leaky.passed);
    assert!(all_leaky.leaks.iter().any(|f| f.path.ends_with("synth.py") && f.token == "singer.wasm"));
    assert!(all_leaky.leaks.iter().any(|f| f.path.ends_with("run.sh") && f.token == "pms_crate"));
    assert!(all_leaky.leaks.iter().any(|f| f.path.ends_with("app.yaml") && f.token == "pms-education"));
    assert!(all_leaky.leaks.iter().any(|f| f.path.ends_with("meta.yml") && f.token == "pms::"));
    assert!(all_leaky.leaks.iter().any(|f| f.path.ends_with("data.json") && f.token == "pms-education"));

    // Now inject runtime C/WGSL/Cargo.toml/Rust leaks: --scope runtime MUST catch them.
    tmp.write("ursula/Cargo.toml", "[dependencies]\npms = { path = \"../pms-education\" }\n");
    tmp.write("ursula/shader.wgsl", "fn f() { let x = pms_crate; }\n");
    tmp.write("ursula/bridge.h", "#include \"../pms-education/a.h\"\n");
    tmp.write("pms/src/bridge.rs", "const REF: &str = \"../ursula/models\";\n");

    let rt_out = Command::new(bin())
        .args([
            "check-ip-firewall",
            "--ursula",
            u.to_str().unwrap(),
            "--pms",
            p.to_str().unwrap(),
            "--scope",
            "runtime",
            "--json",
        ])
        .output()
        .expect("run runtime cli");
    assert_eq!(rt_out.status.code(), Some(1));
    let j = json::parse(std::str::from_utf8(&rt_out.stdout).unwrap()).expect("valid json");
    assert_eq!(j.get("passed").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(j.get("scope").and_then(|v| v.as_str()), Some("runtime"));

    let rt_leaky = firewall::check_firewall_with_scope(&u, &p, firewall::ScanScope::Runtime)
        .expect("rt leaky");
    assert!(rt_leaky.leaks.iter().any(|f| f.path.ends_with("Cargo.toml") && f.token == "pms-education"));
    assert!(rt_leaky.leaks.iter().any(|f| f.path.ends_with("shader.wgsl") && f.token == "pms_crate"));
    assert!(rt_leaky.leaks.iter().any(|f| f.path.ends_with("bridge.h") && f.token == "pms-education"));
    assert!(rt_leaky.leaks.iter().any(|f| f.side == "pms" && f.token == "ursula"));

    // Invalid --scope returns exit 2.
    let bad_scope = Command::new(bin())
        .args([
            "check-ip-firewall",
            "--ursula",
            u.to_str().unwrap(),
            "--pms",
            p.to_str().unwrap(),
            "--scope",
            "bogus",
        ])
        .output()
        .expect("run bad scope");
    assert_eq!(bad_scope.status.code(), Some(2));

    // Missing directory returns exit 2.
    let bad = Command::new(bin())
        .args([
            "check-ip-firewall",
            "--ursula",
            tmp.path().join("absent").to_str().unwrap(),
            "--pms",
            p.to_str().unwrap(),
        ])
        .output()
        .expect("run cli");
    assert_eq!(bad.status.code(), Some(2));
}

fn synthetic_abi_fixtures(tmp: &TempDir) -> (PathBuf, PathBuf, PathBuf, PathBuf, PathBuf) {
    let rust_abi = tmp.write(
        "sex-soma-abi/src/lib.rs",
        r#"
#[repr(u16)]
pub enum JepaDomain {
    Unknown = 0,
    OsKernel = 1,
    CodeAst = 2,
    AudioPms = 3,
    VoiceUrsula = 4,
    FaceGenny = 5,
    RayHouse = 6,
    ThermalDvfs = 7,
}
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;
#[repr(u8)]
pub enum BurstClass {
    Unknown = 0,
    Interactive = 1,
    SteadyStream = 2,
    BatchCompute = 3,
    RealTimeMedia = 4,
}
#[repr(u8)]
pub enum DvfsPhase {
    Idle = 0,
    Decode = 1,
    Prefill = 2,
    Burst = 3,
}
#[repr(C, align(64))]
pub struct SurpriseEvent {
    pub epoch: u64,
    pub domain: u16,
    pub tile_or_id: u16,
    pub surprise_q16: u32,
    pub energy_budget: u32,
    pub confidence_q16: u16,
    pub verifier_flags: u16,
    pub hyp_fp16: u16,
    pub pad: u16,
    pub reserved: [u8; 4],
    pub latent_hash: [u8; 8],
    pub telepathy: [u8; 16],
    pub tail_reserved: [u8; 8],
}
#[repr(C, align(64))]
pub struct AdvisoryPolicySlot {
    pub epoch: u64,
    pub prefetch_lba: u64,
    pub core_hint: u16,
    pub max_staleness: u16,
    pub prefetch_pages: u16,
    pub ray_spp_budget: u16,
    pub burst_class: u8,
    pub dvfs_phase: u8,
    pub confidence_q16: u16,
    pub flags: u32,
    pub checksum: u32,
    pub reserved: [u8; 28],
}
const _: () = assert!(core::mem::size_of::<TelepathyPacket>() == 16);
const _: () = assert!(core::mem::size_of::<SurpriseEvent>() == 64);
const _: () = assert!(core::mem::align_of::<SurpriseEvent>() == 64);
const _: () = assert!(core::mem::size_of::<AdvisoryPolicySlot>() == 64);
const _: () = assert!(core::mem::align_of::<AdvisoryPolicySlot>() == 64);
"#,
    );
    let c_header = tmp.write(
        "sex-soma-abi/include/sex_soma_abi.h",
        r#"
#ifndef SEX_SOMA_ABI_H
#define SEX_SOMA_ABI_H
#include <stdint.h>
#include <stddef.h>
#define SOMA_ALIGN64 _Alignas(64)
#define SOMA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define SOMA_STATIC_ASSERT_ALIGN64(T, msg) _Static_assert(_Alignof(T) == 64, msg)
enum sex_soma_domain {
    SOMA_DOMAIN_UNKNOWN      = 0,
    SOMA_DOMAIN_OS_KERNEL    = 1,
    SOMA_DOMAIN_CODE_AST     = 2,
    SOMA_DOMAIN_AUDIO_PMS    = 3,
    SOMA_DOMAIN_VOICE_URSULA = 4,
    SOMA_DOMAIN_FACE_GENNY   = 5,
    SOMA_DOMAIN_RAY_HOUSE    = 6,
    SOMA_DOMAIN_THERMAL_DVFS = 7
};
#define SOMA_VERIFY_NONE                0u
#define SOMA_VERIFY_COMPILER_OR_KANI    (1u << 0)
#define SOMA_VERIFY_AUDIO_ECHOGRAM      (1u << 1)
#define SOMA_VERIFY_AUDIO_PHASE_PLV     (1u << 2)
#define SOMA_VERIFY_RAY_ENERGY_CONSERVED (1u << 3)
#define SOMA_VERIFY_SCHED_DEADLINE      (1u << 4)
#define SOMA_VERIFY_PKU_BOUNDS          (1u << 5)
typedef struct sex_soma_telepathy_packet { uint8_t bytes[16]; } sex_soma_telepathy_packet_t;
typedef struct sex_soma_surprise_event {
    SOMA_ALIGN64 uint64_t epoch;
    uint16_t domain;
    uint16_t tile_or_id;
    uint32_t surprise_q16;
    uint32_t energy_budget;
    uint16_t confidence_q16;
    uint16_t verifier_flags;
    uint16_t hyp_fp16;
    uint16_t pad;
    uint8_t  reserved[4];
    uint8_t  latent_hash[8];
    uint8_t  telepathy[16];
    uint8_t  tail_reserved[8];
} sex_soma_surprise_event_t;
typedef struct sex_soma_advisory_policy_slot {
    SOMA_ALIGN64 uint64_t epoch;
    uint64_t prefetch_lba;
    uint16_t core_hint;
    uint16_t max_staleness;
    uint16_t prefetch_pages;
    uint16_t ray_spp_budget;
    uint8_t  burst_class;
    uint8_t  dvfs_phase;
    uint16_t confidence_q16;
    uint32_t flags;
    uint32_t checksum;
    uint8_t  reserved[28];
} sex_soma_advisory_policy_slot_t;
SOMA_STATIC_ASSERT(sizeof(sex_soma_telepathy_packet_t) == 16, "telepathy packet must be 16B");
SOMA_STATIC_ASSERT(sizeof(sex_soma_surprise_event_t) == 64, "surprise event must be 64B");
SOMA_STATIC_ASSERT_ALIGN64(sex_soma_surprise_event_t, "surprise event must be 64B aligned");
SOMA_STATIC_ASSERT(sizeof(sex_soma_advisory_policy_slot_t) == 64, "advisory slot must be 64B");
SOMA_STATIC_ASSERT_ALIGN64(sex_soma_advisory_policy_slot_t, "advisory slot must be 64B aligned");
#endif
"#,
    );
    let kernel_advisory = tmp.write(
        "advisory.rs",
        r#"
#[repr(u8)]
pub enum DvfsPhase { Idle = 0, Decode = 1, Prefill = 2, Burst = 3 }
#[repr(u8)]
pub enum BurstClass { Unknown = 0, Interactive = 1, SteadyStream = 2, BatchCompute = 3, RealTimeMedia = 4 }
#[repr(C, align(64))]
pub struct AdvisorySlot {
    pub epoch: u64,
    pub prefetch_lba: u64,
    pub core_hint: u16,
    pub max_staleness: u16,
    pub prefetch_pages: u16,
    pub ray_spp_budget: u16,
    pub burst_class: u8,
    pub dvfs_phase: u8,
    pub confidence_q16: u16,
    pub flags: u32,
    pub checksum: u32,
    pub reserved: [u8; 28],
}
const _: () = assert!(size_of::<AdvisorySlot>() == 64);
const _: () = assert!(align_of::<AdvisorySlot>() == 64);
const _: () = assert!(offset_of!(AdvisorySlot, epoch) == 0);
const _: () = assert!(offset_of!(AdvisorySlot, prefetch_lba) == 8);
const _: () = assert!(offset_of!(AdvisorySlot, core_hint) == 16);
const _: () = assert!(offset_of!(AdvisorySlot, max_staleness) == 18);
const _: () = assert!(offset_of!(AdvisorySlot, prefetch_pages) == 20);
const _: () = assert!(offset_of!(AdvisorySlot, ray_spp_budget) == 22);
const _: () = assert!(offset_of!(AdvisorySlot, burst_class) == 24);
const _: () = assert!(offset_of!(AdvisorySlot, dvfs_phase) == 25);
const _: () = assert!(offset_of!(AdvisorySlot, confidence_q16) == 26);
const _: () = assert!(offset_of!(AdvisorySlot, flags) == 30);
const _: () = assert!(offset_of!(AdvisorySlot, checksum) == 32);
const _: () = assert!(offset_of!(AdvisorySlot, reserved) == 36);
"#,
    );
    let router_mirror = tmp.write(
        "soma_router.rs",
        r#"
#[repr(u8)]
pub enum BurstClass { Unknown = 0, Interactive = 1, SteadyStream = 2, BatchCompute = 3, RealTimeMedia = 4, }
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;
"#,
    );
    let dvfs_mirror = tmp.write(
        "soma_dvfs.rs",
        r#"
#[repr(u8)]
pub enum DvfsPhase { Idle = 0, Decode = 1, Prefill = 2, Burst = 3, }
"#,
    );
    (rust_abi, c_header, kernel_advisory, router_mirror, dvfs_mirror)
}

#[test]
fn abi_parity_live_3way_and_drift_detection() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let live_rust_abi = root.join("crates/sex-soma-abi/src/lib.rs");
    let live_c_header = root.join("crates/sex-soma-abi/include/sex_soma_abi.h");
    let live_kernel_advisory = root.join("crates/sex-kernel-rules/src/advisory.rs");

    let tmp = TempDir::new("abi");
    let (syn_rust_abi, syn_c_header, syn_kernel_advisory, _, _) = synthetic_abi_fixtures(&tmp);
    let (rust_abi, c_header, kernel_advisory) =
        if live_rust_abi.is_file() && live_c_header.is_file() && live_kernel_advisory.is_file() {
            // REAL LIVE 3-WAY CHECK via CLI (NO --skip-kernel-advisory!).
            let live_cli = Command::new(bin())
                .args([
                    "check-abi-parity",
                    "--rust-abi",
                    live_rust_abi.to_str().unwrap(),
                    "--c-header",
                    live_c_header.to_str().unwrap(),
                    "--kernel-advisory",
                    live_kernel_advisory.to_str().unwrap(),
                    "--json",
                ])
                .output()
                .expect("run live 3-way abi cli");
            assert_eq!(
                live_cli.status.code(),
                Some(0),
                "stdout={} stderr={}",
                String::from_utf8_lossy(&live_cli.stdout),
                String::from_utf8_lossy(&live_cli.stderr)
            );
            let live_json =
                json::parse(std::str::from_utf8(&live_cli.stdout).unwrap()).expect("valid live json");
            assert_eq!(live_json.get("passed").and_then(|v| v.as_bool()), Some(true));
            (live_rust_abi, live_c_header, live_kernel_advisory)
        } else {
            eprintln!(
                "SKIPPED live 3-way ABI check (unmerged crates absent: rust_abi={}, c_header={}, kernel_advisory={}); running full synthetic drift suite",
                live_rust_abi.is_file(),
                live_c_header.is_file(),
                live_kernel_advisory.is_file(),
            );
            // Ensure synthetic `flags` offset is 28 so baseline fixture passes.
            let fixed_k = tmp.write(
                "advisory_ok.rs",
                &fs::read_to_string(&syn_kernel_advisory)
                    .unwrap()
                    .replace("offset_of!(AdvisorySlot, flags) == 30", "offset_of!(AdvisorySlot, flags) == 28"),
            );
            let syn_cli = Command::new(bin())
                .args([
                    "check-abi-parity",
                    "--abi-crate",
                    tmp.path().join("sex-soma-abi").to_str().unwrap(),
                    "--kernel-advisory",
                    fixed_k.to_str().unwrap(),
                    "--json",
                ])
                .output()
                .expect("run synthetic 3-way abi cli");
            assert_eq!(
                syn_cli.status.code(),
                Some(0),
                "stdout={} stderr={}",
                String::from_utf8_lossy(&syn_cli.stdout),
                String::from_utf8_lossy(&syn_cli.stderr)
            );
            (syn_rust_abi, syn_c_header, fixed_k)
        };

    // Also test eval_u32_expr with |, +, <<, precedence, overflow.
    assert_eq!(abi_parity::eval_u32_expr("(1u << 0) | (1u << 3)"), Some(9));
    assert_eq!(abi_parity::eval_u32_expr("(1u << 2) + 3"), Some(7));
    assert_eq!(abi_parity::eval_u32_expr("1 << 1 + 1"), Some(4));
    assert_eq!(abi_parity::eval_u32_expr("0x01 | 0x02 + 0x04"), Some(7));
    assert_eq!(abi_parity::eval_u32_expr("1u << 32"), None);
    assert_eq!(abi_parity::eval_u32_expr("0xFFFF_FFFF + 1"), None);

    // Synthetic layout-mirror AdvisorySlot drift detection (offsets, align, enums, comment-in-string).
    let drifted_kernel = tmp.write(
        "advisory.rs",
        r#"
#[repr(u8)]
pub enum DvfsPhase { Idle = 0, Decode = 1, Prefill = 2, Burst = 9 }
#[repr(u8)]
pub enum BurstClass { Unknown = 0, Interactive = 1, SteadyStream = 2, BatchCompute = 3, RealTimeMedia = 5 }
#[repr(C, align(64))]
pub struct AdvisorySlot {
    pub epoch: u64,
    pub prefetch_lba: u64,
    pub core_hint: u16,
    pub max_staleness: u16,
    pub prefetch_pages: u16,
    pub ray_spp_budget: u16,
    pub dvfs_phase: u8,
    pub burst_class: u8,
    pub confidence_q16: u16,
    pub flags: u32,
    pub checksum: u32,
    pub reserved: [u8; 28],
}
const _: () = assert!(size_of::<AdvisorySlot>() == 64);
const _: () = assert!(align_of::<AdvisorySlot>() == 32);
const _: () = assert!(offset_of!(AdvisorySlot, epoch) == 0);
const _: () = assert!(offset_of!(AdvisorySlot, prefetch_lba) == 8);
const _: () = assert!(offset_of!(AdvisorySlot, core_hint) == 16);
const _: () = assert!(offset_of!(AdvisorySlot, max_staleness) == 18);
const _: () = assert!(offset_of!(AdvisorySlot, prefetch_pages) == 20);
const _: () = assert!(offset_of!(AdvisorySlot, ray_spp_budget) == 22);
const _: () = assert!(offset_of!(AdvisorySlot, burst_class) == 24);
const _: () = assert!(offset_of!(AdvisorySlot, dvfs_phase) == 25);
const _: () = assert!(offset_of!(AdvisorySlot, confidence_q16) == 26);
const _: () = assert!(offset_of!(AdvisorySlot, flags) == 30);
const _: () = assert!(offset_of!(AdvisorySlot, checksum) == 32);
const _: () = assert!(offset_of!(AdvisorySlot, reserved) == 36);
"#,
    );
    let kd = abi_parity::check_abi_parity(&rust_abi, &c_header, Some(&drifted_kernel))
        .expect("kernel drift");
    assert!(!kd.passed);
    assert!(kd.mismatches.iter().any(|m| m.contains("DvfsPhase") && m.contains("BURST")), "{:?}", kd.mismatches);
    assert!(kd.mismatches.iter().any(|m| m.contains("BurstClass") && m.contains("REAL_TIME_MEDIA")), "{:?}", kd.mismatches);
    assert!(kd.mismatches.iter().any(|m| m.contains("struct align")), "{:?}", kd.mismatches);
    assert!(kd.mismatches.iter().any(|m| m.contains("offset_of!") && m.contains("flags")), "{:?}", kd.mismatches);
    assert!(kd.mismatches.iter().any(|m| m.contains("layout offset") && m.contains("burst_class")), "{:?}", kd.mismatches);

    // String literal containing `/* ... */` must NOT corrupt parsing.
    let string_comment_hdr = tmp.write(
        "sex_soma_abi.h",
        &fs::read_to_string(&c_header)
            .unwrap()
            .replace(
                "\"telepathy packet must be 16B\"",
                "\"telepathy /* not a comment // still string */ 16B\"",
            ),
    );
    let sc_ok = abi_parity::check_abi_parity(&rust_abi, &string_comment_hdr, Some(&kernel_advisory))
        .expect("string literal comment safety");
    assert!(sc_ok.passed, "mismatches: {:?}", sc_ok.mismatches);

    // Empty kernel advisory file MUST fail (zero silent skipping).
    let empty_adv = tmp.write("empty.rs", "// empty\n");
    let empty_res = abi_parity::check_abi_parity(&rust_abi, &c_header, Some(&empty_adv))
        .expect("empty advisory");
    assert!(!empty_res.passed);
    assert!(empty_res.mismatches.iter().any(|m| m.contains("JepaDomain")));

    // Missing non-skipped kernel-advisory returns clear exit-2 error.
    let miss = Command::new(bin())
        .args([
            "check-abi-parity",
            "--rust-abi",
            rust_abi.to_str().unwrap(),
            "--c-header",
            c_header.to_str().unwrap(),
            "--kernel-advisory",
            tmp.path().join("nope.rs").to_str().unwrap(),
        ])
        .output()
        .expect("run cli");
    assert_eq!(miss.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&miss.stderr).contains("kernel-advisory"));

    // Synthetic full-mirror 3-way match passes (using assert_eq! in kernel-advisory).
    let good_adv = tmp.write(
        "full_advisory.rs",
        r#"
pub enum JepaDomain {
    Unknown = 0,
    OsKernel = 1,
    CodeAst = 2,
    AudioPms = 3,
    VoiceUrsula = 4,
    FaceGenny = 5,
    RayHouse = 6,
    ThermalDvfs = 7,
}
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;
const _: () = {
    assert_eq!(core::mem::size_of::<TelepathyPacket>(), 16);
    assert_eq!(core::mem::size_of::<SurpriseEvent>(), 64);
    assert_eq!(core::mem::size_of::<AdvisoryPolicySlot>(), 64);
};
"#,
    );
    let three = abi_parity::check_abi_parity(&rust_abi, &c_header, Some(&good_adv)).expect("3-way");
    assert!(three.passed, "mismatches: {:?}", three.mismatches);

    // Drifted domain ID, bitmask, and struct size all detected.
    let bad_adv = tmp.write(
        "bad_advisory.rs",
        r#"
pub enum JepaDomain {
    Unknown = 0,
    OsKernel = 1,
    CodeAst = 2,
    AudioPms = 3,
    VoiceUrsula = 9,
    FaceGenny = 5,
    RayHouse = 6,
    ThermalDvfs = 7,
}
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 4;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
const _: () = assert!(core::mem::size_of::<TelepathyPacket>() == 16);
const _: () = assert!(core::mem::size_of::<SurpriseEvent>() == 56);
const _: () = assert!(core::mem::size_of::<AdvisoryPolicySlot>() == 64);
"#,
    );
    let drift = abi_parity::check_abi_parity(&rust_abi, &c_header, Some(&bad_adv)).expect("drift");
    assert!(!drift.passed);
    assert!(drift.mismatches.iter().any(|m| m.contains("VOICE_URSULA")));
    assert!(drift.mismatches.iter().any(|m| m.contains("VERIFY_RAY_ENERGY_CONSERVED")));
    assert!(drift.mismatches.iter().any(|m| m.contains("VERIFY_PKU_BOUNDS")));
    assert!(drift.mismatches.iter().any(|m| m.contains("SurpriseEvent")));
}

#[test]
fn abi_parity_live_6way_and_extra_mirror_mutation_detection() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let live_rust_abi = root.join("crates/sex-soma-abi/src/lib.rs");
    let live_c_header = root.join("crates/sex-soma-abi/include/sex_soma_abi.h");
    let live_kernel_advisory = root.join("crates/sex-kernel-rules/src/advisory.rs");
    let live_router_mirror = root.join("crates/sex-agent/src/soma_router.rs");
    let live_dvfs_mirror = root.join("crates/sex-amd-pm/src/soma_dvfs.rs");
    let ray_jepa_mirror = root.join("tools/ray-jepa-bench/src/jepa.rs");
    assert!(ray_jepa_mirror.is_file(), "expected live mirror at {}", ray_jepa_mirror.display());

    let tmp = TempDir::new("abi-extra-mut");
    let (syn_rust_abi, syn_c_header, syn_kernel_advisory, syn_router_mirror, syn_dvfs_mirror) =
        synthetic_abi_fixtures(&tmp);
    let syn_kernel_ok = tmp.write(
        "advisory_ok.rs",
        &fs::read_to_string(&syn_kernel_advisory)
            .unwrap()
            .replace("offset_of!(AdvisorySlot, flags) == 30", "offset_of!(AdvisorySlot, flags) == 28"),
    );

    let all_live = [
        &live_rust_abi,
        &live_c_header,
        &live_kernel_advisory,
        &live_router_mirror,
        &live_dvfs_mirror,
    ]
    .iter()
    .all(|p| p.is_file());

    let (rust_abi, c_header, kernel_advisory, router_mirror, dvfs_mirror) = if all_live {
        (
            live_rust_abi,
            live_c_header,
            live_kernel_advisory,
            live_router_mirror,
            live_dvfs_mirror,
        )
    } else {
        eprintln!("SKIPPED live 6-way ABI check (unmerged crates absent); testing live jepa.rs + synthetic mirrors");
        (
            syn_rust_abi,
            syn_c_header,
            syn_kernel_ok,
            syn_router_mirror,
            syn_dvfs_mirror,
        )
    };

    // 6-way check via CLI (live if all unmerged crates exist, else honest synthetic + live jepa.rs).
    let live_cli = Command::new(bin())
        .args([
            "check-abi-parity",
            "--rust-abi",
            rust_abi.to_str().unwrap(),
            "--c-header",
            c_header.to_str().unwrap(),
            "--kernel-advisory",
            kernel_advisory.to_str().unwrap(),
            "--extra-mirror",
            router_mirror.to_str().unwrap(),
            "--extra-mirror",
            dvfs_mirror.to_str().unwrap(),
            "--extra-mirror",
            ray_jepa_mirror.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run 6-way abi cli");
    assert_eq!(
        live_cli.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&live_cli.stdout),
        String::from_utf8_lossy(&live_cli.stderr)
    );
    let live_json =
        json::parse(std::str::from_utf8(&live_cli.stdout).unwrap()).expect("valid 6-way json");
    assert_eq!(live_json.get("passed").and_then(|v| v.as_bool()), Some(true));
    let sources = match live_json.get("checked_sources") {
        Some(json::Value::Array(items)) => items,
        other => panic!("expected checked_sources array, got {other:?}"),
    };
    assert_eq!(sources.len(), 6, "expected 6 checked sources, got {sources:?}");

    // Fail-before/pass-after mutation test: copy `soma_router.rs` to tempdir, confirm unmodified
    // copy passes (exit 0), flip 1 enum discriminant (`BurstClass::RealTimeMedia = 4 -> 9`),
    // and prove `check-abi-parity` exits 1!
    let orig_router = fs::read_to_string(&router_mirror).expect("read router mirror");
    let router_copy = tmp.write("soma_router.rs", &orig_router);
    let unmutated = Command::new(bin())
        .args([
            "check-abi-parity",
            "--rust-abi",
            rust_abi.to_str().unwrap(),
            "--c-header",
            c_header.to_str().unwrap(),
            "--kernel-advisory",
            kernel_advisory.to_str().unwrap(),
            "--extra-mirror",
            router_copy.to_str().unwrap(),
            "--extra-mirror",
            dvfs_mirror.to_str().unwrap(),
            "--extra-mirror",
            ray_jepa_mirror.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run unmutated copy");
    assert_eq!(unmutated.status.code(), Some(0), "unmutated copy must pass");

    let mutated_router = orig_router.replacen("RealTimeMedia = 4,", "RealTimeMedia = 9,", 1);
    assert_ne!(mutated_router, orig_router, "mutation target not found in soma_router.rs");
    let mutated_router_path = tmp.write("soma_router.rs", &mutated_router);
    let mut_out = Command::new(bin())
        .args([
            "check-abi-parity",
            "--rust-abi",
            rust_abi.to_str().unwrap(),
            "--c-header",
            c_header.to_str().unwrap(),
            "--kernel-advisory",
            kernel_advisory.to_str().unwrap(),
            "--extra-mirror",
            mutated_router_path.to_str().unwrap(),
            "--extra-mirror",
            dvfs_mirror.to_str().unwrap(),
            "--extra-mirror",
            ray_jepa_mirror.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run mutated router mirror");
    assert_eq!(
        mut_out.status.code(),
        Some(1),
        "mutated router enum discriminant must exit 1, stdout={} stderr={}",
        String::from_utf8_lossy(&mut_out.stdout),
        String::from_utf8_lossy(&mut_out.stderr)
    );
    let mut_json =
        json::parse(std::str::from_utf8(&mut_out.stdout).unwrap()).expect("valid mut json");
    assert_eq!(mut_json.get("passed").and_then(|v| v.as_bool()), Some(false));
    let mut_mm = match mut_json.get("mismatches") {
        Some(json::Value::Array(items)) => items,
        other => panic!("expected mismatches array, got {other:?}"),
    };
    assert!(
        mut_mm.iter().any(|m| {
            m.as_str()
                .map(|s| s.contains("BurstClass") && s.contains("REAL_TIME_MEDIA"))
                .unwrap_or(false)
        }),
        "expected BurstClass REAL_TIME_MEDIA mismatch, got {mut_mm:?}"
    );

    // Deleting a single VERIFY_* flag from router mirror must also fail (full-group enforcement).
    let missing_flag_router = orig_router.replacen("pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;", "", 1);
    let missing_flag_path = tmp.write("soma_router_missing_flag.rs", &missing_flag_router);
    let mf_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&kernel_advisory),
        &[&missing_flag_path],
    )
    .expect("missing flag check");
    assert!(!mf_res.passed);
    assert!(
        mf_res.mismatches.iter().any(|m| m.contains("VERIFY_PKU_BOUNDS")),
        "{:?}",
        mf_res.mismatches
    );

    // Mutating `soma_dvfs.rs` (`DvfsPhase::Burst = 3 -> 7`) must fail with exit 1.
    let orig_dvfs = fs::read_to_string(&dvfs_mirror).expect("read dvfs mirror");
    let mutated_dvfs = orig_dvfs.replacen("Burst = 3,", "Burst = 7,", 1);
    assert_ne!(mutated_dvfs, orig_dvfs, "mutation target not found in soma_dvfs.rs");
    let dvfs_path = tmp.write("soma_dvfs.rs", &mutated_dvfs);
    let dvfs_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&kernel_advisory),
        &[&dvfs_path],
    )
    .expect("dvfs mutation");
    assert!(!dvfs_res.passed);
    assert!(
        dvfs_res.mismatches.iter().any(|m| m.contains("DvfsPhase") && m.contains("BURST")),
        "{:?}",
        dvfs_res.mismatches
    );

    // Mutating unified `jepa.rs` (replacing `sex_soma_abi::` re-export/alias with drifted values) must fail.
    let orig_jepa = fs::read_to_string(&ray_jepa_mirror).expect("read jepa mirror");
    let mutated_jepa = orig_jepa
        .replacen(
            "pub const JEPA_DOMAIN_RAY_HOUSE: u16 = sex_soma_abi::JepaDomain::RayHouse as u16;",
            "pub const JEPA_DOMAIN_RAY_HOUSE: u16 = sex_soma_abi::JepaDomain::OsKernel as u16;",
            1,
        )
        .replacen(
            "pub use sex_soma_abi::VERIFY_RAY_ENERGY_CONSERVED;",
            "pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 4;",
            1,
        );
    assert_ne!(mutated_jepa, orig_jepa, "mutation target not found in jepa.rs");
    let jepa_path = tmp.write("jepa.rs", &mutated_jepa);
    let jepa_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&kernel_advisory),
        &[&jepa_path],
    )
    .expect("jepa mutation");
    assert!(!jepa_res.passed);
    assert!(
        jepa_res.mismatches.iter().any(|m| m.contains("RAY_HOUSE")),
        "{:?}",
        jepa_res.mismatches
    );
    assert!(
        jepa_res.mismatches.iter().any(|m| m.contains("VERIFY_RAY_ENERGY_CONSERVED")),
        "{:?}",
        jepa_res.mismatches
    );

    // Spoofed `pub use sex_soma_abi::*;` inside a comment or string literal must fail closed.
    let spoof_mirror = tmp.write(
        "spoof_mirror.rs",
        "// pub use sex_soma_abi::*;\npub const S: &str = \"pub use sex_soma_abi::*;\";\n",
    );
    let spoof_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&kernel_advisory),
        &[&spoof_mirror],
    )
    .expect("spoof extra mirror");
    assert!(!spoof_res.passed);
    assert!(
        spoof_res.mismatches.iter().any(|m| m.contains("no recognized ABI constants")),
        "{:?}",
        spoof_res.mismatches
    );

    // Empty extra mirror must fail closed (never silently skipped).
    let empty_mirror = tmp.write("empty_mirror.rs", "// empty\n");
    let empty_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&kernel_advisory),
        &[&empty_mirror],
    )
    .expect("empty extra mirror");
    assert!(!empty_res.passed);
    assert!(
        empty_res.mismatches.iter().any(|m| m.contains("no recognized ABI constants")),
        "{:?}",
        empty_res.mismatches
    );

    // Missing extra mirror must return exit code 2.
    let miss = Command::new(bin())
        .args([
            "check-abi-parity",
            "--rust-abi",
            rust_abi.to_str().unwrap(),
            "--c-header",
            c_header.to_str().unwrap(),
            "--kernel-advisory",
            kernel_advisory.to_str().unwrap(),
            "--extra-mirror",
            tmp.path().join("absent_mirror.rs").to_str().unwrap(),
        ])
        .output()
        .expect("run missing extra mirror");
    assert_eq!(miss.status.code(), Some(2));
}

#[test]
fn abi_parity_skip_missing_mirrors_reports_partial_honestly() {
    let tmp = TempDir::new("abi-partial");
    synthetic_abi_fixtures(&tmp);
    let absent_k = tmp.path().join("absent_advisory.rs");
    let absent_m = tmp.path().join("absent_mirror.rs");
    let out = Command::new(bin())
        .args([
            "check-abi-parity",
            "--abi-crate",
            tmp.path().join("sex-soma-abi").to_str().unwrap(),
            "--kernel-advisory",
            absent_k.to_str().unwrap(),
            "--extra-mirror",
            absent_m.to_str().unwrap(),
            "--skip-missing-mirrors",
        ])
        .output()
        .expect("run partial abi check");
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("PARTIAL: 2 skipped"), "stdout={stdout}");
    assert!(stdout.contains("SKIP: kernel-advisory"), "stdout={stdout}");
    assert!(stdout.contains("SKIP: extra-mirror:absent_mirror.rs"), "stdout={stdout}");
}

#[test]
fn report_distinguishes_host_prototype_only_vs_target_verified() {
    let proto = report::check_report_json(
        r#"{"host_arch":"aarch64","target_arch":"x86_64","opt_level":"3","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("proto report");
    assert!(proto.passed);
    assert!(proto.host_prototype_only);
    assert!(!proto.target_verified);

    let verified = report::check_report_json(
        r#"{"host_arch":"x86_64","target_arch":"x86_64","opt_level":"3","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("verified report");
    assert!(verified.passed);
    assert!(!verified.host_prototype_only);
    assert!(verified.target_verified);

    let no_target = report::check_report_json(
        r#"{"host_arch":"aarch64","opt_level":"3","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("no target report");
    assert!(no_target.passed);
    assert!(!no_target.host_prototype_only);
    assert!(!no_target.target_verified);
}

#[test]
fn self_test_subcommand_passes() {
    let out = Command::new(bin())
        .arg("self-test")
        .output()
        .expect("run self-test");
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains("SELF-TEST PASS"));
}

#[test]
fn g3_bounded_reads_reject_oversized_and_non_regular_files() {
    let tmp = TempDir::new("bounded-read");
    let small = tmp.write("small.txt", "hello");
    assert_eq!(
        soma_bench_gate::read_file_bounded(&small, 5).expect("exact limit"),
        "hello"
    );
    let err = soma_bench_gate::read_file_bounded(&small, 4).unwrap_err();
    assert!(err.contains("exceeds maximum allowed size"), "err={err}");

    // Sparse file exceeding MAX_INPUT_BYTES rejected before reading full content.
    let big = tmp.path().join("huge.json");
    let f = fs::File::create(&big).expect("create huge sparse file");
    f.set_len(soma_bench_gate::MAX_INPUT_BYTES + 1).expect("set_len");
    drop(f);
    let rerr = report::check_report_file(&big, &report::ReportCriteria::default()).unwrap_err();
    assert!(rerr.contains("exceeds maximum allowed size"), "rerr={rerr}");

    // Non-regular directory path rejected cleanly.
    let derr = soma_bench_gate::read_bytes_bounded(tmp.path(), 1024).unwrap_err();
    assert!(derr.contains("non-regular file"), "derr={derr}");
}

#[test]
fn g4_require_target_never_overwrites_report_target_arch() {
    // Spoofing attempt: report says host=aarch64, target=x86_64, caller passes --require-target aarch64.
    let spoof = report::check_report_json(
        r#"{"host_arch":"aarch64","target_arch":"x86_64","opt_level":"3","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria {
            require_target: Some("aarch64".into()),
            ..Default::default()
        },
    )
    .expect("parse spoof");
    assert!(!spoof.passed, "spoofed --require-target must fail");
    assert_eq!(spoof.target_arch.as_deref(), Some("x86_64"), "must preserve report target_arch");
    assert!(spoof.host_prototype_only);
    assert!(!spoof.target_verified);
    assert!(
        spoof.failures.iter().any(|f| f.contains("report target_arch=x86_64")),
        "failures={:?}",
        spoof.failures
    );

    // Matching host=aarch64, target=aarch64, require=aarch64 passes cleanly.
    let ok = report::check_report_json(
        r#"{"host_arch":"arm64","target_arch":"aarch64","opt_level":"3","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria {
            require_target: Some("aarch64".into()),
            ..Default::default()
        },
    )
    .expect("parse matching");
    assert!(ok.passed, "failures={:?}", ok.failures);
    assert!(!ok.host_prototype_only);
    assert!(ok.target_verified);
    assert_eq!(ok.target_arch.as_deref(), Some("aarch64"));

    // Cross-host claim: host=aarch64, target=x86_64, require=x86_64 fails.
    let cross = report::check_report_json(
        r#"{"host_arch":"aarch64","target_arch":"x86_64","opt_level":"3","p50_ns":50,"black_box":true}"#,
        &report::ReportCriteria {
            require_target: Some("x86_64".into()),
            ..Default::default()
        },
    )
    .expect("parse cross");
    assert!(!cross.passed);
    assert!(cross.host_prototype_only);
    assert!(!cross.target_verified);
}

#[test]
fn g8_negative_p99_and_energy_mj_rejected_unconditionally() {
    let neg_p99 = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"3","p50_ns":10,"p99_ns":-5,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("parse neg p99");
    assert!(!neg_p99.passed);
    assert!(neg_p99.failures.iter().any(|f| f.contains("p99_ns")));

    let neg_e = report::check_report_json(
        r#"{"host_arch":"x86_64","opt_level":"3","p50_ns":10,"energy_mj":-0.1,"black_box":true}"#,
        &report::ReportCriteria::default(),
    )
    .expect("parse neg energy");
    assert!(!neg_e.passed);
    assert!(neg_e.failures.iter().any(|f| f.contains("energy_mj")));
}

#[test]
fn g5_g6_firewall_camelcase_pms_imports_and_non_utf8_files() {
    let (u_leaks, _) = firewall::scan_source_text(
        "leak.rs",
        concat!(
            "struct MoanSynth;\n",
            "use pms;\n",
            "mod pms;\n",
            "extern crate pms;\n",
            "let a = \"sex-pms\";\n",
            "let b = \"sex_pms\";\n",
            "let c = \"path = \\\"../pms\\\"\";\n",
            "let ok = \"moaning\";\n",
        ),
        firewall::ScanSide::Ursula,
    );
    assert!(u_leaks.iter().any(|f| f.line == 1 && f.token == "Moan"), "{u_leaks:?}");
    assert!(u_leaks.iter().any(|f| f.line == 2 && f.token == "use pms;"), "{u_leaks:?}");
    assert!(u_leaks.iter().any(|f| f.line == 3 && f.token == "mod pms;"), "{u_leaks:?}");
    assert!(u_leaks.iter().any(|f| f.line == 4 && f.token == "extern crate pms;"), "{u_leaks:?}");
    assert!(u_leaks.iter().any(|f| f.line == 5 && f.token == "sex-pms"), "{u_leaks:?}");
    assert!(u_leaks.iter().any(|f| f.line == 6 && f.token == "sex_pms"), "{u_leaks:?}");
    assert!(!u_leaks.iter().any(|f| f.line == 8), "benign moaning must not leak: {u_leaks:?}");

    let (toml_leaks, _) = firewall::scan_source_text(
        "Cargo.toml",
        "dep = { path = \"../pms\" }\n",
        firewall::ScanSide::Ursula,
    );
    assert!(
        toml_leaks.iter().any(|f| f.token == "path = \"../pms\""),
        "{toml_leaks:?}"
    );

    let (p_leaks, _) = firewall::scan_source_text(
        "voice.rs",
        "struct UrsulaVoice;\nfn loadUrsula() {}\n",
        firewall::ScanSide::Pms,
    );
    assert!(p_leaks.iter().any(|f| f.line == 1 && f.token == "ursula"), "{p_leaks:?}");
    assert!(p_leaks.iter().any(|f| f.line == 2 && f.token == "ursula"), "{p_leaks:?}");

    // G6: Non-UTF-8 .rs file containing `pms_education` MUST still be scanned and caught!
    let tmp = TempDir::new("fw-non-utf8");
    let u = tmp.path().join("ursula");
    let p = tmp.path().join("pms");
    fs::create_dir_all(&u).unwrap();
    fs::create_dir_all(&p).unwrap();
    fs::write(u.join("bad_utf8.rs"), b"\xff\xfe use pms_education::secret;\n").unwrap();
    fs::write(p.join("clean.rs"), "pub fn ok() {}\n").unwrap();
    let res = firewall::check_firewall(&u, &p).expect("non-utf8 firewall");
    assert!(!res.passed, "non-UTF-8 file with leak must fail");
    assert!(
        res.leaks.iter().any(|f| f.token == "pms_education"),
        "expected pms_education leak in non-UTF-8 file, got {:?}",
        res.leaks
    );
}

#[test]
fn g7_g12_surprise_offsets_expr_depth_nested_comments_and_multiline_verify() {
    // G12: Deeply nested parens must return None cleanly instead of overflowing stack.
    let deep_ok = format!("{}{}{}", "(".repeat(64), "1", ")".repeat(64));
    assert_eq!(abi_parity::eval_u32_expr(&deep_ok), Some(1));
    let deep_bad = format!("{}{}{}", "(".repeat(65), "1", ")".repeat(65));
    assert_eq!(abi_parity::eval_u32_expr(&deep_bad), None);
    let huge_bad = format!("{}{}{}", "(".repeat(5000), "1", ")".repeat(5000));
    assert_eq!(abi_parity::eval_u32_expr(&huge_bad), None);

    // G12: Nested block comments & multi-line VERIFY_* const declarations in Rust.
    let rust_src = r#"
/* outer /* inner */ pub const VERIFY_PKU_BOUNDS: u16 = 999; */
pub const VERIFY_NONE: u16 =
    0;
pub const VERIFY_PKU_BOUNDS: u16 =
    1u16 << 5;
"#;
    let parsed = abi_parity::parse_rust_abi("rust-nested", rust_src);
    assert_eq!(parsed.verify_flags.get("VERIFY_NONE"), Some(&0));
    assert_eq!(parsed.verify_flags.get("VERIFY_PKU_BOUNDS"), Some(&32));

    // G7: SurpriseEvent layout drift caught in rust-abi, c-header, AND extra_mirrors.
    let tmp = TempDir::new("abi-g7");
    let (rust_abi, c_header, k_adv, _, _) = synthetic_abi_fixtures(&tmp);
    let fixed_k = tmp.write(
        "advisory_ok.rs",
        &fs::read_to_string(&k_adv)
            .unwrap()
            .replace("offset_of!(AdvisorySlot, flags) == 30", "offset_of!(AdvisorySlot, flags) == 28"),
    );

    // Swapping two u16 fields in SurpriseEvent keeps size=64 but breaks offsets!
    let bad_rust_abi = tmp.write(
        "bad_rust/src/lib.rs",
        &fs::read_to_string(&rust_abi)
            .unwrap()
            .replace(
                "pub domain: u16,\n    pub tile_or_id: u16,",
                "pub tile_or_id: u16,\n    pub domain: u16,",
            ),
    );
    let r_drift = abi_parity::check_abi_parity(&bad_rust_abi, &c_header, Some(&fixed_k))
        .expect("rust surprise drift");
    assert!(!r_drift.passed);
    assert!(
        r_drift.mismatches.iter().any(|m| m.contains("SurpriseEvent layout offset") && m.contains("domain")),
        "{:?}",
        r_drift.mismatches
    );

    // C header SurpriseEvent alignment drift caught.
    let bad_c = tmp.write(
        "bad_c.h",
        &fs::read_to_string(&c_header)
            .unwrap()
            .replace(
                "typedef struct sex_soma_surprise_event {\n    SOMA_ALIGN64 uint64_t epoch;",
                "typedef struct sex_soma_surprise_event {\n    uint64_t epoch;",
            ),
    );
    let c_drift = abi_parity::check_abi_parity(&rust_abi, &bad_c, Some(&fixed_k))
        .expect("c surprise align drift");
    assert!(!c_drift.passed);
    assert!(
        c_drift.mismatches.iter().any(|m| m.contains("c-header") && m.contains("SurpriseEvent") && m.contains("align")),
        "{:?}",
        c_drift.mismatches
    );

    // Live unified `tools/ray-jepa-bench/src/abi.rs` re-exports `sex_soma_abi::*` and passes.
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let jepa_abi = root.join("tools/ray-jepa-bench/src/abi.rs");
    let ok_extra = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&jepa_abi],
    )
    .expect("extra mirror ray-jepa-bench/src/abi.rs");
    assert!(ok_extra.passed, "mismatches={:?}", ok_extra.mismatches);
    assert!(
        ok_extra
            .checked_sources
            .iter()
            .any(|s| s.contains("abi.rs (re-exported from sex_soma_abi)")),
        "checked_sources={:?}",
        ok_extra.checked_sources
    );

    // Negative mutation test: `pub use sex_soma_abi::*;` + conflicting `VERIFY_RAY_ENERGY_CONSERVED`
    // MUST still fail parity (drift can never hide behind a fake `pub use`).
    let orig_jepa_abi = fs::read_to_string(&jepa_abi).expect("read jepa abi.rs");
    let bad_reexport_const = tmp.write(
        "bad_reexport_const.rs",
        &format!(
            "{orig_jepa_abi}\npub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 999;\n"
        ),
    );
    let bad_const_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&bad_reexport_const],
    )
    .expect("reexport + wrong verify const");
    assert!(!bad_const_res.passed);
    assert!(
        bad_const_res
            .mismatches
            .iter()
            .any(|m| m.contains("VERIFY_RAY_ENERGY_CONSERVED") && m.contains("999")),
        "{:?}",
        bad_const_res.mismatches
    );

    // Negative mutation test: `pub use sex_soma_abi::*;` + duplicate SurpriseEvent with broken layout
    // MUST still fail parity.
    let bad_reexport_struct = tmp.write(
        "bad_reexport_struct.rs",
        &format!(
            "{orig_jepa_abi}\n\
#[repr(C, align(64))]\n\
pub struct SurpriseEvent {{\n\
    pub epoch: u64,\n\
    pub domain: u16,\n\
    pub tile_or_id: u16,\n\
    pub surprise_q16: u32,\n\
    pub energy_budget: u32,\n\
    pub confidence_q16: u16,\n\
    pub verifier_flags: u16,\n\
    pub hyp_fp16: u16,\n\
    pub reserved: [u8; 4],\n\
    pub pad: u16,\n\
    pub latent_hash: [u8; 8],\n\
    pub telepathy: [u8; 16],\n\
    pub tail_reserved: [u8; 8],\n\
}}\n"
        ),
    );
    let bad_extra = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&bad_reexport_struct],
    )
    .expect("reexport + bad SurpriseEvent");
    assert!(!bad_extra.passed);
    assert!(
        bad_extra.mismatches.iter().any(|m| m.contains("SurpriseEvent layout offset")),
        "{:?}",
        bad_extra.mismatches
    );

    // Negative mutation test: `pub use sex_soma_abi::*;` + duplicate TelepathyPacket without size assert
    // MUST fail closed.
    let bad_reexport_telepathy = tmp.write(
        "bad_reexport_telepathy.rs",
        &format!("{orig_jepa_abi}\npub struct TelepathyPacket(pub [u8; 32]);\n"),
    );
    let bad_tel_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&bad_reexport_telepathy],
    )
    .expect("reexport + duplicate TelepathyPacket");
    assert!(!bad_tel_res.passed);
    assert!(
        bad_tel_res.mismatches.iter().any(|m| m.contains("TelepathyPacket")),
        "{:?}",
        bad_tel_res.mismatches
    );
}

#[test]
fn g9_strict_mirrors_fails_when_skipped_sources_nonzero() {
    let tmp = TempDir::new("abi-strict");
    synthetic_abi_fixtures(&tmp);
    let absent_k = tmp.path().join("absent_advisory.rs");
    let out = Command::new(bin())
        .args([
            "check-abi-parity",
            "--abi-crate",
            tmp.path().join("sex-soma-abi").to_str().unwrap(),
            "--kernel-advisory",
            absent_k.to_str().unwrap(),
            "--skip-missing-mirrors",
            "--strict-mirrors",
            "--json",
        ])
        .output()
        .expect("run strict mirrors");
    assert_eq!(out.status.code(), Some(1), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let parsed = json::parse(std::str::from_utf8(&out.stdout).unwrap()).expect("valid json");
    assert_eq!(parsed.get("passed").and_then(|v| v.as_bool()), Some(false));
}

#[test]
fn p2_2_char_literal_quote_does_not_mask_reexport_or_drift() {
    let tmp = TempDir::new("abi-p2-2-char-quote");
    let (rust_abi, c_header, k_adv, _, _) = synthetic_abi_fixtures(&tmp);
    let fixed_k = tmp.write(
        "advisory_ok.rs",
        &fs::read_to_string(&k_adv)
            .unwrap()
            .replace("offset_of!(AdvisorySlot, flags) == 30", "offset_of!(AdvisorySlot, flags) == 28"),
    );

    // Char literal `'"'` before a drifted VERIFY_* const and duplicate struct MUST NOT
    // start a fake string literal that hides drift behind `pub use sex_soma_abi::*;`.
    let char_quote_drift = tmp.write(
        "char_quote_drift.rs",
        concat!(
            "pub use sex_soma_abi::*;\n",
            "const Q: char = '\"';\n",
            "pub const B: u8 = b'\"';\n",
            "pub fn f<'a>(x: &'a str) -> char { 'é' }\n",
            "pub const VERIFY_PKU_BOUNDS: u16 = 999;\n",
            "pub struct TelepathyPacket(pub [u8; 32]);\n",
        ),
    );
    let parsed_drift = abi_parity::parse_rust_abi(
        "char-quote-drift",
        &fs::read_to_string(&char_quote_drift).unwrap(),
    );
    assert_eq!(parsed_drift.reexport_kind, abi_parity::SomaAbiReexport::Glob);
    assert!(parsed_drift.has_telepathy_struct);
    assert_eq!(parsed_drift.verify_flags.get("VERIFY_PKU_BOUNDS"), Some(&999));

    let drift_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&char_quote_drift],
    )
    .expect("char quote drift check");
    assert!(!drift_res.passed, "char literal '\"' masked drift: {:?}", drift_res.checked_sources);
    assert!(
        drift_res.mismatches.iter().any(|m| m.contains("VERIFY_PKU_BOUNDS") && m.contains("999")),
        "{:?}",
        drift_res.mismatches
    );
    assert!(
        drift_res.mismatches.iter().any(|m| m.contains("TelepathyPacket")),
        "{:?}",
        drift_res.mismatches
    );

    // Char literal `'"'` before a glob re-export MUST still recognize the re-export cleanly.
    let char_quote_reexport = tmp.write(
        "char_quote_reexport.rs",
        concat!(
            "const Q: char = '\"';\n",
            "const E: char = '\\'';\n",
            "pub use sex_soma_abi::*;\n",
        ),
    );
    let ok_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&char_quote_reexport],
    )
    .expect("char quote reexport");
    assert!(ok_res.passed, "mismatches={:?}", ok_res.mismatches);
    assert!(
        ok_res
            .checked_sources
            .iter()
            .any(|s| s.contains("char_quote_reexport.rs (re-exported from sex_soma_abi)")),
        "checked_sources={:?}",
        ok_res.checked_sources
    );
}

#[test]
fn p2_2_glob_vs_partial_reexport_distinction_and_fail_closed() {
    let tmp = TempDir::new("abi-p2-2-reexport");
    let (rust_abi, c_header, k_adv, _, _) = synthetic_abi_fixtures(&tmp);
    let fixed_k = tmp.write(
        "advisory_ok.rs",
        &fs::read_to_string(&k_adv)
            .unwrap()
            .replace("offset_of!(AdvisorySlot, flags) == 30", "offset_of!(AdvisorySlot, flags) == 28"),
    );

    // Parser classification matrix.
    assert_eq!(
        abi_parity::parse_rust_abi("glob", "pub use sex_soma_abi::*;").reexport_kind,
        abi_parity::SomaAbiReexport::Glob
    );
    assert_eq!(
        abi_parity::parse_rust_abi("abs-glob", "pub use ::sex_soma_abi::* ;").reexport_kind,
        abi_parity::SomaAbiReexport::Glob
    );
    assert_eq!(
        abi_parity::parse_rust_abi("single", "pub use sex_soma_abi::Foo;").reexport_kind,
        abi_parity::SomaAbiReexport::Partial
    );
    assert_eq!(
        abi_parity::parse_rust_abi("group", "pub use sex_soma_abi::{Foo, Bar};").reexport_kind,
        abi_parity::SomaAbiReexport::Partial
    );
    assert_eq!(
        abi_parity::parse_rust_abi("submod-glob", "pub use sex_soma_abi::sub::*;").reexport_kind,
        abi_parity::SomaAbiReexport::Partial
    );
    // Earlier partial must not mask a later crate-root glob.
    assert_eq!(
        abi_parity::parse_rust_abi(
            "partial-then-glob",
            "pub use sex_soma_abi::Foo;\npub use sex_soma_abi::*;\n"
        )
        .reexport_kind,
        abi_parity::SomaAbiReexport::Glob
    );
    // Private import or unrelated crate name must be None.
    assert_eq!(
        abi_parity::parse_rust_abi("priv", "use sex_soma_abi::*;").reexport_kind,
        abi_parity::SomaAbiReexport::None
    );
    assert_eq!(
        abi_parity::parse_rust_abi("other", "pub use sex_soma_abi_extra::*;").reexport_kind,
        abi_parity::SomaAbiReexport::None
    );
    // G4: Nested `mod` / `fn` re-exports MUST NOT spoof a crate-root re-export.
    assert_eq!(
        abi_parity::parse_rust_abi("nested-mod-glob", "mod inner { pub use sex_soma_abi::*; }")
            .reexport_kind,
        abi_parity::SomaAbiReexport::None
    );
    assert_eq!(
        abi_parity::parse_rust_abi(
            "nested-fn-partial",
            "fn helper() { pub use sex_soma_abi::Foo; }"
        )
        .reexport_kind,
        abi_parity::SomaAbiReexport::None
    );
    assert_eq!(
        abi_parity::parse_rust_abi(
            "str-close-brace-then-nested-mod",
            "const S: &str = \"}\";\nmod inner { pub use sex_soma_abi::*; }\n"
        )
        .reexport_kind,
        abi_parity::SomaAbiReexport::None
    );
    assert_eq!(
        abi_parity::parse_rust_abi(
            "char-open-brace-then-root-glob",
            "const C: char = '{';\npub use sex_soma_abi::*;\n"
        )
        .reexport_kind,
        abi_parity::SomaAbiReexport::Glob
    );
    assert_eq!(
        abi_parity::parse_rust_abi(
            "group-then-root-glob",
            "pub use sex_soma_abi::{Foo, Bar};\npub use sex_soma_abi::*;\n"
        )
        .reexport_kind,
        abi_parity::SomaAbiReexport::Glob
    );

    // Lone single-item `pub use sex_soma_abi::Foo;` MUST fail closed.
    let single_only = tmp.write("single_only.rs", "pub use sex_soma_abi::Foo;\n");
    let single_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&single_only],
    )
    .expect("single-item reexport");
    assert!(!single_res.passed);
    assert!(
        single_res
            .mismatches
            .iter()
            .any(|m| m.contains("partial sex_soma_abi re-export")),
        "{:?}",
        single_res.mismatches
    );

    // Single-item re-export paired with a canonical alias passes and is labeled as partial.
    let partial_with_alias = tmp.write(
        "partial_with_alias.rs",
        concat!(
            "pub use sex_soma_abi::VERIFY_RAY_ENERGY_CONSERVED;\n",
            "pub const JEPA_DOMAIN_RAY_HOUSE: u16 = sex_soma_abi::JepaDomain::RayHouse as u16;\n",
        ),
    );
    let partial_ok = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&partial_with_alias],
    )
    .expect("partial with alias");
    assert!(partial_ok.passed, "mismatches={:?}", partial_ok.mismatches);
    assert!(
        partial_ok
            .checked_sources
            .iter()
            .any(|s| s.contains("partial_with_alias.rs (partial re-export from sex_soma_abi)")),
        "checked_sources={:?}",
        partial_ok.checked_sources
    );

    // Single-item re-export paired with drifted duplicate const MUST fail closed.
    let partial_drift = tmp.write(
        "partial_drift.rs",
        concat!(
            "pub use sex_soma_abi::VERIFY_RAY_ENERGY_CONSERVED;\n",
            "pub const VERIFY_PKU_BOUNDS: u16 = 777;\n",
        ),
    );
    let pd_res = abi_parity::check_abi_parity_with_mirrors(
        &rust_abi,
        &c_header,
        Some(&fixed_k),
        &[&partial_drift],
    )
    .expect("partial drift");
    assert!(!pd_res.passed);
    assert!(
        pd_res
            .mismatches
            .iter()
            .any(|m| m.contains("VERIFY_PKU_BOUNDS") && m.contains("777")),
        "{:?}",
        pd_res.mismatches
    );
}
