#![allow(dead_code)]
#[path="../crates/sex-pdx/src/app_catalog.rs"] mod app_catalog;
#[path="../crates/sex-pdx/src/fs.rs"] mod fs;
#[path="../crates/sex-pdx/src/program_pool.rs"] #[allow(dead_code)] mod program_pool;
use fs::ReadIoStats as Stats;

#[test]
fn stats_wire_is_exact_and_rejects_partial_or_extra_records() {
    let value = Stats { requests: 1, device_calls: 0x1234, device_bytes: 0x12345678 };
    let mut out = [0xaa; 32];
    value.encode(&mut out).unwrap();
    assert_eq!(&out[..24], &[1,0,0,0,0,0,0,0, 0x34,0x12,0,0,0,0,0,0, 0x78,0x56,0x34,0x12,0,0,0,0]);
    assert_eq!(&out[24..], &[0xaa; 8]);
    assert_eq!(Stats::decode(&out[..24]), Some(value));
    for n in 0..32 { if n != 24 { assert_eq!(Stats::decode(&out[..n]), None); } }
    let mut short = [0xaa; 23]; assert_eq!(value.encode(&mut short), None); assert_eq!(short, [0xaa; 23]);
}
#[test]
fn reset_or_reordered_counters_cannot_wrap_into_a_large_read() {
    let before = Stats { requests: 10, device_calls: 30, device_bytes: 8192 };
    let after = Stats { requests: 12, device_calls: 34, device_bytes: 16384 };
    assert_eq!(after.since(before), Some(Stats { requests: 2, device_calls: 4, device_bytes: 8192 }));
    for reset in [Stats::ZERO, Stats { requests: 9, ..after }, Stats { device_calls: 29, ..after }, Stats { device_bytes: 4096, ..after }] {
        assert_eq!(reset.since(before), None);
    }
}

/// A program built before the history page asks for 248 KiB at once. Files' own buffer is
/// `DATA_MAX` and a program's data area ends at `data_end`: both must still hold that.
#[test]
fn programs_built_earlier_keep_their_whole_request() {
    const BUILT_EARLIER: usize = 248 * 1024;
    assert!(fs::DATA_MAX >= BUILT_EARLIER);
    for index in fs::SERVICE_INDEX_BASE..fs::PROGRAM_INDEX_BASE + 64 {
        assert_eq!(fs::data_end(index), fs::CACHE_AT);
        assert!(fs::data_end(index) - fs::PATH_BYTES >= BUILT_EARLIER);
    }
}

/// Only a Spindle gives up 4 KiB, and none of its requests reach its history page.
#[test]
fn a_spindles_requests_end_before_its_history_page() {
    for index in 0..fs::SERVICE_INDEX_BASE { assert_eq!(fs::data_end(index), fs::HISTORY_AT); }
    assert_eq!(fs::PATH_BYTES + fs::SPINDLE_DATA_MAX, fs::HISTORY_AT);
    assert_eq!(fs::HISTORY_AT + fs::HISTORY_BYTES, fs::CACHE_AT);
    assert_eq!(fs::SPINDLE_IO_MAX, 244 * 1024);
}
