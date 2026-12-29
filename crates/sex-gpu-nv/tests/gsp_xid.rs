// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unit tests for `sex_gpu_nv::gsp_xid` (parsers, fast-path latch, queue,
//! and stock `NVRM: Xid` formatter).

use sex_gpu_nv::gsp_xid::{
    format_xid_line, OsErrorLog, PciLocation, PushOutcome, RcTriggered, XidQueue, XidReport,
    XidSource, NO_CHANNEL, OS_ERROR_LOG_HEADER_LEN, OS_ERROR_LOG_STR_LEN, RC_TRIGGERED_LEN,
    XID_FAST_PATH,
};

fn encode_rc(engine: u32, chid: u32, xid: u32, scope: u32, partition: u16, tail: [u8; 2]) -> [u8; RC_TRIGGERED_LEN] {
    let mut buf = [0u8; RC_TRIGGERED_LEN];
    buf[0..4].copy_from_slice(&engine.to_le_bytes());
    buf[4..8].copy_from_slice(&chid.to_le_bytes());
    buf[8..12].copy_from_slice(&xid.to_le_bytes());
    buf[12..16].copy_from_slice(&scope.to_le_bytes());
    buf[16..18].copy_from_slice(&partition.to_le_bytes());
    buf[18..20].copy_from_slice(&tail);
    buf
}

fn encode_error_log(xid: u32, runlist: u32, chid: u32, msg: &[u8]) -> [u8; OS_ERROR_LOG_HEADER_LEN + OS_ERROR_LOG_STR_LEN] {
    let mut buf = [0u8; OS_ERROR_LOG_HEADER_LEN + OS_ERROR_LOG_STR_LEN];
    buf[0..4].copy_from_slice(&xid.to_le_bytes());
    buf[4..8].copy_from_slice(&runlist.to_le_bytes());
    buf[8..12].copy_from_slice(&chid.to_le_bytes());
    let n = msg.len().min(OS_ERROR_LOG_STR_LEN);
    buf[12..12 + n].copy_from_slice(&msg[..n]);
    buf
}

fn fmt_str<'a>(buf: &'a mut [u8], pci: PciLocation, report: &XidReport) -> &'a str {
    let n = format_xid_line(buf, pci, report);
    core::str::from_utf8(&buf[..n]).expect("formatted Xid line must be valid ASCII/UTF-8")
}

#[test]
fn rc_triggered_parse_valid_x17_xid13() {
    let raw = encode_rc(1, 48, 13, 1, 233, [0, 0]);
    let rc = RcTriggered::parse(&raw).unwrap();
    assert_eq!(rc.engine, 1);
    assert_eq!(rc.chid, 48);
    assert_eq!(rc.xid, 13);
    assert_eq!(rc.scope, 1);
    assert_eq!(rc.partition, 233);
}

#[test]
fn rc_triggered_parse_rejects_short_and_long() {
    let raw = encode_rc(1, 48, 13, 1, 233, [0, 0]);
    assert!(RcTriggered::parse(&[]).is_none());
    assert!(RcTriggered::parse(&raw[..RC_TRIGGERED_LEN - 1]).is_none());
    let mut too_long = [0u8; RC_TRIGGERED_LEN + 1];
    too_long[..RC_TRIGGERED_LEN].copy_from_slice(&raw);
    assert!(RcTriggered::parse(&too_long).is_none());
    let mut much_longer = [0u8; RC_TRIGGERED_LEN + 4];
    much_longer[..RC_TRIGGERED_LEN].copy_from_slice(&raw);
    assert!(RcTriggered::parse(&much_longer).is_none());
}

#[test]
fn rc_triggered_parse_ignores_reserved_tail_bytes() {
    let raw = encode_rc(2, 7, 31, 0, 0x1234, [0xde, 0xad]);
    let rc = RcTriggered::parse(&raw).unwrap();
    assert_eq!((rc.engine, rc.chid, rc.xid, rc.scope, rc.partition), (2, 7, 31, 0, 0x1234));
}

#[test]
fn os_error_log_parse_valid_nul_terminated() {
    let mut raw = encode_error_log(13, 0xffff, NO_CHANNEL, b"Graphics SM Warp\0TRAILING");
    raw[OS_ERROR_LOG_HEADER_LEN + 25] = b'!';
    let log = OsErrorLog::parse(&raw).unwrap();
    assert_eq!(log.xid, 13);
    assert_eq!(log.runlist, 0xffff);
    assert_eq!(log.chid, NO_CHANNEL);
    assert_eq!(log.text(), "Graphics SM Warp");
}

#[test]
fn os_error_log_parse_truncated_header_returns_none() {
    let raw = encode_error_log(13, 0, 48, b"abc");
    assert!(OsErrorLog::parse(&[]).is_none());
    assert!(OsErrorLog::parse(&raw[..4]).is_none());
    assert!(OsErrorLog::parse(&raw[..8]).is_none());
    assert!(OsErrorLog::parse(&raw[..OS_ERROR_LOG_HEADER_LEN - 1]).is_none());
}

#[test]
fn os_error_log_parse_header_only_is_empty_text() {
    let raw = encode_error_log(31, 2, 40, b"");
    let log = OsErrorLog::parse(&raw[..OS_ERROR_LOG_HEADER_LEN]).unwrap();
    assert_eq!((log.xid, log.runlist, log.chid), (31, 2, 40));
    assert_eq!(log.text(), "");
}

#[test]
fn os_error_log_parse_unterminated_and_oversized_is_bounded() {
    let mut raw = [b'A'; OS_ERROR_LOG_HEADER_LEN + 512];
    raw[0..4].copy_from_slice(&13u32.to_le_bytes());
    raw[4..8].copy_from_slice(&1u32.to_le_bytes());
    raw[8..12].copy_from_slice(&48u32.to_le_bytes());
    let log = OsErrorLog::parse(&raw).unwrap();
    assert_eq!(log.text().len(), OS_ERROR_LOG_STR_LEN);
    assert!(log.text_bytes().iter().all(|&b| b == b'A'));
}

#[test]
fn os_error_log_parse_sanitizes_control_and_non_ascii_bytes() {
    let raw = encode_error_log(13, 0, 48, b"SM\nWarp\r\t\x1b[31m\x7f\xffok\0");
    let log = OsErrorLog::parse(&raw).unwrap();
    assert_eq!(log.text(), "SM Warp   [31m  ok");
    assert!(!log.text().bytes().any(|b| !(0x20..=0x7e).contains(&b)));
}

#[test]
fn pci_location_validation() {
    assert!(PciLocation::new(0, 1, 0, 0).is_some());
    assert!(PciLocation::new(0xffff, 0xff, 31, 7).is_some());
    assert!(PciLocation::new(0, 1, 32, 0).is_none());
    assert!(PciLocation::new(0, 1, 0, 8).is_none());
    assert!(PciLocation::new(0, 1, 255, 255).is_none());
    assert!(!(PciLocation { domain: 0, bus: 1, dev: 32, func: 0 }).is_valid());
    assert!(!(PciLocation { domain: 0, bus: 1, dev: 0, func: 8 }).is_valid());
}

#[test]
fn fast_path_rc_given_false_disarms_latch_early() {
    let mut q: XidQueue<8> = XidQueue::new();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics Exception")).unwrap();
    let rc = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 233 };

    assert_eq!(q.push_os_error_log(&log), PushOutcome::Queued);
    assert_eq!(q.latch(), Some((13, 48)));

    // Ack handled before the queue ever saw Xid 141 (`given=false`).
    assert!(q.fast_path_rc());
    assert_eq!(q.latch(), None);
    assert!(!q.fast_path_rc());

    // Subsequent real RC of the exact same (xid, chid) MUST NOT be swallowed.
    assert_eq!(q.push_rc_triggered(&rc), PushOutcome::Queued);
    assert_eq!(q.len(), 2);
    assert_eq!(q.pop().unwrap().source, XidSource::OsErrorLog);
    assert_eq!(q.pop().unwrap().source, XidSource::RcTriggered);
}

#[test]
fn fast_path_rc_given_true_xid_141_ignored_and_disarms_latch() {
    let mut q: XidQueue<8> = XidQueue::new();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics Exception")).unwrap();
    let fast_ack = RcTriggered { engine: 1, chid: 99, xid: XID_FAST_PATH, scope: 0, partition: 0 };
    let rc = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 233 };

    assert_eq!(XID_FAST_PATH, 141);
    assert_eq!(q.push_os_error_log(&log), PushOutcome::Queued);
    assert_eq!(q.latch(), Some((13, 48)));

    // Fast-path ack delivered through push_rc_triggered (`given=true`).
    assert_eq!(q.push_rc_triggered(&fast_ack), PushOutcome::IgnoredFastPath);
    assert_eq!(q.latch(), None);
    assert_eq!(q.len(), 1);

    // Later real RC with same (xid, chid) MUST print.
    assert_eq!(q.push_rc_triggered(&rc), PushOutcome::Queued);
    assert_eq!(q.len(), 2);
}

#[test]
fn os_error_log_dedupes_matching_rc_without_suppressing_second_rc() {
    let mut q: XidQueue<8> = XidQueue::new();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics SM Warp")).unwrap();
    let rc = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 233 };

    assert_eq!(q.push_os_error_log(&log), PushOutcome::Queued);
    assert_eq!(q.push_rc_triggered(&rc), PushOutcome::Suppressed);
    assert_eq!(q.latch(), None);
    assert_eq!(q.len(), 1);

    // A later distinct RC with the same (xid, chid) MUST be queued.
    assert_eq!(q.push_rc_triggered(&rc), PushOutcome::Queued);
    assert_eq!(q.len(), 2);
    assert_eq!(q.pop().unwrap().source, XidSource::OsErrorLog);
    assert_eq!(q.pop().unwrap().source, XidSource::RcTriggered);
}

#[test]
fn mismatched_rc_xid_is_not_suppressed() {
    let mut q: XidQueue<8> = XidQueue::new();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics SM Warp")).unwrap();
    let other_xid = RcTriggered { engine: 1, chid: 48, xid: 31, scope: 1, partition: 0 };

    assert_eq!(q.push_os_error_log(&log), PushOutcome::Queued);
    assert_eq!(q.push_rc_triggered(&other_xid), PushOutcome::Queued);
    assert_eq!(q.len(), 2);
    assert_eq!(q.latch(), Some((13, 48)));
}

#[test]
fn mismatched_rc_chid_is_not_suppressed_and_preserves_latch() {
    let mut q: XidQueue<8> = XidQueue::new();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics SM Warp")).unwrap();
    let other_chid = RcTriggered { engine: 1, chid: 40, xid: 13, scope: 1, partition: 0 };
    let matching = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 0 };

    assert_eq!(q.push_os_error_log(&log), PushOutcome::Queued);
    assert_eq!(q.push_rc_triggered(&other_chid), PushOutcome::Queued);
    assert_eq!(q.push_rc_triggered(&matching), PushOutcome::Suppressed);
    assert_eq!(q.len(), 2);
}

#[test]
fn full_queue_saturates_dropped_and_does_not_arm_orphan_latch() {
    let mut q: XidQueue<2> = XidQueue::new();
    let rc1 = RcTriggered { engine: 1, chid: 1, xid: 31, scope: 0, partition: 0 };
    let rc2 = RcTriggered { engine: 1, chid: 2, xid: 32, scope: 0, partition: 0 };
    let dropped_log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"dropped")).unwrap();
    let rc48 = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 0 };

    assert_eq!(q.push_rc_triggered(&rc1), PushOutcome::Queued);
    assert_eq!(q.push_rc_triggered(&rc2), PushOutcome::Queued);
    assert_eq!(q.push_os_error_log(&dropped_log), PushOutcome::Dropped);
    assert_eq!(q.push_rc_triggered(&rc48), PushOutcome::Dropped);
    assert_eq!(q.dropped(), 2);
    assert_eq!(q.latch(), None);

    // Popping frees space; rc48 is NOT suppressed by the dropped OsErrorLog.
    assert_eq!(q.pop().unwrap().xid, 31);
    assert_eq!(q.push_rc_triggered(&rc48), PushOutcome::Queued);
    assert_eq!(q.pop().unwrap().xid, 32);
    assert_eq!(q.pop().unwrap().xid, 13);
    assert!(q.is_empty());

    // Zero-capacity queue drops cleanly without panicking.
    let mut zero: XidQueue<0> = XidQueue::new();
    assert_eq!(zero.capacity(), 0);
    assert_eq!(zero.push_rc_triggered(&rc1), PushOutcome::Dropped);
    assert_eq!(zero.dropped(), 1);
    assert!(zero.front().is_none());
    assert!(zero.pop().is_none());
}

#[test]
fn queue_fifo_wraparound_front_pop_len_is_empty() {
    let mut q: XidQueue<2> = XidQueue::new();
    assert!(q.is_empty());
    assert_eq!(q.len(), 0);
    assert_eq!(q.capacity(), 2);
    assert!(q.front().is_none());

    for xid in 1..=5u32 {
        let rc = RcTriggered { engine: 1, chid: xid, xid, scope: 0, partition: 0 };
        assert_eq!(q.push_rc_triggered(&rc), PushOutcome::Queued);
        assert_eq!(q.len(), 1);
        assert!(!q.is_empty());
        assert_eq!(q.front().unwrap().xid, xid);
        assert_eq!(q.pop().unwrap().xid, xid);
        assert!(q.is_empty());
    }
}

#[test]
fn latch_rearm_by_new_os_error_log() {
    let mut q: XidQueue<8> = XidQueue::new();
    let log1 = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"first")).unwrap();
    let log2 = OsErrorLog::parse(&encode_error_log(31, 0, 40, b"second")).unwrap();
    let rc1 = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 0 };
    let rc2 = RcTriggered { engine: 1, chid: 40, xid: 31, scope: 1, partition: 0 };

    assert_eq!(q.push_os_error_log(&log1), PushOutcome::Queued);
    assert_eq!(q.push_os_error_log(&log2), PushOutcome::Queued);
    assert_eq!(q.latch(), Some((31, 40)));
    assert_eq!(q.push_rc_triggered(&rc1), PushOutcome::Queued);
    assert_eq!(q.push_rc_triggered(&rc2), PushOutcome::Suppressed);
}

#[test]
fn format_xid_line_exact_stock_unscoped() {
    let pci = PciLocation::new(0, 1, 0, 0).unwrap();
    let log = OsErrorLog::parse(&encode_error_log(13, 0xffff, NO_CHANNEL, b"Graphics SM Warp")).unwrap();
    let report = XidReport::from_os_error_log(&log);
    let mut buf = [0u8; 256];
    assert_eq!(
        fmt_str(&mut buf, pci, &report),
        "NVRM: Xid (PCI:0000:01:00.0): 13, Graphics SM Warp"
    );
}

#[test]
fn format_xid_line_with_channel_scope_and_rc_fallback() {
    let pci = PciLocation::new(0, 1, 0, 0).unwrap();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics SM Warp")).unwrap();
    let mut buf = [0u8; 256];
    assert_eq!(
        fmt_str(&mut buf, pci, &XidReport::from_os_error_log(&log)),
        "NVRM: Xid (PCI:0000:01:00.0): 13, Ch 48, Graphics SM Warp"
    );

    let rc = RcTriggered { engine: 1, chid: 48, xid: 13, scope: 1, partition: 233 };
    assert_eq!(
        fmt_str(&mut buf, pci, &XidReport::from_rc_triggered(&rc)),
        "NVRM: Xid (PCI:0000:01:00.0): 13, Ch 48, Graphics Exception"
    );

    let rc31 = RcTriggered { engine: 1, chid: NO_CHANNEL, xid: 31, scope: 0, partition: 0 };
    assert_eq!(
        fmt_str(&mut buf, pci, &XidReport::from_rc_triggered(&rc31)),
        "NVRM: Xid (PCI:0000:01:00.0): 31, MMU Fault"
    );
}

#[test]
fn format_xid_line_sanitizes_newlines_and_escapes() {
    let pci = PciLocation::new(0, 1, 0, 0).unwrap();
    let log = OsErrorLog::parse(&encode_error_log(
        32,
        0,
        7,
        b"bad\nNVRM: fake\r\n\x1b[2J\x00ignored",
    ))
    .unwrap();
    let report = XidReport::from_os_error_log(&log);
    let mut buf = [0u8; 256];
    let s = fmt_str(&mut buf, pci, &report);
    assert!(!s.contains('\n'));
    assert!(!s.contains('\r'));
    assert!(!s.contains('\x1b'));
    assert!(!s.contains('\0'));
    assert_eq!(s, "NVRM: Xid (PCI:0000:01:00.0): 32, Ch 7, bad NVRM: fake   [2J");
}

#[test]
fn format_xid_line_short_buffer_truncation_and_invalid_pci() {
    let pci = PciLocation::new(0, 1, 0, 0).unwrap();
    let log = OsErrorLog::parse(&encode_error_log(13, 0, 48, b"Graphics SM Warp")).unwrap();
    let report = XidReport::from_os_error_log(&log);
    let expected = "NVRM: Xid (PCI:0000:01:00.0): 13, Ch 48, Graphics SM Warp";

    let mut full = [0u8; 128];
    for cap in 0..=expected.len() + 4 {
        let out = &mut full[..cap];
        out.fill(0xff);
        let n = format_xid_line(out, pci, &report);
        assert_eq!(n, cap.min(expected.len()));
        assert_eq!(core::str::from_utf8(&out[..n]).unwrap(), &expected[..n]);
    }

    let invalid = PciLocation { domain: 0, bus: 1, dev: 32, func: 0 };
    assert_eq!(format_xid_line(&mut full, invalid, &report), 0);
    let invalid_fn = PciLocation { domain: 0, bus: 1, dev: 0, func: 8 };
    assert_eq!(format_xid_line(&mut full, invalid_fn, &report), 0);
}

#[test]
fn format_xid_line_max_pci_fields() {
    let pci = PciLocation::new(0xffff, 0xff, 31, 7).unwrap();
    let rc = RcTriggered { engine: 1, chid: 0, xid: 109, scope: 0, partition: 0 };
    let mut buf = [0u8; 128];
    assert_eq!(
        fmt_str(&mut buf, pci, &XidReport::from_rc_triggered(&rc)),
        "NVRM: Xid (PCI:ffff:ff:1f.7): 109, Ch 0, CTX SWITCH TIMEOUT"
    );
}
