// SPDX-License-Identifier: GPL-3.0-only
//! Security and hardening regression tests for `sex_calendar::ics`:
//! duration overflow/negation, UTF-8 boundary safety, DoS bounds, CRLF injection
//! prevention on export/reply, and valid RFC 5545 round-trips.
use sex_calendar::ics;
use sex_calendar::{Attendee, Date, Event, PartStat, Rule};

fn d(y: i32, m: u8, day: u8) -> Date { Date::new(y, m, day).unwrap() }

fn wrap_event(body: &str) -> String {
    format!("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n{body}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n")
}

#[test]
fn duration_overflow_and_negation_no_panic() {
    for bad in [
        "",
        "P",
        "PT",
        "P1DT",
        "P1T2H",
        "PTT1H",
        "PT1H5",
        "P1H",
        "P99999999999999W",
        "-P99999999999999W",
        "+P99999999999999W",
        "P999999999999999D",
        "-P999999999999999D",
        "PT9999999999999999H",
        "PT999999999999999999M",
        "P10000000000000W10000000000000W",
        "P15250284452472W",
        "PT9223372036854775808S",
        "-PT9223372036854775808S",
    ] {
        assert_eq!(ics::parse_duration(bad), None, "expected None for {bad:?}");
    }

    let huge_digits = format!("P{}S", "9".repeat(10_000));
    let huge_zeros = format!("P{}1S", "0".repeat(10_000));
    assert_eq!(ics::parse_duration(&huge_digits), None);
    assert_eq!(ics::parse_duration(&huge_zeros), None);

    // Valid extremes and sign handling.
    assert_eq!(ics::parse_duration("PT99999999999999999M"), Some(99_999_999_999_999_999));
    assert_eq!(ics::parse_duration("PT9223372036854775807S"), Some(i64::MAX / 60));
    assert_eq!(ics::parse_duration("-PT9223372036854775807S"), Some(-(i64::MAX / 60)));
    assert_eq!(ics::parse_duration(&format!("P{}W", i64::MAX / 604_800)), Some((i64::MAX / 604_800) * 10_080));
    assert_eq!(ics::parse_duration(&format!("P{}W", i64::MAX / 604_800 + 1)), None);
    assert_eq!(ics::parse_duration("+PT15M"), Some(15));
    assert_eq!(ics::parse_duration("-PT0S"), Some(0));
    assert_eq!(ics::parse_duration("p1dt2h"), Some(1560));

    // Importing hostile DURATION and TRIGGER values must not panic or wrap years.
    for dur in ["P99999999999999W", "-P99999999999999W", "P9999999999W", "PT9223372036854775807S", "-PT9223372036854775807S"] {
        let ics_text = wrap_event(&format!(
            "UID:dur@x\r\nDTSTART:20260316T090000Z\r\nDURATION:{dur}\r\nSUMMARY:Dur\r\nBEGIN:VALARM\r\nTRIGGER:{dur}\r\nEND:VALARM"
        ));
        let events = ics::import(&ics_text).unwrap();
        assert_eq!(events.len(), 1);
        assert!(events[0].span >= 1 && events[0].span <= 3660);
    }
    let far_end = ics::import(&wrap_event("UID:max@x\r\nDTSTART:99991231T235900Z\r\nDURATION:P9999999W\r\nSUMMARY:Max")).unwrap();
    assert_eq!(far_end.len(), 1);
    assert_eq!(far_end[0].span, 1);
}

#[test]
fn export_alarm_i32_min_no_panic() {
    let mut e = Event::all_day(d(2026, 3, 16), "Extreme alarm");
    e.uid = "alarm@x".into();
    e.alarms = vec![i32::MIN, i32::MAX, -15, 0, 15];
    let text = ics::export([&e], None, "20260316T000000Z");
    assert!(text.contains("TRIGGER:PT2147483648M\r\n"));
    assert!(text.contains("TRIGGER:-PT2147483647M\r\n"));
}

#[test]
fn parse_when_seconds_and_utf8_boundaries() {
    assert_eq!(ics::parse_when("20260316T235960Z"), Some(ics::When { date: d(2026, 3, 16), minute: Some(1439), utc: true }));
    assert_eq!(ics::parse_when("20260316T120061Z"), None);
    assert_eq!(ics::parse_when("20260316T120099Z"), None);

    for bad in [
        "20260316é",
        "20260316T120000é",
        "é20260316",
        "2026é316",
        "20260316T12é000",
        "日本語",
        "",
    ] {
        assert_eq!(ics::parse_when(bad), None, "expected None for {bad:?}");
    }
}

#[test]
fn utf8_slicing_and_rrule_byday_safety() {
    // Non-ASCII RRULE BYDAY tokens previously panicked inside Rule::parse split_at.
    for rule in [
        "FREQ=WEEKLY;BYDAY=éa",
        "FREQ=WEEKLY;BYDAY=1éa",
        "FREQ=WEEKLY;BYDAY=日本語",
        "FREQ=DAILY;BYDAY=😀",
    ] {
        let events = ics::import(&wrap_event(&format!("UID:r@x\r\nDTSTART:20260316\r\nRRULE:{rule}\r\nSUMMARY:R"))).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].rule, None);
    }

    for bad in ["é", "-é", "+é", "Pé", "P1é", "PT1é", "😀"] {
        assert_eq!(ics::parse_duration(bad), None);
    }

    assert_eq!(ics::unescape("abc\\"), "abc");
    assert_eq!(ics::unescape("\\é\\😀\\N\\n"), "é😀\n\n");

    let (name, params, value) = ics::split_line("ATTENDEE;CN=\"Doe; 日本語:テスト\";PARTSTAT=ACCEPTED:mailto:a@b").unwrap();
    assert_eq!(name, "ATTENDEE");
    assert_eq!(params, vec![
        ("CN".into(), "Doe; 日本語:テスト".into()),
        ("PARTSTAT".into(), "ACCEPTED".into()),
    ]);
    assert_eq!(value, "mailto:a@b");

    // Quoted UTF-8 line with embedded multi-byte characters and no colon.
    assert_eq!(ics::split_line("SUMMARY;CN=\"é:é\""), None);
}

#[test]
fn dos_caps_lines_folding_events_and_properties() {
    // Deeply folded ASCII line must be capped cleanly.
    let mut folded = String::from("SUMMARY:x");
    for _ in 0..50_000 { folded.push_str("\r\n abcd"); }
    let unfolded = ics::unfold(&folded);
    assert_eq!(unfolded.len(), 1);
    assert!(unfolded[0].len() <= 64 * 1024);

    // Deeply folded multi-byte UTF-8 line must stay valid UTF-8 and capped.
    let mut utf8_folded = String::from("SUMMARY:x");
    for _ in 0..50_000 { utf8_folded.push_str("\r\n é"); }
    let utf8_unfolded = ics::unfold(&utf8_folded);
    assert_eq!(utf8_unfolded.len(), 1);
    assert!(utf8_unfolded[0].len() <= 64 * 1024);
    assert!(utf8_unfolded[0].is_char_boundary(utf8_unfolded[0].len()));

    // Excessive line count must be capped.
    let many_lines = "X-FOO:bar\n".repeat(150_000);
    let capped_lines = ics::unfold(&many_lines);
    assert!(capped_lines.len() <= 100_000);

    // Excessive parameter count must be capped.
    let mut many_params = String::from("X");
    for i in 0..500 { many_params.push_str(&format!(";P{i}=1")); }
    many_params.push_str(":val");
    let (_, params, val) = ics::split_line(&many_params).unwrap();
    assert!(params.len() <= 64);
    assert_eq!(val, "val");

    // Excessive VEVENT count must be capped.
    let mut many_events = String::from("BEGIN:VCALENDAR\r\nVERSION:2.0\r\n");
    for i in 0..10_500 {
        many_events.push_str(&format!("BEGIN:VEVENT\r\nUID:u{i}\r\nDTSTART:20260316\r\nEND:VEVENT\r\n"));
    }
    many_events.push_str("END:VCALENDAR\r\n");
    let events = ics::import(&many_events).unwrap();
    assert!(events.len() <= 10_000);

    // Excessive EXDATE/RDATE/VALARM/ATTENDEE per event must be capped.
    let mut dates = Vec::with_capacity(2_000);
    for day in 0..2_000 {
        let dt = d(2026, 1, 1).add_days(day);
        dates.push(format!("{:04}{:02}{:02}", dt.year, dt.month, dt.day));
    }
    let date_list = dates.join(",");
    let mut body = format!(
        "UID:big@x\r\nDTSTART:20260101\r\nEXDATE;VALUE=DATE:{date_list}\r\nRDATE;VALUE=DATE:{date_list}\r\n"
    );
    for i in 0..150 {
        body.push_str(&format!("BEGIN:VALARM\r\nTRIGGER:-PT{i}M\r\nEND:VALARM\r\n"));
    }
    for i in 0..700 {
        body.push_str(&format!("ATTENDEE:mailto:u{i}@example.org\r\n"));
    }
    let big = ics::import(&wrap_event(&body)).unwrap();
    assert_eq!(big.len(), 1);
    assert!(big[0].exdates.len() <= 1_024);
    assert!(big[0].rdates.len() <= 1_024);
    assert!(big[0].alarms.len() <= 64);
    assert!(big[0].attendees.len() <= 512);
}

#[test]
fn export_and_reply_prevent_crlf_injection() {
    let mut e = Event::all_day(d(2026, 3, 16), "Safe\r\nSUMMARY:INJECTED_TITLE");
    e.uid = "u@x\r\nX-EVIL-UID:1".into();
    e.location = "Loc\r\nX-EVIL-LOC:1".into();
    e.description = "Desc\r\nX-EVIL-DESC:1".into();
    e.organizer = "mailto:org@x\r\nX-EVIL-ORG:1".into();
    e.attendees = vec![Attendee {
        address: "mailto:me@x\r\nX-EVIL-ADDR:1".into(),
        name: "Me\r\nX-EVIL-CN:1".into(),
        partstat: PartStat::Accepted,
        rsvp: false,
    }];

    let exported = ics::export([&e], Some("REQUEST\r\nX-EVIL-METHOD:1"), "20260316T000000Z\r\nX-EVIL-STAMP:1");
    for raw_line in exported.split("\r\n") {
        assert!(!raw_line.starts_with("X-EVIL-"), "CRLF injection leaked line: {raw_line:?}");
        assert!(!raw_line.starts_with("SUMMARY:INJECTED_TITLE"), "CRLF injection leaked SUMMARY: {raw_line:?}");
        assert!(!raw_line.contains('\r') && !raw_line.contains('\n'), "bare CR/LF inside line: {raw_line:?}");
        assert!(raw_line.len() <= 75, "folded line exceeds 75 octets: {}", raw_line.len());
    }

    let reply = ics::reply(&e, &["me@x\r\nX-EVIL-ADDR:1"], "20260316T000000Z\r\nX-EVIL-STAMP:1").unwrap();
    for raw_line in reply.split("\r\n") {
        assert!(!raw_line.starts_with("X-EVIL-"), "CRLF injection in reply: {raw_line:?}");
        assert!(!raw_line.contains('\r') && !raw_line.contains('\n'));
    }
}

#[test]
fn valid_round_trip_with_quoted_semicolon_and_unicode() {
    let mut e = Event::all_day(d(2026, 7, 1), "Café; long, with \\ backslash\nand second line ünïcödé");
    e.uid = "rt@example.org".into();
    e.location = "Room 4; Floor 2".into();
    e.description = "Notes: bring café\nand snacks".into();
    e.rule = Rule::parse("FREQ=WEEKLY;BYDAY=MO,WE;COUNT=4");
    e.exdates = vec![d(2026, 7, 8)];
    e.rdates = vec![d(2026, 7, 9)];
    e.attendees = vec![Attendee {
        address: "mailto:john@example.org".into(),
        name: "Doe; John".into(),
        partstat: PartStat::Tentative,
        rsvp: true,
    }];
    e.alarms = vec![15, -5];
    let text = ics::export([&e], None, "20260701T000000Z");
    let back = ics::import(&text).unwrap();
    assert_eq!(back, vec![e]);
}

#[test]
fn moved_overrides_fast_and_bounded() {
    let mut text = String::from("BEGIN:VCALENDAR\r\nVERSION:2.0\r\n");
    text.push_str("BEGIN:VEVENT\r\nUID:same@x\r\nDTSTART:20260101\r\nRRULE:FREQ=DAILY\r\nEND:VEVENT\r\n");
    for i in 0..1_200 {
        let dt = d(2026, 1, 1).add_days(i);
        text.push_str(&format!(
            "BEGIN:VEVENT\r\nUID:same@x\r\nRECURRENCE-ID:{:04}{:02}{:02}\r\nDTSTART:{:04}{:02}{:02}\r\nEND:VEVENT\r\n",
            dt.year, dt.month, dt.day, dt.year, dt.month, dt.day
        ));
    }
    text.push_str("END:VCALENDAR\r\n");
    let events = ics::import(&text).unwrap();
    assert_eq!(events.len(), 1_201);
    assert!(events[0].exdates.len() <= 1_024);
}
