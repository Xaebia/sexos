use super::*;

fn entry(name: &str, hosts: &[&str], programs: &[&str], value: &str) -> Entry {
    Entry {
        name: name.into(), kind: Kind::ApiKey,
        hosts: hosts.iter().map(|h| String::from(*h)).collect(),
        programs: programs.iter().map(|p| String::from(*p)).collect(),
        note: "for mods".into(), value: value.as_bytes().to_vec(), created: 1_700_000_000, last_used: 0,
    }
}

#[test]
fn hosts_match_exactly_or_below_a_wildcard() {
    assert!(host_matches(b"api.nexusmods.com", b"API.nexusmods.com"));
    assert!(!host_matches(b"api.nexusmods.com", b"nexusmods.com"));
    assert!(!host_matches(b"api.nexusmods.com", b"api.nexusmods.com.evil.net"));
    assert!(host_matches(b"*.stripe.com", b"api.stripe.com"));
    assert!(host_matches(b"*.stripe.com", b"a.b.stripe.com"));
    assert!(!host_matches(b"*.stripe.com", b"stripe.com"));
    assert!(!host_matches(b"*.stripe.com", b"evilstripe.com"));
    assert!(!host_matches(b"*.stripe.com", b".stripe.com"));
    assert!(!valid_pattern(b"*.com"));
    assert!(!valid_pattern(b"*"));
    assert!(!valid_pattern(b"a..b"));
    assert!(!valid_pattern(b"exa mple.com"));
    assert!(host_list_matches(b"github.com,*.github.com", b"api.github.com"));
    assert!(!host_list_matches(b"github.com,*.github.com", b"gitlab.com"));
}

#[test]
fn fill_replaces_only_this_entry() {
    let req = b"GET /v1/games HTTP/1.1\r\nHost: api.nexusmods.com\r\napikey: {{secret nexusmods.com}}\r\n\r\n";
    let out = fill(req, b"nexusmods.com", b"KEY123", 4096).unwrap();
    assert_eq!(out, b"GET /v1/games HTTP/1.1\r\nHost: api.nexusmods.com\r\napikey: KEY123\r\n\r\n".to_vec());
    assert_eq!(fill(b"GET / HTTP/1.1\r\n\r\n", b"x", b"v", 4096), Err(FillError::Missing));
    assert_eq!(fill(b"a: {{secret x}} b: {{secret y}}", b"x", b"v", 4096), Err(FillError::Other));
    assert_eq!(fill(b"a: {{secret x", b"x", b"v", 4096), Err(FillError::Other));
    assert_eq!(fill(b"a: {{secret x}}", b"x", &[b'v'; 100], 50), Err(FillError::TooLong));
    assert_eq!(fill(b"{{secret x}}{{secret x}}", b"x", b"ab", 64).unwrap(), b"abab".to_vec());
    assert_eq!(fill(b"authorization: Basic {{secret nas.lan base64}}\r\n", b"nas.lan", b"user:pass", 128).unwrap(), b"authorization: Basic dXNlcjpwYXNz\r\n".to_vec());
    assert_eq!(fill(b"{{secret nas.lan base64}}", b"nas.lan", b"f", 64).unwrap(), b"Zg==".to_vec());
    assert_eq!(fill(b"{{secret nas.lan hex}}", b"nas.lan", b"f", 64), Err(FillError::Other));
    assert_eq!(fill(b"GET /x?a=1&key={{secret%20steampowered.com}} HTTP/1.1\r\n\r\n", b"steampowered.com", b"ABC", 4096).unwrap(), b"GET /x?a=1&key=ABC HTTP/1.1\r\n\r\n".to_vec());
    assert_eq!(fill(b"{{secret%20nas.lan%20base64}} {{secret nas.lan}}", b"nas.lan", b"f", 64).unwrap(), b"Zg== f".to_vec());
    assert_eq!(fill(b"{{secret%20other}}", b"nas.lan", b"f", 64), Err(FillError::Other));
    assert_eq!(fill(b"refresh_token={{secret val.rt url}}&x=1", b"val.rt", b"1//ab+cd/ef=", 128).unwrap(), b"refresh_token=1%2F%2Fab%2Bcd%2Fef%3D&x=1".to_vec());
}

#[test]
fn fill_mail_sign_ins() {
    // AUTHENTICATE PLAIN: base64 of NUL user NUL password (RFC 4616).
    let line = b"v1 AUTHENTICATE PLAIN {{secret mail.example plain me@example.org}}\r\n";
    let out = fill(line, b"mail.example", b"hunter2", 1024).unwrap();
    assert_eq!(out, b"v1 AUTHENTICATE PLAIN AG1lQGV4YW1wbGUub3JnAGh1bnRlcjI=\r\n".to_vec());
    // XOAUTH2: user=..^Aauth=Bearer token^A^A.
    let out = fill(b"AUTH XOAUTH2 {{secret gmail xoauth2 a@b.c}}", b"gmail", b"tok", 1024).unwrap();
    assert_eq!(out, b"AUTH XOAUTH2 dXNlcj1hQGIuYwFhdXRoPUJlYXJlciB0b2sBAQ==".to_vec());
    // A user name with a space or a brace, or none, is not a placeholder of this entry.
    assert_eq!(fill(b"{{secret gmail plain }}", b"gmail", b"x", 64), Err(FillError::Other));
    assert_eq!(fill(b"{{secret gmail plain a b}}", b"gmail", b"x", 64), Err(FillError::Other));
    assert_eq!(fill(b"{{secret gmailx plain a}}", b"gmail", b"x", 64), Err(FillError::Other));
    assert!(valid_user(b"me@example.org") && !valid_user(b"a}b") && !valid_user(b""));
}

#[test]
fn entries_refuse_line_breaks_and_bad_names() {
    assert_eq!(entry("ok", &["a.com"], &["sexport"], "v").check(), Ok(()));
    assert_eq!(entry("bad name", &["a.com"], &[], "v").check(), Err(Invalid::Name));
    assert_eq!(entry("n", &[], &[], "v").check(), Err(Invalid::Hosts));
    assert_eq!(entry("n", &["*.com"], &[], "v").check(), Err(Invalid::Hosts));
    assert_eq!(entry("n", &["a.com"], &["../x"], "v").check(), Err(Invalid::Programs));
    assert_eq!(entry("n", &["a.com"], &[], "v\r\nX-Evil: 1").check(), Err(Invalid::Value));
    assert_eq!(entry("n", &["a.com"], &[], "").check(), Err(Invalid::Value));
}

#[test]
fn store_round_trips_and_replaces_by_name() {
    let mut s = Store::new([7; 32]);
    s.put(entry("nexusmods.com", &["api.nexusmods.com"], &["sexport"], "K1")).unwrap();
    s.put(entry("GITHUB_TOKEN", &["github.com", "*.github.com"], &["sexport", "vegavis"], "ghp")).unwrap();
    let mut newer = entry("nexusmods.com", &["api.nexusmods.com"], &["sexport"], "K2");
    newer.created = 5;
    s.put(newer).unwrap();
    assert_eq!(s.entries.len(), 2);
    assert_eq!(s.get(b"nexusmods.com").unwrap().value, b"K2");
    assert_eq!(s.get(b"nexusmods.com").unwrap().created, 1_700_000_000);
    let bytes = s.encode();
    let back = Store::decode(&bytes).unwrap();
    assert_eq!(back, s);
    assert_eq!(back.usable(b"vegavis").count(), 1);
    assert_eq!(back.usable(b"sexport").count(), 2);
    assert_eq!(back.usable(b"loom").count(), 0);
    assert!(Store::decode(&bytes[..bytes.len() - 1]).is_err());
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(Store::decode(&longer).is_err());
    assert!(s.prune(b"GITHUB_TOKEN"));
    assert!(!s.prune(b"GITHUB_TOKEN"));
}

#[test]
fn store_is_full_at_its_limit() {
    let mut s = Store::new([1; 32]);
    for i in 0..ENTRIES_MAX { s.put(entry(&alloc::format!("k{}", i), &["a.com"], &[], "v")).unwrap(); }
    assert_eq!(s.put(entry("one-more", &["a.com"], &[], "v")), Err(Invalid::Full));
    assert!(s.encode().len() < STORE_MAX);
    let mut big = Store::new([1; 32]);
    let long = "v".repeat(VALUE_MAX);
    let added = (0..ENTRIES_MAX).take_while(|i| big.put(entry(&alloc::format!("k{}", i), &["a.com"], &[], &long)).is_ok()).count();
    assert!(added > 10 && added < ENTRIES_MAX);
    assert!(big.encode().len() <= STORE_MAX);
}

fn seal_all(key: &[u8; 32], data: &[u8]) -> Vec<u8> {
    let mut s = Sealer::new(key, [9; 16]);
    let mut out = s.header().to_vec();
    let mut pieces = data.chunks(CHUNK).peekable();
    if data.is_empty() { out.extend(s.seal(&[], true).unwrap()); }
    while let Some(p) = pieces.next() { out.extend(s.seal(p, pieces.peek().is_none()).unwrap()); }
    out
}
fn open_all(key: &[u8; 32], file: &[u8]) -> Result<Vec<u8>, SealError> {
    let mut o = Opener::new(key, file.get(..SEAL_HEADER).ok_or(SealError::Damaged)?)?;
    let body = &file[SEAL_HEADER..];
    let mut out = Vec::new();
    let mut pieces = body.chunks(CHUNK + TAG).peekable();
    if body.is_empty() { return Err(SealError::Damaged); }
    while let Some(p) = pieces.next() { out.extend(o.open(p, pieces.peek().is_none())?); }
    Ok(out)
}

#[test]
fn sealed_files_open_only_whole_and_with_the_same_key() {
    let master = [3u8; 32];
    let key = program_key(&master, b"sexport");
    assert_ne!(key, program_key(&master, b"vegavis"));
    for len in [0usize, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK + 17] {
        let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        let file = seal_all(&key, &data);
        assert_eq!(file.len() as u64, sealed_size(len as u64));
        assert_eq!(open_all(&key, &file).unwrap(), data);
        if len > CHUNK {
            // Cut after a whole piece: the new last piece was not sealed as last.
            assert_eq!(open_all(&key, &file[..SEAL_HEADER + CHUNK + TAG]), Err(SealError::Damaged));
        }
    }
    let file = seal_all(&key, b"save game");
    assert_eq!(open_all(&program_key(&master, b"vegavis"), &file), Err(SealError::WrongKey));
    let mut bent = file.clone();
    let at = bent.len() - 3;
    bent[at] ^= 1;
    assert_eq!(open_all(&key, &bent), Err(SealError::Damaged));
    let mut header = file.clone();
    header[20] ^= 1;
    assert_eq!(open_all(&key, &header), Err(SealError::Damaged));
    assert_eq!(open_all(&key, b"not sealed at all, just some bytes"), Err(SealError::Damaged));
}

#[test]
fn host_matches_rejects_wildcard_request_hosts() {
    // Concrete request hosts must never contain wildcards; previously `valid_pattern(host)`
    // allowed `*.x.y` and `*.api.stripe.com` to match `*.x.y` / `*.stripe.com`.
    assert!(!host_matches(b"*.x.y", b"*.x.y"));
    assert!(!host_matches(b"*.stripe.com", b"*.stripe.com"));
    assert!(!host_matches(b"*.stripe.com", b"*.api.stripe.com"));
    assert!(!host_matches(b"*.stripe.com", b"a.*.stripe.com"));
    assert!(!host_matches(b"*.stripe.com", b"api.stripe.com."));
    assert!(!host_matches(b"*.stripe.com", b"-api.stripe.com"));
    assert!(!host_matches(b"*.stripe.com", b"a..stripe.com"));
    assert!(!host_list_matches(b"*.stripe.com,github.com", b"*.stripe.com"));
    assert!(!entry("k", &["*.stripe.com"], &[], "v").allows_host(b"*.stripe.com"));
    // Concrete hosts below the wildcard still match case-insensitively.
    assert!(host_matches(b"*.x.y", b"a.x.y"));
    assert!(host_matches(b"*.stripe.com", b"API.STRIPE.COM"));
}

#[test]
fn store_encoded_len_is_exact_and_put_preserves_state_on_full() {
    let mut s = Store::new([0x42; 32]);
    assert_eq!(s.encoded_len(), s.encode().len());
    let encoded_empty = s.encode();
    assert_eq!(encoded_empty.capacity(), encoded_empty.len());

    let long = "x".repeat(VALUE_MAX);
    let mut i = 0usize;
    while s.put(entry(&alloc::format!("k{i}"), &["api.example.com"], &["sexport"], &long)).is_ok() {
        let enc = s.encode();
        assert_eq!(s.encoded_len(), enc.len());
        // Exact pre-allocation prevents reallocating and abandoning unwiped secret buffers.
        assert_eq!(enc.capacity(), enc.len());
        i += 1;
    }
    assert!(i > 10 && i < ENTRIES_MAX);
    // Replacing an entry with a smaller value succeeds and keeps created timestamp.
    let mut small = entry("k0", &["api.example.com"], &["sexport"], "short");
    small.created = 1;
    assert_eq!(s.put(small), Ok(()));
    assert_eq!(s.get(b"k0").unwrap().value, b"short");
    assert_eq!(s.get(b"k0").unwrap().created, 1_700_000_000);
    // Filling remaining room and attempting an oversized replacement must restore the old entry.
    let mut almost = Store::new([0x11; 32]);
    let mut idx = 0usize;
    while almost.put(entry(&alloc::format!("e{idx}"), &["a.com"], &[], &long)).is_ok() {
        idx += 1;
    }
    let small_tail = entry("tail", &["a.com"], &[], "tiny");
    if almost.put(small_tail).is_ok() {
        let oversized = entry("tail", &["a.com"], &["sexport"], &long);
        assert_eq!(almost.put(oversized), Err(Invalid::Full));
        assert_eq!(almost.get(b"tail").unwrap().value, b"tiny");
    }
}

#[test]
fn fill_handles_long_sasl_url_and_max_bounds() {
    let user = "u".repeat(254);
    assert!(valid_user(user.as_bytes()));
    let req = alloc::format!("AUTH PLAIN {{{{secret mail plain {user}}}}}\r\n");
    let filled = fill(req.as_bytes(), b"mail", b"secret-pw-123", usize::MAX).unwrap();
    let expected_raw = alloc::format!("\0{user}\0secret-pw-123");
    let expected_b64 = base64(expected_raw.as_bytes());
    let mut expected = b"AUTH PLAIN ".to_vec();
    expected.extend_from_slice(&expected_b64);
    expected.extend_from_slice(b"\r\n");
    assert_eq!(filled, expected);

    // Percent-encoding in address form and error paths.
    assert_eq!(
        fill(b"GET /?t={{secret%20rt%20url}} HTTP/1.1", b"rt", b"a+b/c=d&e", 128).unwrap(),
        b"GET /?t=a%2Bb%2Fc%3Dd%26e HTTP/1.1".to_vec()
    );
    assert_eq!(fill(b"{{secret a base64}}{{secret b}}", b"a", b"secret", 1024), Err(FillError::Other));
    assert_eq!(fill(b"{{secret a url}}", b"a", b"///", 8), Err(FillError::TooLong));
}

#[test]
fn store_decode_rejects_truncated_entry_value_and_trailing_bytes() {
    let mut s = Store::new([9; 32]);
    s.put(entry("tok", &["a.com"], &["app"], "secret-value")).unwrap();
    let enc = s.encode();
    // Truncating right after `value` (missing created/last_used u64s) must fail cleanly.
    assert_eq!(Store::decode(&enc[..enc.len() - 12]), Err(Invalid::Damaged));
    assert_eq!(Store::decode(&enc[..enc.len() - 4]), Err(Invalid::Damaged));
}
