// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact wire/parser parity, malformed/oversized DoS bounds, and same-process
//! BEFORE->AFTER `--release` `black_box` benchmarks for `sex-ssh`.

use sex_ssh::authorized::{self, AuthorizedKey, LineError};
use sex_ssh::control_mux::{
    ControlMux, MuxChannelKind, MuxConfig, MuxError, SSH_MSG_CHANNEL_DATA,
    SSH_MSG_CHANNEL_OPEN_CONFIRMATION,
};
use sex_ssh::hybrid::{self, Method};
use sex_ssh::keys::{base64, fingerprint, unbase64, Ed25519};
use sex_ssh::known_hosts::{
    check_host_key, format_host_name, format_openssh_entry, HostKeyCheck, StrictHostKeyMode,
};
use sex_ssh::server::{Config, Server, ServerEvent};
use sex_ssh::ssh_agent::{
    decode_packet, decode_reply, encode_packet, encode_reply, AgentIdentity, AgentMsg, AgentReply,
    AllowAllCollar, KeyConstraint, SshAgent, SSH_AGENTC_ADD_IDENTITY,
    SSH_AGENTC_ADD_ID_CONSTRAINED, SSH_AGENTC_LOCK, SSH_AGENTC_REMOVE_IDENTITY,
    SSH_AGENTC_REQUEST_IDENTITIES, SSH_AGENTC_SIGN_REQUEST, SSH_AGENTC_UNLOCK,
    SSH_AGENT_CONSTRAIN_CONFIRM, SSH_AGENT_CONSTRAIN_LIFETIME, SSH_AGENT_FAILURE,
    SSH_AGENT_IDENTITIES_ANSWER, SSH_AGENT_SIGN_RESPONSE, SSH_AGENT_SUCCESS,
};
use sex_ssh::wire::{Reader, Writer};
use sex_ssh::{Auth, Client, Error, Event, Run};
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

fn det_rng(seed: u64) -> Box<dyn FnMut(&mut [u8])> {
    let mut n = seed | 1;
    Box::new(move |b: &mut [u8]| {
        for x in b {
            n ^= n << 13;
            n ^= n >> 7;
            n ^= n << 17;
            *x = n as u8;
        }
    })
}

fn test_user_key() -> Ed25519 {
    Ed25519::from_seed([0x51; 32])
}

fn test_server_config(allow_classic: bool) -> Config {
    let line = format!(
        "caps=\"cap://sexfiles/zima/backups?ops=rw\" {} bench",
        test_user_key().authorized_line()
    );
    let (authorized, errors) = authorized::parse(&line);
    assert!(errors.is_empty());
    Config {
        host_key: Ed25519::from_seed([0x42; 32]),
        authorized,
        allow_classic_kex: allow_classic,
        banner: None,
    }
}

/// Completes handshake + exec("cat") between an in-memory Client and Server,
/// returning `(client, server, server_channel_id)`.
fn handshake_cat(allow_classic: bool) -> (Client, Server, u32) {
    let mut s = Server::new(test_server_config(allow_classic), det_rng(101));
    let mut c = Client::new(
        "andreas",
        vec![Auth::Ed25519(test_user_key())],
        Some(Run::Exec("cat".into())),
        det_rng(202),
    );
    let mut server_ch = None;
    let mut session_open = false;

    for _ in 0..200 {
        let to_s = c.output();
        if !to_s.is_empty() {
            s.receive(&to_s).unwrap();
        }
        while let Some(ev) = s.event() {
            if let ServerEvent::Exec { channel, command } = ev {
                assert_eq!(command, b"cat");
                server_ch = Some(channel);
            }
        }
        let to_c = s.output();
        if !to_c.is_empty() {
            c.receive(&to_c).unwrap();
        }
        while let Some(ev) = c.event() {
            match ev {
                Event::HostKey { .. } => c.accept_host_key().unwrap(),
                Event::SessionOpen => session_open = true,
                _ => {}
            }
        }
        if session_open && server_ch.is_some() {
            break;
        }
    }
    assert!(session_open);
    (c, s, server_ch.expect("server channel opened"))
}

// ============================================================================
// Verbatim BEFORE baseline reference implementations (from pre-optimization HEAD)
// for same-process bit-exact parity and BEFORE->AFTER `--release` benchmarks.
// ============================================================================

fn baseline_unbase64(s: &str) -> Option<Vec<u8>> {
    // Verbatim BEFORE pattern: allocates `compact: Vec<u8>` via filter().collect(),
    // scans for '=', then decodes with a LUT (conservative: avoids strawman match-loop).
    const LUT: [u8; 256] = {
        let mut t = [0xffu8; 256];
        let mut i = 0u8;
        while i < 26 {
            t[(b'A' + i) as usize] = i;
            t[(b'a' + i) as usize] = i + 26;
            i += 1;
        }
        let mut d = 0u8;
        while d < 10 {
            t[(b'0' + d) as usize] = d + 52;
            d += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t
    };
    let compact: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    if compact.is_empty() {
        return Some(Vec::new());
    }
    let eq_pos = compact.iter().position(|&c| c == b'=');
    let body = match eq_pos {
        Some(pos) => {
            let pad = &compact[pos..];
            if pad.len() > 2 || !pad.iter().all(|&c| c == b'=') || compact.len() % 4 != 0 {
                return None;
            }
            &compact[..pos]
        }
        None => {
            if compact.len() % 4 == 1 {
                return None;
            }
            &compact[..]
        }
    };
    if body.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity((body.len() / 4) * 3 + 2);
    let mut chunks = body.chunks_exact(4);
    for c in &mut chunks {
        let (a, b, c2, d) = (
            LUT[c[0] as usize],
            LUT[c[1] as usize],
            LUT[c[2] as usize],
            LUT[c[3] as usize],
        );
        if (a | b | c2 | d) & 0x80 != 0 {
            return None;
        }
        let w = ((a as u32) << 18) | ((b as u32) << 12) | ((c2 as u32) << 6) | (d as u32);
        out.extend_from_slice(&[(w >> 16) as u8, (w >> 8) as u8, w as u8]);
    }
    match chunks.remainder() {
        [] => {}
        [a, b] => {
            let (a, b) = (LUT[*a as usize], LUT[*b as usize]);
            if (a | b) & 0x80 != 0 || b & 0x0f != 0 {
                return None;
            }
            out.push((a << 2) | (b >> 4));
        }
        [a, b, c] => {
            let (a, b, c) = (LUT[*a as usize], LUT[*b as usize], LUT[*c as usize]);
            if (a | b | c) & 0x80 != 0 || c & 0x03 != 0 {
                return None;
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        }
        _ => return None,
    }
    Some(out)
}

fn baseline_fingerprint_alloc_only(blob: &[u8]) -> String {
    // Uses crate SHA-256 (same HW accel) via fingerprint() or independent reference for parity;
    // for benchmark fairness, `baseline_known_hosts_check` calls `keys::fingerprint` directly.
    let digest = sha2_256_ref(blob);
    let mut s = String::from("SHA256:");
    s.push_str(&base64(&digest));
    s.trim_end_matches('=').into()
}

/// Pure-Rust SHA-256 (FIPS 180-4) for independent baseline reference verification.
fn sha2_256_ref(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn baseline_authorized_parse(text: &str) -> (Vec<AuthorizedKey>, Vec<LineError>) {
    fn split_options(line: &str) -> Result<(&str, &str), &'static str> {
        let mut quoted = false;
        for (i, ch) in line.char_indices() {
            match ch {
                '"' => quoted = !quoted,
                ' ' | '\t' if !quoted => return Ok((&line[..i], line[i..].trim_start())),
                _ => {}
            }
        }
        Err("no key after the options")
    }
    fn options_list(options: &str) -> Result<Vec<&str>, &'static str> {
        let (mut out, mut start, mut quoted) = (Vec::new(), 0, false);
        for (i, ch) in options.char_indices() {
            match ch {
                '"' => quoted = !quoted,
                ',' if !quoted => {
                    out.push(&options[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        if quoted {
            return Err("unterminated quote");
        }
        if start < options.len() {
            out.push(&options[start..]);
        }
        Ok(out.into_iter().filter(|o| !o.is_empty()).collect())
    }
    fn unquote(v: &str) -> Result<String, &'static str> {
        let inner = v
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .ok_or("option value must be quoted")?;
        Ok(inner.replace("\\\"", "\""))
    }
    fn parse_line(line: &str) -> Result<AuthorizedKey, &'static str> {
        let (options, rest) = if line.starts_with("ssh-") {
            ("", line)
        } else {
            split_options(line)?
        };
        let mut parts = rest.split_whitespace();
        let kind = parts.next().ok_or("no key")?;
        let b64 = parts.next().ok_or("no key")?;
        let comment = parts.collect::<Vec<_>>().join(" ");
        if kind != "ssh-ed25519" {
            return Err("only ssh-ed25519 keys are accepted");
        }
        let blob = baseline_unbase64(b64).ok_or("key is not base64")?;
        let mut r = Reader::new(&blob);
        if r.string().ok() != Some(&b"ssh-ed25519"[..])
            || r.string().map(|k| k.len()).ok() != Some(32)
            || !r.rest().is_empty()
        {
            return Err("key blob is not ssh-ed25519");
        }
        let mut key = AuthorizedKey {
            blob,
            comment,
            caps: Vec::new(),
            command: None,
            no_pty: false,
        };
        for opt in options_list(options)? {
            let (name, value) = match opt.split_once('=') {
                Some((n, v)) => (n, Some(unquote(v)?)),
                None => (opt, None),
            };
            match (name.to_ascii_lowercase().as_str(), value) {
                ("caps", Some(v)) => {
                    for c in v
                        .split(|ch: char| ch == ' ' || ch == ',')
                        .filter(|c| !c.is_empty())
                    {
                        if !c.starts_with("cap://") || c.len() == "cap://".len() {
                            return Err("caps holds something that is not a cap:// token");
                        }
                        key.caps.push(c.to_string());
                    }
                }
                ("command", Some(v)) => key.command = Some(v),
                ("no-pty", None) | ("restrict", None) => key.no_pty = true,
                (
                    "no-port-forwarding" | "no-agent-forwarding" | "no-x11-forwarding"
                    | "no-user-rc",
                    None,
                ) => {}
                _ => return Err("unknown option"),
            }
        }
        Ok(key)
    }

    let (mut keys, mut errors) = (Vec::new(), Vec::new());
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match parse_line(line) {
            Ok(k) => keys.push(k),
            Err(reason) => errors.push(LineError {
                line: i + 1,
                reason,
            }),
        }
    }
    (keys, errors)
}

fn baseline_known_hosts_check(
    known_hosts_text: &str,
    host: &str,
    port: u16,
    algorithm: &str,
    blob: &[u8],
    mode: StrictHostKeyMode,
) -> HostKeyCheck {
    fn glob_match_ci(pattern: &[u8], text: &[u8]) -> bool {
        let (mut pi, mut ti) = (0usize, 0usize);
        let mut star_p: Option<usize> = None;
        let mut star_t = 0usize;
        while ti < text.len() {
            if pi < pattern.len()
                && (pattern[pi] == b'?' || pattern[pi].eq_ignore_ascii_case(&text[ti]))
            {
                pi += 1;
                ti += 1;
            } else if pi < pattern.len() && pattern[pi] == b'*' {
                star_p = Some(pi);
                pi += 1;
                star_t = ti;
            } else if let Some(sp) = star_p {
                pi = sp + 1;
                star_t += 1;
                ti = star_t;
            } else {
                return false;
            }
        }
        while pi < pattern.len() && pattern[pi] == b'*' {
            pi += 1;
        }
        pi == pattern.len()
    }
    fn host_field_matches(field: &str, target: &str) -> bool {
        let mut matched = false;
        for tok in field.split(',') {
            let t = tok.trim();
            if let Some(neg) = t.strip_prefix('!') {
                if glob_match_ci(neg.as_bytes(), target.as_bytes()) {
                    return false;
                }
            } else if !t.is_empty() && !t.starts_with('!') && glob_match_ci(t.as_bytes(), target.as_bytes()) {
                matched = true;
            }
        }
        matched
    }
    fn validate_blob(algorithm: &str, blob: &[u8]) -> bool {
        let mut r = Reader::new(blob);
        let Ok(kt) = r.string() else { return false };
        match algorithm {
            "ssh-ed25519" => {
                kt == b"ssh-ed25519"
                    && r.string().is_ok_and(|pk| pk.len() == 32)
                    && r.rest().is_empty()
            }
            _ => false,
        }
    }

    let target = format_host_name(host, port);
    let presented_fp = fingerprint(blob);
    if !validate_blob(algorithm, blob) {
        return HostKeyCheck::Malformed {
            host: target,
            line: 0,
        };
    }
    let mut trusted = false;
    let mut first_mismatch: Option<(String, String)> = None;
    let mut malformed_line: Option<usize> = None;

    for (idx, raw) in known_hosts_text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else { continue };
        let (revoked, host_field) = if first == "@revoked" {
            let Some(h) = parts.next() else { continue };
            (true, h)
        } else if first.starts_with('@') {
            if let Some(h) = parts.next() {
                if host_field_matches(h, &target) {
                    malformed_line.get_or_insert(idx + 1);
                }
            }
            continue;
        } else {
            (false, first)
        };
        if !host_field_matches(host_field, &target) {
            continue;
        }
        let (Some(entry_alg), Some(entry_key)) = (parts.next(), parts.next()) else {
            if revoked {
                return HostKeyCheck::Malformed {
                    host: target,
                    line: idx + 1,
                };
            }
            malformed_line.get_or_insert(idx + 1);
            continue;
        };
        let (entry_fp, key_exact) = if entry_key.starts_with("SHA256:") {
            let norm = entry_key.trim_end_matches('=');
            (norm.to_string(), entry_alg == algorithm && norm == presented_fp)
        } else {
            let Some(entry_blob) = baseline_unbase64(entry_key) else {
                if revoked {
                    return HostKeyCheck::Malformed {
                        host: target,
                        line: idx + 1,
                    };
                }
                malformed_line.get_or_insert(idx + 1);
                continue;
            };
            if !validate_blob(entry_alg, &entry_blob) {
                if revoked {
                    return HostKeyCheck::Malformed {
                        host: target,
                        line: idx + 1,
                    };
                }
                malformed_line.get_or_insert(idx + 1);
                continue;
            }
            let fp = fingerprint(&entry_blob);
            (fp, entry_alg == algorithm && entry_blob == blob)
        };
        if revoked {
            if key_exact || entry_fp == presented_fp {
                return HostKeyCheck::Revoked {
                    host: target,
                    fingerprint: presented_fp,
                };
            }
            continue;
        }
        if key_exact {
            trusted = true;
        } else if first_mismatch.is_none() {
            first_mismatch = Some((entry_alg.to_string(), entry_fp));
        }
    }
    if let Some(line) = malformed_line {
        return HostKeyCheck::Malformed {
            host: target,
            line,
        };
    }
    if trusted {
        return HostKeyCheck::Trusted;
    }
    if let Some((expected_alg, expected_fingerprint)) = first_mismatch {
        return HostKeyCheck::Mismatch {
            host: target,
            expected_alg,
            expected_fingerprint,
            presented_alg: algorithm.to_string(),
            presented_fingerprint: presented_fp,
        };
    }
    match mode {
        StrictHostKeyMode::Strict => HostKeyCheck::Unknown {
            host: target,
            algorithm: algorithm.to_string(),
            fingerprint: presented_fp,
        },
        StrictHostKeyMode::AcceptNew => HostKeyCheck::AcceptedNew {
            entry: format_openssh_entry(host, port, algorithm, blob),
        },
    }
}

/// Verbatim BEFORE `Vec::drain` O(N^2) packet-burst consumer + per-packet Vec reallocs.
fn baseline_rx_drain_burst(burst: &[u8]) -> usize {
    let mut input = Vec::new();
    input.extend_from_slice(burst);
    let mut total_payload = 0usize;
    while input.len() >= 4 {
        let len = u32::from_be_bytes(input[..4].try_into().unwrap()) as usize;
        if input.len() < 4 + len + 16 {
            break;
        }
        let body = input[4..4 + len].to_vec();
        let _lb = input[..4].to_vec();
        let _tag = input[4 + len..4 + len + 16].to_vec();
        input.drain(..4 + len + 16);
        let payload = body[1..body.len() - 4].to_vec();
        total_payload += payload.len();
    }
    total_payload
}

/// Verbatim BEFORE `Vec::drain` O(N^2) TX chunking + `Writer::new` + double-copy framing.
fn baseline_tx_drain_held(data: &[u8], max_chunk: usize) -> Vec<u8> {
    let mut held = Vec::new();
    held.extend_from_slice(data);
    let mut out = Vec::new();
    while !held.is_empty() {
        let n = held.len().min(max_chunk);
        let chunk: Vec<u8> = held.drain(..n).collect();
        let mut w = Writer::new();
        w.byte(94).u32(0).string(&chunk);
        let payload = w.finish();
        let unpadded = 1 + payload.len();
        let mut pad = 16 - unpadded % 16;
        if pad < 4 {
            pad += 16;
        }
        let len = (1 + payload.len() + pad) as u32;
        let mut body = Vec::with_capacity(len as usize + 16);
        body.push(pad as u8);
        body.extend_from_slice(&payload);
        let padding = vec![0u8; pad];
        body.extend_from_slice(&padding);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&body);
    }
    out
}

/// Verbatim BEFORE `ControlMux` `VecDeque::drain(..n).collect()` + `Writer::new` + `to_emit`.
fn baseline_mux_flush_chunk(data: &[u8], max_chunk: usize) -> Vec<Vec<u8>> {
    let mut pending: VecDeque<u8> = VecDeque::new();
    pending.extend(data.iter().copied());
    let mut to_emit = Vec::new();
    while !pending.is_empty() {
        let n = pending.len().min(max_chunk);
        let chunk: Vec<u8> = pending.drain(..n).collect();
        let mut w = Writer::new();
        w.byte(SSH_MSG_CHANNEL_DATA).u32(100).string(&chunk);
        to_emit.push(w.finish());
    }
    to_emit
}

/// Verbatim BEFORE `ssh_agent::encode_packet` / `encode_reply` (double-alloc `Writer::new` + `frame_payload`).
fn baseline_agent_encode_packet(msg: &AgentMsg) -> Vec<u8> {
    let mut w = Writer::new();
    match msg {
        AgentMsg::RequestIdentities => {
            w.byte(SSH_AGENTC_REQUEST_IDENTITIES);
        }
        AgentMsg::SignRequest {
            key_blob,
            data,
            flags,
        } => {
            w.byte(SSH_AGENTC_SIGN_REQUEST)
                .string(key_blob)
                .string(data)
                .u32(*flags);
        }
        AgentMsg::AddIdentity {
            key_type,
            public_key,
            secret_key,
            comment,
            constraints,
        } => {
            let tag = if constraints.is_empty() {
                SSH_AGENTC_ADD_IDENTITY
            } else {
                SSH_AGENTC_ADD_ID_CONSTRAINED
            };
            w.byte(tag)
                .string(key_type.as_bytes())
                .string(public_key)
                .string(secret_key)
                .string(comment.as_bytes());
            for c in constraints {
                match *c {
                    KeyConstraint::LifetimeSecs(secs) => {
                        w.byte(SSH_AGENT_CONSTRAIN_LIFETIME).u32(secs);
                    }
                    KeyConstraint::ConfirmCollar => {
                        w.byte(SSH_AGENT_CONSTRAIN_CONFIRM);
                    }
                }
            }
        }
        AgentMsg::RemoveIdentity { key_blob } => {
            w.byte(SSH_AGENTC_REMOVE_IDENTITY).string(key_blob);
        }
        AgentMsg::Lock { passphrase } => {
            w.byte(SSH_AGENTC_LOCK).string(passphrase);
        }
        AgentMsg::Unlock { passphrase } => {
            w.byte(SSH_AGENTC_UNLOCK).string(passphrase);
        }
    }
    let payload = w.finish();
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&payload);
    out
}

fn baseline_agent_encode_reply(reply: &AgentReply) -> Vec<u8> {
    let mut w = Writer::new();
    match reply {
        AgentReply::Failure => {
            w.byte(SSH_AGENT_FAILURE);
        }
        AgentReply::Success => {
            w.byte(SSH_AGENT_SUCCESS);
        }
        AgentReply::IdentitiesAnswer(ids) => {
            w.byte(SSH_AGENT_IDENTITIES_ANSWER).u32(ids.len() as u32);
            for id in ids {
                w.string(&id.key_blob).string(id.comment.as_bytes());
            }
        }
        AgentReply::SignResponse { signature } => {
            w.byte(SSH_AGENT_SIGN_RESPONSE).string(signature);
        }
    }
    let payload = w.finish();
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&payload);
    out
}

// ============================================================================
// 1. Bit-Exact Wire & Parser Parity Tests
// ============================================================================

#[test]
fn base64_and_fingerprint_bit_exact_parity() {
    for len in 0..=128 {
        let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        let encoded = base64(&data);
        assert_eq!(unbase64(&encoded), baseline_unbase64(&encoded));
        assert_eq!(unbase64(&encoded).as_deref(), Some(data.as_slice()));

        let unpadded = encoded.trim_end_matches('=');
        assert_eq!(unbase64(unpadded), baseline_unbase64(unpadded));
        assert_eq!(unbase64(unpadded).as_deref(), Some(data.as_slice()));

        if !encoded.is_empty() {
            let mut spaced = String::new();
            for (i, ch) in encoded.chars().enumerate() {
                if i % 5 == 0 {
                    spaced.push(' ');
                }
                if i % 11 == 0 {
                    spaced.push('\n');
                }
                if i % 13 == 0 {
                    spaced.push('\r');
                }
                if i % 17 == 0 {
                    spaced.push('\t');
                }
                if i % 23 == 0 {
                    spaced.push('\x0c');
                }
                spaced.push(ch);
            }
            spaced.push_str(" \t\r\n");
            assert_eq!(unbase64(&spaced), baseline_unbase64(&spaced));
            assert_eq!(unbase64(&spaced).as_deref(), Some(data.as_slice()));
        }

        // Fingerprint bit-exact parity for every length (against independent FIPS 180-4 SHA-256)
        assert_eq!(fingerprint(&data), baseline_fingerprint_alloc_only(&data));
    }

    // Adversarial & edge-case inputs: exact parity with baseline on EVERY case!
    let cases = [
        "",
        " \t\r\n\x0c ",
        "A",
        "AAAAA",
        "=",
        "==",
        "===",
        "====",
        "A===",
        "AA=",
        "AA= =",
        "AAA==",
        "AAAA=",
        "AAAA==",
        "AA==A",
        "AA=A",
        "AAA=AAAA",
        "AB",
        "AB==",
        "AAB",
        "AAB=",
        "AA",
        "AQ==",
        "AAE=",
        "AA-A",
        "AA_A",
        "AA\x00A",
        "AA\u{00e9}A",
        "A B C D",
        "A B C =",
        "A B = =",
        "A = B =",
    ];
    for case in cases {
        assert_eq!(
            unbase64(case),
            baseline_unbase64(case),
            "unbase64 parity mismatch on {case:?}"
        );
    }

    // Ed25519 authorized_line parity
    let k = test_user_key();
    let expected_line = format!("ssh-ed25519 {}", base64(&k.public_blob()));
    assert_eq!(k.authorized_line(), expected_line);
}

#[test]
fn authorized_keys_parser_parity_and_caps_invariants() {
    let k1 = Ed25519::from_seed([0x11; 32]);
    let k2 = Ed25519::from_seed([0x22; 32]);
    let l1 = k1.authorized_line();
    let l2 = k2.authorized_line();

    let text = format!(
        "\n\
         # comment line\n\
         {l1}\n\
         {l1}   single_comment\n\
         {l2} multi   word\tcomment\n\
         CAPS=\"cap://a/1,cap://b/2 cap://c/3\",No-Pty,no-port-forwarding,no-agent-forwarding,no-x11-forwarding,no-user-rc {l1} ops@host\n\
         command=\"echo \\\"hi\\\"\",RESTRICT {l2} forced\n\
         caps=\"cap://\" {l1}\n\
         caps=\"http://not-a-cap\" {l1}\n\
         caps {l1}\n\
         no-pty=\"yes\" {l1}\n\
         command=\"unterminated {l1}\n\
         unknown=\"x\",command=\"unterminated\" {l1}\n\
         from=\"127.0.0.1\" {l1}\n\
         ssh-rsa AAAA legacy\n\
         ssh-ed25519 NOT_BASE64!!!\n\
         ssh-ed25519 AAAA\n"
    );

    let got = authorized::parse(&text);
    let expected = baseline_authorized_parse(&text);
    assert_eq!(got, expected, "authorized::parse must match baseline exactly");
    assert_eq!(got.0.len(), 5);
    assert_eq!(got.0[3].caps, ["cap://a/1", "cap://b/2", "cap://c/3"]);
    assert_eq!(got.0[4].command.as_deref(), Some("echo \"hi\""));
    assert!(got.0[4].no_pty);
}

#[test]
fn known_hosts_parity_wildcards_negation_revocation_and_fail_closed() {
    let k1 = Ed25519::from_seed([0x31; 32]).public_blob();
    let k2 = Ed25519::from_seed([0x32; 32]).public_blob();
    let fp2 = fingerprint(&k2);

    let kh = format!(
        "# header\n\
         *.internal,!blocked.internal ssh-ed25519 {}\n\
         app?.example.org,10.0.0.5 ssh-ed25519 {}\n\
         [custom.host]:2222 ssh-ed25519 {}\n\
         @revoked revoked.internal ssh-ed25519 {}\n\
         @revoked #bad-revoked ssh-ed25519 {}\n\
         legacy.host ssh-ed25519 {}\n\
         corrupt.host ssh-ed25519 NOT_B64!!!\n",
        base64(&k1),
        base64(&k2),
        base64(&k1),
        base64(&k1),
        base64(&k1),
        fp2,
    );

    let queries: &[(&str, u16, &[u8], StrictHostKeyMode)] = &[
        ("db.internal", 22, &k1, StrictHostKeyMode::Strict),
        ("blocked.internal", 22, &k1, StrictHostKeyMode::Strict),
        ("APP7.EXAMPLE.ORG", 22, &k2, StrictHostKeyMode::Strict),
        ("custom.host", 2222, &k1, StrictHostKeyMode::Strict),
        ("revoked.internal", 22, &k1, StrictHostKeyMode::AcceptNew),
        ("#bad-revoked", 22, &k1, StrictHostKeyMode::Strict),
        ("legacy.host", 22, &k2, StrictHostKeyMode::Strict),
        ("legacy.host", 22, &k1, StrictHostKeyMode::AcceptNew),
        ("corrupt.host", 22, &k1, StrictHostKeyMode::AcceptNew),
        ("fresh.local", 2200, &k1, StrictHostKeyMode::AcceptNew),
        ("fresh.local", 22, b"short", StrictHostKeyMode::AcceptNew),
    ];

    for &(host, port, blob, mode) in queries {
        let got = check_host_key(&kh, host, port, "ssh-ed25519", blob, mode);
        let expected = baseline_known_hosts_check(&kh, host, port, "ssh-ed25519", blob, mode);
        assert_eq!(got, expected, "known_hosts parity mismatch for {host}:{port}");
    }
}

#[test]
fn ssh_agent_wire_codec_bit_exact_parity() {
    let k = test_user_key();
    let blob = k.public_blob();
    let msgs = vec![
        AgentMsg::RequestIdentities,
        AgentMsg::SignRequest {
            key_blob: blob.clone(),
            data: b"wire-parity-payload".to_vec(),
            flags: 0x04,
        },
        k.to_agent_add_msg(vec![]),
        k.to_agent_add_msg(vec![
            KeyConstraint::LifetimeSecs(600),
            KeyConstraint::ConfirmCollar,
        ]),
        AgentMsg::RemoveIdentity {
            key_blob: blob.clone(),
        },
        AgentMsg::Lock {
            passphrase: b"pw123".to_vec(),
        },
        AgentMsg::Unlock {
            passphrase: b"pw123".to_vec(),
        },
    ];
    for m in &msgs {
        let got = encode_packet(m);
        let expected = baseline_agent_encode_packet(m);
        assert_eq!(got, expected, "encode_packet mismatch for {m:?}");
        let (dec, consumed) = decode_packet(&got).unwrap();
        assert_eq!(consumed, got.len());
        assert_eq!(&dec, m);
    }

    let replies = vec![
        AgentReply::Failure,
        AgentReply::Success,
        AgentReply::IdentitiesAnswer(vec![
            AgentIdentity {
                key_blob: blob.clone(),
                comment: "alice@sexos".into(),
            },
            AgentIdentity {
                key_blob: blob.clone(),
                comment: "bob@sexos".into(),
            },
        ]),
        AgentReply::SignResponse {
            signature: k.sign(b"test"),
        },
    ];
    for r in &replies {
        let got = encode_reply(r);
        let expected = baseline_agent_encode_reply(r);
        assert_eq!(got, expected, "encode_reply mismatch for {r:?}");
        let (dec, consumed) = decode_reply(&got).unwrap();
        assert_eq!(consumed, got.len());
        assert_eq!(&dec, r);
    }

    // Verify SshAgent::sign_wire enforces MAX_AGENT_PACKET_LEN bound cleanly.
    let mut agent = SshAgent::new();
    let id_blob = agent.add_ed25519_seed([0x51; 32], "k", &[], 10).unwrap();
    let mut consent = AllowAllCollar;
    let oversized = vec![0u8; sex_ssh::ssh_agent::MAX_AGENT_PACKET_LEN];
    assert!(agent.sign_wire(&id_blob, &oversized, 10, &mut consent).is_none());
    assert!(agent.sign_wire(&id_blob, b"ok", 10, &mut consent).is_some());
}

#[test]
fn client_server_trickle_and_burst_stream_parity() {
    for allow_classic in [false, true] {
        let (mut c, mut s, ch) = handshake_cat(allow_classic);
        let payload: Vec<u8> = (0..180_000usize)
            .map(|i| ((i * 13 + 5) & 0xff) as u8)
            .collect();
        c.send(&payload);
        c.eof();

        let mut received = Vec::new();
        let mut status = None;
        for step in 0..2000 {
            let to_s = c.output();
            if !to_s.is_empty() {
                let chunk_sz = if step % 3 == 0 {
                    17
                } else if step % 3 == 1 {
                    4093
                } else {
                    to_s.len()
                };
                for part in to_s.chunks(chunk_sz) {
                    s.receive(part).unwrap();
                }
            }
            while let Some(ev) = s.event() {
                match ev {
                    ServerEvent::Data { channel, bytes } => s.send(channel, &bytes),
                    ServerEvent::Eof { channel } => {
                        s.exit(channel, 0);
                    }
                    _ => {}
                }
            }
            if s.pending(ch) > 0 {
                s.send(ch, b"");
            }
            let to_c = s.output();
            if !to_c.is_empty() {
                let chunk_sz = if step % 2 == 0 { 131 } else { to_c.len() };
                for part in to_c.chunks(chunk_sz) {
                    c.receive(part).unwrap();
                }
            }
            while let Some(ev) = c.event() {
                match ev {
                    Event::Data { bytes, stderr } => {
                        assert!(!stderr);
                        received.extend_from_slice(&bytes);
                    }
                    Event::ExitStatus(code) => status = Some(code),
                    _ => {}
                }
            }
            if c.closed() {
                break;
            }
        }
        assert_eq!(received.len(), payload.len());
        assert_eq!(received, payload);
        assert_eq!(status, Some(0));
    }
}

// ============================================================================
// 2. Malformed & Oversized Packet DoS Bounds Tests
// ============================================================================

#[test]
fn malformed_and_oversized_packet_dos_bounds() {
    // 1. Client rejects oversized banner > 8192 bytes (both single-shot and streamed).
    let mut c = Client::new("u", vec![], None, det_rng(1));
    assert_eq!(c.receive(&vec![b'A'; 8193]), Err(Error::Protocol));

    let mut c_stream = Client::new("u", vec![], None, det_rng(11));
    c_stream.receive(&vec![b'A'; 4096]).unwrap();
    c_stream.receive(&vec![b'A'; 4096]).unwrap();
    assert_eq!(c_stream.receive(b"A"), Err(Error::Protocol));

    // 2. Server rejects oversized version > 255 bytes (both single-shot and streamed).
    let mut s = Server::new(test_server_config(false), det_rng(2));
    assert_eq!(s.receive(&vec![b'B'; 256]), Err(Error::Protocol));
    assert!(s.closed());

    let mut s_stream = Server::new(test_server_config(false), det_rng(12));
    s_stream.receive(&vec![b'B'; 200]).unwrap();
    assert_eq!(s_stream.receive(&vec![b'B'; 56]), Err(Error::Protocol));
    assert!(s_stream.closed());

    // 3. Oversized SSH packet length (< 5, > 256 KiB, and u32::MAX) rejected immediately.
    for bad_len in [0u32, 4u32, 256 * 1024 + 1, u32::MAX] {
        let mut pkt = b"SSH-2.0-Peer\r\n".to_vec();
        pkt.extend_from_slice(&bad_len.to_be_bytes());
        pkt.extend_from_slice(&[0u8; 32]);

        let mut c = Client::new("u", vec![], None, det_rng(3));
        assert_eq!(c.receive(&pkt), Err(Error::Protocol), "client bad_len={bad_len}");

        let mut s = Server::new(test_server_config(false), det_rng(4));
        assert_eq!(s.receive(&pkt), Err(Error::Protocol), "server bad_len={bad_len}");
    }

    // 4. Client paused at Stage::HostKey enforces MAX_RX_BUFFERED DoS cap!
    {
        let mut s = Server::new(test_server_config(false), det_rng(21));
        let mut c = Client::new("u", vec![Auth::Ed25519(test_user_key())], None, det_rng(22));
        s.receive(&c.output()).unwrap();
        c.receive(&s.output()).unwrap();
        s.receive(&c.output()).unwrap();
        let reply = s.output();
        let first_pkt_len = 4 + u32::from_be_bytes(reply[..4].try_into().unwrap()) as usize;
        c.receive(&reply[..first_pkt_len]).unwrap();
        assert!(matches!(c.event(), Some(Event::HostKey { .. })));
        // Flood > 320 KiB while paused awaiting host-key acceptance -> MUST reject!
        let flood = vec![0x41u8; 400 * 1024];
        assert_eq!(c.receive(&flood), Err(Error::Protocol));
    }

    // 5. Tampered AES-GCM tag / ciphertext MUST fail constant-time integrity check.
    let (mut c, mut s, _ch) = handshake_cat(false);
    c.send(b"hello secure world");
    let mut wire = c.output();
    let last = wire.len() - 1;
    wire[last] ^= 0x01;
    assert_eq!(s.receive(&wire), Err(Error::Protocol));
    assert!(s.closed());

    let (mut c2, mut s2, ch2) = handshake_cat(false);
    s2.send(ch2, b"server-to-client");
    let mut wire2 = s2.output();
    let mid = wire2.len() / 2;
    wire2[mid] ^= 0x80;
    assert_eq!(c2.receive(&wire2), Err(Error::Integrity));

    // 6. ControlMux rejects window-exceeding packets cleanly.
    let mut mux = ControlMux::new(
        MuxConfig {
            initial_window: 64,
            ..MuxConfig::default()
        },
        0,
    );
    let ch = mux.open_channel(MuxChannelKind::SubsystemSftp, 1).unwrap();
    let _ = mux.drain_outbound_packets();
    let mut conf = Writer::new();
    conf.byte(SSH_MSG_CHANNEL_OPEN_CONFIRMATION)
        .u32(ch)
        .u32(1)
        .u32(1024)
        .u32(512);
    mux.receive_packet(&conf.finish(), 2).unwrap();
    let mut over = Writer::new();
    over.byte(SSH_MSG_CHANNEL_DATA).u32(ch).string(&[0x55; 65]);
    assert_eq!(
        mux.receive_packet(&over.finish(), 3),
        Err(MuxError::WindowExceeded)
    );
}

// ============================================================================
// 3. Same-Process BEFORE -> AFTER `--release` `black_box` Benchmarks
// ============================================================================

#[test]
fn release_black_box_benchmarks() {
    // Bench 1: Small-packet RX burst (4,000 encrypted 64B packets in ONE receive() call)
    // Compares BEFORE O(N^2) Vec::drain + 4 allocs/pkt (without even running AES-GCM!)
    // vs AFTER real Server::receive (INCLUDING full AES-256-GCM decryption + RFC 4254 dispatch!)
    {
        let (mut c, mut s, _ch) = handshake_cat(false);
        for i in 0..4000u32 {
            let msg = [i as u8; 64];
            c.send(&msg);
        }
        let burst = c.output();

        let t0 = Instant::now();
        let before_bytes = baseline_rx_drain_burst(black_box(&burst));
        let dt_before = t0.elapsed();
        black_box(before_bytes);

        let t1 = Instant::now();
        s.receive(black_box(&burst)).unwrap();
        let mut count = 0usize;
        while let Some(ev) = s.event() {
            if let ServerEvent::Data { bytes, .. } = ev {
                count += bytes.len();
            }
        }
        let dt_after = t1.elapsed();
        assert_eq!(count, 4000 * 64);
        black_box(count);
        eprintln!(
            "[BENCH] ssh_rx_burst_4000_pkts: BEFORE(drain-only-no-crypto)={:?} -> AFTER(full-AES-GCM+dispatch)={:?} ({:.2}x)",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // Bench 2: End-to-end encrypted SSH Client <-> Server 4 MiB duplex stream
    {
        let payload: Vec<u8> = (0..(4usize << 20))
            .map(|i| (i.wrapping_mul(31)) as u8)
            .collect();

        let t0 = Instant::now();
        let before_out = baseline_tx_drain_held(black_box(&payload), 32_704);
        let dt_before_drain = t0.elapsed();
        black_box(before_out.len());

        let (mut c, mut s, ch) = handshake_cat(false);
        let t1 = Instant::now();
        c.send(black_box(&payload));
        let mut total_rx = 0usize;
        while total_rx < payload.len() {
            let to_s = c.output();
            if !to_s.is_empty() {
                s.receive(black_box(&to_s)).unwrap();
            }
            while let Some(ev) = s.event() {
                if let ServerEvent::Data { channel, bytes } = ev {
                    s.send(channel, &bytes);
                }
            }
            if s.pending(ch) > 0 {
                s.send(ch, b"");
            }
            let to_c = s.output();
            if !to_c.is_empty() {
                c.receive(black_box(&to_c)).unwrap();
            }
            while let Some(ev) = c.event() {
                if let Event::Data { bytes, .. } = ev {
                    total_rx += bytes.len();
                }
            }
        }
        let dt_after = t1.elapsed();
        assert_eq!(total_rx, payload.len());
        black_box(total_rx);
        let mib_s = (payload.len() as f64 * 2.0) / dt_after.as_secs_f64() / (1024.0 * 1024.0);
        eprintln!(
            "[BENCH] ssh_duplex_4mib_encrypted: BEFORE(tx-drain-no-crypto)={:?}, AFTER(full-AES-GCM-8MiB)={:?} ({:.1} MiB/s)",
            dt_before_drain, dt_after, mib_s
        );
    }

    // Bench 3: ControlMux 4 channels x 1 MiB (BEFORE VecDeque drain vs AFTER direct slice + ByteQueue)
    {
        let chunk = vec![0xabu8; 1 << 20];
        let t0 = Instant::now();
        let mut b_acc = 0usize;
        for _ in 0..4 {
            let pkts = baseline_mux_flush_chunk(black_box(&chunk), 32_768);
            for p in pkts {
                b_acc += p.len();
            }
        }
        let dt_before = t0.elapsed();
        black_box(b_acc);

        let mut mux = ControlMux::new(MuxConfig::default(), 0);
        let mut chs = Vec::new();
        for i in 0..4u32 {
            let id = mux.open_channel(MuxChannelKind::SubsystemSftp, 1).unwrap();
            let mut conf = Writer::new();
            conf.byte(SSH_MSG_CHANNEL_OPEN_CONFIRMATION)
                .u32(id)
                .u32(100 + i)
                .u32(4 << 20)
                .u32(32_768);
            mux.receive_packet(&conf.finish(), 2).unwrap();
            chs.push(id);
        }
        let _ = mux.drain_outbound_packets();
        let t1 = Instant::now();
        let mut a_acc = 0usize;
        for &id in &chs {
            mux.send_data(id, black_box(&chunk), 3).unwrap();
            let pkts = mux.drain_outbound_packets();
            for p in pkts {
                a_acc += p.len();
            }
        }
        let dt_after = t1.elapsed();
        assert_eq!(a_acc, b_acc);
        black_box(a_acc);
        eprintln!(
            "[BENCH] control_mux_4ch_x_1mib_tx: BEFORE={:?} -> AFTER={:?} ({:.2}x)",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // Bench 4: Hybrid ML-KEM-768 + X25519 KEX (100 handshakes)
    {
        let mut rng_a = det_rng(11);
        let mut rng_b = det_rng(22);
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..100 {
            let (sec, qc) = hybrid::client_init(Method::Mlkem, &mut *rng_a).unwrap();
            let (qs, ks) =
                hybrid::server_reply(Method::Mlkem, black_box(&qc), &mut *rng_b).unwrap();
            let kc = hybrid::client_finish(&sec, black_box(&qs)).unwrap();
            assert_eq!(kc, ks);
            acc += kc.len();
        }
        let dt = t0.elapsed();
        black_box(acc);
        eprintln!("[BENCH] hybrid_mlkem768_kex_100x (cached dk): {:?}", dt);
    }

    // Bench 5: authorized_keys parse (500 lines x 20 iterations)
    {
        let mut doc = String::new();
        for i in 0..500u32 {
            let mut seed = [0u8; 32];
            seed[0] = (i & 0xff) as u8;
            seed[1] = ((i >> 8) & 0xff) as u8;
            seed[31] = 1;
            let k = Ed25519::from_seed(seed);
            doc.push_str(&format!(
                "caps=\"cap://sexfiles/vol{i}?ops=rw cap://sexctl/svc{i}?ops=ro\",no-pty,no-agent-forwarding {} user{i}@sexos\n",
                k.authorized_line()
            ));
        }
        let t0 = Instant::now();
        let mut b_keys = 0usize;
        for _ in 0..20 {
            let (ks, errs) = baseline_authorized_parse(black_box(&doc));
            debug_assert!(errs.is_empty());
            b_keys += ks.len();
        }
        let dt_before = t0.elapsed();

        let t1 = Instant::now();
        let mut a_keys = 0usize;
        for _ in 0..20 {
            let (ks, errs) = authorized::parse(black_box(&doc));
            debug_assert!(errs.is_empty());
            a_keys += ks.len();
        }
        let dt_after = t1.elapsed();
        assert_eq!(a_keys, b_keys);
        black_box((a_keys, b_keys));
        eprintln!(
            "[BENCH] authorized_parse_500_lines_x20: BEFORE={:?} -> AFTER={:?} ({:.2}x)",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // Bench 6: known_hosts check_host_key (2,000 lines x 100 lookups)
    {
        let target_blob = Ed25519::from_seed([0x77; 32]).public_blob();
        let other_blob = Ed25519::from_seed([0x78; 32]).public_blob();
        let other_b64 = base64(&other_blob);
        let target_b64 = base64(&target_blob);
        let mut kh = String::new();
        for i in 0..1999u32 {
            kh.push_str(&format!(
                "host{i}.cluster.local,10.0.{}.{} ssh-ed25519 {other_b64}\n",
                i / 256,
                i % 256
            ));
        }
        kh.push_str(&format!("target.cluster.local ssh-ed25519 {target_b64}\n"));

        let t0 = Instant::now();
        let mut b_ok = 0usize;
        for _ in 0..100 {
            if baseline_known_hosts_check(
                black_box(&kh),
                "target.cluster.local",
                22,
                "ssh-ed25519",
                black_box(&target_blob),
                StrictHostKeyMode::Strict,
            ) == HostKeyCheck::Trusted
            {
                b_ok += 1;
            }
        }
        let dt_before = t0.elapsed();

        let t1 = Instant::now();
        let mut a_ok = 0usize;
        for _ in 0..100 {
            if check_host_key(
                black_box(&kh),
                "target.cluster.local",
                22,
                "ssh-ed25519",
                black_box(&target_blob),
                StrictHostKeyMode::Strict,
            ) == HostKeyCheck::Trusted
            {
                a_ok += 1;
            }
        }
        let dt_after = t1.elapsed();
        assert_eq!(a_ok, 100);
        assert_eq!(b_ok, 100);
        black_box((a_ok, b_ok));
        eprintln!(
            "[BENCH] known_hosts_2000_lines_x100: BEFORE={:?} -> AFTER={:?} ({:.2}x)",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // Bench 7: keys::unbase64 (50,000 iterations, conservative LUT baseline with compact Vec vs zero-copy single-pass LUT)
    {
        let blob = test_user_key().public_blob();
        let b64 = base64(&blob);

        let t0 = Instant::now();
        let mut b_acc = 0usize;
        for _ in 0..50_000 {
            let dec = baseline_unbase64(black_box(&b64)).unwrap();
            b_acc += dec.len();
        }
        let dt_before = t0.elapsed();

        let t1 = Instant::now();
        let mut a_acc = 0usize;
        for _ in 0..50_000 {
            let dec = unbase64(black_box(&b64)).unwrap();
            a_acc += dec.len();
        }
        let dt_after = t1.elapsed();
        assert_eq!(a_acc, b_acc);
        black_box((a_acc, b_acc));
        eprintln!(
            "[BENCH] keys_unbase64_50k: BEFORE={:?} -> AFTER={:?} ({:.2}x)",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // Bench 8: ssh_agent wire encode/decode (20,000 iterations)
    {
        let blob = test_user_key().public_blob();
        let msg = AgentMsg::SignRequest {
            key_blob: blob.clone(),
            data: vec![0x33; 128],
            flags: 0,
        };
        let reply = AgentReply::IdentitiesAnswer(vec![
            AgentIdentity {
                key_blob: blob.clone(),
                comment: "a@x".into(),
            },
            AgentIdentity {
                key_blob: blob,
                comment: "b@x".into(),
            },
        ]);

        let t0 = Instant::now();
        let mut b_acc = 0usize;
        for _ in 0..20_000 {
            let w1 = baseline_agent_encode_packet(black_box(&msg));
            let (d1, c1) = decode_packet(black_box(&w1)).unwrap();
            let w2 = baseline_agent_encode_reply(black_box(&reply));
            let (d2, c2) = decode_reply(black_box(&w2)).unwrap();
            b_acc += c1 + c2;
            black_box((d1, d2));
        }
        let dt_before = t0.elapsed();

        let t1 = Instant::now();
        let mut a_acc = 0usize;
        for _ in 0..20_000 {
            let w1 = encode_packet(black_box(&msg));
            let (d1, c1) = decode_packet(black_box(&w1)).unwrap();
            let w2 = encode_reply(black_box(&reply));
            let (d2, c2) = decode_reply(black_box(&w2)).unwrap();
            a_acc += c1 + c2;
            black_box((d1, d2));
        }
        let dt_after = t1.elapsed();
        assert_eq!(a_acc, b_acc);
        black_box((a_acc, b_acc));
        eprintln!(
            "[BENCH] ssh_agent_wire_codec_20k: BEFORE={:?} -> AFTER={:?} ({:.2}x)",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }
}
