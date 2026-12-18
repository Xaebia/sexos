// SPDX-License-Identifier: GPL-3.0-only
//! Native `git push` (`receive-pack` over local bare paths, smart HTTP/HTTPS via
//! `gix-transport`'s `http-client-sexos`, and safe SSH handoff) plus `git remote`.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use gix::bstr::{BStr, ByteSlice};
use gix::objs::{Kind, Write as _};
use gix::ObjectId;
use gix_transport::client::blocking_io::http::{Http, PostBodyDataKind};

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const AGENT: &str = "git/sexos-gix-0.91";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefUpdate {
    pub src: String,
    pub dst: String,
    pub old_oid: ObjectId,
    pub new_oid: ObjectId,
    pub delete: bool,
    pub force: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportStatus {
    pub unpack_ok: bool,
    pub unpack_msg: String,
    pub refs: Vec<(String, Result<(), String>)>,
    pub progress: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshTarget {
    pub user: Option<String>,
    pub host: String,
    pub port: Option<u16>,
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteKind {
    Local(PathBuf),
    Http(String),
    Ssh(SshTarget),
}

/// Encodes one Git pkt-line payload (length prefix includes the 4 hex digits).
pub fn pkt_line(data: &[u8]) -> Res<Vec<u8>> {
    let total = data.len() + 4;
    if total > 65520 {
        return Err(format!("pkt-line payload too large ({total} bytes)").into());
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(format!("{total:04x}").as_bytes());
    out.extend_from_slice(data);
    Ok(out)
}

pub fn pkt_flush() -> &'static [u8] {
    b"0000"
}

/// Decodes pkt-lines from a slice (`None` denotes a flush `0000` or delim `0001`).
pub fn parse_pkt_lines(mut buf: &[u8]) -> Res<Vec<Option<Vec<u8>>>> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        if buf.len() < 4 {
            return Err("truncated pkt-line length header".into());
        }
        let hex = std::str::from_utf8(&buf[..4]).map_err(|_| "invalid pkt-line header")?;
        let len = usize::from_str_radix(hex, 16).map_err(|_| format!("bad pkt-line len '{hex}'"))?;
        buf = &buf[4..];
        if len == 0 || len == 1 || len == 2 {
            out.push(None);
            continue;
        }
        if len < 4 {
            return Err(format!("invalid pkt-line length {len}").into());
        }
        let payload_len = len - 4;
        if buf.len() < payload_len {
            return Err("truncated pkt-line payload".into());
        }
        out.push(Some(buf[..payload_len].to_vec()));
        buf = &buf[payload_len..];
    }
    Ok(out)
}

/// Reads pkt-lines from a stream until the first flush packet (`0000`).
fn read_pkt_section<R: Read>(r: &mut R) -> Res<Vec<Vec<u8>>> {
    let mut lines = Vec::new();
    let mut hdr = [0u8; 4];
    loop {
        match r.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && lines.is_empty() => break,
            Err(e) => return Err(e.into()),
        }
        let hex = std::str::from_utf8(&hdr).map_err(|_| "invalid pkt-line header")?;
        let len = usize::from_str_radix(hex, 16).map_err(|_| format!("bad pkt-line len '{hex}'"))?;
        if len == 0 {
            break;
        }
        if len == 1 || len == 2 {
            continue;
        }
        if len < 4 {
            return Err(format!("invalid pkt-line length {len}").into());
        }
        let mut payload = vec![0u8; len - 4];
        r.read_exact(&mut payload)?;
        lines.push(payload);
    }
    Ok(lines)
}

/// Parses a `git-receive-pack` ref advertisement (with or without smart-HTTP `# service=` preamble).
pub fn parse_ref_advertisement(body: &[u8], http_preamble: bool) -> Res<(BTreeMap<String, ObjectId>, Vec<String>)> {
    let pkts = parse_pkt_lines(body)?;
    let mut idx = 0;
    if http_preamble {
        if let Some(Some(first)) = pkts.get(idx) {
            if first.starts_with(b"# service=") {
                idx += 1;
                if matches!(pkts.get(idx), Some(None)) {
                    idx += 1;
                }
            }
        }
    }
    let mut refs = BTreeMap::new();
    let mut caps = Vec::new();
    for item in &pkts[idx..] {
        let Some(line) = item else { break };
        parse_adv_line(line, &mut refs, &mut caps)?;
    }
    Ok((refs, caps))
}

fn parse_adv_line(line: &[u8], refs: &mut BTreeMap<String, ObjectId>, caps: &mut Vec<String>) -> Res<()> {
    let (main, cap_part) = match line.iter().position(|&b| b == 0) {
        Some(pos) => (&line[..pos], Some(&line[pos + 1..])),
        None => (line, None),
    };
    if let Some(c) = cap_part {
        let s = String::from_utf8_lossy(c);
        for tok in s.trim_end_matches(['\n', '\r']).split(' ').filter(|t| !t.is_empty()) {
            caps.push(tok.to_string());
        }
    }
    let text = std::str::from_utf8(main).map_err(|_| "non-UTF8 ref advertisement")?;
    let text = text.trim_end_matches(['\n', '\r']);
    if text.is_empty() {
        return Ok(());
    }
    let (oid_hex, name) = text.split_once(' ').ok_or_else(|| format!("malformed ref line '{text}'"))?;
    if name == "capabilities^{}" {
        return Ok(());
    }
    let oid = ObjectId::from_hex(oid_hex.as_bytes()).map_err(|e| format!("bad oid '{oid_hex}': {e}"))?;
    refs.insert(name.to_string(), oid);
    Ok(())
}

/// Encodes the ref-update command section followed by optional PACKv2 bytes.
pub fn encode_update_request(updates: &[RefUpdate], server_caps: &[String], pack: &[u8]) -> Res<Vec<u8>> {
    let mut req = Vec::new();
    let mut sent_caps = Vec::new();
    if server_caps.iter().any(|c| c == "report-status") {
        sent_caps.push("report-status".to_string());
    }
    if server_caps.iter().any(|c| c == "ofs-delta") {
        // We emit full (non-delta) PACKv2 entries, which every server accepts without ofs-delta.
    }
    if server_caps.iter().any(|c| c.starts_with("agent=")) {
        sent_caps.push(format!("agent={AGENT}"));
    }
    let cap_str = sent_caps.join(" ");
    for (i, u) in updates.iter().enumerate() {
        let line = if i == 0 && !cap_str.is_empty() {
            format!("{} {} {}\0{cap_str}\n", u.old_oid.to_hex(), u.new_oid.to_hex(), u.dst)
        } else {
            format!("{} {} {}\n", u.old_oid.to_hex(), u.new_oid.to_hex(), u.dst)
        };
        req.extend_from_slice(&pkt_line(line.as_bytes())?);
    }
    req.extend_from_slice(pkt_flush());
    if updates.iter().any(|u| !u.delete && u.new_oid != ObjectId::null(gix::hash::Kind::Sha1)) {
        req.extend_from_slice(pack);
    }
    Ok(req)
}

/// Parses `git-receive-pack` report-status (plain pkt-line or side-band-64k).
pub fn parse_report_status(body: &[u8]) -> Res<ReportStatus> {
    let pkts = parse_pkt_lines(body)?;
    let mut inner = Vec::new();
    let mut progress = Vec::new();
    let mut sideband_err: Option<String> = None;
    for p in pkts {
        let Some(bytes) = p else { break };
        if let Some((&band, rest)) = bytes.split_first() {
            match band {
                1 => inner.extend_from_slice(rest),
                2 => progress.push(String::from_utf8_lossy(rest).trim_end().to_string()),
                3 => sideband_err = Some(String::from_utf8_lossy(rest).trim_end().to_string()),
                _ => {
                    // Not side-band: treat original packet as plain report-status text.
                    inner.clear();
                    return parse_plain_report(body, progress);
                }
            }
        }
    }
    if let Some(err) = sideband_err {
        return Err(format!("remote error: {err}").into());
    }
    if !inner.is_empty() {
        return parse_plain_report(&inner, progress);
    }
    parse_plain_report(body, progress)
}

fn parse_plain_report(body: &[u8], progress: Vec<String>) -> Res<ReportStatus> {
    let pkts = parse_pkt_lines(body)?;
    let mut unpack_ok = false;
    let mut unpack_msg = String::new();
    let mut refs = Vec::new();
    for p in pkts {
        let Some(bytes) = p else { break };
        let line = String::from_utf8_lossy(&bytes).trim_end_matches(['\n', '\r']).to_string();
        if let Some(rest) = line.strip_prefix("unpack ") {
            unpack_ok = rest == "ok";
            unpack_msg = rest.to_string();
        } else if let Some(refname) = line.strip_prefix("ok ") {
            refs.push((refname.to_string(), Ok(())));
        } else if let Some(rest) = line.strip_prefix("ng ") {
            let (refname, reason) = rest.split_once(' ').unwrap_or((rest, "rejected"));
            refs.push((refname.to_string(), Err(reason.to_string())));
        }
    }
    if !unpack_ok && unpack_msg.is_empty() {
        return Err("remote did not return unpack status".into());
    }
    Ok(ReportStatus { unpack_ok, unpack_msg, refs, progress })
}

fn obj_type_code(kind: Kind) -> u8 {
    match kind {
        Kind::Commit => 1,
        Kind::Tree => 2,
        Kind::Blob => 3,
        Kind::Tag => 4,
    }
}

fn encode_pack_entry_header(out: &mut Vec<u8>, kind: Kind, mut size: usize) {
    let mut first = (obj_type_code(kind) << 4) | ((size & 0x0f) as u8);
    size >>= 4;
    if size != 0 {
        first |= 0x80;
    }
    out.push(first);
    while size != 0 {
        let mut byte = (size & 0x7f) as u8;
        size >>= 7;
        if size != 0 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

/// Builds a valid Git PACKv2 byte stream containing `objects`, sealed with SHA-1.
pub fn build_packfile(objects: &[(Kind, Vec<u8>)]) -> Res<Vec<u8>> {
    let mut pack = Vec::with_capacity(32 + objects.len() * 64);
    pack.extend_from_slice(b"PACK");
    pack.extend_from_slice(&2u32.to_be_bytes());
    pack.extend_from_slice(&(objects.len() as u32).to_be_bytes());
    for (kind, data) in objects {
        encode_pack_entry_header(&mut pack, *kind, data.len());
        let mut z = gix::zlib::stream::deflate::Write::new(Vec::new(), gix::zlib::Compression::default());
        z.write_all(data)?;
        z.flush()?;
        pack.extend_from_slice(&z.into_inner());
    }
    let mut hasher = gix::hash::hasher(gix::hash::Kind::Sha1);
    hasher.update(&pack);
    let digest = hasher.try_finalize()?;
    pack.extend_from_slice(digest.as_bytes());
    Ok(pack)
}

/// Collects every object reachable from `wants` and not reachable from `haves`.
pub fn collect_push_objects(
    repo: &gix::Repository,
    wants: &[ObjectId],
    haves: &BTreeSet<ObjectId>,
) -> Res<Vec<(ObjectId, Kind, Vec<u8>)>> {
    let mut excluded = BTreeSet::new();
    let mut q: VecDeque<ObjectId> = haves.iter().copied().collect();
    while let Some(id) = q.pop_front() {
        if !excluded.insert(id) {
            continue;
        }
        let Some(obj) = repo.try_find_object(id)? else { continue };
        match obj.kind {
            Kind::Commit => {
                let c = obj.into_commit();
                if let Ok(t) = c.tree_id() {
                    q.push_back(t.detach());
                }
                for p in c.parent_ids() {
                    q.push_back(p.detach());
                }
            }
            Kind::Tree => {
                let t = obj.into_tree();
                for e in t.iter() {
                    if let Ok(e) = e {
                        if !e.mode().is_commit() {
                            q.push_back(e.oid().to_owned());
                        }
                    }
                }
            }
            Kind::Tag => {
                if let Ok(tag) = obj.into_tag().target_id() {
                    q.push_back(tag.detach());
                }
            }
            Kind::Blob => {}
        }
    }

    let mut seen = BTreeSet::new();
    let mut queue: VecDeque<ObjectId> = wants.iter().copied().collect();
    let mut objects = Vec::new();
    while let Some(id) = queue.pop_front() {
        if id.is_null() || excluded.contains(&id) || !seen.insert(id) {
            continue;
        }
        let obj = repo.find_object(id)?;
        let kind = obj.kind;
        let data = obj.data.to_vec();
        match kind {
            Kind::Commit => {
                let c = obj.into_commit();
                queue.push_back(c.tree_id()?.detach());
                for p in c.parent_ids() {
                    queue.push_back(p.detach());
                }
            }
            Kind::Tree => {
                let t = obj.into_tree();
                for e in t.iter() {
                    let e = e?;
                    if !e.mode().is_commit() {
                        queue.push_back(e.oid().to_owned());
                    }
                }
            }
            Kind::Tag => {
                queue.push_back(obj.into_tag().target_id()?.detach());
            }
            Kind::Blob => {}
        }
        objects.push((id, kind, data));
    }
    Ok(objects)
}

/// Returns `true` if `ancestor` is reachable by walking parents from `descendant`.
pub fn is_ancestor(repo: &gix::Repository, ancestor: ObjectId, descendant: ObjectId) -> bool {
    if ancestor == descendant {
        return true;
    }
    let mut seen = BTreeSet::new();
    let mut q = VecDeque::new();
    q.push_back(descendant);
    while let Some(id) = q.pop_front() {
        if !seen.insert(id) {
            continue;
        }
        if id == ancestor {
            return true;
        }
        if let Ok(c) = repo.find_commit(id) {
            for p in c.parent_ids() {
                q.push_back(p.detach());
            }
        }
    }
    false
}

fn validate_ssh_component(s: &str, label: &str) -> Res<()> {
    if s.is_empty() {
        return Err(format!("empty SSH {label}").into());
    }
    if s.starts_with('-') {
        return Err(format!("refusing SSH {label} starting with '-'").into());
    }
    if s.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!("refusing control bytes in SSH {label}").into());
    }
    Ok(())
}

/// Single-quotes a path for safe transmission to a remote POSIX shell.
pub fn shell_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Parses `ssh://[user@]host[:port]/path` or SCP-style `[user@]host:path`.
pub fn parse_ssh_remote(url: &str) -> Res<SshTarget> {
    let safe_url = strip_url_credentials(url);
    if url.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err("refusing control characters in SSH remote URL".into());
    }
    let parsed = gix::url::parse(url).map_err(|e| format!("invalid remote URL '{safe_url}': {e}"))?;
    if parsed.scheme != gix::url::Scheme::Ssh {
        return Err(format!("not an SSH URL: '{safe_url}'").into());
    }
    let host = parsed.host().ok_or("SSH URL missing host")?.to_string();
    validate_ssh_component(&host, "host")?;
    let user = match parsed.user() {
        Some(u) if !u.is_empty() => {
            validate_ssh_component(u, "user")?;
            Some(u.to_string())
        }
        _ => None,
    };
    let path = parsed.path.to_str_lossy().into_owned();
    validate_ssh_component(&path, "path")?;
    if let Some(port) = parsed.port {
        if port == 0 {
            return Err("SSH port must be 1..=65535".into());
        }
    }
    Ok(SshTarget { user, host, port: parsed.port, path })
}

/// Builds argv for handing `git-receive-pack` / `git-upload-pack` to `ssh`.
pub fn ssh_handoff_args(target: &SshTarget, service: &str, strict_host_key: bool) -> Res<Vec<String>> {
    if service != "git-receive-pack" && service != "git-upload-pack" {
        return Err(format!("unsupported git SSH service '{service}'").into());
    }
    validate_ssh_component(&target.host, "host")?;
    if let Some(u) = &target.user {
        validate_ssh_component(u, "user")?;
    }
    validate_ssh_component(&target.path, "path")?;
    let mut args = Vec::new();
    if let Some(port) = target.port {
        args.push("-p".to_string());
        args.push(port.to_string());
    }
    if strict_host_key {
        args.push("-o".to_string());
        args.push("StrictHostKeyChecking=yes".to_string());
    }
    args.push("--".to_string());
    let dest = match &target.user {
        Some(u) => format!("{u}@{}", target.host),
        None => target.host.clone(),
    };
    args.push(dest);
    args.push(format!("{service} {}", shell_single_quote(&target.path)));
    Ok(args)
}

pub fn classify_remote(url: &str) -> Res<RemoteKind> {
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(RemoteKind::Http(url.trim_end_matches('/').to_string()));
    }
    if let Some(rest) = url.strip_prefix("file://") {
        return Ok(RemoteKind::Local(PathBuf::from(rest)));
    }
    if url.starts_with("ssh://") || (url.contains(':') && !url.contains("://") && !Path::new(url).exists()) {
        return Ok(RemoteKind::Ssh(parse_ssh_remote(url)?));
    }
    Ok(RemoteKind::Local(PathBuf::from(url)))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HttpOrigin {
    https: bool,
    host: String,
    port: u16,
}

fn parse_http_origin(url: &str) -> Option<HttpOrigin> {
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return None;
    };
    let authority = rest.split('/').next().unwrap_or(rest);
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let (host, port) = if let Some(h) = authority.strip_prefix('[') {
        let (h, tail) = h.split_once(']')?;
        let p = tail.strip_prefix(':').map(str::parse).transpose().ok()?;
        (h.to_ascii_lowercase(), p)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h.to_ascii_lowercase(), Some(p.parse().ok()?))
    } else {
        (authority.to_ascii_lowercase(), None)
    };
    Some(HttpOrigin { https, host, port: port.unwrap_or(if https { 443 } else { 80 }) })
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Returns true only when `a` and `b` share scheme, host (case-insensitive), and port.
pub fn same_http_origin(a: &str, b: &str) -> bool {
    match (parse_http_origin(a), parse_http_origin(b)) {
        (Some(oa), Some(ob)) => oa == ob,
        _ => false,
    }
}

#[cfg(test)]
pub fn basic_auth_header_for_test(url: &str) -> Res<Option<String>> {
    basic_auth_header(url)
}

fn basic_auth_header(url: &str) -> Res<Option<String>> {
    let origin = parse_http_origin(url);
    let allow_insecure = std::env::var("GIT_ALLOW_INSECURE_HTTP_TOKEN").as_deref() == Ok("1")
        && origin.as_ref().is_some_and(|o| is_loopback_host(&o.host));
    let is_https = origin.as_ref().is_some_and(|o| o.https);

    // Prefer explicit URL credentials, then GIT_TOKEN / GITHUB_TOKEN (never logged).
    let (user, pass) = if let Some(rest) = url.split_once("://").map(|(_, r)| r) {
        let auth_part = rest.split('/').next().unwrap_or("");
        if let Some((creds, _host)) = auth_part.rsplit_once('@') {
            if !is_https && !allow_insecure {
                return Err("refusing to send credentials over plaintext http://".into());
            }
            if let Some((u, p)) = creds.split_once(':') {
                (u.to_string(), p.to_string())
            } else {
                ("x-access-token".to_string(), creds.to_string())
            }
        } else if let Some(tok) = env_token_for(origin.as_ref()) {
            // Ambient tokens are never sent over plaintext http:// (unless the loopback
            // test opt-in is set); the push goes on unauthenticated instead of failing.
            if !is_https && !allow_insecure {
                return Ok(None);
            }
            ("x-access-token".to_string(), tok)
        } else {
            return Ok(None);
        }
    } else {
        return Ok(None);
    };
    Ok(Some(format!("Authorization: Basic {}", base64_encode(format!("{user}:{pass}").as_bytes()))))
}

/// The ambient token for `origin`: `GIT_TOKEN` for any host the person pushes to, but
/// `GITHUB_TOKEN` only for GitHub itself, so a GitHub credential never reaches some
/// other server named by a remote URL.
fn env_token_for(origin: Option<&HttpOrigin>) -> Option<String> {
    let origin = origin?;
    if let Ok(tok) = std::env::var("GIT_TOKEN") {
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    let github = origin.host == "github.com" || origin.host.ends_with(".github.com");
    match std::env::var("GITHUB_TOKEN") {
        Ok(tok) if github && !tok.is_empty() => Some(tok),
        _ => None,
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 0x3f) as usize] as char);
        out.push(LUT[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 { LUT[((n >> 6) & 0x3f) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { LUT[(n & 0x3f) as usize] as char } else { '=' });
    }
    out
}

pub fn strip_url_credentials(url: &str) -> String {
    if let Some((scheme, rest)) = url.split_once("://") {
        let (auth, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        if let Some((creds, host)) = auth.rsplit_once('@') {
            if let Some((user, _pass)) = creds.split_once(':') {
                // Keep username only for SSH; redact password/token everywhere else.
                if scheme == "ssh" {
                    return format!("{scheme}://{user}@{host}{path}");
                }
                return format!("{scheme}://***@{host}{path}");
            }
            // Bare userinfo in HTTP/HTTPS URLs is commonly a bearer/PAT token (e.g. https://ghp_xxx@host).
            if scheme == "ssh" {
                return format!("{scheme}://{creds}@{host}{path}");
            }
            return format!("{scheme}://***@{host}{path}");
        }
        format!("{scheme}://{auth}{path}")
    } else {
        url.to_string()
    }
}

fn set_config_value(repo: &gix::Repository, key: &str, value: &str) -> Res<()> {
    let path = repo.git_dir().join("config");
    let mut file = gix::config::File::from_path_no_includes(path.clone(), gix::config::Source::Local)?;
    let (section, name) = key.rsplit_once('.').ok_or("key does not contain a section")?;
    let (section, sub) = match section.split_once('.') {
        Some((s, sub)) => (s, Some(BStr::new(sub))),
        None => (section, None),
    };
    file.set_raw_value_by(section, sub, name.to_string(), BStr::new(value))?;
    let mut out = Vec::new();
    file.write_to(&mut out)?;
    std::fs::write(path, out)?;
    Ok(())
}

fn update_tracking_ref(repo: &gix::Repository, remote_name: &str, u: &RefUpdate) -> Res<()> {
    let Some(short) = u.dst.strip_prefix("refs/heads/") else { return Ok(()) };
    let tracking = format!("refs/remotes/{remote_name}/{short}");
    if u.delete {
        if let Some(r) = repo.try_find_reference(tracking.as_str())? {
            r.delete()?;
        }
    } else {
        repo.reference(
            tracking.as_str(),
            u.new_oid,
            gix::refs::transaction::PreviousValue::Any,
            format!("update by push to {remote_name}"),
        )?;
    }
    Ok(())
}

fn remote_url_for(repo: &gix::Repository, remote_name: &str) -> Res<String> {
    let cfg = repo.config_snapshot();
    if let Some(u) = cfg.string(&format!("remote.{remote_name}.url")) {
        return Ok(u.to_string());
    }
    // Allow pushing directly to a URL or local repo path.
    if remote_name.contains("://") || remote_name.contains(':') || Path::new(remote_name).exists() {
        return Ok(remote_name.to_string());
    }
    Err(format!("'{remote_name}' does not appear to be a git repository").into())
}

fn resolve_push_updates(
    repo: &gix::Repository,
    remote_name: &str,
    remote_refs: &BTreeMap<String, ObjectId>,
    refspecs: &[String],
    delete_flag: bool,
    force: bool,
    force_with_lease: bool,
) -> Res<Vec<RefUpdate>> {
    let zero = ObjectId::null(gix::hash::Kind::Sha1);
    let specs: Vec<String> = if refspecs.is_empty() {
        let cur = repo.head_name()?.ok_or("HEAD is detached; specify a branch or refspec to push")?;
        vec![cur.as_bstr().to_str_lossy().into_owned()]
    } else {
        refspecs.to_vec()
    };

    let mut updates = Vec::new();
    for raw in specs {
        let (spec_force, spec) = match raw.strip_prefix('+') {
            Some(s) => (true, s),
            None => (false, raw.as_str()),
        };
        let is_force = force || spec_force;
        let (src, dst) = if let Some((s, d)) = spec.split_once(':') {
            (s.to_string(), normalize_ref_name(repo, d)?)
        } else if delete_flag {
            (String::new(), normalize_ref_name(repo, spec)?)
        } else {
            let full = normalize_ref_name(repo, spec)?;
            (full.clone(), full)
        };
        let delete = delete_flag || src.is_empty();
        let new_oid = if delete {
            zero
        } else {
            repo.rev_parse_single(src.as_str())?.detach()
        };
        let old_oid = remote_refs.get(&dst).copied().unwrap_or(zero);
        if old_oid == new_oid {
            continue;
        }
        if !delete && !old_oid.is_null() && !is_force {
            if force_with_lease {
                let short = dst.strip_prefix("refs/heads/").unwrap_or(&dst);
                let tracking = format!("refs/remotes/{remote_name}/{short}");
                let expected = repo.try_find_reference(tracking.as_str())?.and_then(|r| r.try_id().map(|id| id.detach())).unwrap_or(zero);
                if old_oid != expected {
                    return Err(format!("rejected {dst} (stale info; remote is at {}, expected {})", old_oid.to_hex(), expected.to_hex()).into());
                }
            } else if !is_ancestor(repo, old_oid, new_oid) {
                return Err(format!("rejected {dst} (non-fast-forward: fetch first or use --force-with-lease)").into());
            }
        }
        updates.push(RefUpdate { src, dst, old_oid, new_oid, delete, force: is_force || force_with_lease });
    }
    Ok(updates)
}

fn normalize_ref_name(repo: &gix::Repository, name: &str) -> Res<String> {
    if name == "HEAD" {
        let cur = repo.head_name()?.ok_or("HEAD is detached")?;
        return Ok(cur.as_bstr().to_str_lossy().into_owned());
    }
    if name.starts_with("refs/") {
        return Ok(name.to_string());
    }
    Ok(format!("refs/heads/{name}"))
}

fn push_local(
    repo: &gix::Repository,
    remote_path: &Path,
    updates: &[RefUpdate],
    dry_run: bool,
) -> Res<ReportStatus> {
    let target = gix::open(remote_path)?;
    if !target.is_bare() {
        if let Ok(Some(head)) = target.head_name() {
            let head_str = head.as_bstr().to_str_lossy();
            for u in updates {
                if u.dst == head_str {
                    return Err(format!("refusing to update checked-out branch '{head_str}' of non-bare repository").into());
                }
            }
        }
    }
    let haves: BTreeSet<ObjectId> = target
        .references()?
        .all()?
        .filter_map(|r| r.ok()?.try_id().map(|id| id.detach()))
        .collect();
    let wants: Vec<ObjectId> = updates.iter().filter(|u| !u.delete).map(|u| u.new_oid).collect();
    let objects = collect_push_objects(repo, &wants, &haves)?;
    if dry_run {
        return Ok(ReportStatus {
            unpack_ok: true,
            unpack_msg: "ok".into(),
            refs: updates.iter().map(|u| (u.dst.clone(), Ok(()))).collect(),
            progress: vec![format!("dry-run: {} object(s) would be transferred", objects.len())],
        });
    }
    // Validate and round-trip PACKv2 encoding even on local push so format bugs surface immediately.
    let pack_entries: Vec<(Kind, Vec<u8>)> = objects.iter().map(|(_, k, d)| (*k, d.clone())).collect();
    let _pack = build_packfile(&pack_entries)?;
    for (_oid, kind, data) in objects {
        target.objects.write_buf(kind, &data)?;
    }
    let mut results = Vec::new();
    for u in updates {
        let prev = if u.old_oid.is_null() {
            gix::refs::transaction::PreviousValue::MustNotExist
        } else {
            gix::refs::transaction::PreviousValue::MustExistAndMatch(gix::refs::Target::Object(u.old_oid))
        };
        let res = if u.delete {
            match target.try_find_reference(u.dst.as_str())? {
                Some(r) => r.delete().map_err(|e| e.to_string()),
                None => Err("ref does not exist".into()),
            }
        } else {
            target
                .reference(u.dst.as_str(), u.new_oid, prev, "push from sexos git")
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        results.push((u.dst.clone(), res));
    }
    Ok(ReportStatus { unpack_ok: true, unpack_msg: "ok".into(), refs: results, progress: Vec::new() })
}

fn push_http(
    repo: &gix::Repository,
    base_url: &str,
    remote_name: &str,
    refspecs: &[String],
    delete_flag: bool,
    force: bool,
    force_with_lease: bool,
    dry_run: bool,
) -> Res<(Vec<RefUpdate>, ReportStatus)> {
    let mut client = gix_transport::client::blocking_io::http::sexos::Remote::default();
    let auth_hdr = basic_auth_header(base_url)?;
    let mut headers = vec![
        format!("User-Agent: {AGENT}"),
        "Accept: application/x-git-receive-pack-advertisement".to_string(),
    ];
    if let Some(auth) = &auth_hdr {
        headers.push(auth.clone());
    }
    let clean_base = strip_url_credentials(base_url);
    let info_url = format!("{clean_base}/info/refs?service=git-receive-pack");
    let mut resp = client.get(&info_url, &clean_base, headers.iter().map(String::as_str))?;
    let mut adv_body = Vec::new();
    resp.body.read_to_end(&mut adv_body)?;
    let eff_base = client.redirected_base_url().unwrap_or_else(|| clean_base.clone());
    if client.redirected_base_url().is_some() {
        if let (Some(orig), Some(eff)) = (parse_http_origin(&clean_base), parse_http_origin(&eff_base)) {
            if orig.https && !eff.https {
                return Err("refusing HTTPS-to-HTTP redirect during git push".into());
            }
        }
    }
    let (remote_refs, server_caps) = parse_ref_advertisement(&adv_body, true)?;
    let updates = resolve_push_updates(repo, remote_name, &remote_refs, refspecs, delete_flag, force, force_with_lease)?;
    if updates.is_empty() {
        return Ok((updates, ReportStatus { unpack_ok: true, unpack_msg: "ok".into(), refs: Vec::new(), progress: Vec::new() }));
    }
    let haves: BTreeSet<ObjectId> = remote_refs.values().copied().collect();
    let wants: Vec<ObjectId> = updates.iter().filter(|u| !u.delete).map(|u| u.new_oid).collect();
    let objects = collect_push_objects(repo, &wants, &haves)?;
    if dry_run {
        return Ok((
            updates.clone(),
            ReportStatus {
                unpack_ok: true,
                unpack_msg: "ok".into(),
                refs: updates.iter().map(|u| (u.dst.clone(), Ok(()))).collect(),
                progress: vec![format!("dry-run: {} object(s) would be pushed", objects.len())],
            },
        ));
    }
    let pack = if wants.is_empty() {
        Vec::new()
    } else {
        let entries: Vec<(Kind, Vec<u8>)> = objects.into_iter().map(|(_, k, d)| (k, d)).collect();
        build_packfile(&entries)?
    };
    let req_body = encode_update_request(&updates, &server_caps, &pack)?;
    let mut post_headers = vec![
        format!("User-Agent: {AGENT}"),
        "Content-Type: application/x-git-receive-pack-request".to_string(),
        "Accept: application/x-git-receive-pack-result".to_string(),
    ];
    // Only forward Authorization on POST when redirected target stays on the exact same origin.
    if let Some(auth) = &auth_hdr {
        if same_http_origin(&clean_base, &eff_base) {
            post_headers.push(auth.clone());
        }
    }
    let post_url = format!("{eff_base}/git-receive-pack");
    let mut post_resp = client.post(
        &post_url,
        &eff_base,
        post_headers.iter().map(String::as_str),
        PostBodyDataKind::BoundedAndFitsIntoMemory,
    )?;
    post_resp.post_body.write_all(&req_body)?;
    post_resp.post_body.flush()?;
    let mut reply = Vec::new();
    post_resp.body.read_to_end(&mut reply)?;
    let status = parse_report_status(&reply)?;
    Ok((updates, status))
}

fn push_ssh(
    repo: &gix::Repository,
    target: &SshTarget,
    remote_name: &str,
    refspecs: &[String],
    delete_flag: bool,
    force: bool,
    force_with_lease: bool,
    dry_run: bool,
) -> Res<(Vec<RefUpdate>, ReportStatus)> {
    let ssh_bin = std::env::var("GIT_SSH").unwrap_or_else(|_| "ssh".to_string());
    let strict = std::env::var("GIT_SSH_STRICT").map(|v| v != "0").unwrap_or(true);
    let argv = ssh_handoff_args(target, "git-receive-pack", strict)?;
    let mut child = Command::new(&ssh_bin)
        .args(&argv)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to launch '{ssh_bin}' for git-receive-pack: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("ssh stdin missing")?;
    let mut stdout = child.stdout.take().ok_or("ssh stdout missing")?;

    let raw_lines = read_pkt_section(&mut stdout)?;
    let mut adv_bytes = Vec::new();
    for line in &raw_lines {
        adv_bytes.extend_from_slice(&pkt_line(line)?);
    }
    adv_bytes.extend_from_slice(pkt_flush());
    let (remote_refs, server_caps) = parse_ref_advertisement(&adv_bytes, false)?;
    let updates = resolve_push_updates(repo, remote_name, &remote_refs, refspecs, delete_flag, force, force_with_lease)?;
    if updates.is_empty() || dry_run {
        let _ = stdin.write_all(pkt_flush());
        drop(stdin);
        let _ = child.wait();
        let report = ReportStatus {
            unpack_ok: true,
            unpack_msg: "ok".into(),
            refs: if dry_run {
                updates.iter().map(|u| (u.dst.clone(), Ok(()))).collect()
            } else {
                Vec::new()
            },
            progress: Vec::new(),
        };
        return Ok((updates, report));
    }
    let haves: BTreeSet<ObjectId> = remote_refs.values().copied().collect();
    let wants: Vec<ObjectId> = updates.iter().filter(|u| !u.delete).map(|u| u.new_oid).collect();
    let objects = collect_push_objects(repo, &wants, &haves)?;
    let pack = if wants.is_empty() {
        Vec::new()
    } else {
        let entries: Vec<(Kind, Vec<u8>)> = objects.into_iter().map(|(_, k, d)| (k, d)).collect();
        build_packfile(&entries)?
    };
    let req_body = encode_update_request(&updates, &server_caps, &pack)?;
    stdin.write_all(&req_body)?;
    stdin.flush()?;
    drop(stdin);
    let mut reply = Vec::new();
    stdout.read_to_end(&mut reply)?;
    let exit = child.wait()?;
    let status = parse_report_status(&reply)?;
    if !exit.success() && status.unpack_ok && status.refs.iter().all(|(_, r)| r.is_ok()) {
        return Err(format!("ssh git-receive-pack exited with {exit}").into());
    }
    Ok((updates, status))
}

fn read_local_refs(path: &Path) -> Res<BTreeMap<String, ObjectId>> {
    let target = gix::open(path)?;
    let mut out = BTreeMap::new();
    for r in target.references()?.all()? {
        let r = r?;
        if let Some(id) = r.try_id() {
            out.insert(r.name().as_bstr().to_str_lossy().into_owned(), id.detach());
        }
    }
    Ok(out)
}

pub fn run_push(repo: &gix::Repository, args: &[String]) -> Res<u8> {
    let mut set_upstream = false;
    let mut force = false;
    let mut force_with_lease = false;
    let mut dry_run = false;
    let mut delete_flag = false;
    let mut positional = Vec::new();
    for a in args {
        match a.as_str() {
            "-u" | "--set-upstream" => set_upstream = true,
            "-f" | "--force" => force = true,
            "--force-with-lease" => force_with_lease = true,
            "-n" | "--dry-run" => dry_run = true,
            "-d" | "--delete" => delete_flag = true,
            s if s.starts_with('-') => return Err(format!("unknown option '{s}' for git push").into()),
            _ => positional.push(a.clone()),
        }
    }
    let remote_name = positional.first().map_or("origin", String::as_str);
    let refspecs: &[String] = if positional.len() > 1 { &positional[1..] } else { &[] };
    let url = remote_url_for(repo, remote_name)?;
    let display_url = strip_url_credentials(&url);
    let kind = classify_remote(&url)?;

    let (updates, report) = match kind {
        RemoteKind::Local(path) => {
            let remote_refs = read_local_refs(&path)?;
            let updates = resolve_push_updates(repo, remote_name, &remote_refs, refspecs, delete_flag, force, force_with_lease)?;
            if updates.is_empty() {
                println!("Everything up-to-date");
                return Ok(0);
            }
            let report = push_local(repo, &path, &updates, dry_run)?;
            (updates, report)
        }
        RemoteKind::Http(base) => {
            push_http(repo, &base, remote_name, refspecs, delete_flag, force, force_with_lease, dry_run)?
        }
        RemoteKind::Ssh(target) => {
            push_ssh(repo, &target, remote_name, refspecs, delete_flag, force, force_with_lease, dry_run)?
        }
    };

    if updates.is_empty() {
        println!("Everything up-to-date");
        return Ok(0);
    }
    for p in &report.progress {
        eprintln!("remote: {p}");
    }
    if !report.unpack_ok {
        return Err(format!("remote unpack failed: {}", report.unpack_msg).into());
    }

    println!("To {display_url}");
    let mut failed = false;
    for u in &updates {
        let status = report.refs.iter().find(|(r, _)| r == &u.dst).map(|(_, r)| r);
        let short_dst = u.dst.strip_prefix("refs/heads/").unwrap_or(&u.dst);
        match status {
            Some(Ok(())) => {
                if u.delete {
                    println!(" - [deleted]         {short_dst}");
                } else if u.old_oid.is_null() {
                    println!(" * [new branch]      {short_dst} -> {short_dst}");
                } else if u.force && !is_ancestor(repo, u.old_oid, u.new_oid) {
                    println!(" + {}...{} {short_dst} -> {short_dst} (forced update)", &u.old_oid.to_hex().to_string()[..7], &u.new_oid.to_hex().to_string()[..7]);
                } else {
                    println!("   {}..{} {short_dst} -> {short_dst}", &u.old_oid.to_hex().to_string()[..7], &u.new_oid.to_hex().to_string()[..7]);
                }
                if !dry_run {
                    if !remote_name.contains("://") && !remote_name.contains(':') && !Path::new(remote_name).exists() {
                        let _ = update_tracking_ref(repo, remote_name, u);
                    }
                    if set_upstream && !u.delete {
                        set_config_value(repo, &format!("branch.{short_dst}.remote"), remote_name)?;
                        set_config_value(repo, &format!("branch.{short_dst}.merge"), &u.dst)?;
                    }
                }
            }
            Some(Err(reason)) => {
                failed = true;
                println!(" ! [rejected]        {short_dst} -> {short_dst} ({reason})");
            }
            None => {
                failed = true;
                println!(" ! [missing status]  {short_dst}");
            }
        }
    }
    if failed {
        return Ok(1);
    }
    Ok(0)
}

pub fn run_remote(repo: &gix::Repository, args: &[String]) -> Res<u8> {
    let verbose = args.first().map(String::as_str) == Some("-v");
    let sub = if verbose { None } else { args.first().map(String::as_str) };
    match sub {
        None => {
            let mut names: Vec<String> = repo.remote_names().into_iter().map(|n| n.to_string()).collect();
            names.sort();
            for name in names {
                if verbose {
                    let url = repo.config_snapshot().string(&format!("remote.{name}.url")).map(|s| s.to_string()).unwrap_or_default();
                    let safe = strip_url_credentials(&url);
                    println!("{name}\t{safe} (fetch)");
                    println!("{name}\t{safe} (push)");
                } else {
                    println!("{name}");
                }
            }
            Ok(0)
        }
        Some("add") => {
            let name = args.get(1).ok_or("usage: git remote add NAME URL")?;
            let url = args.get(2).ok_or("usage: git remote add NAME URL")?;
            set_config_value(repo, &format!("remote.{name}.url"), url)?;
            set_config_value(repo, &format!("remote.{name}.fetch"), &format!("+refs/heads/*:refs/remotes/{name}/*"))?;
            Ok(0)
        }
        Some("get-url") => {
            let name = args.get(1).ok_or("usage: git remote get-url NAME")?;
            let url = repo.config_snapshot().string(&format!("remote.{name}.url")).ok_or_else(|| format!("No such remote '{name}'"))?.to_string();
            println!("{url}");
            Ok(0)
        }
        Some("set-url") => {
            let name = args.get(1).ok_or("usage: git remote set-url NAME URL")?;
            let url = args.get(2).ok_or("usage: git remote set-url NAME URL")?;
            set_config_value(repo, &format!("remote.{name}.url"), url)?;
            Ok(0)
        }
        Some("remove") | Some("rm") => {
            let name = args.get(1).ok_or("usage: git remote remove NAME")?;
            let path = repo.git_dir().join("config");
            let mut file = gix::config::File::from_path_no_includes(path.clone(), gix::config::Source::Local)?;
            file.remove_section("remote", Some(BStr::new(name.as_str())));
            let mut out = Vec::new();
            file.write_to(&mut out)?;
            std::fs::write(path, out)?;
            Ok(0)
        }
        Some(other) => Err(format!("unknown remote subcommand '{other}'").into()),
    }
}
