// SPDX-License-Identifier: GPL-3.0-only
//! SexOS packages: one signed file holding a program, its data and the grants it asks for.
//!
//! ```text
//! "SEXPKG01"  u32 manifest bytes  u32 entry count          (16 byte head)
//! manifest: UTF-8 lines `key=value`
//! entry * count: u16 name bytes, u64 data bytes, name, data
//! "SIG1"  publisher key (32)  Ed25519 signature (64)        (100 byte trailer)
//! ```
//!
//! The signature covers SHA-256 of [`DOMAIN`] followed by every byte before the trailer,
//! so a reader checks it in one pass without holding the file. Only a key the system
//! trusts counts: the release key it was built with, or a key the person added. A package
//! is data until Files checks it; nothing in it grants anything by being there. Its
//! manifest only *asks* for grants (network, microphone), and the person answers.
//!
//! Entry names say where each file goes: `bin/PROGRAM` is the one program (installed as
//! `/bin/PROGRAM`), `data/PATH` lands in the program's own folder `/data/PROGRAM/PATH`.
#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;
use sha2::{Digest, Sha256};

pub const MAGIC: [u8; 8] = *b"SEXPKG01";
pub const HEAD: usize = 16;
pub const TRAILER: usize = 100;
pub const TRAILER_TAG: [u8; 4] = *b"SIG1";
/// Signed before the body, so a package signature can never pass as any other signature.
pub const DOMAIN: &[u8] = b"SexOS package v1\0";
pub const MANIFEST_MAX: usize = 4096;
pub const ENTRIES_MAX: u32 = 4096;
pub const ENTRY_HEAD: usize = 10;
pub const ENTRY_NAME_MAX: usize = 200;
/// A program and its names fit the program store's 16 bytes.
pub const NAME_MAX: usize = 16;
/// The largest single file in a package.
pub const FILE_MAX: u64 = 512 * 1024 * 1024;
/// The installed program's largest image (the program store's limit).
pub const PROGRAM_MAX: u64 = 64 * 1024 * 1024;

/// What a package may ask the person for. Bits, as stored in a consent record.
pub const GRANT_NETWORK: u32 = 1;
pub const GRANT_MICROPHONE: u32 = 2;
pub const GRANTS: [(u32, &str); 2] = [(GRANT_NETWORK, "network"), (GRANT_MICROPHONE, "microphone")];
pub fn grant_name(bit: u32) -> &'static str { GRANTS.iter().find(|g| g.0 == bit).map(|g| g.1).unwrap_or("?") }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The file ends before its parts do.
    Short,
    /// Not a package.
    Magic,
    Manifest(&'static str),
    Entry(&'static str),
    /// The signature does not match the contents.
    Signature,
    /// Signed, but by a key this system does not trust.
    Untrusted,
    TooLarge,
}
impl Error {
    pub fn why(self) -> &'static str {
        match self {
            Error::Short => "The package is cut short.",
            Error::Magic => "That file is not a SexOS package.",
            Error::Manifest(m) | Error::Entry(m) => m,
            Error::Signature => "The package was changed after it was signed.",
            Error::Untrusted => "The package is signed by a publisher this system does not trust. Trust it first with: pkg trust KEY",
            Error::TooLarge => "The package is too large.",
        }
    }
}

/// A dotted version, up to four numbers: 5.4.7 < 5.10.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version(pub [u32; 4]);
impl Version {
    pub fn parse(s: &str) -> Option<Self> {
        let mut v = [0u32; 4];
        let mut n = 0usize;
        for part in s.split('.') {
            let bytes = part.as_bytes();
            if n == 4 || bytes.is_empty() || bytes.len() > 9 {
                return None;
            }
            let mut acc = 0u32;
            for &b in bytes {
                let d = b.wrapping_sub(b'0');
                if d > 9 {
                    return None;
                }
                acc = acc * 10 + d as u32;
            }
            v[n] = acc;
            n += 1;
        }
        Some(Version(v))
    }
}
impl core::fmt::Display for Version {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let last = self.0.iter().rposition(|x| *x != 0).unwrap_or(0).max(1);
        for (i, x) in self.0[..=last].iter().enumerate() { if i > 0 { f.write_char('.')?; } write!(f, "{x}")?; }
        Ok(())
    }
}

/// A name a program, package or store entry may carry: lowercase letters, digits, `-`, `_`.
pub fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= NAME_MAX && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        && s.as_bytes()[0].is_ascii_alphanumeric()
}
/// A relative path inside a program's folder: plain parts, no `.`/`..`, no spaces.
pub fn valid_rel(s: &str) -> bool {
    !s.is_empty() && s.len() <= ENTRY_NAME_MAX && !s.starts_with('/') && !s.ends_with('/')
        && s.split('/').all(|p| !p.is_empty() && p != "." && p != ".." && p.bytes().all(|b| b.is_ascii_graphic() && b != b'\\'))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub name: String,
    pub version: Version,
    pub summary: String,
    /// The `/bin` name it installs; the package's name unless it says otherwise.
    pub program: String,
    pub grants: u32,
    pub license: String,
}
impl Manifest {
    pub fn new(name: &str, version: &str) -> Self {
        Manifest { name: name.into(), version: Version::parse(version).unwrap_or_default(), summary: String::new(), program: name.into(), grants: 0, license: String::new() }
    }
    pub fn parse(text: &str) -> Result<Self, Error> {
        let (mut name, mut version, mut summary, mut program, mut grants, mut license) = (None, None, String::new(), None, 0u32, String::new());
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (k, v) = line.split_once('=').ok_or(Error::Manifest("A manifest line has no '='."))?;
            let v = v.trim();
            match k.trim() {
                "name" => { if !valid_name(v) { return Err(Error::Manifest("The package name must be 1 to 16 lowercase letters, digits, '-' or '_'.")); } name = Some(v.to_string()) }
                "version" => version = Some(Version::parse(v).ok_or(Error::Manifest("The version must be numbers separated by dots."))?),
                "summary" => { summary = v.chars().filter(|c| !c.is_control()).take(120).collect() }
                "program" => { if !valid_name(v) { return Err(Error::Manifest("The program name must be 1 to 16 lowercase letters, digits, '-' or '_'.")); } program = Some(v.to_string()) }
                "license" => { license = v.chars().filter(|c| !c.is_control()).take(60).collect() }
                "grant" => grants |= GRANTS.iter().find(|g| g.1 == v).ok_or(Error::Manifest("The package asks for a grant SexOS does not know."))?.0,
                // Unknown keys are for newer tools; they grant nothing.
                _ => {}
            }
        }
        let name = name.ok_or(Error::Manifest("The manifest has no name."))?;
        let version = version.ok_or(Error::Manifest("The manifest has no version."))?;
        let program = program.unwrap_or_else(|| name.clone());
        Ok(Manifest { name, version, summary, program, grants, license })
    }
    pub fn to_text(&self) -> String {
        fn push_clean(out: &mut String, v: &str) {
            if !v.bytes().any(|b| b < 0x20 || b >= 0x7F) {
                out.push_str(v);
            } else {
                for c in v.chars().filter(|c| !c.is_control()) {
                    out.push(c);
                }
            }
        }
        let cap = 32
            + self.name.len()
            + self.program.len()
            + self.summary.len()
            + self.license.len()
            + 32;
        let mut s = String::with_capacity(cap);
        s.push_str("name=");
        push_clean(&mut s, &self.name);
        let _ = write!(s, "\nversion={}\nprogram=", self.version);
        push_clean(&mut s, &self.program);
        s.push('\n');
        if !self.summary.is_empty() {
            s.push_str("summary=");
            push_clean(&mut s, &self.summary);
            s.push('\n');
        }
        if !self.license.is_empty() {
            s.push_str("license=");
            push_clean(&mut s, &self.license);
            s.push('\n');
        }
        for (bit, word) in GRANTS {
            if self.grants & bit != 0 {
                s.push_str("grant=");
                s.push_str(word);
                s.push('\n');
            }
        }
        s
    }
    pub fn grant_words(&self) -> String {
        String::from(grant_words_str(self.grants))
    }
}

#[inline]
pub(crate) fn grant_words_str(grants: u32) -> &'static str {
    match grants & (GRANT_NETWORK | GRANT_MICROPHONE) {
        0 => "none",
        GRANT_NETWORK => "network",
        GRANT_MICROPHONE => "microphone",
        _ => "network,microphone",
    }
}

/// Where an entry goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// `/bin/PROGRAM`.
    Program,
    /// `/data/PROGRAM/PATH`.
    Data(String),
}
pub fn target(name: &str, manifest: &Manifest) -> Result<Target, Error> {
    if let Some(p) = name.strip_prefix("bin/") {
        return if p == manifest.program { Ok(Target::Program) } else { Err(Error::Entry("A package grafts only its own program into /bin.")) };
    }
    match name.strip_prefix("data/") {
        Some(rel) if valid_rel(rel) => Ok(Target::Data(rel.into())),
        _ => Err(Error::Entry("A package file must be bin/PROGRAM or data/PATH with plain path parts.")),
    }
}

/// The 16 byte head: manifest length and entry count.
pub fn parse_head(head: &[u8]) -> Result<(usize, u32), Error> {
    if head.len() < HEAD { return Err(Error::Short); }
    if head[..8] != MAGIC { return Err(Error::Magic); }
    let m = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(head[12..16].try_into().unwrap());
    if m == 0 || m > MANIFEST_MAX { return Err(Error::Manifest("The manifest is empty or over 4 KiB.")); }
    if n == 0 || n > ENTRIES_MAX { return Err(Error::Entry("A package holds 1 to 4096 files.")); }
    Ok((m, n))
}
pub fn parse_entry_head(b: &[u8]) -> Result<(usize, u64), Error> {
    if b.len() < ENTRY_HEAD { return Err(Error::Short); }
    let n = u16::from_le_bytes([b[0], b[1]]) as usize;
    let size = u64::from_le_bytes(b[2..10].try_into().unwrap());
    if n == 0 || n > ENTRY_NAME_MAX + 5 { return Err(Error::Entry("A file name in the package is empty or too long.")); }
    if size > FILE_MAX { return Err(Error::TooLarge); }
    Ok((n, size))
}

/// Constant-time equality comparison for 32-byte digests.
#[inline]
pub(crate) fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

/// Checks whether `key` is present in `trusted` without early exit on match.
#[inline]
pub(crate) fn ct_contains_key(trusted: &[[u8; 32]], key: &[u8; 32]) -> bool {
    let mut found = 0u8;
    for candidate in trusted {
        found |= u8::from(ct_eq_32(candidate, key));
    }
    core::hint::black_box(found) != 0
}

/// The signature check, fed the file in order: everything before the trailer, then the trailer.
pub struct Verifier(Sha256);
impl Default for Verifier { fn default() -> Self { Self::new() } }
impl Verifier {
    pub fn new() -> Self { let mut h = Sha256::new(); h.update(DOMAIN); Verifier(h) }
    pub fn update(&mut self, body: &[u8]) { self.0.update(body); }
    /// The publisher key, if the trailer's signature matches and that key is trusted.
    pub fn finish(self, trailer: &[u8], trusted: &[[u8; 32]]) -> Result<[u8; 32], Error> {
        if trailer.len() != TRAILER { return Err(Error::Short); }
        if trailer[..4] != TRAILER_TAG { return Err(Error::Magic); }
        let key: [u8; 32] = trailer[4..36].try_into().unwrap();
        let sig: [u8; 64] = trailer[36..100].try_into().unwrap();
        let digest = self.0.finalize();
        ed25519_compact::PublicKey::new(key).verify(digest, &ed25519_compact::Signature::new(sig)).map_err(|_| Error::Signature)?;
        if !ct_contains_key(trusted, &key) { return Err(Error::Untrusted); }
        Ok(key)
    }
}

/// One file inside a package: where it goes, and where its bytes are in the package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry { pub target: Target, pub offset: u64, pub size: u64 }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout { pub manifest: Manifest, pub entries: Vec<Entry> }

/// Reads a package's layout through `read(offset, buf)` (which fills `buf` or fails), for
/// a file `total` bytes long. Checks every rule except the signature: the files exactly
/// fill the body, exactly one is the program, no two land on the same path.
pub fn layout<E>(total: u64, mut read: impl FnMut(u64, &mut [u8]) -> Result<(), E>) -> Result<Layout, Result<Error, E>> {
    if total < (HEAD + TRAILER) as u64 { return Err(Ok(Error::Short)); }
    let body = total - TRAILER as u64;
    let mut head = [0u8; HEAD];
    read(0, &mut head).map_err(Err)?;
    let (mlen, count) = parse_head(&head).map_err(Ok)?;
    if (HEAD + mlen) as u64 > body { return Err(Ok(Error::Short)); }
    let mut text = alloc::vec![0u8; mlen];
    read(HEAD as u64, &mut text).map_err(Err)?;
    let text = core::str::from_utf8(&text).map_err(|_| Ok(Error::Manifest("The manifest is not UTF-8.")))?;
    let manifest = Manifest::parse(text).map_err(Ok)?;
    let mut at = (HEAD + mlen) as u64;
    let max_possible = (body.saturating_sub(at) / (ENTRY_HEAD as u64 + 1)) as usize;
    let mut entries: Vec<Entry> = Vec::with_capacity((count as usize).min(max_possible));
    let mut name_buf = [0u8; ENTRY_NAME_MAX + 5];
    let mut has_program = false;
    for _ in 0..count {
        if at.checked_add(ENTRY_HEAD as u64).is_none_or(|end| end > body) { return Err(Ok(Error::Short)); }
        let mut eh = [0u8; ENTRY_HEAD];
        read(at, &mut eh).map_err(Err)?;
        let (nlen, size) = parse_entry_head(&eh).map_err(Ok)?;
        at += ENTRY_HEAD as u64;
        if at.checked_add(nlen as u64).is_none_or(|end| end > body) { return Err(Ok(Error::Short)); }
        let name_slice = &mut name_buf[..nlen];
        read(at, name_slice).map_err(Err)?;
        at += nlen as u64;
        let name = core::str::from_utf8(name_slice).map_err(|_| Ok(Error::Entry("A file name in the package is not UTF-8.")))?;
        let t = target(name, &manifest).map_err(Ok)?;
        if t == Target::Program {
            if has_program {
                return Err(Ok(Error::Entry("The package names one file twice.")));
            }
            if size > PROGRAM_MAX { return Err(Ok(Error::TooLarge)); }
            has_program = true;
        }
        if at.checked_add(size).is_none_or(|end| end > body) { return Err(Ok(Error::Short)); }
        entries.push(Entry { target: t, offset: at, size });
        at += size;
    }
    let mut data_paths: Vec<&str> = Vec::with_capacity(entries.len());
    for e in &entries {
        if let Target::Data(p) = &e.target {
            data_paths.push(p.as_str());
        }
    }
    data_paths.sort_unstable();
    for pair in data_paths.windows(2) {
        if pair[0] == pair[1] {
            return Err(Ok(Error::Entry("The package names one file twice.")));
        }
    }
    if at != body { return Err(Ok(Error::Entry("The package has bytes no file accounts for."))); }
    if !has_program { return Err(Ok(Error::Entry("A package holds exactly one program, bin/PROGRAM."))); }
    // A data file may not sit where another needs a folder: `a` and `a/b`.
    for &path in &data_paths {
        let bytes = path.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'/' && data_paths.binary_search(&&path[..i]).is_ok() {
                return Err(Ok(Error::Entry("A package file is also another file's folder.")));
            }
        }
    }
    Ok(Layout { manifest, entries })
}

/// A whole package in memory, checked: its layout and its publisher key.
pub fn verify(bytes: &[u8], trusted: &[[u8; 32]]) -> Result<(Layout, [u8; 32]), Error> {
    if bytes.len() < HEAD + TRAILER { return Err(Error::Short); }
    let (body, trailer) = bytes.split_at(bytes.len() - TRAILER);
    let layout = layout::<()>(bytes.len() as u64, |off, buf| {
        let s = usize::try_from(off).map_err(|_| ())?;
        let end = s.checked_add(buf.len()).ok_or(())?;
        buf.copy_from_slice(bytes.get(s..end).ok_or(())?);
        Ok(())
    }).map_err(|e| e.unwrap_or(Error::Short))?;
    let mut v = Verifier::new();
    v.update(body);
    let key = v.finish(trailer, trusted)?;
    Ok((layout, key))
}

/// Builds and signs a package. `files` are (entry name, bytes).
pub fn build(manifest: &Manifest, files: &[(&str, &[u8])], seed: [u8; 32]) -> Result<Vec<u8>, Error> {
    let text = manifest.to_text();
    if text.is_empty() || text.len() > MANIFEST_MAX {
        return Err(Error::Manifest("The manifest is empty or over 4 KiB."));
    }
    if files.is_empty() || files.len() > ENTRIES_MAX as usize {
        return Err(Error::Entry("A package holds 1 to 4096 files."));
    }
    let mut total_cap = HEAD + text.len() + TRAILER;
    for (name, data) in files {
        target(name, manifest)?;
        if name.is_empty() || name.len() > ENTRY_NAME_MAX + 5 {
            return Err(Error::Entry("A file name in the package is empty or too long."));
        }
        if (data.len() as u64) > FILE_MAX {
            return Err(Error::TooLarge);
        }
        total_cap = total_cap
            .checked_add(ENTRY_HEAD + name.len() + data.len())
            .ok_or(Error::TooLarge)?;
    }
    let mut out = Vec::with_capacity(total_cap);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(&(files.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    for (name, data) in files {
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
    }
    sign(out, seed)
}
/// Appends the trailer for `body`.
pub fn sign(mut body: Vec<u8>, seed: [u8; 32]) -> Result<Vec<u8>, Error> {
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
    let mut v = Verifier::new();
    v.update(&body);
    let digest = v.0.finalize();
    let sig = kp.sk.sign(digest, None);
    body.extend_from_slice(&TRAILER_TAG);
    body.extend_from_slice(kp.pk.as_ref());
    body.extend_from_slice(sig.as_ref());
    Ok(body)
}
pub fn public_key(seed: [u8; 32]) -> [u8; 32] {
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
    let mut k = [0u8; 32];
    k.copy_from_slice(kp.pk.as_ref());
    k
}

pub(crate) const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
pub(crate) const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
pub(crate) const HEX_DECODE_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0u8;
    while i < 10 {
        t[(b'0' + i) as usize] = i;
        i += 1;
    }
    let mut j = 0u8;
    while j < 6 {
        t[(b'a' + j) as usize] = 10 + j;
        t[(b'A' + j) as usize] = 10 + j;
        j += 1;
    }
    t
};

#[inline]
pub(crate) fn hex_encode_32(bytes: &[u8; 32]) -> [u8; 64] {
    let mut buf = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        let b = bytes[i];
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0F) as usize];
        i += 1;
    }
    buf
}

#[inline]
pub(crate) fn push_hex_32(out: &mut String, bytes: &[u8; 32]) {
    let buf = hex_encode_32(bytes);
    out.push_str(core::str::from_utf8(&buf).expect("hex table is ASCII"));
}

#[inline]
pub(crate) fn unhex_exact<const N: usize>(s: &[u8]) -> Option<[u8; N]> {
    if s.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    let mut invalid = 0u8;
    for (dst, pair) in out.iter_mut().zip(s.chunks_exact(2)) {
        let hi = HEX_DECODE_LUT[pair[0] as usize];
        let lo = HEX_DECODE_LUT[pair[1] as usize];
        invalid |= hi | lo;
        *dst = (hi << 4) | lo;
    }
    if (invalid & 0xF0) != 0 {
        return None;
    }
    Some(out)
}

#[cfg(feature = "pq")]
pub(crate) fn unhex_vec(s: &[u8]) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = alloc::vec![0u8; s.len() / 2];
    let mut invalid = 0u8;
    for (dst, pair) in out.iter_mut().zip(s.chunks_exact(2)) {
        let hi = HEX_DECODE_LUT[pair[0] as usize];
        let lo = HEX_DECODE_LUT[pair[1] as usize];
        invalid |= hi | lo;
        *dst = (hi << 4) | lo;
    }
    if (invalid & 0xF0) != 0 {
        return None;
    }
    Some(out)
}

pub fn hex(bytes: &[u8]) -> String {
    let mut out = alloc::vec![0u8; bytes.len() * 2];
    for (&b, dst) in bytes.iter().zip(out.chunks_exact_mut(2)) {
        dst[0] = HEX_LOWER[(b >> 4) as usize];
        dst[1] = HEX_LOWER[(b & 0x0F) as usize];
    }
    String::from_utf8(out).expect("hex table is ASCII")
}
pub fn unhex<const N: usize>(s: &[u8]) -> Option<[u8; N]> {
    unhex_exact(s.trim_ascii())
}
/// Keys from a trust file: one 64-digit hex key per line, `#` comments.
pub fn parse_keys(text: &[u8]) -> Vec<[u8; 32]> {
    text.split(|b| *b == b'\n').map(|l| l.split(|b| *b == b'#').next().unwrap_or(l)).filter_map(unhex::<32>).collect()
}

pub mod blake3_cas;
pub mod build_cache;
pub mod catalogue;
pub mod early_boot_guard;
pub mod index;
pub mod journal;
pub mod lockfile_audit;
pub mod registry_mirror;
pub mod repo;
pub mod rollback;

#[cfg(test)]
mod tests;
