// SPDX-License-Identifier: GPL-3.0-only
//! Signed updates into the system slot that is not running, with one try before the new
//! system becomes the default.
//!
//! A release is three files: the boot image, an index naming it (version, size, SHA-256)
//! and an Ed25519 signature over the index. Only an index signed by the release key this
//! system was built with, newer than the running system, is used, and only an image whose
//! size and hash are the ones the index names.
//!
//! The boot menu carries the slot state in a comment line, rewritten in place:
//!
//! ```text
//! # sexos-state version=7 candidate=8 current=b trial=pending prev=3
//! DEFAULT_ENTRY=1
//! ```
//!
//! `current` is the slot whose entries come first; `prev` is the number of the entry that
//! starts the other slot. After an update the new slot is current and the trial pending,
//! so the next start runs it. As soon as Files starts there it marks the trial started and
//! makes the previous system the default, so a crash or hang from then on falls back on
//! the next start. When the desktop answers (Spindle's first request) the trial passes and
//! the new system becomes the default for good. A start in the previous slot during a
//! trial marks it failed. Limine cannot count tries itself, so a failure before Files
//! starts repeats until someone picks "SexOS previous system" in the menu, which the menu
//! always shows.
//!
//! `once=N` (written only while set) starts entry N on the next start alone, for a test
//! boot asked for remotely (`boot once TITLE` in Spindle): Files clears it as soon as it
//! starts, so the start after that is the usual one again.
use crate::fat::{self, Fat};
use crate::gpt::{Extent, Gpt, Guid, TYPE_ESP, TYPE_SEXOS_BOOT};
use crate::install::{compose, pad, pad_to, LEGACY_MENU_BYTES, MENU_BYTES, MENU_MARK, MENU_PATH};
use crate::{BlockDev, Error, Window, SECTOR};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256, Sha384};

pub const STATE_TAG: &str = "# sexos-state ";
pub const PREVIOUS_TITLE: &str = ":SexOS previous system";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot { A, B }
impl Slot {
    pub fn other(self) -> Self { match self { Slot::A => Slot::B, Slot::B => Slot::A } }
    fn letter(self) -> &'static str { match self { Slot::A => "a", Slot::B => "b" } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trial { None, Pending, Started, Failed }
impl Trial {
    fn word(self) -> &'static str { match self { Trial::None => "none", Trial::Pending => "pending", Trial::Started => "started", Trial::Failed => "failed" } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    /// The version of the last system that passed its trial (0: as installed).
    pub version: u64,
    /// The version being tried, or last tried.
    pub candidate: u64,
    pub current: Slot,
    pub trial: Trial,
    /// The number of the entry that starts the other slot (0: it holds no system).
    pub prev: u32,
    /// The entry to start on the next start only (0: none).
    pub once: u32,
}
impl State {
    pub fn fresh() -> Self { Self { version: 0, candidate: 0, current: Slot::A, trial: Trial::None, prev: 0, once: 0 } }
    pub fn line(&self) -> String {
        let once = if self.once != 0 { format!(" once={}", self.once) } else { String::new() };
        format!("{STATE_TAG}version={} candidate={} current={} trial={} prev={}{}\n", self.version, self.candidate, self.current.letter(), self.trial.word(), self.prev, once)
    }
    /// The entry Limine starts unasked.
    pub fn default_entry(&self) -> u32 {
        if self.once != 0 { return self.once; }
        match self.trial { Trial::Started | Trial::Failed if self.prev != 0 => self.prev, _ => 1 }
    }
    pub fn parse(menu: &[u8]) -> Result<Self, Error> {
        if !menu.starts_with(MENU_MARK.as_bytes()) { return Err(Error::NotFound); }
        let text = core::str::from_utf8(menu).map_err(|_| Error::Corrupt)?;
        let line = text.lines().find_map(|l| l.strip_prefix(STATE_TAG)).ok_or(Error::NotFound)?;
        let mut st = State::fresh();
        let (mut cur, mut tri) = (false, false);
        for kv in line.split_ascii_whitespace() {
            let (k, v) = kv.split_once('=').ok_or(Error::Corrupt)?;
            let num = || v.parse::<u64>().map_err(|_| Error::Corrupt);
            match k {
                "version" => st.version = num()?,
                "candidate" => st.candidate = num()?,
                "prev" => st.prev = num()? as u32,
                "once" => st.once = num()? as u32,
                "current" => { st.current = match v { "a" => Slot::A, "b" => Slot::B, _ => return Err(Error::Corrupt) }; cur = true; }
                "trial" => { st.trial = match v { "none" => Trial::None, "pending" => Trial::Pending, "started" => Trial::Started, "failed" => Trial::Failed, _ => return Err(Error::Corrupt) }; tri = true; }
                _ => {}
            }
        }
        if !cur || !tri { return Err(Error::Corrupt); }
        Ok(st)
    }
    /// What a start in `booted` changes, if anything. A one-time entry is used up.
    pub fn on_start(&self, booted: Slot) -> Option<State> {
        let mut next = State { once: 0, ..*self };
        match self.trial {
            Trial::Pending if booted == self.current => next.trial = Trial::Started,
            Trial::Pending | Trial::Started if booted != self.current => next.trial = Trial::Failed,
            _ if self.once != 0 => {}
            _ => return None,
        }
        Some(next)
    }
    /// The state that starts `entry` (a number from [`entry_number`]) on the next start only.
    /// Refused during a trial, whose own default must not be overridden.
    pub fn boot_once(&self, entry: u32) -> Option<State> {
        if entry == 0 || matches!(self.trial, Trial::Pending | Trial::Started) { return None; }
        Some(State { once: entry, ..*self })
    }
    /// A trial whose system started but cannot read the data disk (a filesystem format it
    /// does not know): it fails now, so the next start goes back to the system before it,
    /// instead of keeping a desktop that has none of the person's files or settings.
    pub fn on_unreadable(&self, booted: Slot) -> Option<State> {
        if !matches!(self.trial, Trial::Started | Trial::Pending) || booted != self.current { return None; }
        Some(State { trial: Trial::Failed, once: 0, ..*self })
    }
    /// What a working desktop in `booted` changes, if anything.
    pub fn on_healthy(&self, booted: Slot) -> Option<State> {
        if !matches!(self.trial, Trial::Started | Trial::Pending) || booted != self.current { return None; }
        Some(State { version: self.version.max(self.candidate), trial: Trial::None, ..*self })
    }
    /// Manually reverts even a confirmed (`Trial::None`) update back to the previous slot
    /// (`prev`) by setting `trial = Trial::Failed` and clearing `once`, flipping
    /// `DEFAULT_ENTRY` to `prev`.
    pub fn rollback(&self) -> Option<State> {
        if self.prev == 0 { return None; }
        Some(State { trial: Trial::Failed, once: 0, ..*self })
    }
}

/// The number Limine gives the menu entry titled `title` (top-level entries from 1, as
/// `DEFAULT_ENTRY` counts them), matched without case.
pub fn entry_number(menu: &[u8], title: &str) -> Option<u32> {
    let text = core::str::from_utf8(menu).ok()?;
    let want = title.trim();
    text.lines().filter_map(|l| { let t = l.trim_start(); (t.starts_with(':') && !t.starts_with("::")).then(|| t[1..].trim()) })
        .position(|t| t.eq_ignore_ascii_case(want)).map(|i| i as u32 + 1)
}

/// The ESP files (paths from the ESP's root, e.g. `/EFI/SEXOS/NVGSP.PAK`) that menu entry
/// `entry` loads; Limine cannot start the entry without them.
pub fn esp_files(menu: &[u8], entry: u32) -> Vec<String> {
    let Ok(text) = core::str::from_utf8(menu) else { return Vec::new() };
    let mut n = 0u32;
    let mut out = Vec::new();
    for l in text.lines() {
        let t = l.trim_start();
        if t.starts_with(':') && !t.starts_with("::") { n += 1; continue; }
        if n != entry { continue; }
        if let Some(at) = t.find(crate::install::ESP_PATH_PREFIX) {
            out.push(String::from(t[at + "boot://".len()..].trim()));
        }
    }
    out
}

fn valid_menu_size(len: usize) -> bool {
    len == MENU_BYTES || len == LEGACY_MENU_BYTES
}

/// `menu` with its state line and default entry replaced by `state`'s, same size.
pub fn restate(menu: &[u8], state: &State) -> Result<Vec<u8>, Error> {
    State::parse(menu)?;
    let text = core::str::from_utf8(menu).map_err(|_| Error::Corrupt)?;
    let mut out = String::new();
    for line in text.lines() {
        if line.starts_with(STATE_TAG) { out.push_str(&state.line()); continue; }
        if line.starts_with("DEFAULT_ENTRY=") { out.push_str(&format!("DEFAULT_ENTRY={}\n", state.default_entry())); continue; }
        // The padding line goes; `pad` puts it back at the new length.
        if line.starts_with('#') && line.len() > 64 && line[1..].bytes().all(|b| b == b' ') { continue; }
        out.push_str(line);
        out.push('\n');
    }
    let bytes = out.into_bytes();
    if valid_menu_size(menu.len()) && bytes.len() + 2 <= menu.len() {
        pad_to(bytes, menu.len())
    } else {
        pad(bytes)
    }
}

/// A signed index: which image, how big, its hashes, and its version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Index {
    pub version: u64,
    pub image: String,
    pub sha256: [u8; 32],
    pub sha384: Option<[u8; 48]>,
    pub blake3: Option<[u8; 32]>,
    pub bytes: u64,
}

pub const HYBRID_INDEX_DOMAIN: &[u8] = b"sexos.update.index.v2";
pub const ROOT_DELEGATION_DOMAIN: &[u8] = b"sexos.ota.root_delegation.v2";

fn hex_nibble(b: u8) -> Option<u8> {
    match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None }
}
pub fn unhex<const N: usize>(text: &[u8]) -> Option<[u8; N]> {
    let text = text.trim_ascii();
    if text.len() != 2 * N { return None; }
    let mut out = [0u8; N];
    for (i, pair) in text.chunks(2).enumerate() { out[i] = hex_nibble(pair[0])? << 4 | hex_nibble(pair[1])?; }
    Some(out)
}
pub fn unhex_vec(text: &[u8]) -> Option<Vec<u8>> {
    let s = core::str::from_utf8(text).ok()?;
    let mut cleaned = Vec::with_capacity(text.len());
    for line in s.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        cleaned.extend_from_slice(l.as_bytes());
    }
    if cleaned.is_empty() || cleaned.len() % 2 != 0 { return None; }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for pair in cleaned.chunks(2) { out.push(hex_nibble(pair[0])? << 4 | hex_nibble(pair[1])?); }
    Some(out)
}

impl Index {
    pub fn parse(text: &[u8]) -> Result<Self, Error> {
        let text = core::str::from_utf8(text).map_err(|_| Error::Corrupt)?;
        let (mut version, mut image, mut sha256, mut sha384, mut blake3, mut bytes) = (None, None, None, None, None, None);
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let (k, v) = line.split_once('=').ok_or(Error::Corrupt)?;
            match k.trim() {
                "version" => version = v.trim().parse().ok(),
                "image" => image = Some(String::from(v.trim())),
                "sha256" => sha256 = unhex::<32>(v.as_bytes()),
                "sha384" => sha384 = Some(unhex::<48>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "blake3" => blake3 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "bytes" => bytes = v.trim().parse().ok(),
                _ => {}
            }
        }
        let bytes: u64 = bytes.ok_or(Error::Corrupt)?;
        if bytes == 0 || bytes % SECTOR as u64 != 0 { return Err(Error::Corrupt); }
        Ok(Index {
            version: version.ok_or(Error::Corrupt)?,
            image: image.ok_or(Error::Corrupt)?,
            sha256: sha256.ok_or(Error::Corrupt)?,
            sha384,
            blake3,
            bytes,
        })
    }
}

/// Checks `sig` (64 bytes, or 128 hex digits) over `index` with the release key, then reads it.
pub fn verify_index(index: &[u8], sig: &[u8], key: &[u8; 32]) -> Result<Index, Error> {
    let sig: [u8; 64] = if sig.len() == 64 { sig.try_into().unwrap() } else { unhex::<64>(sig).ok_or(Error::BadSignature)? };
    let pk = ed25519_compact::PublicKey::new(*key);
    pk.verify(index, &ed25519_compact::Signature::new(sig)).map_err(|_| Error::BadSignature)?;
    Index::parse(index)
}

/// Checks a dual-mandatory `Ed25519 + ML-DSA-87` hybrid signature (raw bytes or hex) over
/// `index` with `vk_bytes` (2624 bytes), then parses the index.
#[cfg(feature = "hybrid-ota")]
pub fn verify_hybrid_index(index: &[u8], sig: &[u8], vk_bytes: &[u8]) -> Result<Index, Error> {
    use sex_crypt::hybrid::{HybridSignature, HybridVerifyKey, HYBRID_SIG_LEN};
    let vk = HybridVerifyKey::from_bytes(vk_bytes).map_err(|_| Error::BadSignature)?;
    let sig_bytes = if sig.len() == HYBRID_SIG_LEN {
        sig.to_vec()
    } else {
        unhex_vec(sig).ok_or(Error::BadSignature)?
    };
    let hsig = HybridSignature::from_bytes(&sig_bytes).map_err(|_| Error::BadSignature)?;
    vk.verify(HYBRID_INDEX_DOMAIN, index, &hsig).map_err(|_| Error::BadSignature)?;
    Index::parse(index)
}

/// Verifies a 2-tier root-delegated update: first checks that the pinned offline
/// `Ed25519 + SLH-DSA-SHAKE-256f` root key signed `release_vk` (`delegation_sig`),
/// then verifies `hsig` (`Ed25519 + ML-DSA-87`) over `index`.
#[cfg(feature = "hybrid-ota")]
pub fn verify_root_delegated_index(
    index: &[u8],
    hsig: &[u8],
    release_vk: &[u8],
    delegation_sig: &[u8],
    root_vk_bytes: &[u8],
) -> Result<Index, Error> {
    use sex_crypt::hybrid::{RootSignature, RootVerifyKey, HYBRID_VK_LEN, ROOT_SIG_LEN};
    let root_vk = RootVerifyKey::from_bytes(root_vk_bytes).map_err(|_| Error::BadSignature)?;
    let rel_bytes = if release_vk.len() == HYBRID_VK_LEN {
        release_vk.to_vec()
    } else {
        unhex_vec(release_vk).ok_or(Error::BadSignature)?
    };
    let del_bytes = if delegation_sig.len() == ROOT_SIG_LEN {
        delegation_sig.to_vec()
    } else {
        unhex_vec(delegation_sig).ok_or(Error::BadSignature)?
    };
    let del_sig = RootSignature::from_bytes(&del_bytes).map_err(|_| Error::BadSignature)?;
    root_vk
        .verify(ROOT_DELEGATION_DOMAIN, &rel_bytes, &del_sig)
        .map_err(|_| Error::BadSignature)?;
    verify_hybrid_index(index, hsig, &rel_bytes)
}

/// Where an installed SexOS lives on its disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct System { pub a: (Extent, Guid), pub b: (Extent, Guid), pub esp: Extent, pub menu: fat::Extent }
impl System {
    pub fn find<D: BlockDev + ?Sized>(dev: &mut D) -> Result<Self, Error> {
        let gpt = Gpt::read(dev)?;
        let mut slots: Vec<(Extent, Guid)> = gpt.find_type(TYPE_SEXOS_BOOT).map(|e| (Extent { first: e.first(), sectors: e.sectors() }, e.part_guid())).collect();
        if slots.len() != 2 { return Err(Error::NotFound); }
        slots.sort_by_key(|s| s.0.first);
        for e in gpt.find_type(TYPE_ESP) {
            let esp = Extent { first: e.first(), sectors: e.sectors() };
            let mut w = Window::new(dev, esp.first, esp.sectors)?;
            let Ok(f) = Fat::open(&mut w) else { continue };
            let Ok(at) = f.extent(&mut w, MENU_PATH) else { continue };
            if !valid_menu_size(at.sectors as usize * SECTOR) { continue; }
            let menu = fat::Extent { first_lba: at.first_lba + esp.first, sectors: at.sectors };
            return Ok(System { a: slots[0], b: slots[1], esp, menu });
        }
        Err(Error::NotFound)
    }
    pub fn slot_of(&self, part: Guid) -> Option<Slot> {
        if part == self.a.1 { Some(Slot::A) } else if part == self.b.1 { Some(Slot::B) } else { None }
    }
    pub fn slot(&self, s: Slot) -> (Extent, Guid) { match s { Slot::A => self.a, Slot::B => self.b } }
    pub fn read_menu<D: BlockDev + ?Sized>(&self, dev: &mut D) -> Result<Vec<u8>, Error> {
        let len = self.menu.sectors as usize * SECTOR;
        if !valid_menu_size(len) { return Err(Error::Invalid); }
        let mut m = vec![0u8; len];
        dev.read(self.menu.first_lba, &mut m)?;
        Ok(m)
    }
    /// Rewrites the menu in place when its size matches the existing extent, or replaces
    /// it atomically on the ESP FAT filesystem when upgrading from a legacy 16 KiB menu.
    pub fn write_menu<D: BlockDev + ?Sized>(&self, dev: &mut D, menu: &[u8]) -> Result<(), Error> {
        if !valid_menu_size(menu.len()) { return Err(Error::Invalid); }
        if menu.len() == self.menu.sectors as usize * SECTOR {
            return dev.write(self.menu.first_lba, menu);
        }
        let mut esp = Window::new(dev, self.esp.first, self.esp.sectors)?;
        let f = Fat::open(&mut esp)?;
        f.write_file(&mut esp, MENU_PATH, menu)?;
        Ok(())
    }
}

/// The entry blocks of a menu: each from its `:` line to the next.
fn blocks(menu: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in menu.lines() {
        if line.trim_start().starts_with(':') { out.push(String::new()); }
        if line.starts_with('#') && line[1..].bytes().all(|b| b == b' ') { continue; }
        if let Some(b) = out.last_mut() { b.push_str(line); b.push('\n'); }
    }
    out
}

/// The menu after an update into `target`: the new image's entries, then the running
/// system's first entry as "SexOS previous system", then the other systems' entries.
pub fn update_menu(old: &[u8], image_cfg: &str, target: (Slot, Guid), booted: Guid, version: u64) -> Result<Vec<u8>, Error> {
    let st = State::parse(old)?;
    let old = core::str::from_utf8(old).map_err(|_| Error::Corrupt)?;
    let mark = format!("guid://{}/", core::str::from_utf8(&booted.text()).unwrap());
    let all = blocks(old);
    let mut prev = all.iter().find(|b| b.contains(&mark)).cloned().ok_or(Error::NotFound)?;
    let first_line = prev.find('\n').unwrap_or(prev.len());
    prev.replace_range(..first_line, PREVIOUS_TITLE);
    let mut extra = vec![prev];
    extra.extend(all.into_iter().filter(|b| b.contains("PROTOCOL=efi_chainload")));
    let entries = image_cfg.lines().filter(|l| { let t = l.trim_start(); t.starts_with(':') && !t.starts_with("::") }).count() as u32;
    let state = State { version: st.version, candidate: version, current: target.0, trial: Trial::Pending, prev: entries + 1, once: 0 };
    compose(image_cfg, target.1, &extra, &state)
}

const CHUNK: usize = 256;

/// Streaming image digests computed in a single pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digests {
    pub sha256: [u8; 32],
    pub sha384: [u8; 48],
    pub blake3: Option<[u8; 32]>,
}

impl Digests {
    pub fn matches(&self, index: &Index) -> bool {
        if self.sha256 != index.sha256 { return false; }
        if let Some(want) = index.sha384 {
            if self.sha384 != want { return false; }
        }
        if let Some(want) = index.blake3 {
            if self.blake3 != Some(want) { return false; }
        }
        true
    }
}

/// Streams `bytes` of `dev` once, returning SHA-256, SHA-384, and (with `hybrid-ota`) BLAKE3.
pub fn hash_all<D: BlockDev + ?Sized>(dev: &mut D, at: u64, bytes: u64) -> Result<Digests, Error> {
    let mut h256 = Sha256::new();
    let mut h384 = Sha384::new();
    #[cfg(feature = "hybrid-ota")]
    let mut hb3 = blake3::Hasher::new();
    let mut buf = vec![0u8; CHUNK * SECTOR];
    let sectors = bytes / SECTOR as u64;
    let mut done = 0;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        dev.read(at + done, &mut buf[..n * SECTOR])?;
        h256.update(&buf[..n * SECTOR]);
        h384.update(&buf[..n * SECTOR]);
        #[cfg(feature = "hybrid-ota")]
        hb3.update(&buf[..n * SECTOR]);
        done += n as u64;
    }
    #[cfg(feature = "hybrid-ota")]
    let blake3 = Some(*hb3.finalize().as_bytes());
    #[cfg(not(feature = "hybrid-ota"))]
    let blake3 = None;
    Ok(Digests { sha256: h256.finalize().into(), sha384: h384.finalize().into(), blake3 })
}

/// SHA-256 of the first `bytes` of `dev`.
pub fn hash<D: BlockDev + ?Sized>(dev: &mut D, at: u64, bytes: u64) -> Result<[u8; 32], Error> {
    Ok(hash_all(dev, at, bytes)?.sha256)
}

/// Writes a verified image into the slot that is not running and points the menu at it
/// for one try. `booted` is the partition the running kernel came from. Returns the slot
/// written. Until the menu's last write the running system's menu is untouched, so a
/// failure anywhere before leaves every start as it was.
pub fn apply<D: BlockDev + ?Sized, I: BlockDev + ?Sized>(dev: &mut D, sys: &System, booted: Guid, index: &Index, image: &mut I, progress: &mut dyn FnMut(&str)) -> Result<Slot, Error> {
    let running = sys.slot_of(booted).ok_or(Error::Unsupported)?;
    let old = sys.read_menu(dev)?;
    let st = State::parse(&old)?;
    if index.version <= st.version { return Err(Error::Older); }
    // The menu already starts the other slot next: overwriting it now could leave the
    // default entry on a half-written image that fails before Files can fall back.
    if st.trial == Trial::Pending { return Err(Error::Pending); }
    let target = running.other();
    let (extent, guid) = sys.slot(target);
    let sectors = index.bytes / SECTOR as u64;
    if image.sectors() < sectors { return Err(Error::BadSignature); }
    if sectors > extent.sectors { return Err(Error::NoSpace); }
    progress("checking the image");
    if !hash_all(image, 0, index.bytes)?.matches(index) { return Err(Error::BadSignature); }
    let cfg = {
        let img = Fat::open(image)?;
        String::from_utf8(img.read_file(image, "/limine.cfg")?).map_err(|_| Error::Corrupt)?
    };
    let menu = update_menu(&old, &cfg, (target, guid), booted, index.version)?;
    progress("writing the other system slot");
    let mut buf = vec![0u8; CHUNK * SECTOR];
    let mut done = 0;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        image.read(done, &mut buf[..n * SECTOR])?;
        dev.write(extent.first + done, &buf[..n * SECTOR])?;
        done += n as u64;
    }
    progress("reading the slot back");
    if !hash_all(dev, extent.first, index.bytes)?.matches(index) { return Err(Error::Io); }
    progress("pointing the boot menu at it");
    sys.write_menu(dev, &menu)?;
    Ok(target)
}

pub const READS_NEEDLE: &[u8] = b"sexos.sexfs.reads=";

fn entry_block(menu: &[u8], entry: u32) -> Option<String> {
    if entry == 0 { return None; }
    let text = core::str::from_utf8(menu).ok()?;
    let mut n = 0u32;
    let mut out = String::new();
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with(':') && !t.starts_with("::") {
            n += 1;
            if n > entry { break; }
        }
        if n == entry {
            out.push_str(line);
            out.push('\n');
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn scan_file_reads<D: BlockDev + ?Sized>(f: &Fat, dev: &mut D, path: &str, best: &mut u32) -> Result<(), Error> {
    let of = match f.open_file(dev, path) {
        Ok(o) => o,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(()),
    };
    const SCAN_CHUNK: usize = 64 * 1024;
    let keep = READS_NEEDLE.len();
    let mut buf = vec![0u8; SCAN_CHUNK + keep + 16];
    let (mut off, mut carry) = (0u64, 0usize);
    while off < of.size {
        let n = f.read_at(dev, &of, off, &mut buf[carry..carry + SCAN_CHUNK])?;
        if n == 0 { break; }
        let end = carry + n;
        let mut i = 0usize;
        while i + keep < end {
            if &buf[i..i + keep] == READS_NEEDLE && buf[i + keep].is_ascii_digit() {
                let mut val = 0u32;
                let mut j = i + keep;
                while j < end && buf[j].is_ascii_digit() {
                    val = val.saturating_mul(10).saturating_add((buf[j] - b'0') as u32);
                    j += 1;
                }
                if val > 0 { *best = (*best).max(val); }
            }
            i += 1;
        }
        let tail = end.min(keep + 15);
        buf.copy_within(end - tail..end, 0);
        carry = tail;
        off += n as u64;
    }
    Ok(())
}

/// Scans the boot slot's kernel and service modules for `sexos.sexfs.reads=N`.
/// Returns `1` when no mark is present (matching `sexfiles::updater`).
pub fn slot_sexfs_reads<D: BlockDev + ?Sized>(dev: &mut D, slot: Extent) -> Result<u32, Error> {
    let mut win = Window::new(dev, slot.first, slot.sectors)?;
    let f = Fat::open(&mut win)?;
    let cfg_bytes = f.read_file(&mut win, "/limine.cfg")?;
    let cfg = core::str::from_utf8(&cfg_bytes).map_err(|_| Error::Corrupt)?;
    let mut paths: Vec<String> = Vec::new();
    for line in cfg.lines() {
        let t = line.trim();
        for prefix in ["KERNEL_PATH=", "MODULE_PATH="] {
            if let Some(rest) = t.strip_prefix(prefix) {
                let val = rest.split('#').next().unwrap_or(rest).trim();
                if val.contains("boot.img") || val.starts_with(crate::install::ESP_PATH_PREFIX) {
                    continue;
                }
                if let Some(rel) = val.strip_prefix("boot:///") {
                    let p = format!("/{rel}");
                    if !paths.contains(&p) { paths.push(p); }
                }
            }
        }
    }
    let default_files = String::from("/servers/sexfiles");
    if !paths.contains(&default_files) {
        paths.push(default_files);
    }
    let mut best = 1u32;
    for p in &paths {
        scan_file_reads(&f, &mut win, p, &mut best)?;
    }
    Ok(best)
}

/// Safely rolls back to the previous system slot (`st.prev` / `st.current.other()`),
/// even when the running update was already confirmed (`Trial::None`).
///
/// Verifies:
/// 1. `LIMINE.CFG` has a valid `prev` entry pointing to the sibling slot's GUID,
/// 2. any ESP files required by that entry exist on the ESP,
/// 3. the sibling slot holds a readable, valid SexOS boot image, and
/// 4. the sibling slot's `sexos.sexfs.reads=N` mark supports `/store`'s `sexfs` version,
/// before rewriting `LIMINE.CFG` (`DEFAULT_ENTRY = prev`, `trial = failed`).
pub fn rollback<D: BlockDev + ?Sized>(dev: &mut D, sys: &System, disk_sexfs_version: Option<u32>) -> Result<Slot, Error> {
    let menu = sys.read_menu(dev)?;
    let st = State::parse(&menu)?;
    if st.prev == 0 {
        return Err(Error::NotFound);
    }
    let target = st.current.other();
    let (target_ext, target_guid) = sys.slot(target);
    let mark = format!("guid://{}/", core::str::from_utf8(&target_guid.text()).unwrap());
    let Some(block) = entry_block(&menu, st.prev) else {
        return Err(Error::NotFound);
    };
    if !block.contains(&mark) {
        return Err(Error::NotFound);
    }
    {
        let mut esp = Window::new(dev, sys.esp.first, sys.esp.sectors)?;
        let f = Fat::open(&mut esp)?;
        for path in esp_files(&menu, st.prev) {
            match f.find(&mut esp, &path) {
                Ok(e) if !e.is_dir => {}
                Err(Error::Io) => return Err(Error::Io),
                _ => return Err(Error::NotFound),
            }
        }
    }
    match crate::install::probe_slot(dev, target_ext)? {
        crate::install::SlotHealth::Healthy => {}
        crate::install::SlotHealth::Empty => return Err(Error::NotFound),
        crate::install::SlotHealth::Corrupt(_) => return Err(Error::Corrupt),
    }
    let required_format = match disk_sexfs_version {
        Some(v) => v,
        None => {
            let store = Gpt::read(dev)?
                .find_type(crate::gpt::TYPE_SEXOS_DATA)
                .next()
                .map(|e| Extent { first: e.first(), sectors: e.sectors() });
            if let Some(store) = store {
                match crate::install::probe_store_sexfs(dev, store)? {
                    crate::install::StoreHealth::Healthy { version, .. } => version,
                    crate::install::StoreHealth::TooNew { version } => version,
                    crate::install::StoreHealth::Corrupt => return Err(Error::Corrupt),
                    crate::install::StoreHealth::Unformatted => 1,
                }
            } else {
                1
            }
        }
    };
    let reads = slot_sexfs_reads(dev, target_ext)?;
    if reads < required_format {
        return Err(Error::Unsupported);
    }
    let next = st.rollback().ok_or(Error::NotFound)?;
    let new_menu = restate(&menu, &next)?;
    sys.write_menu(dev, &new_menu)?;
    Ok(target)
}

#[cfg(test)]
mod tests;
