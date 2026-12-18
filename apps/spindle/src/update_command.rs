//! `update [URL]`: downloads a release's signed index and signature, asks Files whether it
//! is good and newer, then downloads the image and has Files write it into the other
//! system slot. URL is the folder holding the release files; by default the project's
//! latest GitHub release. Driven one step at a time from the main loop, like `fetch`.
use crate::fetch_command::FETCH;
use crate::fs_commands::{FS, UPDATE_STATUS};
use crate::Scrollback;
use sex_pdx::fs as w;

pub const DEFAULT_BASE: &[u8] = b"https://github.com/Xaebia/sexos/releases/latest/download/";
const NAMES: [&[u8]; 6] = [
    b"sexos-update.txt",
    b"sexos-update.sig",
    b"sexos-update.hsig",
    b"sexos-update.hpub",
    b"sexos-update.delegation",
    b"sexos-boot.img",
];
const FILES: [&[u8]; 6] = [
    b"/sexos-update.txt",
    b"/sexos-update.sig",
    b"/sexos-update.hsig",
    b"/sexos-update.hpub",
    b"/sexos-update.delegation",
    b"/sexos-boot.img",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage { Idle, Index, Sig, HybridSig, HybridPub, Delegation, Check, Image, Apply }
pub struct Update { stage: Stage, base: [u8; 400], base_len: usize, asked: bool }
pub static mut UPDATE: Update = Update { stage: Stage::Idle, base: [0; 400], base_len: 0, asked: false };

impl Update {
    pub fn busy(&self) -> bool { self.stage != Stage::Idle }
    pub fn start(&mut self, args: &[u8], sb: &mut Scrollback) {
        if args.trim_ascii().eq_ignore_ascii_case(b"rollback") {
            rollback(sb);
            return;
        }
        if self.busy() { sb.push(b"An update is already running."); return; }
        let url = args.trim_ascii();
        let url = if url.is_empty() { DEFAULT_BASE } else { url };
        if !(url.starts_with(b"http://") || url.starts_with(b"https://")) || url.len() + 2 > self.base.len() { sb.push(b"Usage: update [URL of the release folder]"); return; }
        self.base[..url.len()].copy_from_slice(url);
        self.base_len = url.len();
        if !url.ends_with(b"/") { self.base[self.base_len] = b'/'; self.base_len += 1; }
        sex_pdx::serial_record!("[spindle.update.start] base={}", core::str::from_utf8(&self.base[..self.base_len]).unwrap_or("?"));
        sb.push(b"Looking for an update...");
        self.fetch(0, sb);
    }
    fn fetch(&mut self, which: usize, sb: &mut Scrollback) {
        let mut line = [0u8; 600];
        let (b, n, f) = (&self.base[..self.base_len], NAMES[which], FILES[which]);
        let mut at = 0;
        for part in [b, n, b" ", f] { line[at..at + part.len()].copy_from_slice(part); at += part.len(); }
        self.stage = [Stage::Index, Stage::Sig, Stage::HybridSig, Stage::HybridPub, Stage::Delegation, Stage::Image][which];
        if which == 5 { sb.push(b"Downloading the system image. It takes a while; the terminal keeps working."); }
        unsafe { FETCH.start(&line[..at], sb, |p, o| { let k = p.len(); if k > o.len() { return None; } o[..k].copy_from_slice(p); Some(k) }); }
        if unsafe { !FETCH.busy() } { self.stop(sb, "the download could not start"); }
    }
    fn ask(&mut self, apply: bool, sb: &mut Scrollback) -> bool {
        let paths: [&[u8]; 3] = [FILES[0], FILES[1], FILES[5]];
        let slice: &[&[u8]] = if apply { &paths } else { &paths[..2] };
        unsafe { FS.start_update(slice, sb) }
    }
    fn stop(&mut self, sb: &mut Scrollback, why: &str) {
        let mut t = [0u8; 120];
        let msg = b"update: ";
        t[..msg.len()].copy_from_slice(msg);
        let n = why.len().min(t.len() - msg.len());
        t[msg.len()..msg.len() + n].copy_from_slice(&why.as_bytes()[..n]);
        sb.push(&t[..msg.len() + n]);
        sex_pdx::serial_record!("[spindle.update.stopped] {}", why);
        self.stage = Stage::Idle;
    }
    /// Moves on when the last step finished. True when it printed something.
    pub fn step(&mut self, sb: &mut Scrollback) -> bool {
        match self.stage {
            Stage::Idle => false,
            Stage::Index | Stage::Sig | Stage::HybridSig | Stage::HybridPub | Stage::Delegation | Stage::Image => {
                if unsafe { FETCH.busy() } { return false; }
                let ok = unsafe { FETCH.result } == Some(true);
                // Hybrid artifacts (.hsig, .hpub, .delegation) are optional to fetch while
                // legacy servers transition; Files enforces them whenever a root or hybrid
                // release key is pinned.
                let optional = matches!(self.stage, Stage::HybridSig | Stage::HybridPub | Stage::Delegation);
                if !ok && !optional { self.stop(sb, "a download failed"); return true; }
                match self.stage {
                    Stage::Index => self.fetch(1, sb),
                    Stage::Sig => self.fetch(2, sb),
                    Stage::HybridSig => self.fetch(3, sb),
                    Stage::HybridPub => self.fetch(4, sb),
                    Stage::Delegation => { self.stage = Stage::Check; self.asked = false; }
                    _ => { self.stage = Stage::Apply; self.asked = false; }
                }
                true
            }
            Stage::Check | Stage::Apply => {
                if !self.asked {
                    if unsafe { FS.busy() } { return false; }
                    self.asked = self.ask(self.stage == Stage::Apply, sb);
                    if self.asked && self.stage == Stage::Apply { sb.push(b"Checking and writing the update. Don't turn the machine off."); }
                    return self.asked;
                }
                let Some(status) = (unsafe { UPDATE_STATUS }) else { return false };
                unsafe { UPDATE_STATUS = None; }
                match (self.stage, status) {
                    (Stage::Check, w::OK) => self.fetch(5, sb),
                    (Stage::Apply, w::OK) => { sex_pdx::serial_record!("[spindle.update.done]"); self.stage = Stage::Idle; }
                    _ => self.stage = Stage::Idle,
                }
                true
            }
        }
    }
}

/// The NVIDIA GPU test entry (limine.cfg; installed by OTA update images).
pub const NVIDIA_ENTRY: &[u8] = b"SexOS with NVIDIA GPU";

/// `update rollback` / `boot rollback`: safely reverts the default boot entry to the
/// previous system slot after verifying that slot's image and `sexfs` compatibility.
pub fn rollback(sb: &mut Scrollback) {
    if unsafe { UPDATE.busy() } { sb.push(b"An update is running; try again when it is done."); return; }
    sex_pdx::serial_record!("[spindle.update.rollback]");
    if !unsafe { FS.start_update(&[b"rollback"], sb) } { sb.push(b"The disk is busy; try again."); }
}

/// `boot measure`, `boot once ENTRY` (`nvidia` for the NVIDIA GPU entry) or `boot rollback`.
/// For `once`, Files points the boot menu at that entry for the next start alone;
/// it puts the usual default back as soon as it starts. Then `restart`.
pub fn boot_once(args: &[u8], sb: &mut Scrollback) {
    let trimmed = args.trim_ascii();
    if trimmed.eq_ignore_ascii_case(b"measure") {
        boot_measure(sb);
        return;
    }
    if trimmed.eq_ignore_ascii_case(b"rollback") {
        rollback(sb);
        return;
    }
    let Some(rest) = trimmed.strip_prefix(b"once") else { sb.push(b"Usage: boot measure | boot once ENTRY|nvidia | boot rollback"); return };
    let title = rest.trim_ascii();
    let title = if title.eq_ignore_ascii_case(b"nvidia") { NVIDIA_ENTRY } else { title };
    if title.is_empty() { sb.push(b"Usage: boot measure | boot once ENTRY|nvidia | boot rollback"); return; }
    if unsafe { UPDATE.busy() } { sb.push(b"An update is running; try again when it is done."); return; }
    sex_pdx::serial_record!("[spindle.boot.once] entry={}", core::str::from_utf8(title).unwrap_or("?"));
    if !unsafe { FS.start_update(&[b"once", title], sb) } { sb.push(b"The disk is busy; try again."); }
}

fn boot_measure(sb: &mut Scrollback) {
    use sex_pdx::crash_log as crash;
    let Some(mb) = crash::boot_measure() else {
        sb.push(b"Measured boot: unavailable or unverified.");
        sex_pdx::serial_record!("[spindle.boot.measure] status=unavailable");
        return;
    };
    let mut hdr = [0u8; 96];
    let mut hlen = 0usize;
    let status_lbl = mb.status.label();
    for part in [b"Measured boot: " as &[u8], status_lbl.as_bytes(), b" (modules="] {
        let take = part.len().min(hdr.len() - hlen);
        hdr[hlen..hlen + take].copy_from_slice(&part[..take]);
        hlen += take;
    }
    let mut digits = [0u8; 8];
    let mut m = mb.module_count as usize;
    let mut di = digits.len();
    loop { di -= 1; digits[di] = b'0' + (m % 10) as u8; m /= 10; if m == 0 { break; } }
    let dslice = &digits[di..];
    let take = dslice.len().min(hdr.len() - hlen);
    hdr[hlen..hlen + take].copy_from_slice(&dslice[..take]);
    hlen += take;
    if hlen < hdr.len() { hdr[hlen] = b')'; hlen += 1; }
    sb.push(&hdr[..hlen]);
    let mut push_pcr = |label: &str, bytes: &[u8; 32]| {
        let mut hex = [0u8; 64];
        let n = crash::hex_into(bytes, &mut hex);
        let mut line = [0u8; 96];
        let mut at = 0usize;
        for part in [label.as_bytes(), &hex[..n]] {
            let take = part.len().min(line.len() - at);
            line[at..at + take].copy_from_slice(&part[..take]);
            at += take;
        }
        sb.push(&line[..at]);
    };
    push_pcr("  pcr0(kernel):   ", &mb.pcr_kernel);
    push_pcr("  pcr1(modules):  ", &mb.pcr_modules);
    push_pcr("  pcr2(manifest): ", &mb.pcr_manifest);
    push_pcr("  digest:         ", &mb.digest);
    let mut dhex = [0u8; 64];
    let dn = crash::hex_into(&mb.digest, &mut dhex);
    sex_pdx::serial_record!("[spindle.boot.measure] status={} modules={} digest={}", status_lbl, mb.module_count, core::str::from_utf8(&dhex[..dn]).unwrap_or("?"));
}

/// Where `firmware nvidia` takes the pack from by default (`fetch URL /NVGSP.PAK` first).
pub const NVIDIA_PACK_PATH: &[u8] = b"/NVGSP.PAK";

/// `firmware nvidia [PATH]`: Files copies the NVIDIA GSP pack from the store onto the EFI
/// system partition (`/EFI/SEXOS/NVGSP.PAK`), where the "SexOS with NVIDIA GPU" entry loads
/// it. The pack is too big for a system slot, so updates never carry it.
pub fn firmware(args: &[u8], sb: &mut Scrollback) {
    let mut words = args.trim_ascii().splitn(2, |b| *b == b' ');
    if !words.next().is_some_and(|w| w.eq_ignore_ascii_case(b"nvidia")) { sb.push(b"Usage: firmware nvidia [PATH]  (fetch URL /NVGSP.PAK first)"); return; }
    let path = words.next().map(|p| p.trim_ascii()).filter(|p| !p.is_empty()).unwrap_or(NVIDIA_PACK_PATH);
    if unsafe { UPDATE.busy() } { sb.push(b"An update is running; try again when it is done."); return; }
    sex_pdx::serial_record!("[spindle.firmware] kind=nvidia path={}", core::str::from_utf8(path).unwrap_or("?"));
    if !unsafe { FS.start_update(&[b"espfw", path], sb) } { sb.push(b"The disk is busy; try again."); }
}
