// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Crash records: what stopped, where, and when. The kernel writes one whenever a
//! service or program faults, a service is started again or given up on, or the kernel
//! itself stops. Files keeps them in a reserved ring on disk, so the next start can show
//! what went wrong last time even on a PC with no serial port.
//!
//! One record is one 512-byte sector, the same bytes in the kernel, on the wire
//! (`SYS_CRASH_LOG`) and on disk.

/// Syscall number. `rdi` selects the operation.
pub const SYSCALL: u64 = 85;
/// rsi: index from 0; rdx: buffer of `RECORD_BYTES`. Copies the record kept at that
/// index (oldest first). Files and Spindle only.
pub const OP_READ: u64 = 0;
/// Returns how many records the kernel holds now in rsi, and the boot id in rdx.
pub const OP_STATUS: u64 = 1;
/// rdx: a record from an earlier start, read from disk. Files only: the kernel keeps it
/// beside this start's own so every reader sees one list.
pub const OP_ADOPT: u64 = 2;
/// Test builds only: Spindle asks the kernel to stop (rsi 0) or to end a service (rsi:
/// its domain id) as if it had faulted. `PROBE_BUSY` and `PROBE_HANG` may be or-ed in.
pub const OP_PROBE_FAULT: u64 = 3;
/// `OP_PROBE_FAULT`: end the service only while it holds a message it took (mid-request).
pub const PROBE_BUSY: u64 = 1 << 8;
/// `OP_PROBE_FAULT`: instead of ending it, stop the service mid-request as a driver
/// stuck on its device would be, so the kernel's hang watch has to find it.
pub const PROBE_HANG: u64 = 1 << 9;
/// The reply a caller gets, from the service's own domain, for a call the service took
/// and then ended (fault or hang) before answering: the device was reset and the
/// service started again, so the caller may send the same request again. Only services
/// that answer every call they take (Drive, USB) send it.
pub const PEER_RESTARTED: u64 = 0xFFFF_FFFF_5E57_A27D;
/// With arg0=0, the caller's legacy restart count. With a nonzero canonical
/// held Domain capability slot and reserved buf=0, a typed peer snapshot:
/// rsi=restart_count+1 (first boot epoch 1), rdx=PeerLife. No raw PD query.
pub const OP_RESTARTS: u64 = 4;
/// A cap-scoped peer snapshot returns a nonzero epoch and one known state. It is
/// an admission observation, not a lease: bracket work with matching snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum PeerLife { Live=1, Starting=2, Ending=3, Exited=4, Dead=5, GaveUp=6, FaultBlocked=7 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerState { pub epoch:u64, pub life:PeerLife }
impl PeerState {
    pub fn decode(epoch:u64,life:u64)->Result<Self,u64>{
        if epoch==0{return Err(INVALID)}
        let life=match life{1=>PeerLife::Live,2=>PeerLife::Starting,3=>PeerLife::Ending,
            4=>PeerLife::Exited,5=>PeerLife::Dead,6=>PeerLife::GaveUp,7=>PeerLife::FaultBlocked,_=>return Err(INVALID)};
        Ok(Self{epoch,life})
    }
    pub const fn live(self)->bool{matches!(self.life,PeerLife::Live)}
}


/// rsi: a page-aligned address in the calling service's own BOOT image; rdx: 1..=4
/// pages. Restarts leave those pages as the last run wrote them instead of putting
/// BOOT's copy back, so a service can carry its session into its next run.
pub const OP_KEEP: u64 = 5;
/// rsi: byte offset; rdx: buffer of `LOG_CHUNK` bytes. Copies the boot log's first part
/// (everything logged until the kernel's 256 KiB head buffer filled) from that offset.
/// Returns bytes copied in rsi and the head's length so far in rdx. Files, Shell and
/// Spindle only: on a PC with no serial port this is how the hardware report is read.
pub const OP_LOG_HEAD: u64 = 6;
pub const LOG_CHUNK: usize = 1024;
/// rsi: absolute byte position in the log (bytes logged since boot); rdx: buffer of
/// `LOG_CHUNK` bytes. Copies the log from there: the kernel holds its newest 1 MiB, so
/// lines logged after the head filled can still be read. Returns bytes copied in rsi
/// (0 for a position no longer held, or a log busy this instant) and bytes logged so far
/// in rdx (0 when busy). Same readers as `OP_LOG_HEAD`.
pub const OP_LOG_TAIL: u64 = 7;
/// How much of the newest log the kernel holds for `OP_LOG_TAIL`.
pub const LOG_TAIL_BYTES: usize = 1024 * 1024;
/// Live userspace server hot-swap: rsi = target_pd, rdx = elf_ptr, r10 = elf_len.
/// Spindle or Shell only. Replaces a captured restartable server's ELF in place and
/// restarts it cleanly. Returns new entry point in rsi on `OK`.
pub const OP_HOTSWAP: u64 = 8;
/// One part of a hot-swap image, gathered by the kernel: rsi = target_pd, rdx = bytes,
/// r10 = length, r8 = offset (0 starts a new image). `OP_HOTSWAP` with r10 = 0 swaps in
/// what was gathered, so the caller never holds the whole image.
pub const OP_HOTSWAP_PART: u64 = 9;
/// Maximum ELF size accepted by `OP_HOTSWAP` (8 MiB, within a server's 16 MiB slot).
pub const HOTSWAP_MAX_BYTES: usize = 8 * 1024 * 1024;

/// The kernel's message to Files (caller 0) when it holds a record Files has not seen.
pub const OP_NOTICE: u64 = 0x0C5A_0001;

pub const OK: u64 = 0;
pub const DENIED: u64 = 1;
pub const NOT_FOUND: u64 = 2;
pub const INVALID: u64 = 3;
/// `OP_ADOPT`: the kernel keeps room for this start's records and takes no more history.
pub const FULL: u64 = 4;
/// A peer restart snapshot is contended; never substitute epoch zero.
pub const RETRY: u64 = 5;

pub const RECORD_BYTES: usize = 512;
pub const MAGIC: [u8; 8] = *b"SEXCRSH1";
/// How many records the kernel keeps for this start, adopted ones included.
pub const KERNEL_CAPACITY: usize = 64;

/// The disk ring: one record per sector in the fixed area before the program store,
/// in sectors no other owner uses (see `crate::DISKFS_*`, `SPINDLE_HISTORY_*`).
pub const DISK_BASE_LBA: u64 = 64;
pub const DISK_SECTORS: u64 = 64;
const _: () = {
    // Past the old SexFS v0 metadata (0..=47), before the first DiskFS proof sectors (128).
    assert!(DISK_BASE_LBA > crate::SEXFS_V0_META_END_LBA);
    assert!(DISK_BASE_LBA + DISK_SECTORS <= crate::SEXDRIVE_AP4_MULTI_BASE_LBA);
    assert!(DISK_BASE_LBA + DISK_SECTORS <= crate::program_store::DIRECTORY_LBA);
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Kind {
    /// The kernel stopped (a panic or a fault in kernel code).
    KernelStop = 1,
    /// A BOOT service faulted.
    ServiceFault = 2,
    /// A program faulted.
    ProgramFault = 3,
    /// A service was started again after it ended.
    ServiceRestart = 4,
    /// A service kept ending and was left down.
    ServiceGaveUp = 5,
}
impl Kind {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v { 1 => Self::KernelStop, 2 => Self::ServiceFault, 3 => Self::ProgramFault,
            4 => Self::ServiceRestart, 5 => Self::ServiceGaveUp, _ => return None })
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::KernelStop => "kernel stopped",
            Self::ServiceFault => "service fault",
            Self::ProgramFault => "program fault",
            Self::ServiceRestart => "service restarted",
            Self::ServiceGaveUp => "service left down",
        }
    }
}

/// The BOOT services by domain id (1-based), as BOOT spawns them.
pub const SERVICE_NAMES: [&str; 15] = ["Display", "Drive", "Shell", "Input", "USB", "Bar", "Linen",
    "Store", "Quil", "Bell", "Files", "Spindle", "Network", "Pager", "Browser"];
/// Optional BOOT services spawned at protection domains `50..=55`.
pub const OPTIONAL_SERVICE_NAMES: [&str; 6] = [
    "sexacpi", "denim", "cufflinks", "sexgpu-nv", "saddle", "sexuvc",
];
pub fn domain_name(pd: u32) -> &'static str {
    match pd {
        1..=15 => SERVICE_NAMES[pd as usize - 1],
        50..=55 => OPTIONAL_SERVICE_NAMES[pd as usize - 50],
        _ => "program",
    }
}
/// Looks up a BOOT service PD (`1..=15` or `50..=55`) by name or short alias.
pub fn service_pd(name: &str) -> Option<u32> {
    if let Some(i) = SERVICE_NAMES.iter().position(|n| n.eq_ignore_ascii_case(name)) {
        return Some(i as u32 + 1);
    }
    if let Some(i) = OPTIONAL_SERVICE_NAMES.iter().position(|n| n.eq_ignore_ascii_case(name)) {
        return Some(i as u32 + 50);
    }
    server_pd_by_name(name)
}

/// Field offsets in a record.
mod at {
    pub const MAGIC: usize = 0;
    pub const BOOT: usize = 8;
    pub const SEQ: usize = 16;
    pub const KIND: usize = 20;
    pub const FLAGS: usize = 21;
    pub const PD: usize = 24;
    pub const VECTOR: usize = 28;
    pub const RIP: usize = 32;
    pub const ADDR: usize = 40;
    pub const ERROR: usize = 48;
    pub const UPTIME_MS: usize = 56;
    pub const STORE_INDEX: usize = 64;
    pub const NAME: usize = 72;
    pub const MESSAGE_LEN: usize = 88;
    pub const MESSAGE: usize = 90;
    pub const CHECKSUM: usize = 504;
}
pub const NAME_BYTES: usize = 16;
pub const MESSAGE_BYTES: usize = at::CHECKSUM - at::MESSAGE;
/// Flag: the record came from an earlier start (adopted from disk or kept in memory
/// across a restart).
pub const FLAG_EARLIER: u8 = 1;

#[derive(Clone, Copy)]
pub struct Record {
    pub boot: u64,
    pub seq: u32,
    pub kind: Kind,
    pub flags: u8,
    pub pd: u32,
    pub vector: u32,
    pub rip: u64,
    pub addr: u64,
    pub error: u64,
    pub uptime_ms: u64,
    /// Files numbers records as it writes them, so the ring's newest is plain to see.
    pub store_index: u64,
    pub name: [u8; NAME_BYTES],
    pub message_len: u16,
    pub message: [u8; MESSAGE_BYTES],
}

fn put(out: &mut [u8], at: usize, v: &[u8]) { out[at..at + v.len()].copy_from_slice(v); }
fn u32_at(b: &[u8], at: usize) -> u32 { u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) }
fn u64_at(b: &[u8], at: usize) -> u64 { u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) }

impl Record {
    pub const fn empty(kind: Kind) -> Self {
        Self { boot: 0, seq: 0, kind, flags: 0, pd: 0, vector: 0, rip: 0, addr: 0, error: 0, uptime_ms: 0,
            store_index: 0, name: [0; NAME_BYTES], message_len: 0, message: [0; MESSAGE_BYTES] }
    }
    pub fn set_name(&mut self, name: &str) {
        let n = name.len().min(NAME_BYTES);
        self.name = [0; NAME_BYTES];
        self.name[..n].copy_from_slice(&name.as_bytes()[..n]);
    }
    pub fn name(&self) -> &[u8] {
        let n = self.name.iter().position(|&b| b == 0).unwrap_or(NAME_BYTES);
        &self.name[..n]
    }
    pub fn message(&self) -> &[u8] { &self.message[..(self.message_len as usize).min(MESSAGE_BYTES)] }
    /// Appends what fits; printable ASCII and newlines only, so any reader can show it.
    pub fn push_message(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.message_len as usize >= MESSAGE_BYTES { return; }
            let b = if b == b'\n' || (0x20..0x7f).contains(&b) { b } else { b'?' };
            self.message[self.message_len as usize] = b;
            self.message_len += 1;
        }
    }
    pub fn encode(&self, out: &mut [u8; RECORD_BYTES]) {
        *out = [0; RECORD_BYTES];
        put(out, at::MAGIC, &MAGIC);
        put(out, at::BOOT, &self.boot.to_le_bytes());
        put(out, at::SEQ, &self.seq.to_le_bytes());
        out[at::KIND] = self.kind as u8;
        out[at::FLAGS] = self.flags;
        put(out, at::PD, &self.pd.to_le_bytes());
        put(out, at::VECTOR, &self.vector.to_le_bytes());
        put(out, at::RIP, &self.rip.to_le_bytes());
        put(out, at::ADDR, &self.addr.to_le_bytes());
        put(out, at::ERROR, &self.error.to_le_bytes());
        put(out, at::UPTIME_MS, &self.uptime_ms.to_le_bytes());
        put(out, at::STORE_INDEX, &self.store_index.to_le_bytes());
        put(out, at::NAME, &self.name);
        let len = (self.message_len as usize).min(MESSAGE_BYTES);
        put(out, at::MESSAGE_LEN, &(len as u16).to_le_bytes());
        put(out, at::MESSAGE, &self.message[..len]);
        let sum = fnv64(&out[..at::CHECKSUM]);
        put(out, at::CHECKSUM, &sum.to_le_bytes());
    }
    /// A record whose magic, kind, length and checksum all hold; anything else is not one.
    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < RECORD_BYTES || b[..8] != MAGIC { return None; }
        if u64_at(b, at::CHECKSUM) != fnv64(&b[..at::CHECKSUM]) { return None; }
        let kind = Kind::from_u8(b[at::KIND])?;
        let len = u16::from_le_bytes([b[at::MESSAGE_LEN], b[at::MESSAGE_LEN + 1]]) as usize;
        if len > MESSAGE_BYTES { return None; }
        let mut r = Self::empty(kind);
        r.boot = u64_at(b, at::BOOT);
        r.seq = u32_at(b, at::SEQ);
        r.flags = b[at::FLAGS];
        r.pd = u32_at(b, at::PD);
        r.vector = u32_at(b, at::VECTOR);
        r.rip = u64_at(b, at::RIP);
        r.addr = u64_at(b, at::ADDR);
        r.error = u64_at(b, at::ERROR);
        r.uptime_ms = u64_at(b, at::UPTIME_MS);
        r.store_index = u64_at(b, at::STORE_INDEX);
        r.name.copy_from_slice(&b[at::NAME..at::NAME + NAME_BYTES]);
        r.message_len = len as u16;
        r.message[..len].copy_from_slice(&b[at::MESSAGE..at::MESSAGE + len]);
        Some(r)
    }
    /// The same event, wherever it was copied: one start's own sequence number.
    pub fn same_event(&self, other: &Self) -> bool { self.boot == other.boot && self.seq == other.seq }
}

/// `SYS_CRASH_LOG`: returns (status, rsi, rdx).
#[cfg(target_arch = "x86_64")]
pub fn call(op: u64, arg: u64, buf: u64) -> (u64, u64, u64) {
    let (status, rsi, rdx): (u64, u64, u64);
    unsafe {
        core::arch::asm!("syscall",
            inlateout("rax") SYSCALL => status, inlateout("rdi") op => _,
            inlateout("rsi") arg => rsi, inlateout("rdx") buf => rdx,
            out("rcx") _, out("r11") _, out("r10") _, out("r8") _, options(nostack));
    }
    (status, rsi, rdx)
}
/// How many times this service has been started again; 0 on its first run.
#[cfg(target_arch = "x86_64")]
pub fn restarts() -> u64 {
    match call(OP_RESTARTS, 0, 0) { (OK, n, _) => n, _ => 0 }
}
/// Checked incarnation for authority-sensitive service protocols. Unlike the
/// legacy presentation helper, a failed query never becomes first-boot epoch1.
#[cfg(target_arch = "x86_64")]
pub fn self_epoch() -> Result<u64,u64> {
    let (status,count,_)=call(OP_RESTARTS,0,0);
    if status!=OK{return Err(status)}
    count.checked_add(1).ok_or(INVALID)
}
/// Keep `pages` pages from `va` across this service's restarts (see `OP_KEEP`).
#[cfg(target_arch = "x86_64")]
pub fn keep(va: u64, pages: u64) -> bool { call(OP_KEEP, va, pages).0 == OK }
/// How many records the kernel holds, and this start's boot id.
#[cfg(target_arch = "x86_64")]
pub fn status() -> Option<(usize, u64)> {
    match call(OP_STATUS, 0, 0) { (OK, n, boot) => Some((n as usize, boot)), _ => None }
}
/// The boot log's head from `offset`: (bytes copied into `buf`, head length so far).
#[cfg(target_arch = "x86_64")]
pub fn log_head(offset: usize, buf: &mut [u8; LOG_CHUNK]) -> Option<(usize, usize)> {
    match call(OP_LOG_HEAD, offset as u64, buf.as_mut_ptr() as u64) { (OK, n, total) => Some((n as usize, total as usize)), _ => None }
}
/// The log from absolute position `at`: (bytes copied into `buf`, bytes logged so far).
#[cfg(target_arch = "x86_64")]
pub fn log_at(at: usize, buf: &mut [u8; LOG_CHUNK]) -> Option<(usize, usize)> {
    match call(OP_LOG_TAIL, at as u64, buf.as_mut_ptr() as u64) { (OK, n, written) => Some((n as usize, written as usize)), _ => None }
}
/// The kernel's record at `index`, oldest first.
#[cfg(target_arch = "x86_64")]
pub fn read(index: usize) -> Option<Record> {
    let mut buf = [0u8; RECORD_BYTES];
    match call(OP_READ, index as u64, buf.as_mut_ptr() as u64) { (OK, _, _) => Record::decode(&buf), _ => None }
}

/// Where Files writes the next record: after the ring's newest, or the first sector of an
/// empty ring. `slots` holds each sector's `store_index`, `None` for no record.
pub fn next_disk_slot(slots: &[Option<u64>]) -> (usize, u64) {
    let newest = slots.iter().enumerate().filter_map(|(i, s)| s.map(|v| (v, i))).max();
    match newest {
        Some((index, slot)) => ((slot + 1) % slots.len().max(1), index + 1),
        None => (0, 1),
    }
}

/// State of a restartable peer named only by a held Domain route. Slot 0 remains
/// the legacy self-count operation and is deliberately refused by this wrapper.
#[cfg(target_arch="x86_64")]
pub fn peer_state(slot:u64)->Result<PeerState,u64>{
    if slot==0{return Err(INVALID)}
    let (status,epoch,life)=call(OP_RESTARTS,slot,0);
    if status!=OK{return Err(status)}
    PeerState::decode(epoch,life)
}
#[cfg(not(target_arch="x86_64"))]
pub fn peer_state(_slot:u64)->Result<PeerState,u64>{ Err(INVALID) }

/// 64-bit FNV-1a offset basis.
pub const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Incremental 64-bit FNV-1a update over `bytes`.
pub fn fnv64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// 64-bit FNV-1a checksum used for crash records and tether binary frames.
pub fn fnv64(bytes: &[u8]) -> u64 { fnv64_update(FNV64_OFFSET, bytes) }

/// Maps a server name (canonical or short alias) to its BOOT protection domain ID.
pub fn server_pd_by_name(name: &str) -> Option<u32> {
    match name {
        "sexdisplay" | "display" => Some(1),
        "sexdrive" | "drive" => Some(2),
        "silk-shell" | "shell" => Some(3),
        "sexinput" | "input" => Some(4),
        "sexusb" | "usb" => Some(5),
        "sexbell" | "bell" => Some(10),
        "sexfiles" | "files" => Some(11),
        "sexnet" | "net" | "network" => Some(13),
        "sexacpi" | "acpi" => Some(50),
        "denim" => Some(51),
        "cufflinks" => Some(52),
        "sexgpu-nv" | "sexgpu" | "gpu" => Some(53),
        "saddle" => Some(54),
        "sexuvc" | "uvc" => Some(55),
        _ => None,
    }
}

/// Parsed `SEXOS-HOTSWAP <server_name> <size> <fnv64_hex>` tether upload header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotswapHeader<'a> {
    pub name: &'a str,
    pub pd: Option<u32>,
    pub size: usize,
    pub fnv: u64,
}

/// Parses `SEXOS-HOTSWAP <server_name> <size> <fnv64_hex>` (without trailing newline).
pub fn parse_hotswap_header(line: &str) -> Option<HotswapHeader<'_>> {
    let mut parts = line.split_ascii_whitespace();
    if parts.next()? != "SEXOS-HOTSWAP" { return None; }
    let name = parts.next()?;
    let size: usize = parts.next()?.parse().ok()?;
    let hex = parts.next()?;
    if parts.next().is_some() || size == 0 || size > HOTSWAP_MAX_BYTES || hex.is_empty() || hex.len() > 16 { return None; }
    let fnv = u64::from_str_radix(hex, 16).ok()?;
    Some(HotswapHeader { name, pd: server_pd_by_name(name), size, fnv })
}

/// Maximum file size accepted by `SEXOS-PUSHFILE` (16 MiB, streamed directly to `sexfiles`).
pub const PUSHFILE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum remote path length in bytes for `SEXOS-PUSHFILE`.
pub const PUSHFILE_MAX_PATH: usize = 240;

/// Parsed `SEXOS-PUSHFILE <remote_path> <size> <fnv64_hex>` tether file upload header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushfileHeader<'a> {
    pub path: &'a str,
    pub size: usize,
    pub fnv: u64,
}

/// Parses `SEXOS-PUSHFILE <remote_path> <size> <fnv64_hex>` (without trailing newline).
pub fn parse_pushfile_header(line: &str) -> Option<PushfileHeader<'_>> {
    let mut parts = line.split_ascii_whitespace();
    if parts.next()? != "SEXOS-PUSHFILE" { return None; }
    let path = parts.next()?;
    let size: usize = parts.next()?.parse().ok()?;
    let hex = parts.next()?;
    if parts.next().is_some()
        || path.is_empty()
        || path.len() > PUSHFILE_MAX_PATH
        || path.bytes().any(|b| b < 0x21 || b == 0x7f)
        || size > PUSHFILE_MAX_BYTES
        || hex.is_empty()
        || hex.len() > 16
    {
        return None;
    }
    let fnv = u64::from_str_radix(hex, 16).ok()?;
    Some(PushfileHeader { path, size, fnv })
}

/// Live userspace server hot-swap: replaces the ELF image of restartable server `pd`
/// and restarts it in place. Returns the new entry point on success.
#[cfg(target_arch = "x86_64")]
pub fn hotswap_server(pd: u32, elf: &[u8]) -> Result<u64, u64> {
    let (status, entry, _): (u64, u64, u64);
    unsafe {
        core::arch::asm!("syscall",
            inlateout("rax") SYSCALL => status,
            inlateout("rdi") OP_HOTSWAP => _,
            inlateout("rsi") pd as u64 => entry,
            inlateout("rdx") elf.as_ptr() as u64 => _,
            inlateout("r10") elf.len() as u64 => _,
            out("rcx") _, out("r11") _, out("r8") _, options(nostack));
    }
    if status == OK { Ok(entry) } else { Err(status) }
}

/// One part of a hot-swap image for `pd`, at byte `at` (0 starts a new image). The kernel
/// gathers the parts; `hotswap_server(pd, &[])` then swaps the gathered image in.
#[cfg(target_arch = "x86_64")]
pub fn hotswap_part(pd: u32, at: usize, bytes: &[u8]) -> Result<(), u64> {
    let status: u64;
    unsafe {
        core::arch::asm!("syscall",
            inlateout("rax") SYSCALL => status,
            inlateout("rdi") OP_HOTSWAP_PART => _,
            inlateout("rsi") pd as u64 => _,
            inlateout("rdx") bytes.as_ptr() as u64 => _,
            inlateout("r10") bytes.len() as u64 => _,
            inlateout("r8") at as u64 => _,
            out("rcx") _, out("r11") _, options(nostack));
    }
    if status == OK { Ok(()) } else { Err(status) }
}

#[cfg(test)]
mod pushfile_tests {
    use super::*;

    #[test]
    fn fnv64_incremental_matches_oneshot() {
        assert_eq!(fnv64(b""), FNV64_OFFSET);
        assert_eq!(fnv64(b"foobar"), 0x8594_4171_f739_67e8);
        let h = fnv64_update(FNV64_OFFSET, b"foo");
        let h = fnv64_update(h, b"bar");
        assert_eq!(h, fnv64(b"foobar"));
    }

    #[test]
    fn parse_pushfile_header_valid_and_invalid() {
        let h = parse_pushfile_header("SEXOS-PUSHFILE /media/Ventoy/moss.wav 750123 0123456789abcdef").unwrap();
        assert_eq!(h.path, "/media/Ventoy/moss.wav");
        assert_eq!(h.size, 750123);
        assert_eq!(h.fnv, 0x0123_4567_89ab_cdef);

        let empty = parse_pushfile_header("SEXOS-PUSHFILE /tmp/empty.bin 0 cbf29ce484222325").unwrap();
        assert_eq!(empty.size, 0);

        assert!(parse_pushfile_header("SEXOS-HOTSWAP sexbell 100 abcd").is_none());
        assert!(parse_pushfile_header("SEXOS-PUSHFILE /a 100 abcd extra").is_none());
        assert!(parse_pushfile_header("SEXOS-PUSHFILE /a 16777217 abcd").is_none());
        assert!(parse_pushfile_header("SEXOS-PUSHFILE /a 10 nothex").is_none());
        assert!(parse_pushfile_header("SEXOS-PUSHFILE /a\x01b 10 abcd").is_none());
    }

    #[test]
    fn service_names_cover_pds_1_to_15_and_50_to_55() {
        assert_eq!(domain_name(1), "Display");
        assert_eq!(domain_name(15), "Browser");
        assert_eq!(domain_name(50), "sexacpi");
        assert_eq!(domain_name(51), "denim");
        assert_eq!(domain_name(52), "cufflinks");
        assert_eq!(domain_name(53), "sexgpu-nv");
        assert_eq!(domain_name(54), "saddle");
        assert_eq!(domain_name(55), "sexuvc");
        assert_eq!(domain_name(41), "program");
        assert_eq!(service_pd("sexacpi"), Some(50));
        assert_eq!(service_pd("SADDLE"), Some(54));
        assert_eq!(service_pd("sexuvc"), Some(55));
        assert_eq!(service_pd("network"), Some(13));
    }
}


/// Wire/text format identifier for opt-in privacy-bounded crash bundles.
pub const TELEMETRY_FORMAT: &str = "sexos.crash_bundle/v1";
/// Strict upper bound on any scrubbed crash bundle payload (bytes).
pub const TELEMETRY_MAX_BYTES: usize = 4096;
/// Maximum number of crash records included in one exported bundle.
pub const TELEMETRY_MAX_RECORDS: usize = 8;
/// Default setting value for `sex_config::id::TELEMETRY_OPT_IN` (strictly OFF).
pub const TELEMETRY_CONSENT_OFF: i32 = 0;

/// Fail-closed consent check matching `sex_config::id::TELEMETRY_OPT_IN` (`1` = opted in).
pub const fn telemetry_allowed(opt_in_setting: i32) -> bool { opt_in_setting == 1 }

/// Errors returned by [`format_telemetry_bundle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TelemetryBundleError {
    /// Telemetry consent is off (or not explicitly `1`). Zero bytes are written.
    ConsentDenied,
    /// Output buffer is too small to hold a bundle header.
    BufferTooSmall,
}

/// Build/runtime metadata included in an opt-in crash bundle (no device or boot ID).
pub struct TelemetryContext<'a> {
    pub os_version: &'a str,
    pub target_arch: &'a str,
    pub crate_versions: &'a [(&'a str, &'a str)],
}

const REDACTED: &str = "<redacted>";
const REDACTED_EMAIL: &str = "<redacted-email>";
const REDACTED_IP: &str = "<redacted-ip>";
const REDACTED_MAC: &str = "<redacted-mac>";
const REDACTED_UUID: &str = "<redacted-uuid>";
const REDACTED_KEY: &str = "<redacted-private-key>";

const SECRET_KEYS: &[&str] = &[
    "access_token", "refresh_token", "auth_token", "id_token", "api_key", "apikey",
    "client_secret", "private_key", "set_cookie", "authorization", "passphrase",
    "passkey", "password", "passwd", "credentials", "credential", "machine_id",
    "session_id", "sessionid", "cookie", "secret", "token", "psk", "ssid",
    "serial", "uuid",
];

/// Suffixes that match prefixed names such as `wifi_password`, `wpa_passphrase`,
/// `wpa_psk`, `x-api-key`, `db_passwd`, `auth-token`, or `device_machine_id`.
const SECRET_SUFFIXES: &[&str] = &[
    "access_token", "refresh_token", "auth_token", "id_token", "api_key", "apikey",
    "client_secret", "private_key", "set_cookie", "authorization", "passphrase",
    "passkey", "password", "passwd", "credentials", "credential", "machine_id",
    "session_id", "sessionid", "cookie", "secret", "token", "psk", "ssid",
    "serial", "uuid",
];

const TOKEN_PREFIXES: &[(&str, usize)] = &[
    ("github_pat_", 12),
    ("ghp_", 12),
    ("gho_", 12),
    ("ghu_", 12),
    ("ghs_", 12),
    ("ghr_", 12),
    ("xoxb-", 12),
    ("xoxp-", 12),
    ("AIza", 12),
    ("AKIA", 12),
    ("ASIA", 12),
    ("sk-", 16),
];

struct ScrubOut<'a> {
    buf: &'a mut [u8],
    len: usize,
    cap: usize,
}

impl<'a> ScrubOut<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        let cap = buf.len().min(TELEMETRY_MAX_BYTES);
        Self { buf, len: 0, cap }
    }
    fn push_bytes(&mut self, bytes: &[u8]) {
        let take = bytes.len().min(self.cap.saturating_sub(self.len));
        self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
        self.len += take;
    }
    fn push_str(&mut self, s: &str) {
        let rem = self.cap.saturating_sub(self.len);
        if s.len() <= rem {
            self.push_bytes(s.as_bytes());
            return;
        }
        let mut end = rem;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        self.push_bytes(&s.as_bytes()[..end]);
    }
}

fn is_ident_char(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b == b'-' }
fn is_token_char(b: u8) -> bool { b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+' | b'/' | b'=') }
fn is_b64url_char(b: u8) -> bool { b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-') }
fn is_email_local_char(b: u8) -> bool { b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-') }
fn is_path_boundary_left(prev: Option<u8>) -> bool {
    match prev {
        None => true,
        Some(b) => matches!(
            b,
            b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b'`' | b'(' | b'[' | b'{' | b':' | b'=' | b',' | b';' | b'<'
        ),
    }
}
fn starts_with_ci(hay: &[u8], needle: &[u8]) -> bool {
    hay.len() >= needle.len() && hay[..needle.len()].eq_ignore_ascii_case(needle)
}
fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() { return None; }
    (0..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}
fn is_value_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b',' | b';' | b'&' | b'}' | b')' | b']' | b'"' | b'\'')
}
fn advance_utf8_char(input: &str, idx: usize) -> usize {
    if idx >= input.len() { return input.len(); }
    match input[idx..].chars().next() {
        Some(ch) => idx + ch.len_utf8(),
        None => input.len(),
    }
}
fn norm_key_byte(b: u8) -> u8 {
    if b == b'-' { b'_' } else { b.to_ascii_lowercase() }
}
fn key_eq_norm(key: &[u8], pat: &str) -> bool {
    let pb = pat.as_bytes();
    key.len() == pb.len() && key.iter().zip(pb.iter()).all(|(&a, &b)| norm_key_byte(a) == b)
}
fn key_ends_with_norm(key: &[u8], pat: &str) -> bool {
    let pb = pat.as_bytes();
    if key.len() <= pb.len() { return false; }
    let split = key.len() - pb.len();
    norm_key_byte(key[split - 1]) == b'_'
        && key[split..].iter().zip(pb.iter()).all(|(&a, &b)| norm_key_byte(a) == b)
}
fn is_secret_key(key: &[u8]) -> bool {
    SECRET_KEYS.iter().any(|&pat| key_eq_norm(key, pat))
        || SECRET_SUFFIXES.iter().any(|&pat| key_ends_with_norm(key, pat))
}
fn is_cookie_key(key: &[u8]) -> bool {
    key_eq_norm(key, "cookie")
        || key_eq_norm(key, "set_cookie")
        || key_ends_with_norm(key, "cookie")
}

/// Returns `(prefix_slice_end, redact_end)` so drive letters and slash styles stay intact.
fn match_home_path(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if !is_path_boundary_left(prev) { return None; }
    let rest = &bytes[i..];
    let (prefix_len, sep, is_win) = if rest.starts_with(b"/home/") {
        (6, b'/', false)
    } else if rest.starts_with(b"/Users/") {
        (7, b'/', false)
    } else if rest.starts_with(b"/media/") {
        (7, b'/', false)
    } else if rest.len() >= 9
        && rest[0].is_ascii_alphabetic()
        && rest[1] == b':'
        && matches!(rest[2], b'\\' | b'/')
        && rest[3..8].eq_ignore_ascii_case(b"users")
        && rest[8] == rest[2]
    {
        (9, rest[2], true)
    } else {
        return None;
    };
    let after = &rest[prefix_len..];
    if after.is_empty() { return None; }
    // Allow multi-word usernames inside quotes or Windows paths followed by a backslash/slash.
    if is_win || matches!(prev, Some(b'"' | b'\'')) {
        if let Some(next_sep) = after.iter().position(|&b| b == sep || b == b'/' || b == b'\\') {
            let seg = &after[..next_sep];
            let valid = !seg.is_empty()
                && !seg.iter().any(|&b| matches!(b, b'\n' | b'\r' | b'"' | b'\'' | b'`' | b'=' | b';'));
            if valid {
                return Some((i + prefix_len, i + prefix_len + next_sep));
            }
        }
    }
    let mut end = 0;
    while end < after.len()
        && after[end] != sep
        && after[end] != b'/'
        && after[end] != b'\\'
        && !after[end].is_ascii_whitespace()
        && !matches!(after[end], b'"' | b'\'' | b'`' | b')' | b']' | b',' | b';' | b':')
    {
        end += 1;
    }
    if end == 0 { return None; }
    Some((i + prefix_len, i + prefix_len + end))
}

fn match_pem_block(bytes: &[u8], i: usize) -> Option<usize> {
    let rest = &bytes[i..];
    if !rest.starts_with(b"-----BEGIN ") { return None; }
    let line_end = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
    let header = &rest[..line_end];
    let end_marker: &[u8] = if find_subslice(header, b"PRIVATE KEY-----").is_some() {
        b"PRIVATE KEY-----"
    } else if find_subslice(header, b"PGP PRIVATE KEY BLOCK-----").is_some() {
        b"PGP PRIVATE KEY BLOCK-----"
    } else {
        return None;
    };
    let after_header = &rest[line_end..];
    let mut search_from = 0;
    while let Some(rel) = find_subslice(&after_header[search_from..], b"-----END ") {
        let abs = search_from + rel;
        let tail = &after_header[abs..];
        let tail_end = tail.iter().position(|&b| b == b'\n').unwrap_or(tail.len());
        if find_subslice(&tail[..tail_end], end_marker).is_some() {
            // Preserve the trailing newline and everything after the END line.
            return Some(i + line_end + abs + tail_end);
        }
        search_from = abs + 9;
    }
    // Truncated PEM: never swallow a subsequent `record seq=` boundary line.
    if let Some(rec_off) = find_subslice(after_header, b"\nrecord seq=") {
        return Some(i + line_end + rec_off);
    }
    Some(bytes.len())
}

fn match_url_userinfo(bytes: &[u8], i: usize) -> Option<usize> {
    let rest = &bytes[i..];
    if !rest.starts_with(b"://") { return None; }
    let body = &rest[3..];
    let limit = body
        .iter()
        .position(|&b| b.is_ascii_whitespace() || matches!(b, b'/' | b'?' | b'#' | b'"' | b'\''))
        .unwrap_or(body.len());
    let at = body[..limit].iter().position(|&b| b == b'@')?;
    if at == 0 { return None; }
    Some(i + 3 + at)
}

fn is_diagnostic_line_start(line: &[u8]) -> bool {
    let t = line.trim_ascii_start();
    t.is_empty()
        || t.starts_with(b"record ")
        || t.starts_with(b"rip=")
        || t.starts_with(b"addr=")
        || t.starts_with(b"vector=")
        || t.starts_with(b"error=")
        || t.starts_with(b"seq=")
        || t.starts_with(b"pd=")
        || t.starts_with(b"uptime_ms=")
        || t.starts_with(b"-----")
}

/// Returns `(value_start, is_cookie)` for secret key-value assignments (including
/// underscore/hyphen-prefixed keys, JSON-quoted keys, and multiline `key:\nsecret`).
fn match_secret_kv(bytes: &[u8], i: usize) -> Option<(usize, bool)> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(is_ident_char) { return None; }
    let rest = &bytes[i..];
    let mut key_len = 0;
    while key_len < rest.len() && is_ident_char(rest[key_len]) {
        key_len += 1;
    }
    if key_len == 0 { return None; }
    let key = &rest[..key_len];
    if !is_secret_key(key) { return None; }
    let mut p = key_len;
    if prev == Some(b'"') && p < rest.len() && rest[p] == b'"' { p += 1; }
    else if prev == Some(b'\'') && p < rest.len() && rest[p] == b'\'' { p += 1; }
    while p < rest.len() && matches!(rest[p], b' ' | b'\t') { p += 1; }
    if p >= rest.len() || !matches!(rest[p], b'=' | b':') { return None; }
    let sep = rest[p];
    p += 1;
    while p < rest.len() && matches!(rest[p], b' ' | b'\t') { p += 1; }
    // Handle multiline `password:\nsecret` while keeping diagnostic labels intact.
    if sep == b':' && p < rest.len() && matches!(rest[p], b'\r' | b'\n') {
        let mut q = p;
        if rest[q] == b'\r' { q += 1; }
        if q < rest.len() && rest[q] == b'\n' { q += 1; }
        while q < rest.len() && matches!(rest[q], b' ' | b'\t') { q += 1; }
        let line_end = rest[q..].iter().position(|&b| matches!(b, b'\r' | b'\n')).map_or(rest.len(), |n| q + n);
        if is_diagnostic_line_start(&rest[q..line_end]) {
            return None;
        }
        p = q;
    }
    Some((i + p, is_cookie_key(key)))
}

fn skip_secret_value(input: &str, start: usize, is_cookie: bool) -> (usize, usize) {
    let bytes = input.as_bytes();
    let rest = &bytes[start..];
    if rest.is_empty() { return (start, start); }
    if rest[0] == b'"' || rest[0] == b'\'' {
        let q = rest[0];
        let mut inner = 1;
        if starts_with_ci(&rest[1..], b"bearer ") { inner = 8; }
        else if starts_with_ci(&rest[1..], b"basic ") { inner = 7; }
        let mut p = start + inner;
        while p < bytes.len() {
            if bytes[p] == b'\\' && p + 1 < bytes.len() {
                p = advance_utf8_char(input, p + 1);
                continue;
            }
            if bytes[p] == q || bytes[p] == b'\n' || bytes[p] == b'\r' { break; }
            p = advance_utf8_char(input, p);
        }
        return (start + inner, p);
    }
    if is_cookie {
        // Multi-entry Cookie / Set-Cookie headers run until newline, not `;`.
        let mut p = start;
        while p < bytes.len() && !matches!(bytes[p], b'\n' | b'\r') {
            p = advance_utf8_char(input, p);
        }
        return (start, p);
    }
    let mut val_start = 0;
    if starts_with_ci(rest, b"bearer ") { val_start = 7; }
    else if starts_with_ci(rest, b"basic ") { val_start = 6; }
    let mut p = start + val_start;
    while p < bytes.len() && !is_value_delim(bytes[p]) {
        p = advance_utf8_char(input, p);
    }
    (start + val_start, p)
}

fn match_auth_scheme(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(is_ident_char) { return None; }
    let rest = &bytes[i..];
    let prefix_len = if starts_with_ci(rest, b"bearer ") {
        7
    } else if starts_with_ci(rest, b"basic ") {
        6
    } else {
        return None;
    };
    let mut p = prefix_len;
    while p < rest.len() && !is_value_delim(rest[p]) { p += 1; }
    if p - prefix_len < 4 { return None; }
    Some((i + prefix_len, i + p))
}

fn match_jwt(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(|b| is_b64url_char(b) || b == b'.') { return None; }
    let rest = &bytes[i..];
    if !rest.starts_with(b"eyJ") { return None; }
    let mut p = 0;
    for seg in 0..3 {
        let seg_start = p;
        while p < rest.len() && is_b64url_char(rest[p]) { p += 1; }
        if p - seg_start < 4 { return None; }
        if seg < 2 {
            if p >= rest.len() || rest[p] != b'.' { return None; }
            p += 1;
        }
    }
    Some(i + p)
}

fn match_token_prefix(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_') { return None; }
    let rest = &bytes[i..];
    for &(prefix, min_tail) in TOKEN_PREFIXES {
        if rest.starts_with(prefix.as_bytes()) {
            let mut p = prefix.len();
            while p < rest.len() && is_token_char(rest[p]) { p += 1; }
            if p - prefix.len() >= min_tail {
                return Some(i + p);
            }
        }
    }
    None
}

fn match_uuid(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'-') { return None; }
    let rest = &bytes[i..];
    if rest.len() < 36 { return None; }
    let groups = [8usize, 4, 4, 4, 12];
    let mut p = 0;
    for (gi, &glen) in groups.iter().enumerate() {
        if !rest[p..p + glen].iter().all(|b| b.is_ascii_hexdigit()) { return None; }
        p += glen;
        if gi < 4 {
            if rest[p] != b'-' { return None; }
            p += 1;
        }
    }
    let end = i + p;
    if end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'-') {
        return None;
    }
    Some(end)
}

fn match_mac(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_hexdigit_or_colon() { return None; }
    let rest = &bytes[i..];
    if rest.len() < 17 { return None; }
    let sep = rest[2];
    if sep != b':' && sep != b'-' { return None; }
    for g in 0..6 {
        let off = g * 3;
        if !rest[off].is_ascii_hexdigit() || !rest[off + 1].is_ascii_hexdigit() { return None; }
        if g < 5 && rest[off + 2] != sep { return None; }
    }
    let end = i + 17;
    if end < bytes.len() && (bytes[end].is_ascii_hexdigit() || bytes[end] == sep) { return None; }
    Some(end)
}

trait OptByteExt {
    fn is_some_hexdigit_or_colon(self) -> bool;
}
impl OptByteExt for Option<u8> {
    fn is_some_hexdigit_or_colon(self) -> bool {
        self.is_some_and(|b| b.is_ascii_hexdigit() || b == b':')
    }
}

fn parse_octet(s: &[u8]) -> Option<usize> {
    let mut n = 0usize;
    let mut val = 0u32;
    while n < s.len() && s[n].is_ascii_digit() {
        val = val * 10 + (s[n] - b'0') as u32;
        if val > 255 { return None; }
        n += 1;
        if n > 3 { return None; }
    }
    if n == 0 { None } else { Some(n) }
}

fn match_ipv4(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-') { return None; }
    let mut p = i;
    for o in 0..4 {
        let len = parse_octet(&bytes[p..])?;
        p += len;
        if o < 3 {
            if p >= bytes.len() || bytes[p] != b'.' { return None; }
            p += 1;
        }
    }
    if p < bytes.len() && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'.' || bytes[p] == b'-') {
        return None;
    }
    Some(p)
}

fn match_ipv6(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(|b| b.is_ascii_alphanumeric() || b == b':') { return None; }
    let rest = &bytes[i..];
    if rest.len() < 3 || (!rest[0].is_ascii_hexdigit() && !rest.starts_with(b"::")) {
        return None;
    }
    let mut p = 0;
    let mut groups = 0usize;
    let mut has_double_colon = false;
    let mut has_ipv4_tail = false;

    if rest.starts_with(b"::") {
        has_double_colon = true;
        p = 2;
        if p >= rest.len() || !rest[p].is_ascii_hexdigit() {
            return None; // Reject bare `::`.
        }
    }

    while p < rest.len() {
        // Optional embedded IPv4 tail (e.g. ::ffff:192.0.2.1).
        if let Some(v4_end) = match_ipv4(bytes, i + p) {
            if groups + 2 <= 8 {
                groups += 2;
                has_ipv4_tail = true;
                p = v4_end - i;
                break;
            }
            return None;
        }
        let gstart = p;
        while p < rest.len() && rest[p].is_ascii_hexdigit() { p += 1; }
        let glen = p - gstart;
        if glen == 0 || glen > 4 { return None; }
        groups += 1;
        if groups > 8 { return None; }

        if p + 1 < rest.len() && rest[p] == b':' && rest[p + 1] == b':' {
            if has_double_colon { return None; }
            has_double_colon = true;
            p += 2;
            if p >= rest.len() || (!rest[p].is_ascii_hexdigit() && !rest[p].is_ascii_digit()) {
                break; // Trailing `::` (e.g. fe80::).
            }
        } else if p < rest.len() && rest[p] == b':' {
            if p + 1 >= rest.len() || !rest[p + 1].is_ascii_hexdigit() {
                break;
            }
            p += 1;
        } else {
            break;
        }
    }

    // Optional RFC 4007 zone ID (e.g. fe80::1%eth0).
    if p < rest.len() && rest[p] == b'%' {
        let zstart = p + 1;
        let mut z = zstart;
        while z < rest.len() && (rest[z].is_ascii_alphanumeric() || matches!(rest[z], b'_' | b'-' | b'.')) {
            z += 1;
        }
        if z > zstart { p = z; }
    }

    let valid_groups = if has_double_colon {
        groups >= 1 && groups < 8
    } else {
        groups == 8 || (has_ipv4_tail && groups == 8)
    };
    if !valid_groups { return None; }
    let end = i + p;
    if end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b':') {
        return None;
    }
    Some(end)
}

fn match_email(bytes: &[u8], i: usize) -> Option<usize> {
    let prev = if i == 0 { None } else { Some(bytes[i - 1]) };
    if prev.is_some_and(|b| is_email_local_char(b) || b == b'@') { return None; }
    let mut p = i;
    while p < bytes.len() && is_email_local_char(bytes[p]) { p += 1; }
    if p == i || p >= bytes.len() || bytes[p] != b'@' { return None; }
    p += 1;
    let domain_start = p;
    let mut last_dot = None;
    while p < bytes.len() && (bytes[p].is_ascii_alphanumeric() || matches!(bytes[p], b'.' | b'-')) {
        if bytes[p] == b'.' { last_dot = Some(p); }
        p += 1;
    }
    let dot = last_dot?;
    // Require a non-empty host label and an alphabetic TLD (keeps `crate@0.1.0` intact).
    if dot == domain_start { return None; }
    let tld = &bytes[dot + 1..p];
    if tld.len() < 2 || tld.len() > 24 || !tld.iter().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    Some(p)
}

/// Scrubs home paths, media volume names, credentials, tokens, passkeys, PEM/PGP private
/// keys, Cookie/Set-Cookie headers, multiline passwords, URL userinfo, emails, JWTs,
/// UUIDs, IPv4/IPv6 addresses, and MAC addresses while keeping panic text, register/PC
/// hex values, vectors, error codes, and crate versions intact.
///
/// Output is strictly capped at `out.len().min(TELEMETRY_MAX_BYTES)` on a valid UTF-8
/// boundary, and running the scrubber twice produces identical output.
pub fn scrub_crash_bundle(input: &str, out: &mut [u8]) -> usize {
    let bytes = input.as_bytes();
    let mut dst = ScrubOut::new(out);
    let mut i = 0;
    while i < bytes.len() && dst.len < dst.cap {
        if let Some(end) = match_pem_block(bytes, i) {
            dst.push_str(REDACTED_KEY);
            i = end;
            continue;
        }
        if let Some((prefix_end, end)) = match_home_path(bytes, i) {
            dst.push_str(&input[i..prefix_end]);
            dst.push_str(REDACTED);
            i = end;
            continue;
        }
        if let Some(user_end) = match_url_userinfo(bytes, i) {
            dst.push_str("://");
            dst.push_str(REDACTED);
            i = user_end;
            continue;
        }
        if let Some((val_start, is_cookie)) = match_secret_kv(bytes, i) {
            let (keep_end, redact_end) = skip_secret_value(input, val_start, is_cookie);
            dst.push_str(&input[i..keep_end]);
            dst.push_str(REDACTED);
            i = redact_end;
            continue;
        }
        if let Some((tok_start, tok_end)) = match_auth_scheme(bytes, i) {
            dst.push_str(&input[i..tok_start]);
            dst.push_str(REDACTED);
            i = tok_end;
            continue;
        }
        if let Some(end) = match_jwt(bytes, i) {
            dst.push_str(REDACTED);
            i = end;
            continue;
        }
        if let Some(end) = match_token_prefix(bytes, i) {
            dst.push_str(REDACTED);
            i = end;
            continue;
        }
        if let Some(end) = match_email(bytes, i) {
            dst.push_str(REDACTED_EMAIL);
            i = end;
            continue;
        }
        if let Some(end) = match_uuid(bytes, i) {
            dst.push_str(REDACTED_UUID);
            i = end;
            continue;
        }
        if let Some(end) = match_mac(bytes, i) {
            dst.push_str(REDACTED_MAC);
            i = end;
            continue;
        }
        if let Some(end) = match_ipv6(bytes, i) {
            dst.push_str(REDACTED_IP);
            i = end;
            continue;
        }
        if let Some(end) = match_ipv4(bytes, i) {
            dst.push_str(REDACTED_IP);
            i = end;
            continue;
        }
        let next = advance_utf8_char(input, i);
        dst.push_str(&input[i..next]);
        i = next;
    }
    dst.len
}

const RAW_BUNDLE_BYTES: usize = TELEMETRY_MAX_BYTES + 2048;

struct RawBuf {
    buf: [u8; RAW_BUNDLE_BYTES],
    len: usize,
}

impl RawBuf {
    fn new() -> Self { Self { buf: [0u8; RAW_BUNDLE_BYTES], len: 0 } }
    fn as_str(&self) -> &str { core::str::from_utf8(&self.buf[..self.len]).unwrap_or("") }
    /// Sanitizes raw record bytes while keeping `\n` intact so scrubbing respects line boundaries.
    fn write_record_text(dst: &mut [u8], src: &[u8]) -> usize {
        let mut len = 0;
        for &b in src {
            if len >= dst.len() { break; }
            dst[len] = match b {
                b'\n' => b'\n',
                b'\r' | b'\t' => b' ',
                0x20..=0x7e => b,
                _ => b'?',
            };
            len += 1;
        }
        len
    }
    fn push_single_line(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if self.len >= self.buf.len() { return false; }
            self.buf[self.len] = if matches!(b, b'\n' | b'\r' | b'\t') { b' ' } else { b };
            self.len += 1;
        }
        true
    }
    fn push_scrubbed_field(&mut self, text: &str, scrub_buf: &mut [u8]) -> bool {
        let n = scrub_crash_bundle(text, scrub_buf);
        self.push_single_line(&scrub_buf[..n])
    }
}

impl core::fmt::Write for RawBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let take = s.len().min(self.buf.len().saturating_sub(self.len));
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        if take == s.len() { Ok(()) } else { Err(core::fmt::Error) }
    }
}

/// Formats and scrubs a privacy-bounded crash bundle when `opt_in_setting == 1`.
///
/// Strictly fails closed when consent is off (`0` or any value other than `1`) without
/// modifying `out`. Deliberately omits `boot` ID and `store_index` so bundles carry no
/// persistent cross-boot tracking identifier. Each field and record message is scrubbed
/// individually with newlines preserved so a truncated PEM block or multi-entry header
/// inside one record can never swallow subsequent records.
pub fn format_telemetry_bundle(
    opt_in_setting: i32,
    ctx: &TelemetryContext<'_>,
    records: &[Record],
    out: &mut [u8],
) -> Result<usize, TelemetryBundleError> {
    if !telemetry_allowed(opt_in_setting) {
        return Err(TelemetryBundleError::ConsentDenied);
    }
    if out.len() < 64 {
        return Err(TelemetryBundleError::BufferTooSmall);
    }
    let included = records.len().min(TELEMETRY_MAX_RECORDS);
    let mut raw = RawBuf::new();
    let mut field_tmp = [0u8; MESSAGE_BYTES];
    let mut scrub_tmp = [0u8; 1024];

    let _ = core::fmt::Write::write_fmt(&mut raw, format_args!("format={}\nos=", TELEMETRY_FORMAT));
    raw.push_scrubbed_field(ctx.os_version, &mut scrub_tmp);
    let _ = core::fmt::Write::write_str(&mut raw, "\narch=");
    raw.push_scrubbed_field(ctx.target_arch, &mut scrub_tmp);
    let _ = core::fmt::Write::write_str(&mut raw, "\ncrates=");
    for (idx, (name, ver)) in ctx.crate_versions.iter().enumerate() {
        if idx > 0 { let _ = core::fmt::Write::write_str(&mut raw, ","); }
        raw.push_scrubbed_field(name, &mut scrub_tmp);
        let _ = core::fmt::Write::write_str(&mut raw, "@");
        raw.push_scrubbed_field(ver, &mut scrub_tmp);
    }
    let _ = core::fmt::Write::write_fmt(
        &mut raw,
        format_args!("\nrecords={}/{}\n", included, records.len()),
    );
    for r in &records[..included] {
        let checkpoint = raw.len;
        let ok = core::fmt::Write::write_fmt(
            &mut raw,
            format_args!(
                "record seq={} kind={} pd={} vector={} rip={:#x} addr={:#x} error={:#x} uptime_ms={} name=",
                r.seq,
                r.kind.label(),
                r.pd,
                r.vector,
                r.rip,
                r.addr,
                r.error,
                r.uptime_ms
            ),
        )
        .is_ok();
        if !ok {
            raw.len = checkpoint;
            break;
        }
        let name_len = RawBuf::write_record_text(&mut field_tmp, r.name());
        let name_str = core::str::from_utf8(&field_tmp[..name_len]).unwrap_or("");
        if !raw.push_scrubbed_field(name_str, &mut scrub_tmp)
            || core::fmt::Write::write_str(&mut raw, " message=").is_err()
        {
            raw.len = checkpoint;
            break;
        }
        let msg_len = RawBuf::write_record_text(&mut field_tmp, r.message());
        let msg_str = core::str::from_utf8(&field_tmp[..msg_len]).unwrap_or("");
        if !raw.push_scrubbed_field(msg_str, &mut scrub_tmp)
            || core::fmt::Write::write_str(&mut raw, "\n").is_err()
        {
            raw.len = checkpoint;
            break;
        }
    }
    let mut dst = ScrubOut::new(out);
    dst.push_str(raw.as_str());
    Ok(dst.len)
}

#[cfg(test)]
mod telemetry_tests {
    use super::*;

    fn assert_scrubbed(input: &str, cap: usize, check: impl FnOnce(&str)) {
        let mut buf = [0u8; TELEMETRY_MAX_BYTES + 1024];
        let limit = cap.min(buf.len());
        let n = scrub_crash_bundle(input, &mut buf[..limit]);
        let s = core::str::from_utf8(&buf[..n]).unwrap();
        check(s);
    }

    #[test]
    fn consent_check_is_strictly_fail_closed() {
        assert!(!telemetry_allowed(TELEMETRY_CONSENT_OFF));
        assert!(!telemetry_allowed(-1));
        assert!(!telemetry_allowed(2));
        assert!(!telemetry_allowed(i32::MAX));
        assert!(telemetry_allowed(1));

        let ctx = TelemetryContext {
            os_version: "1.0.0-beta",
            target_arch: "x86_64",
            crate_versions: &[("sex-pdx", "0.1.0")],
        };
        let mut out = [0xAAu8; 512];
        assert_eq!(
            format_telemetry_bundle(0, &ctx, &[], &mut out),
            Err(TelemetryBundleError::ConsentDenied)
        );
        assert_eq!(
            format_telemetry_bundle(2, &ctx, &[], &mut out),
            Err(TelemetryBundleError::ConsentDenied)
        );
        assert!(out.iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn scrubs_paths_secrets_passkeys_and_identifiers_preserving_crash_fields() {
        let raw = "\
panic in crates/sex-pdx/src/crash_log.rs:42 rip=0xffffffff80123456 addr=0xdeadbeef vector=14 error=0x2\n\
crates=sex-pdx@0.1.0,sex-config@0.1.0 os=1.0.0-beta\n\
file=/home/andreas/secrets/notes.txt tick=`/home/bob/wifi.conf` mac_path=/Users/andreas/.ssh/id_ed25519\n\
win=D:\\Users\\Jane Doe\\vault.kdbx media=/media/Ventoy/dump.txt\n\
token=abc123SECRET api_key=\"sk-proj1234567890abcdef\" passkey=pk-998877 passphrase='correct horse battery'\n\
authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig ghp_1234567890abcdef\n\
url=https://alice:hunter2@example.org/upload email=andreas@example.com ip=192.168.1.42 mac=aa:bb:cc:dd:ee:ff\n\
-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----\ntrailing=ok\n";

        let mut buf1 = [0u8; TELEMETRY_MAX_BYTES];
        let n1 = scrub_crash_bundle(raw, &mut buf1);
        let scrubbed = core::str::from_utf8(&buf1[..n1]).unwrap();
        for secret in [
            "andreas", "bob", "Jane Doe", "Ventoy", "abc123SECRET", "sk-proj1234567890abcdef",
            "pk-998877", "correct horse battery", "eyJhbGciOiJIUzI1NiJ9",
            "ghp_1234567890abcdef", "hunter2", "192.168.1.42", "aa:bb:cc:dd:ee:ff",
            "AAAAb3BlbnNzaC1rZXktdjE=", "andreas@example.com",
        ] {
            assert!(!scrubbed.contains(secret), "leaked {secret:?} in:\n{scrubbed}");
        }
        for keep in [
            "panic in crates/sex-pdx/src/crash_log.rs:42",
            "rip=0xffffffff80123456",
            "addr=0xdeadbeef",
            "vector=14",
            "error=0x2",
            "sex-pdx@0.1.0",
            "sex-config@0.1.0",
            "os=1.0.0-beta",
            "/home/<redacted>/secrets/notes.txt",
            "`/home/<redacted>/wifi.conf`",
            "/Users/<redacted>/.ssh/id_ed25519",
            "D:\\Users\\<redacted>\\vault.kdbx",
            "/media/<redacted>/dump.txt",
            "token=<redacted>",
            "api_key=\"<redacted>\"",
            "passkey=<redacted>",
            "passphrase='<redacted>'",
            "authorization: Bearer <redacted>",
            "https://<redacted>@example.org/upload",
            "<redacted-email>",
            "<redacted-ip>",
            "<redacted-mac>",
            "<redacted-private-key>",
            "trailing=ok",
        ] {
            assert!(scrubbed.contains(keep), "missing {keep:?} in:\n{scrubbed}");
        }
        assert_scrubbed(scrubbed, TELEMETRY_MAX_BYTES, |twice| assert_eq!(twice, scrubbed));
    }

    #[test]
    fn scrubs_adversarial_keys_headers_multiline_pgp_jwt_uuid_ipv6_and_utf8_escapes() {
        let adv = "\
wifi_password=myWifiPass1 wpa_passphrase=\"My Secret Net\" wpa_psk=deadbeefcafe99\n\
x-api-key: topsecret42 machine-id=abc987def654 ssid=\"Home 5GHz\"\n\
Cookie: sid=s3cr3t1; theme=dark; csrf=tok999\n\
Set-Cookie: auth=tokABC; Path=/; HttpOnly\n\
password:\nmyMultilineSecret\nrip=0xffffffff80001234\n\
Basic dXNlcjpwYXNzMTIzNA== ASIA1234567890ABCDEF\n\
jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\n\
bare_jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiI5OTkifQ.signaturePart12345\n\
uuid=550e8400-e29b-41d4-a716-446655440000 bare=123e4567-e89b-12d3-a456-426614174000\n\
v6a=fe80::1ff:fe23:4567:890a%eth0 v6b=2001:db8:85a3::8a2e:370:7334 v6c=[::1]\n\
-----BEGIN PGP PRIVATE KEY BLOCK-----\nPGPBODYLINE1\n-----END PGP PRIVATE KEY BLOCK-----\nafter_pgp=kept\n\
token=\"abc\\édef\" after_utf8=ok\n";

        let mut buf = [0u8; TELEMETRY_MAX_BYTES];
        let n = scrub_crash_bundle(adv, &mut buf);
        let out = core::str::from_utf8(&buf[..n]).unwrap();
        for secret in [
            "myWifiPass1", "My Secret Net", "deadbeefcafe99", "topsecret42", "abc987def654",
            "Home 5GHz", "s3cr3t1", "theme=dark", "tok999", "tokABC", "Path=/",
            "myMultilineSecret", "dXNlcjpwYXNzMTIzNA==", "ASIA1234567890ABCDEF",
            "eyJzdWIiOiIxMjM0NTYifQ", "eyJzdWIiOiI5OTkifQ", "signaturePart12345",
            "550e8400-e29b-41d4-a716-446655440000", "123e4567-e89b-12d3-a456-426614174000",
            "fe80::1ff:fe23:4567:890a", "2001:db8:85a3::8a2e:370:7334", "::1",
            "PGPBODYLINE1", "abc\\édef",
        ] {
            assert!(!out.contains(secret), "leaked {secret:?} in:\n{out}");
        }
        for keep in [
            "wifi_password=<redacted>",
            "wpa_passphrase=\"<redacted>\"",
            "wpa_psk=<redacted>",
            "x-api-key: <redacted>",
            "machine-id=<redacted>",
            "ssid=\"<redacted>\"",
            "Cookie: <redacted>",
            "Set-Cookie: <redacted>",
            "password:\n<redacted>\nrip=0xffffffff80001234",
            "Basic <redacted>",
            "<redacted-uuid>",
            "<redacted-ip>",
            "<redacted-private-key>\nafter_pgp=kept",
            "token=\"<redacted>\" after_utf8=ok",
        ] {
            assert!(out.contains(keep), "missing {keep:?} in:\n{out}");
        }
        assert_scrubbed(out, TELEMETRY_MAX_BYTES, |twice| assert_eq!(twice, out));
        assert_scrubbed("{\"authorization\": \"Bearer secret.jwt.token\", \"token\": \"xyz999\"}", 256, |j| {
            assert!(j.contains("\"authorization\": \"Bearer <redacted>\""), "{j}");
            assert!(j.contains("\"token\": \"<redacted>\""), "{j}");
        });
    }

    #[test]
    fn truncated_pem_in_one_record_never_swallows_next_record() {
        let mut recs = [Record::empty(Kind::ServiceFault); 2];
        recs[0].seq = 1;
        recs[0].pd = 13;
        recs[0].rip = 0x1111;
        recs[0].set_name("Network");
        recs[0].push_message(b"-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA");
        recs[1].seq = 2;
        recs[1].pd = 4;
        recs[1].rip = 0x2222;
        recs[1].set_name("Input");
        recs[1].push_message(b"second fault preserved ok");

        let ctx = TelemetryContext {
            os_version: "1.0.0-beta",
            target_arch: "x86_64",
            crate_versions: &[("sex-pdx", "0.1.0")],
        };
        let mut out = [0u8; TELEMETRY_MAX_BYTES];
        let n = format_telemetry_bundle(1, &ctx, &recs, &mut out).unwrap();
        let text = core::str::from_utf8(&out[..n]).unwrap();
        assert!(!text.contains("MIIEowIBAAKCAQEA"), "leaked PEM in:\n{text}");
        assert!(text.contains("<redacted-private-key>"), "{text}");
        assert!(text.contains("record seq=2 kind=service fault pd=4 vector=0 rip=0x2222"), "{text}");
        assert!(text.contains("second fault preserved ok"), "{text}");
    }

    #[test]
    fn payload_is_strictly_bounded_on_utf8_boundaries() {
        let mut long_buf = [0u8; 10_000];
        for chunk in long_buf.chunks_exact_mut(2) {
            chunk.copy_from_slice("é".as_bytes());
        }
        let long_msg = core::str::from_utf8(&long_buf).unwrap();
        let mut out = [0u8; TELEMETRY_MAX_BYTES + 1024];
        let n = scrub_crash_bundle(long_msg, &mut out);
        assert!(n <= TELEMETRY_MAX_BYTES);
        assert!(n % 2 == 0, "multi-byte UTF-8 char must not be split");
        let s = core::str::from_utf8(&out[..n]).unwrap();
        assert!(s.chars().all(|c| c == 'é'));

        let mut tiny = [0u8; 32];
        let ctx = TelemetryContext {
            os_version: "1.0.0-beta",
            target_arch: "x86_64",
            crate_versions: &[],
        };
        assert_eq!(
            format_telemetry_bundle(1, &ctx, &[], &mut tiny),
            Err(TelemetryBundleError::BufferTooSmall)
        );
    }

    #[test]
    fn format_bundle_omits_boot_id_and_caps_records() {
        let mut recs = [Record::empty(Kind::ServiceFault); 10];
        for (idx, r) in recs.iter_mut().enumerate() {
            r.boot = 0xCAFE_BABE_DEAD_BEEF;
            r.store_index = 9999;
            r.seq = idx as u32 + 1;
            r.pd = 13;
            r.vector = 14;
            r.rip = 0xffff_ffff_8000_1234;
            r.addr = 0x40;
            r.error = 2;
            r.uptime_ms = 42_000;
            r.set_name("Network");
            r.push_message(b"panic at /home/alice/wifi.conf token=supersecret123");
        }
        let ctx = TelemetryContext {
            os_version: "1.0.0-beta",
            target_arch: "x86_64",
            crate_versions: &[("sex-pdx", "0.1.0"), ("sexnet", "0.1.0")],
        };
        let mut out = [0u8; TELEMETRY_MAX_BYTES];
        let n = format_telemetry_bundle(1, &ctx, &recs, &mut out).unwrap();
        let text = core::str::from_utf8(&out[..n]).unwrap();
        assert!(text.starts_with("format=sexos.crash_bundle/v1\n"));
        assert!(text.contains("records=8/10\n"));
        assert!(text.contains("sex-pdx@0.1.0,sexnet@0.1.0"));
        assert!(text.contains("rip=0xffffffff80001234"));
        assert!(text.contains("/home/<redacted>/wifi.conf"));
        assert!(text.contains("token=<redacted>"));
        assert!(!text.contains("alice"));
        assert!(!text.contains("supersecret123"));
        assert!(!text.contains("cafebabe"));
        assert!(!text.contains("9999"));
        assert!(!text.contains("record seq=9 "));
        assert!(n <= TELEMETRY_MAX_BYTES);
    }
}
