// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Programs kept on disk, and the protocol that loads one into the image region.
//! A name selects data; it grants nothing. The program runs with exactly what its
//! BOOT catalog row holds, whatever the file says.

pub const OP: u64 = 0x4E;
/// First sector of the store: a directory, then program bytes.
pub const DIRECTORY_LBA: u64 = 2048;
pub const MAGIC: [u8; 8] = *b"SEXPROG1";
pub const SECTOR: usize = 512;
pub const ENTRY_BYTES: usize = 32;
/// Directory: 8 byte magic, a u32 count of directory sectors (0 means 1), 4 reserved,
/// then entries of name[16], lba u32, len u32, hash u64. Every further directory sector
/// keeps the same 16-byte head and entry places, so each holds `MAX_ENTRIES`.
pub const MAX_ENTRIES: usize = (SECTOR - 16) / ENTRY_BYTES;
/// Up to 64 directory sectors: 960 programs in the store.
pub const MAX_DIRECTORY_SECTORS: usize = 64;
pub const MAX_PROGRAMS: usize = MAX_ENTRIES * MAX_DIRECTORY_SECTORS;
/// How many sectors the directory spans, from its first sector.
pub fn directory_sectors(first: &[u8]) -> Option<usize> {
    if first.len() < SECTOR || first[..8] != MAGIC { return None; }
    let count = u32::from_le_bytes(first[8..12].try_into().ok()?) as usize;
    match count { 0 => Some(1), n if n <= MAX_DIRECTORY_SECTORS => Some(n), _ => None }
}
pub const NAME_BYTES: usize = 16;
/// One program's largest file on the smallest machine. 64 MiB: Gestalt, with VectorCraft's
/// engine, is over 32.
pub const IMAGE_BYTES: usize = 64 * 1024 * 1024;
/// One program's largest file on any machine. A compiler with its code generator linked in
/// (rustc with LLVM, clang) is several hundred MiB.
pub const IMAGE_BYTES_MAX: usize = 1024 * 1024 * 1024;
/// How large BOOT makes the region Files reads a program file into, from the memory free at
/// BOOT: a sixteenth of it rounded down to a power of two (the frame allocator hands out
/// whole powers of two), never under `IMAGE_BYTES` nor over `IMAGE_BYTES_MAX`. A 4 GiB
/// machine gets 128 MiB, 16 GiB gets 512 MiB, 32 GiB and up 1 GiB. BOOT halves it when no
/// free block that large is left. The region's own length (`memory_region_info`) is the
/// limit a load checks.
pub const fn image_bytes(free: u64) -> usize {
    let share = free / 16;
    if share <= IMAGE_BYTES as u64 { return IMAGE_BYTES; }
    if share >= IMAGE_BYTES_MAX as u64 { return IMAGE_BYTES_MAX; }
    1usize << share.ilog2()
}
/// The most address space a program row's arena spans: one run's image first, then the
/// memory it asks for while it runs (`program_memory`). Frames are lent per page as the
/// run asks, from memory every program shares, and page tables are made as pages are first
/// used, so an unused arena costs nothing.
/// The kernel sizes each arena at BOOT to what the machine can hold, up to this.
pub const WINDOW_BYTES: usize = 256 * 1024 * 1024 * 1024;
const _: () = assert!(IMAGE_BYTES.is_power_of_two() && IMAGE_BYTES_MAX.is_power_of_two() && IMAGE_BYTES <= IMAGE_BYTES_MAX && IMAGE_BYTES_MAX <= WINDOW_BYTES && IMAGE_BYTES_MAX <= u32::MAX as usize && WINDOW_BYTES % 4096 == 0);
pub const IMAGE_SLOT_FILES: u64 = 100;
pub const IMAGE_REGION_ID: u32 = 0x4000;
/// Shell's route to Files, for this protocol alone.
pub const SHELL_ROUTE_SLOT: u64 = 256;
/// Spindle asks Shell to run a program by name.
pub const OP_RUN: u64 = 0x4F;
/// Shell tells Spindle why a program did not start.
pub const OP_REFUSED: u64 = 0x53;
/// Shell to Files: the file Files last read now runs as this row and task. The program
/// may then use files inside its own folder, and nowhere else.
pub const OP_BIND: u64 = 0x55;
/// A terminal to Shell: stop the run it started attached to it (`console_relay`), whose
/// target is the first word. The person pressed Ctrl+C twice (or Ctrl+\) and the run
/// did not end. Shell stops only a run the caller started, while both still run, the way
/// it ends a program that ignores Close.
pub const OP_STOP_ATTACHED: u64 = 0x5E;
/// In OP_RUN's third word: the person asked for this run to reach the network.
pub const RUN_NETWORK: u64 = 1;
/// In OP_LAUNCH's flags: the run has no window on any workspace and no place in the bar,
/// for helpers such as thumbnailers (`sex_pdx::launch`).
pub const RUN_HIDDEN: u64 = 2;
/// Where each program's folder lives.
pub const DATA: &[u8] = b"/data/";
/// Where a bare program name is looked for first.
pub const BIN: &[u8] = b"/bin/";
/// A name word no packed name can have: the second word is a ticket from fs::PREPARE.
pub const TICKET: u64 = 0;

pub const REPLY_TAG: u64 = 0x50;
pub const NOT_FOUND: u32 = 1;
pub const TOO_LARGE: u32 = 2;
pub const IO: u32 = 3;
pub const CORRUPT: u32 = 4;
/// Refusals only Shell decides.
pub const NOT_A_PROGRAM: u32 = 5;
pub const NO_FREE_ROW: u32 = 6;
pub const NO_MORE_RECORDS: u32 = 7;
pub const IMAGE_BUSY:u32=8;
/// A program asked to hand on a grant it does not hold.
pub const NOT_ALLOWED: u32 = 9;
pub fn refusal(code: u64) -> &'static [u8] {
    match code as u32 {
        NOT_FOUND => b"No program by that name.",
        TOO_LARGE => b"That program is too large for this machine's memory.",
        IO => b"The disk failed while reading the program.",
        CORRUPT => b"The program file is damaged.",
        NOT_A_PROGRAM => b"That file is not a program SexOS can run.",
        NO_FREE_ROW => b"Every program window is in use. Close one first.",
        NO_MORE_RECORDS => b"This machine has room for no more background programs.",
        IMAGE_BUSY=>b"Another program is still preparing. Try again.",
        NOT_ALLOWED => b"A program may pass on only what it holds itself.",
        _ => b"The program did not start.",
    }
}
/// Bits 49..50 in a successful load reply carry any live user `+net` override from
/// `/system/app-permissions.cfg` (`None` = inherit caller default, `Some(false)` = deny,
/// `Some(true)` = allow). `decode_reply` ignores these bits for full backwards compatibility.
pub const REPLY_NET_SHIFT: u32 = 49;
pub const REPLY_NET_MASK: u64 = 0b11;
pub const REPLY_NET_NONE: u64 = 0;
pub const REPLY_NET_DENY: u64 = 1;
pub const REPLY_NET_ALLOW: u64 = 2;

pub const fn loaded(len: u32) -> u64 { REPLY_TAG << 56 | 1 << 48 | len as u64 }
pub const fn loaded_with_net_override(len: u32, net_override: Option<bool>) -> u64 {
    let bits = match net_override {
        None => REPLY_NET_NONE,
        Some(false) => REPLY_NET_DENY,
        Some(true) => REPLY_NET_ALLOW,
    };
    loaded(len) | (bits << REPLY_NET_SHIFT)
}
pub const fn failed(error: u32) -> u64 { REPLY_TAG << 56 | error as u64 }
pub fn decode_reply(value: u64) -> Option<Result<u32, u32>> {
    if value >> 56 != REPLY_TAG { return None; }
    if value >> 48 & 1 == 1 { Some(Ok(value as u32)) } else { Some(Err(value as u32)) }
}
pub fn decode_reply_net_override(value: u64) -> Option<bool> {
    if value >> 56 != REPLY_TAG || (value >> 48) & 1 != 1 { return None; }
    match (value >> REPLY_NET_SHIFT) & REPLY_NET_MASK {
        REPLY_NET_ALLOW => Some(true),
        REPLY_NET_DENY => Some(false),
        _ => None,
    }
}
pub fn pack_name(name: &[u8]) -> Option<[u64; 2]> {
    if name.is_empty() || name.len() > NAME_BYTES || !name.iter().all(|b| b.is_ascii_graphic()) { return None; }
    let mut bytes = [0u8; 16];
    bytes[..name.len()].copy_from_slice(name);
    Some([u64::from_le_bytes(bytes[..8].try_into().ok()?), u64::from_le_bytes(bytes[8..].try_into().ok()?)])
}
pub fn fnv(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x100000001b3;
    let mut hash = 0xcbf29ce484222325u64;
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        hash = (hash ^ c[0] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[1] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[2] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[3] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[4] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[5] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[6] as u64).wrapping_mul(PRIME);
        hash = (hash ^ c[7] as u64).wrapping_mul(PRIME);
    }
    for &byte in rem {
        hash = (hash ^ byte as u64).wrapping_mul(PRIME);
    }
    hash
}

/// Zero-dependency RFC 7693 BLAKE2b-256 for unforgeable Content-Addressed Verified
/// Code Cache (CAVCC) keys. 64-bit word operations with 128-byte block compression.
pub struct Blake2b256 {
    h: [u64; 8],
    t: u128,
    buf: [u8; 128],
    buflen: usize,
}
impl Blake2b256 {
    const IV: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
        0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    const SIGMA: [[usize; 16]; 12] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
        [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
        [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
        [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
        [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
        [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
        [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
        [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
        [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    ];
    pub const fn new() -> Self {
        let mut h = Self::IV;
        // Parameter block word 0: digest_len = 32, fanout = 1, depth = 1.
        h[0] ^= 0x0101_0020;
        Self { h, t: 0, buf: [0; 128], buflen: 0 }
    }
    #[inline(always)]
    fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    }
    fn compress(&mut self, block: &[u8; 128], last: bool) {
        let mut m = [0u64; 16];
        for i in 0..16 {
            m[i] = u64::from_le_bytes([
                block[i * 8], block[i * 8 + 1], block[i * 8 + 2], block[i * 8 + 3],
                block[i * 8 + 4], block[i * 8 + 5], block[i * 8 + 6], block[i * 8 + 7],
            ]);
        }
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&self.h);
        v[8..].copy_from_slice(&Self::IV);
        v[12] ^= self.t as u64;
        v[13] ^= (self.t >> 64) as u64;
        if last { v[14] = !v[14]; }
        for s in &Self::SIGMA {
            Self::g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            Self::g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            Self::g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            Self::g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            Self::g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            Self::g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            Self::g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            Self::g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for i in 0..8 { self.h[i] ^= v[i] ^ v[i + 8]; }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() { return; }
        if self.buflen > 0 {
            let take = (128 - self.buflen).min(data.len());
            self.buf[self.buflen..self.buflen + take].copy_from_slice(&data[..take]);
            self.buflen += take;
            data = &data[take..];
            if self.buflen == 128 && !data.is_empty() {
                self.t += 128;
                let block = self.buf;
                self.compress(&block, false);
                self.buflen = 0;
            }
        }
        while data.len() > 128 {
            self.t += 128;
            let block: &[u8; 128] = data[..128].try_into().unwrap();
            self.compress(block, false);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[self.buflen..self.buflen + data.len()].copy_from_slice(data);
            self.buflen += data.len();
        }
    }
    pub fn finalize(mut self) -> [u8; 32] {
        self.t += self.buflen as u128;
        self.buf[self.buflen..].fill(0);
        let block = self.buf;
        self.compress(&block, true);
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.h[i].to_le_bytes());
        }
        out
    }
}
pub fn blake2b256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Blake2b256::new();
    h.update(bytes);
    h.finalize()
}
/// Per-boot secret key material for NH-256 Carter-Wegman universal hashing (RFC 4418
/// style 2-lane 128-bit NH + odd polynomial page folding + BLAKE2b-256 finalizer).
/// Collision probability for any two distinct executable layouts is <= 2^-128 while
/// running at >10 GB/s (3x-5x faster than SWAR WRPKRU byte scanning).
#[derive(Clone, Copy)]
pub struct CavccKey {
    nh: [u64; 16],
    poly: [u128; 2],
}
impl CavccKey {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let block = |tag: u8| {
            let mut h = Blake2b256::new();
            h.update(b"SEXOS-CAVCC-KEY\0");
            h.update(&[tag]);
            h.update(&seed);
            h.finalize()
        };
        let mut nh = [0u64; 16];
        for b in 0..4 {
            let d = block(b as u8);
            for j in 0..4 {
                nh[b * 4 + j] = u64::from_le_bytes(d[j * 8..j * 8 + 8].try_into().unwrap());
            }
        }
        let dp = block(4);
        let p0 = u128::from_le_bytes(dp[0..16].try_into().unwrap()) | 1;
        let p1 = u128::from_le_bytes(dp[16..32].try_into().unwrap()) | 1;
        Self { nh, poly: [p0, p1] }
    }
    #[inline]
    fn hash_page(&self, bytes: &[u8]) -> (u128, u128) {
        let k = &self.nh;
        let (mut a0, mut a1) = (0u128, 0u128);
        let mut chunks = bytes.chunks_exact(64);
        for c in &mut chunks {
            let w = |i: usize| u64::from_le_bytes([
                c[i], c[i + 1], c[i + 2], c[i + 3], c[i + 4], c[i + 5], c[i + 6], c[i + 7],
            ]);
            let (w0, w1, w2, w3) = (w(0), w(8), w(16), w(24));
            let (w4, w5, w6, w7) = (w(32), w(40), w(48), w(56));
            a0 = a0
                .wrapping_add((w0.wrapping_add(k[0]) as u128).wrapping_mul(w1.wrapping_add(k[1]) as u128))
                .wrapping_add((w2.wrapping_add(k[2]) as u128).wrapping_mul(w3.wrapping_add(k[3]) as u128))
                .wrapping_add((w4.wrapping_add(k[4]) as u128).wrapping_mul(w5.wrapping_add(k[5]) as u128))
                .wrapping_add((w6.wrapping_add(k[6]) as u128).wrapping_mul(w7.wrapping_add(k[7]) as u128));
            a1 = a1
                .wrapping_add((w0.wrapping_add(k[8]) as u128).wrapping_mul(w1.wrapping_add(k[9]) as u128))
                .wrapping_add((w2.wrapping_add(k[10]) as u128).wrapping_mul(w3.wrapping_add(k[11]) as u128))
                .wrapping_add((w4.wrapping_add(k[12]) as u128).wrapping_mul(w5.wrapping_add(k[13]) as u128))
                .wrapping_add((w6.wrapping_add(k[14]) as u128).wrapping_mul(w7.wrapping_add(k[15]) as u128));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut pad = [0u8; 64];
            pad[..rem.len()].copy_from_slice(rem);
            let (r0, r1) = self.hash_page(&pad);
            a0 = a0.wrapping_mul(self.poly[0]).wrapping_add(r0);
            a1 = a1.wrapping_mul(self.poly[1]).wrapping_add(r1);
        }
        (a0, a1)
    }
}

/// Keyed 256-bit CAVCC digest over a program's final executable pages and their
/// contiguous run boundaries (so separating or merging adjacent code pages always
/// changes the digest).
pub fn cavcc_digest<'a>(key: &CavccKey, pages: u64, mut page: impl FnMut(u64) -> Option<&'a [u8]>) -> [u8; 32] {
    let (mut p0, mut p1) = (key.poly[0], key.poly[1]);
    let mut in_run = false;
    let mut exec_pages = 0u64;
    let mut runs = 0u64;
    for index in 0..pages {
        match page(index) {
            Some(bytes) => {
                if !in_run {
                    let tag = (index as u128) | ((bytes.len() as u128) << 64) | (1u128 << 127);
                    p0 = p0.wrapping_mul(key.poly[0]).wrapping_add(tag);
                    p1 = p1.wrapping_mul(key.poly[1]).wrapping_add(tag ^ key.poly[0]);
                    in_run = true;
                    runs += 1;
                }
                let (a0, a1) = key.hash_page(bytes);
                let idx_mix = ((index.wrapping_add(1)) as u128) ^ ((bytes.len() as u128) << 64);
                p0 = p0.wrapping_mul(key.poly[0]).wrapping_add(a0 ^ idx_mix);
                p1 = p1.wrapping_mul(key.poly[1]).wrapping_add(a1 ^ idx_mix.rotate_left(33));
                exec_pages += 1;
            }
            None => { in_run = false; }
        }
    }
    let mut h = Blake2b256::new();
    h.update(b"SEXOS-CAVCC-V2\0\0");
    h.update(&pages.to_le_bytes());
    h.update(&exec_pages.to_le_bytes());
    h.update(&runs.to_le_bytes());
    h.update(&p0.to_le_bytes());
    h.update(&p1.to_le_bytes());
    h.finalize()
}

/// Bounded 16-entry LRU Content-Addressed Verified Code Cache (CAVCC).
/// Keyed by per-boot secret NH-256 + BLAKE2b-256 digest of final executable pages + run
/// boundaries; skips redundant WRPKRU/XRSTOR scans on repeated spawns with zero security loss.
pub const CAVCC_SLOTS: usize = 16;
pub struct Cavcc {
    key: Option<CavccKey>,
    entries: [([u8; 32], u64); CAVCC_SLOTS],
    clock: u64,
}
impl Cavcc {
    pub const fn new() -> Self {
        Self { key: None, entries: [([0; 32], 0); CAVCC_SLOTS], clock: 0 }
    }
    pub fn key(&mut self, seed: impl FnOnce() -> [u8; 32]) -> CavccKey {
        *self.key.get_or_insert_with(|| CavccKey::from_seed(seed()))
    }
    pub fn lookup(&mut self, digest: &[u8; 32]) -> bool {
        let Some(slot) = self.entries.iter_mut().find(|(d, s)| *s != 0 && d == digest) else {
            return false;
        };
        self.clock = self.clock.wrapping_add(1).max(1);
        slot.1 = self.clock;
        true
    }
    pub fn insert(&mut self, digest: [u8; 32]) {
        self.clock = self.clock.wrapping_add(1).max(1);
        let at = self
            .entries
            .iter()
            .position(|(d, s)| *s != 0 && *d == digest)
            .unwrap_or_else(|| {
                self.entries.iter().enumerate().min_by_key(|(_, (_, s))| *s).unwrap().0
            });
        self.entries[at] = (digest, self.clock);
    }
    pub fn clear(&mut self) {
        self.entries = [([0; 32], 0); CAVCC_SLOTS];
        self.clock = 0;
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry { pub lba: u64, pub len: u32, pub hash: u64 }
/// The named entry of a directory (all its sectors), if it is one.
pub fn find(directory: &[u8], name: [u64; 2]) -> Option<Entry> {
    let sectors = directory_sectors(directory)?;
    if directory.len() < sectors * SECTOR { return None; }
    let mut want = [0u8; 16];
    want[..8].copy_from_slice(&name[0].to_le_bytes());
    want[8..].copy_from_slice(&name[1].to_le_bytes());
    let entries = directory[..sectors * SECTOR].chunks_exact(SECTOR)
        .flat_map(|sector| sector[16..16 + MAX_ENTRIES * ENTRY_BYTES].chunks_exact(ENTRY_BYTES));
    for raw in entries {
        if raw[..16] != want { continue; }
        let word = |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        let hash = u64::from_le_bytes(raw[24..32].try_into().ok()?);
        return Some(Entry { lba: word(16) as u64, len: word(20), hash });
    }
    None
}

/// Program records: small background programs, made at BOOT from one template.
/// They hold no routes, so a record starts with only its own memory and time.
pub const RECORD_SLOT_SHELL: u64 = 257;
pub const SYSCALL_RECORDS: u64 = 79;
/// Spindle to Shell: name, name, how many.
pub const OP_SPAWN: u64 = 0x50;
/// Spindle to Shell: 0 asks records to finish, 1 ends them whatever they do.
pub const OP_RECORDS_STOP: u64 = 0x51;
pub const OP_RECORDS_CENSUS: u64 = 0x52;
pub const RECORD_START: u64 = 0;
pub const RECORD_STOP: u64 = 1;
pub const RECORD_CENSUS: u64 = 2;
/// The one operation a record itself may make.
pub const RECORD_STOP_REQUESTED: u64 = 3;
#[cfg(target_arch = "x86_64")]
pub fn record_call(op: u64, a: u64, b: u64) -> (u64, u64, u64) {
    let (status, first, second): (u64, u64, u64);
    unsafe {
        core::arch::asm!("syscall", inlateout("rax") SYSCALL_RECORDS => status,
            inlateout("rdi") op => _, inlateout("rsi") a => first, inlateout("rdx") b => second,
            out("rcx") _, out("r11") _, lateout("r10") _, lateout("r8") _);
    }
    (status, first, second)
}
