// SPDX-License-Identifier: GPL-3.0-only
//! SexStore bounded K/V persistence core (`no_std`, `#![forbid(unsafe_code)]`).
//!
//! Provides the dual-page atomic swap durable format, rollover-safe sequence
//! selection, per-page CRC-32C + per-record CRC-16-IBM validation, capability
//! policy enforcement, and IPC request handling for `servers/sexstore`.
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

// Local opcode definitions — promoted to sex-pdx when silk-shell integration lands.
// Kept local to avoid sex-pdx change and ABI hash update this phase.
pub const OP_KV_GET: u64 = 0xB0;
pub const OP_KV_PUT: u64 = 0xB1;
pub const OP_KV_DEL: u64 = 0xB2; // E6: DELETE / tombstone

// Status codes — E6 remap aligned with E2 spec.
// GET success: reply is stored u64 (bit 63 = 0).
// Status reply: bit 63 = 1 (REPLY_STATUS_BIT), lower bits = code.
pub const KV_OK: u64 = 0x00;
pub const KV_NOT_FOUND: u64 = 0x01;
pub const KV_FULL: u64 = 0x02;
pub const KV_INVALID_KEY: u64 = 0x03;
pub const KV_INVALID_VALUE: u64 = 0x04;
pub const KV_DENIED: u64 = 0x05; // E6 remap: was 0x01 in E4
pub const KV_IO_ERROR: u64 = 0x06; // Durable backend write/verify failure

// Reply discriminator: bit 63 = 1 indicates status code (not stored value).
pub const REPLY_STATUS_BIT: u64 = 0x8000_0000_0000_0000;

pub const KV_SLOT_COUNT: usize = 16;

// E4: Key owner class and capability checking.
// Silk-shell (domain 3) is the only authorized caller in E4.
// NOTE: This value must match silk-shell's domain ID as assigned by
// kernel/src/init.rs fixed spawn order (module_paths[2] = "silk-shell" -> domain_id=3).
pub const KV_SHELL_CALLER: u64 = 3;

// E13: Durable backend constants — dual-page atomic swap layout.
pub const DURABLE_PAGE_SIZE: usize = 512;
pub const DURABLE_REGION_SIZE: usize = DURABLE_PAGE_SIZE * 2;
pub const DURABLE_RECORD_COUNT: usize = KV_SLOT_COUNT;
pub const DURABLE_PAGE_A_OFFSET: usize = 0;
pub const DURABLE_PAGE_B_OFFSET: usize = DURABLE_PAGE_SIZE;
pub const DURABLE_PAGE_ID_MAGIC: u32 = 0x0000_A5A5;
pub const DURABLE_RECORD_MAGIC: u16 = 0xD5E5;
pub const DURABLE_FORMAT_VERSION: u8 = 0x01;

// Page header field offsets (within 512-byte page)
pub const PH_OFF_PAGE_ID: usize = 0; // 4 bytes: u32 magic
pub const PH_OFF_SEQ: usize = 4; // 4 bytes: u32 sequence number (1..=u32::MAX; 0 invalid)
pub const PH_OFF_CRC32: usize = 8; // 4 bytes: u32 CRC-32C of page (zeroed during compute)
pub const PH_OFF_RESERVED: usize = 12; // 4 bytes: zero
pub const PH_SIZE: usize = 16;

// Record field offsets (within 24-byte record, relative to record start)
pub const REC_OFF_MAGIC: usize = 0; // 2 bytes: u16 0xD5E5
pub const REC_OFF_VERSION: usize = 2; // 1 byte: u8 0x01
pub const REC_OFF_FLAGS: usize = 3; // 1 byte: bit0=active, bit1=tombstone
pub const REC_OFF_SLOT_ID: usize = 4; // 2 bytes: u16 slot index
pub const REC_OFF_CRC16: usize = 6; // 2 bytes: CRC-16-IBM of record
pub const REC_OFF_STATE: usize = 8; // 1 byte: 0=Empty, 1=Active, 2=Tombstoned
pub const REC_OFF_GENERATION: usize = 9; // 1 byte: write count (0 if empty, 1..=255 otherwise)
pub const REC_OFF_PAD: usize = 10; // 2 bytes: zero
pub const REC_OFF_KEY: usize = 12; // 4 bytes: u32 key
pub const REC_OFF_VAL: usize = 16; // 8 bytes: u64 value
pub const REC_SIZE: usize = 24;

// Compile-time geometry invariants for the dual-page durable format.
const _: () = assert!(PH_SIZE + DURABLE_RECORD_COUNT * REC_SIZE <= DURABLE_PAGE_SIZE);
const _: () = assert!(DURABLE_PAGE_A_OFFSET + DURABLE_PAGE_SIZE <= DURABLE_PAGE_B_OFFSET);
const _: () = assert!(DURABLE_PAGE_B_OFFSET + DURABLE_PAGE_SIZE <= DURABLE_REGION_SIZE);

/// Slot lifecycle states.
pub const SLOT_EMPTY: u8 = 0;
pub const SLOT_ACTIVE: u8 = 1;
pub const SLOT_TOMBSTONED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSlot {
    pub state: u8,      // 0=Empty, 1=Active, 2=Tombstoned
    pub generation: u8, // 0=never written, 1..=255=write count (wraps 255 -> 1)
    pub key: u32,
    pub val: u64,
}

impl KvSlot {
    pub const EMPTY: Self = Self {
        state: SLOT_EMPTY,
        generation: 0,
        key: 0,
        val: 0,
    };

    /// Bump slot generation (wraps 255 -> 1, never 0).
    #[inline]
    pub fn bump_generation(&mut self) {
        self.generation = if self.generation >= 255 {
            1
        } else {
            self.generation + 1
        };
    }
}

/// Identifies one of the two atomic swap pages in the durable region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSlot {
    A,
    B,
}

impl PageSlot {
    #[inline]
    pub const fn offset(self) -> usize {
        match self {
            PageSlot::A => DURABLE_PAGE_A_OFFSET,
            PageSlot::B => DURABLE_PAGE_B_OFFSET,
        }
    }

    #[inline]
    pub const fn other(self) -> Self {
        match self {
            PageSlot::A => PageSlot::B,
            PageSlot::B => PageSlot::A,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            PageSlot::A => "A",
            PageSlot::B => "B",
        }
    }
}

/// Outcome of inspecting both dual-page sequence numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageSelection {
    /// Currently authoritative valid page and its sequence number, if any.
    pub active: Option<(PageSlot, u32)>,
    /// Inactive page that should receive the next atomic snapshot.
    pub next_target: PageSlot,
    /// Sequence number to stamp onto `next_target` (always in `1..=u32::MAX`).
    pub next_seq: u32,
}

/// Advance a commit sequence number in the valid ring `1..=u32::MAX` (0 is reserved).
/// Never overflows or panics even at `u32::MAX`.
#[inline]
pub const fn next_seq(seq: u32) -> u32 {
    if seq == 0 || seq == u32::MAX {
        1
    } else {
        seq + 1
    }
}

/// Modular serial-number comparison on the ring `1..=u32::MAX` (modulus `M = 2^32 - 1`).
///
/// Returns `true` iff `a` is strictly newer than `b`.
/// Because `M = 2^32 - 1` is odd, for any distinct `a, b in 1..=u32::MAX`, the
/// forward distances `d(b -> a)` and `d(a -> b)` sum to `M` and can never tie:
/// exactly one lies in `1..=0x7FFF_FFFF`, giving a total antisymmetric order
/// across `u32::MAX -> 1` rollover.
#[inline]
pub const fn seq_is_newer(a: u32, b: u32) -> bool {
    if a == 0 || b == 0 || a == b {
        return false;
    }
    // Forward distance from `b` to `a` in the ring `1..=u32::MAX`:
    //   a > b => a - b
    //   a < b => (u32::MAX - b) + a   (since b >= a + 1, result <= u32::MAX - 1; cannot overflow)
    let forward_dist = if a > b { a - b } else { (u32::MAX - b) + a };
    forward_dist <= 0x7FFF_FFFF
}

/// Select the authoritative page and the next inactive write target from the two
/// validated page sequences (`None` or `Some(0)` means invalid/unreadable).
pub const fn select_pages(seq_a: Option<u32>, seq_b: Option<u32>) -> PageSelection {
    let seq_a = match seq_a {
        Some(0) => None,
        other => other,
    };
    let seq_b = match seq_b {
        Some(0) => None,
        other => other,
    };
    match (seq_a, seq_b) {
        (None, None) => PageSelection {
            active: None,
            next_target: PageSlot::A,
            next_seq: 1,
        },
        (Some(a), None) => PageSelection {
            active: Some((PageSlot::A, a)),
            next_target: PageSlot::B,
            next_seq: next_seq(a),
        },
        (None, Some(b)) => PageSelection {
            active: Some((PageSlot::B, b)),
            next_target: PageSlot::A,
            next_seq: next_seq(b),
        },
        (Some(a), Some(b)) => {
            // Tie-break on equal seq: Page A is authoritative, target Page B.
            if a == b || seq_is_newer(a, b) {
                PageSelection {
                    active: Some((PageSlot::A, a)),
                    next_target: PageSlot::B,
                    next_seq: next_seq(a),
                }
            } else {
                PageSelection {
                    active: Some((PageSlot::B, b)),
                    next_target: PageSlot::A,
                    next_seq: next_seq(b),
                }
            }
        }
    }
}

/// Parse a 64-bit IPC `arg0` into a 32-bit key without silent truncation.
/// Rejects any value whose upper 32 bits are non-zero.
#[inline]
pub const fn parse_ipc_key(raw_arg0: u64) -> Option<u32> {
    if raw_arg0 > u32::MAX as u64 {
        None
    } else {
        Some(raw_arg0 as u32)
    }
}

/// Return the owner class for a key.
/// 0 = invalid (key 0x00), 1 = shell range (0x01..=0x0F), 2 = reserved (0x10+).
#[inline]
pub const fn store_key_owner_class(key: u32) -> u8 {
    if key == 0 {
        0
    } else if key <= 0x0F {
        1
    } else {
        2
    }
}

/// Check whether `caller_pd` is authorized for operations on `key`.
/// E4: only silk-shell (domain 3) on shell range (0x01..=0x0F) is allowed.
#[inline]
pub const fn store_cap_allowed(caller_pd: u64, key: u32) -> bool {
    store_key_owner_class(key) == 1 && caller_pd == KV_SHELL_CALLER
}

/// Validate value envelope for known keys.
/// Rejects any value with bit 63 set (`REPLY_STATUS_BIT`).
/// Key 0x01: must have magic=0xAC, version=0x01, valid 7-bit XOR checksum.
#[inline]
pub const fn store_validate_value(key: u32, value: u64) -> bool {
    if value & REPLY_STATUS_BIT != 0 {
        return false;
    }
    if key == 0x01 {
        let b = value.to_le_bytes();
        if b[0] != 0xAC || b[1] != 0x01 {
            return false;
        }
        let chk = (b[0] ^ b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[5] ^ b[6]) & 0x7F;
        if b[7] != chk {
            return false;
        }
    }
    true
}

// ── E13: CRC helpers (Slice-by-8 CRC-32C + Slice-by-8 CRC-16-IBM) ───────────

const ZERO_TAIL_OFFSET: usize = PH_SIZE + DURABLE_RECORD_COUNT * REC_SIZE;

const fn build_crc32c_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut j = 0;
        while j < 256 {
            let prev = t[s - 1][j];
            t[s][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            j += 1;
        }
        s += 1;
    }
    t
}

static CRC32C_TABLES: [[u32; 256]; 8] = build_crc32c_tables();

/// Precomputed GF(2) nibble maps for advancing a raw CRC-32C state by the trailing
/// byte count after each record slot `idx` (`512 - (16 + (idx + 1) * 24)` bytes).
/// Note that slot 15's trailing distance is `ZERO_TAIL_LEN` (112 bytes).
const fn build_crc32c_slot_shifts() -> [[[u32; 16]; 8]; DURABLE_RECORD_COUNT] {
    let t0 = CRC32C_TABLES[0];
    let mut out = [[[0u32; 16]; 8]; DURABLE_RECORD_COUNT];
    let mut idx = 0;
    while idx < DURABLE_RECORD_COUNT {
        let shift_bytes = DURABLE_PAGE_SIZE - (PH_SIZE + (idx + 1) * REC_SIZE);
        let mut nib = 0;
        while nib < 8 {
            let mut val = 0;
            while val < 16 {
                let mut c = (val as u32) << (nib * 4);
                let mut k = 0;
                while k < shift_bytes {
                    c = t0[(c & 0xFF) as usize] ^ (c >> 8);
                    k += 1;
                }
                out[idx][nib][val] = c;
                val += 1;
            }
            nib += 1;
        }
        idx += 1;
    }
    out
}

static CRC32C_SLOT_SHIFTS: [[[u32; 16]; 8]; DURABLE_RECORD_COUNT] = build_crc32c_slot_shifts();

/// Precomputed GF(2) nibble map mapping `old_seq ^ new_seq` directly to its
/// contribution to the 512-byte page CRC-32C (`PH_OFF_SEQ = 4..8`, shifted by 504 bytes).
const fn build_crc32c_delta_seq() -> [[u32; 16]; 8] {
    let t0 = CRC32C_TABLES[0];
    let shift_bytes = DURABLE_PAGE_SIZE - (PH_OFF_SEQ + 4);
    let mut out = [[0u32; 16]; 8];
    let mut nib = 0;
    while nib < 8 {
        let mut val = 0;
        while val < 16 {
            let bytes = ((val as u32) << (nib * 4)).to_le_bytes();
            let mut c = 0u32;
            let mut b = 0;
            while b < 4 {
                c = t0[((c ^ bytes[b] as u32) & 0xFF) as usize] ^ (c >> 8);
                b += 1;
            }
            let mut k = 0;
            while k < shift_bytes {
                c = t0[(c & 0xFF) as usize] ^ (c >> 8);
                k += 1;
            }
            out[nib][val] = c;
            val += 1;
        }
        nib += 1;
    }
    out
}

static CRC32C_DELTA_SEQ: [[u32; 16]; 8] = build_crc32c_delta_seq();

#[inline]
fn apply_crc32c_nibble_map(table: &[[u32; 16]; 8], v: u32) -> u32 {
    table[0][(v & 0xF) as usize]
        ^ table[1][((v >> 4) & 0xF) as usize]
        ^ table[2][((v >> 8) & 0xF) as usize]
        ^ table[3][((v >> 12) & 0xF) as usize]
        ^ table[4][((v >> 16) & 0xF) as usize]
        ^ table[5][((v >> 20) & 0xF) as usize]
        ^ table[6][((v >> 24) & 0xF) as usize]
        ^ table[7][((v >> 28) & 0xF) as usize]
}

#[inline]
fn crc32c_step8(crc: u32, chunk: &[u8]) -> u32 {
    let low = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    let high = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    CRC32C_TABLES[7][(low & 0xFF) as usize]
        ^ CRC32C_TABLES[6][((low >> 8) & 0xFF) as usize]
        ^ CRC32C_TABLES[5][((low >> 16) & 0xFF) as usize]
        ^ CRC32C_TABLES[4][((low >> 24) & 0xFF) as usize]
        ^ CRC32C_TABLES[3][(high & 0xFF) as usize]
        ^ CRC32C_TABLES[2][((high >> 8) & 0xFF) as usize]
        ^ CRC32C_TABLES[1][((high >> 16) & 0xFF) as usize]
        ^ CRC32C_TABLES[0][((high >> 24) & 0xFF) as usize]
}

#[inline]
fn crc32c_raw(mut crc: u32, buf: &[u8]) -> u32 {
    let chunks = buf.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        crc = crc32c_step8(crc, chunk);
    }
    for &b in rem {
        crc = CRC32C_TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// Raw CRC-32C of a 24-byte XOR delta (init = 0) in 3 Slice-by-8 steps.
#[inline]
fn crc32c_raw_24(buf: &[u8; REC_SIZE]) -> u32 {
    let c = crc32c_step8(0, &buf[0..8]);
    let c = crc32c_step8(c, &buf[8..16]);
    crc32c_step8(c, &buf[16..24])
}

#[inline]
fn crc32c_append_zero_tail(crc: u32) -> u32 {
    apply_crc32c_nibble_map(&CRC32C_SLOT_SHIFTS[DURABLE_RECORD_COUNT - 1], crc)
}

#[inline]
fn crc32c_delta_seq(seq_xor: u32) -> u32 {
    apply_crc32c_nibble_map(&CRC32C_DELTA_SEQ, seq_xor)
}

#[inline]
fn crc32c_delta_record(slot_idx: usize, rec_xor: &[u8; REC_SIZE]) -> u32 {
    let raw = crc32c_raw_24(rec_xor);
    apply_crc32c_nibble_map(&CRC32C_SLOT_SHIFTS[slot_idx], raw)
}

/// Zero-copy page CRC-32C over all 512 bytes with the 4-byte `PH_OFF_CRC32` field treated as zero.
#[inline]
fn crc32c_page_full(page: &[u8; DURABLE_PAGE_SIZE]) -> u32 {
    let mut crc = crc32c_step8(!0u32, &page[0..8]);
    let hdr_hi = [0, 0, 0, 0, page[12], page[13], page[14], page[15]];
    crc = crc32c_step8(crc, &hdr_hi);
    for chunk in page[16..].chunks_exact(8) {
        crc = crc32c_step8(crc, chunk);
    }
    !crc
}

/// Page CRC-32C for canonical pages whose `PH_OFF_CRC32`, `PH_OFF_RESERVED`,
/// and trailing padding `[ZERO_TAIL_OFFSET..DURABLE_PAGE_SIZE]` are all zero.
#[inline]
fn crc32c_page_canonical(page: &[u8; DURABLE_PAGE_SIZE]) -> u32 {
    let mut crc = crc32c_step8(!0u32, &page[0..8]);
    const ZEROS8: [u8; 8] = [0u8; 8];
    crc = crc32c_step8(crc, &ZEROS8);
    for chunk in page[16..ZERO_TAIL_OFFSET].chunks_exact(8) {
        crc = crc32c_step8(crc, chunk);
    }
    !crc32c_append_zero_tail(crc)
}

/// CRC-32C (Castagnoli). Polynomial 0x1EDC6F41, reflected 0x82F63B78.
#[inline]
pub fn crc32c(buf: &[u8]) -> u32 {
    !crc32c_raw(!0u32, buf)
}

const fn build_crc16_ibm_tables() -> [[u16; 256]; 8] {
    let mut t = [[0u16; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x8005
            } else {
                c << 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut j = 0;
        while j < 256 {
            let prev = t[s - 1][j];
            t[s][j] = (prev << 8) ^ t[0][(prev >> 8) as usize];
            j += 1;
        }
        s += 1;
    }
    t
}

static CRC16_IBM_TABLES: [[u16; 256]; 8] = build_crc16_ibm_tables();

#[inline]
fn crc16_ibm_step8(crc: u16, chunk: &[u8]) -> u16 {
    CRC16_IBM_TABLES[7][(((crc >> 8) as u8) ^ chunk[0]) as usize]
        ^ CRC16_IBM_TABLES[6][((crc as u8) ^ chunk[1]) as usize]
        ^ CRC16_IBM_TABLES[5][chunk[2] as usize]
        ^ CRC16_IBM_TABLES[4][chunk[3] as usize]
        ^ CRC16_IBM_TABLES[3][chunk[4] as usize]
        ^ CRC16_IBM_TABLES[2][chunk[5] as usize]
        ^ CRC16_IBM_TABLES[1][chunk[6] as usize]
        ^ CRC16_IBM_TABLES[0][chunk[7] as usize]
}

/// Zero-copy CRC-16-IBM of a 24-byte durable record with its 2-byte `REC_OFF_CRC16`
/// field (bytes `6..8`) treated as zero.
#[inline]
fn crc16_ibm_record(rec: &[u8]) -> u16 {
    // Initial crc = 0 and bytes 6..8 are zeroed (T[1][0] == 0, T[0][0] == 0).
    let crc = CRC16_IBM_TABLES[7][rec[0] as usize]
        ^ CRC16_IBM_TABLES[6][rec[1] as usize]
        ^ CRC16_IBM_TABLES[5][rec[2] as usize]
        ^ CRC16_IBM_TABLES[4][rec[3] as usize]
        ^ CRC16_IBM_TABLES[3][rec[4] as usize]
        ^ CRC16_IBM_TABLES[2][rec[5] as usize];
    let crc = crc16_ibm_step8(crc, &rec[8..16]);
    crc16_ibm_step8(crc, &rec[16..24])
}

/// CRC-16-IBM (Slice-by-8). Polynomial 0x8005, initial 0x0000, no XOR out.
pub fn crc16_ibm(buf: &[u8]) -> u16 {
    let mut crc = 0x0000u16;
    let chunks = buf.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        crc = crc16_ibm_step8(crc, chunk);
    }
    for &b in rem {
        crc = (crc << 8) ^ CRC16_IBM_TABLES[0][(((crc >> 8) as u8) ^ b) as usize];
    }
    crc
}

/// Precomputed 8-byte headers (including valid CRC-16-IBM) for canonical `SLOT_EMPTY`
/// records `0..DURABLE_RECORD_COUNT` (remaining 16 bytes of an empty record are all zero).
const fn build_empty_rec_headers() -> [[u8; 8]; DURABLE_RECORD_COUNT] {
    let mut out = [[0u8; 8]; DURABLE_RECORD_COUNT];
    let magic = DURABLE_RECORD_MAGIC.to_le_bytes();
    let t0 = CRC16_IBM_TABLES[0];
    let mut i = 0;
    while i < DURABLE_RECORD_COUNT {
        let sid = (i as u16).to_le_bytes();
        let mut rec = [0u8; REC_SIZE];
        rec[0] = magic[0];
        rec[1] = magic[1];
        rec[2] = DURABLE_FORMAT_VERSION;
        rec[3] = 0;
        rec[4] = sid[0];
        rec[5] = sid[1];
        let mut crc = 0u16;
        let mut j = 0;
        while j < REC_SIZE {
            crc = (crc << 8) ^ t0[(((crc >> 8) as u8) ^ rec[j]) as usize];
            j += 1;
        }
        let crc_b = crc.to_le_bytes();
        out[i] = [
            magic[0],
            magic[1],
            DURABLE_FORMAT_VERSION,
            0,
            sid[0],
            sid[1],
            crc_b[0],
            crc_b[1],
        ];
        i += 1;
    }
    out
}

static EMPTY_REC_HEADERS: [[u8; 8]; DURABLE_RECORD_COUNT] = build_empty_rec_headers();

// ── E13: Page I/O backend abstraction ────────────────────────────────────────

/// Dual-page storage backend (RAM scaffold in V1; pluggable for block/NVM media).
pub trait PageBackend {
    /// Read a 512-byte page from `slot` into `buf`. Returns `false` on I/O error.
    fn read_page(&self, slot: PageSlot, buf: &mut [u8; DURABLE_PAGE_SIZE]) -> bool;

    /// Write a 512-byte page to `slot` and verify via readback. Returns `false` on failure.
    fn write_page(&mut self, slot: PageSlot, buf: &[u8; DURABLE_PAGE_SIZE]) -> bool;
}

/// Bounds-checked 1024-byte RAM-backed dual-page storage (V1 scaffold).
pub struct RamPageBackend {
    region: [u8; DURABLE_REGION_SIZE],
}

impl RamPageBackend {
    pub const fn new() -> Self {
        Self {
            region: [0u8; DURABLE_REGION_SIZE],
        }
    }

    /// Bounds-checked page read at an arbitrary byte offset.
    pub fn read_at(&self, page_offset: usize, buf: &mut [u8; DURABLE_PAGE_SIZE]) -> bool {
        let Some(end) = page_offset.checked_add(DURABLE_PAGE_SIZE) else {
            return false;
        };
        if end > self.region.len() {
            return false;
        }
        buf.copy_from_slice(&self.region[page_offset..end]);
        true
    }

    /// Bounds-checked page write + readback verification at an arbitrary byte offset.
    pub fn write_at(&mut self, page_offset: usize, buf: &[u8; DURABLE_PAGE_SIZE]) -> bool {
        let Some(end) = page_offset.checked_add(DURABLE_PAGE_SIZE) else {
            return false;
        };
        if end > self.region.len() {
            return false;
        }
        let dst = &mut self.region[page_offset..end];
        dst.copy_from_slice(buf);
        dst == &buf[..]
    }

    /// Inspect raw backing bytes (useful for diagnostics and tests).
    pub fn raw(&self) -> &[u8; DURABLE_REGION_SIZE] {
        &self.region
    }

    /// Mutate raw backing bytes (useful for fault-injection tests).
    pub fn raw_mut(&mut self) -> &mut [u8; DURABLE_REGION_SIZE] {
        &mut self.region
    }
}

impl Default for RamPageBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl PageBackend for RamPageBackend {
    fn read_page(&self, slot: PageSlot, buf: &mut [u8; DURABLE_PAGE_SIZE]) -> bool {
        self.read_at(slot.offset(), buf)
    }

    fn write_page(&mut self, slot: PageSlot, buf: &[u8; DURABLE_PAGE_SIZE]) -> bool {
        self.write_at(slot.offset(), buf)
    }
}

// ── E13: Page validation & encoding ──────────────────────────────────────────

#[inline]
const fn expected_flags_for_state(state: u8) -> u8 {
    match state {
        SLOT_ACTIVE => 0x01,
        SLOT_TOMBSTONED => 0x02,
        _ => 0x00,
    }
}

/// Validate a 512-byte page: magic, non-zero seq, zero reserved header, and CRC-32C.
pub fn durable_validate_page(page: &[u8; DURABLE_PAGE_SIZE]) -> bool {
    let page_id = u32::from_le_bytes([page[0], page[1], page[2], page[3]]);
    if page_id != DURABLE_PAGE_ID_MAGIC {
        return false;
    }
    let seq = u32::from_le_bytes([page[4], page[5], page[6], page[7]]);
    if seq == 0 {
        return false;
    }
    if page[PH_OFF_RESERVED..PH_OFF_RESERVED + 4] != [0u8; 4] {
        return false;
    }
    let stored_crc = u32::from_le_bytes([page[8], page[9], page[10], page[11]]);
    stored_crc == crc32c_page_full(page)
}

/// Return the sequence number of a validated page, or `None` if invalid.
pub fn durable_page_seq(page: &[u8; DURABLE_PAGE_SIZE]) -> Option<u32> {
    if durable_validate_page(page) {
        Some(u32::from_le_bytes([page[4], page[5], page[6], page[7]]))
    } else {
        None
    }
}

/// Encode a single slot record into its 24-byte slice inside a page buffer.
#[inline]
fn encode_record_into(dst: &mut [u8], slot_idx: usize, slot: &KvSlot) {
    if slot.state == SLOT_EMPTY && slot.generation == 0 && slot.key == 0 && slot.val == 0 {
        dst[0..8].copy_from_slice(&EMPTY_REC_HEADERS[slot_idx]);
        dst[8..REC_SIZE].fill(0);
        return;
    }
    dst[REC_OFF_MAGIC..REC_OFF_MAGIC + 2].copy_from_slice(&DURABLE_RECORD_MAGIC.to_le_bytes());
    dst[REC_OFF_VERSION] = DURABLE_FORMAT_VERSION;
    dst[REC_OFF_FLAGS] = expected_flags_for_state(slot.state);
    dst[REC_OFF_SLOT_ID..REC_OFF_SLOT_ID + 2].copy_from_slice(&(slot_idx as u16).to_le_bytes());
    dst[REC_OFF_CRC16..REC_OFF_CRC16 + 2].copy_from_slice(&[0u8; 2]);
    dst[REC_OFF_STATE] = slot.state;
    dst[REC_OFF_GENERATION] = slot.generation;
    dst[REC_OFF_PAD..REC_OFF_PAD + 2].copy_from_slice(&[0u8; 2]);
    dst[REC_OFF_KEY..REC_OFF_KEY + 4].copy_from_slice(&slot.key.to_le_bytes());
    dst[REC_OFF_VAL..REC_OFF_VAL + 8].copy_from_slice(&slot.val.to_le_bytes());

    let rec_crc = crc16_ibm_record(dst);
    dst[REC_OFF_CRC16..REC_OFF_CRC16 + 2].copy_from_slice(&rec_crc.to_le_bytes());
}

/// Build a full 512-byte page snapshot from the 16-slot RAM table.
/// `seq` must be non-zero (`0` is normalized to `1` to uphold format invariants).
pub fn durable_build_page(slots: &[KvSlot; KV_SLOT_COUNT], seq: u32) -> [u8; DURABLE_PAGE_SIZE] {
    let seq = if seq == 0 { 1 } else { seq };
    let mut page = [0u8; DURABLE_PAGE_SIZE];

    page[PH_OFF_PAGE_ID..PH_OFF_PAGE_ID + 4].copy_from_slice(&DURABLE_PAGE_ID_MAGIC.to_le_bytes());
    page[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&seq.to_le_bytes());
    // PH_OFF_CRC32 and PH_OFF_RESERVED remain zero during CRC computation.

    for i in 0..DURABLE_RECORD_COUNT {
        let off = PH_SIZE + i * REC_SIZE;
        let slot = &slots[i];
        if slot.state == SLOT_EMPTY && slot.generation == 0 && slot.key == 0 && slot.val == 0 {
            // Bytes 8..24 are already zeroed in `page`.
            page[off..off + 8].copy_from_slice(&EMPTY_REC_HEADERS[i]);
        } else {
            encode_record_into(&mut page[off..off + REC_SIZE], i, slot);
        }
    }

    let page_crc = crc32c_page_canonical(&page);
    page[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&page_crc.to_le_bytes());
    page
}

/// Statistics returned from hydrating a durable page into RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadStats {
    pub seq: u32,
    pub total: u32,
    pub valid: u32,
    pub corrupt: u32,
}

/// Validate and decode a single 24-byte record at slot `i` without copying to stack.
#[inline]
fn decode_record_single(page: &[u8; DURABLE_PAGE_SIZE], i: usize) -> Option<KvSlot> {
    let off = PH_SIZE + i * REC_SIZE;
    let rec = &page[off..off + REC_SIZE];

    // Fast path for canonical empty slots (precomputed header + 16 zero bytes).
    if rec[0..8] == EMPTY_REC_HEADERS[i]
        && (u64::from_le_bytes([
            rec[8], rec[9], rec[10], rec[11], rec[12], rec[13], rec[14], rec[15],
        ]) | u64::from_le_bytes([
            rec[16], rec[17], rec[18], rec[19], rec[20], rec[21], rec[22], rec[23],
        ])) == 0
    {
        return Some(KvSlot::EMPTY);
    }

    let magic = u16::from_le_bytes([rec[REC_OFF_MAGIC], rec[REC_OFF_MAGIC + 1]]);
    if magic != DURABLE_RECORD_MAGIC || rec[REC_OFF_VERSION] != DURABLE_FORMAT_VERSION {
        return None;
    }

    let slot_id = u16::from_le_bytes([rec[REC_OFF_SLOT_ID], rec[REC_OFF_SLOT_ID + 1]]);
    if slot_id as usize != i {
        return None;
    }

    let state = rec[REC_OFF_STATE];
    if state > SLOT_TOMBSTONED || rec[REC_OFF_FLAGS] != expected_flags_for_state(state) {
        return None;
    }
    if rec[REC_OFF_PAD] != 0 || rec[REC_OFF_PAD + 1] != 0 {
        return None;
    }

    let generation = rec[REC_OFF_GENERATION];
    let key = u32::from_le_bytes([
        rec[REC_OFF_KEY],
        rec[REC_OFF_KEY + 1],
        rec[REC_OFF_KEY + 2],
        rec[REC_OFF_KEY + 3],
    ]);
    let val = u64::from_le_bytes([
        rec[REC_OFF_VAL],
        rec[REC_OFF_VAL + 1],
        rec[REC_OFF_VAL + 2],
        rec[REC_OFF_VAL + 3],
        rec[REC_OFF_VAL + 4],
        rec[REC_OFF_VAL + 5],
        rec[REC_OFF_VAL + 6],
        rec[REC_OFF_VAL + 7],
    ]);

    // Enforce per-state record invariants before paying for CRC-16 so malformed records
    // fail fast and cannot poison GET replies (e.g., bit 63 set).
    let invariants_ok = match state {
        SLOT_EMPTY => key == 0 && val == 0 && generation == 0,
        SLOT_ACTIVE => key != 0 && generation != 0 && (val & REPLY_STATUS_BIT) == 0,
        SLOT_TOMBSTONED => key != 0 && generation != 0,
        _ => false,
    };
    if !invariants_ok {
        return None;
    }

    let stored_rec_crc = u16::from_le_bytes([rec[REC_OFF_CRC16], rec[REC_OFF_CRC16 + 1]]);
    if crc16_ibm_record(rec) != stored_rec_crc {
        return None;
    }

    Some(KvSlot {
        state,
        generation,
        key,
        val,
    })
}

/// Decode all 16 records of a validated page into `out`, resetting corrupt slots to `KvSlot::EMPTY`.
pub fn decode_page_records(
    page: &[u8; DURABLE_PAGE_SIZE],
    seq: u32,
    out: &mut [KvSlot; KV_SLOT_COUNT],
) -> LoadStats {
    *out = [KvSlot::EMPTY; KV_SLOT_COUNT];

    let mut valid: u32 = 0;
    let mut corrupt: u32 = 0;
    // O(1) duplicate-key tracking: 16-bit bitmask for shell keys 1..=15 plus
    // 32-slot open-addressed hash set for any arbitrary u32 keys >= 16.
    let mut seen_small: u16 = 0;
    let mut seen_large = [0u32; 32];
    let mut has_large = false;

    for i in 0..DURABLE_RECORD_COUNT {
        let Some(slot) = decode_record_single(page, i) else {
            corrupt += 1;
            continue;
        };

        if slot.state != SLOT_EMPTY {
            if slot.key < 16 {
                let bit = 1u16 << slot.key;
                if seen_small & bit != 0 {
                    corrupt += 1;
                    continue;
                }
                seen_small |= bit;
            } else {
                // Open-addressed hash set (keys are always != 0 for non-empty slots).
                let mut h = (slot.key.wrapping_mul(0x9E37_79B9) >> 27) as usize;
                let mut duplicate = false;
                if has_large {
                    loop {
                        let cur = seen_large[h];
                        if cur == 0 {
                            seen_large[h] = slot.key;
                            break;
                        }
                        if cur == slot.key {
                            duplicate = true;
                            break;
                        }
                        h = (h + 1) & 31;
                    }
                } else {
                    seen_large[h] = slot.key;
                    has_large = true;
                }
                if duplicate {
                    corrupt += 1;
                    continue;
                }
            }
        }

        out[i] = slot;
        valid += 1;
    }

    LoadStats {
        seq,
        total: DURABLE_RECORD_COUNT as u32,
        valid,
        corrupt,
    }
}

/// Returns `true` if `page` (already page-CRC validated) contains at least one valid
/// record. Short-circuits on the first valid record; because every preceding record was
/// invalid, the first valid record can never collide as a duplicate key.
#[inline]
fn page_has_valid_record(page: &[u8; DURABLE_PAGE_SIZE]) -> bool {
    for i in 0..DURABLE_RECORD_COUNT {
        if decode_record_single(page, i).is_some() {
            return true;
        }
    }
    false
}

// ── Structured log events & rate-limit budgets ───────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreEvent {
    DurableInit {
        ok: bool,
    },
    DurableLoad {
        seq: u32,
        records: u32,
        valid: u32,
        corrupt: u32,
    },
    DurableAllCorrupt,
    DurableWrite {
        first_key: u32,
        seq: u32,
        page: PageSlot,
    },
    DurableWriteFail,
    KeyInvalid {
        caller: u64,
        raw_key: u64,
    },
    PolicyDeny {
        caller: u64,
        key: u32,
        class: u8,
        detailed: bool,
    },
    PolicyAllow {
        caller: u64,
        key: u32,
        op: &'static str,
    },
    ValueInvalid {
        caller: u64,
        key: u32,
    },
    PutReject {
        caller: u64,
        key: u64,
        status: &'static str,
        reason: &'static str,
    },
    PutAllow {
        caller: u64,
        key: u32,
        state: u8,
        gen: u8,
    },
    KvPut {
        key: u32,
        was_update: bool,
    },
    GetReject {
        caller: u64,
        key: u64,
        status: &'static str,
        reason: &'static str,
    },
    GetAllow {
        caller: u64,
        key: u32,
        gen: u8,
    },
    KvGet {
        key: u32,
        hit: bool,
    },
    DeleteReject {
        caller: u64,
        key: u64,
        status: &'static str,
        reason: &'static str,
    },
    DeleteAllow {
        caller: u64,
        key: u32,
        gen: Option<u8>,
        reason: &'static str,
    },
    TombstoneRecord {
        key: u32,
        slot: usize,
        gen: u8,
        reason: &'static str,
    },
    TombstoneGet {
        key: u32,
        slot: usize,
        gen: u8,
    },
    TombstoneRevive {
        key: u32,
        old_gen: u8,
    },
    GenerationBump {
        key: u32,
        slot: usize,
        gen: u8,
        op: &'static str,
    },
    ReplyError {
        caller: u64,
        op: u64,
    },
}

pub trait EventSink {
    fn emit(&mut self, event: StoreEvent);
}

pub struct NullSink;

impl EventSink for NullSink {
    #[inline]
    fn emit(&mut self, _event: StoreEvent) {}
}

struct LogBudgets {
    put: u32,
    get: u32,
    policy_allow: u32,
    policy_deny: u32,
    key_invalid: u32,
    value_invalid: u32,
    reply_error: u32,
    generation_bump: u32,
    tombstone_record: u32,
    tombstone_get: u32,
    tombstone_revive: u32,
    put_allow: u32,
    put_reject: u32,
    get_allow: u32,
    get_reject: u32,
    delete_allow: u32,
    delete_reject: u32,
    durable_write: u32,
    durable_write_fail: u32,
}

impl LogBudgets {
    const fn new() -> Self {
        Self {
            put: 32,
            get: 32,
            policy_allow: 32,
            policy_deny: 32,
            key_invalid: 8,
            value_invalid: 8,
            reply_error: 8,
            generation_bump: 64,
            tombstone_record: 32,
            tombstone_get: 32,
            tombstone_revive: 16,
            put_allow: 32,
            put_reject: 16,
            get_allow: 32,
            get_reject: 16,
            delete_allow: 16,
            delete_reject: 8,
            durable_write: 16,
            durable_write_fail: 8,
        }
    }
}

#[inline]
fn take_budget(counter: &mut u32) -> bool {
    if *counter > 0 {
        *counter -= 1;
        true
    } else {
        false
    }
}

// ── SexStore state machine ───────────────────────────────────────────────────

const SLOT_NONE: u8 = 0xFF;

pub struct SexStore<B: PageBackend> {
    slots: [KvSlot; KV_SLOT_COUNT],
    /// O(1) direct index for shell keys `0..KV_SLOT_COUNT` (`SLOT_NONE` = absent).
    shell_index: [u8; KV_SLOT_COUNT],
    /// Bit `i` set iff `slots[i].state == SLOT_EMPTY`.
    empty_mask: u16,
    /// Bit `i` set iff `slots[i].state == SLOT_TOMBSTONED`.
    tombstone_mask: u16,
    /// Cached `(next_target, next_seq)` for dual-page ping-pong commits.
    /// Automatically invalidated on `backend_mut()` or any write failure.
    durable_cache: Option<(PageSlot, u32)>,
    /// Incremental canonical page buffer synchronized with `slots` so single-slot
    /// `PUT`/`DEL` only re-encodes 1 record (24 bytes) and updates page CRC-32C in O(1)
    /// via GF(2) delta folding.
    page_buf: [u8; DURABLE_PAGE_SIZE],
    page_buf_seq: u32,
    page_buf_crc: u32,
    page_buf_synced: bool,
    backend: B,
    budgets: LogBudgets,
}

impl<B: PageBackend> SexStore<B> {
    pub const fn new(backend: B) -> Self {
        Self {
            slots: [KvSlot::EMPTY; KV_SLOT_COUNT],
            shell_index: [SLOT_NONE; KV_SLOT_COUNT],
            empty_mask: 0xFFFF,
            tombstone_mask: 0,
            durable_cache: None,
            page_buf: [0u8; DURABLE_PAGE_SIZE],
            page_buf_seq: 0,
            page_buf_crc: 0,
            page_buf_synced: false,
            backend,
            budgets: LogBudgets::new(),
        }
    }

    pub fn slots(&self) -> &[KvSlot; KV_SLOT_COUNT] {
        &self.slots
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        // External code may mutate backing storage or fault-injection flags;
        // force the next durable write to re-probe both pages cleanly.
        self.durable_cache = None;
        &mut self.backend
    }

    #[inline]
    fn find_slot(&self, key: u32) -> Option<usize> {
        let k = key as usize;
        if k < KV_SLOT_COUNT {
            let idx = self.shell_index[k];
            if (idx as usize) < KV_SLOT_COUNT {
                return Some(idx as usize);
            }
            return None;
        }
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.state != SLOT_EMPTY && slot.key == key {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    fn set_slot(&mut self, idx: usize, new_slot: KvSlot) {
        let old = self.slots[idx];
        if old.state != SLOT_EMPTY && (old.key as usize) < KV_SLOT_COUNT {
            if self.shell_index[old.key as usize] == idx as u8 {
                self.shell_index[old.key as usize] = SLOT_NONE;
            }
        }
        let bit = 1u16 << idx;
        self.empty_mask &= !bit;
        self.tombstone_mask &= !bit;
        match new_slot.state {
            SLOT_EMPTY => self.empty_mask |= bit,
            SLOT_TOMBSTONED => self.tombstone_mask |= bit,
            _ => {}
        }
        if new_slot.state != SLOT_EMPTY && (new_slot.key as usize) < KV_SLOT_COUNT {
            self.shell_index[new_slot.key as usize] = idx as u8;
        }
        self.slots[idx] = new_slot;
    }

    fn rebuild_index(&mut self) {
        self.shell_index = [SLOT_NONE; KV_SLOT_COUNT];
        self.empty_mask = 0;
        self.tombstone_mask = 0;
        for (i, slot) in self.slots.iter().enumerate() {
            let bit = 1u16 << i;
            match slot.state {
                SLOT_EMPTY => self.empty_mask |= bit,
                SLOT_TOMBSTONED => {
                    self.tombstone_mask |= bit;
                    if (slot.key as usize) < KV_SLOT_COUNT {
                        self.shell_index[slot.key as usize] = i as u8;
                    }
                }
                _ => {
                    if (slot.key as usize) < KV_SLOT_COUNT {
                        self.shell_index[slot.key as usize] = i as u8;
                    }
                }
            }
        }
    }

    fn sync_page_buf(&mut self, seq: u32) {
        self.page_buf = [0u8; DURABLE_PAGE_SIZE];
        self.page_buf[PH_OFF_PAGE_ID..PH_OFF_PAGE_ID + 4]
            .copy_from_slice(&DURABLE_PAGE_ID_MAGIC.to_le_bytes());
        self.page_buf[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&seq.to_le_bytes());
        for i in 0..DURABLE_RECORD_COUNT {
            let off = PH_SIZE + i * REC_SIZE;
            let slot = &self.slots[i];
            if slot.state == SLOT_EMPTY && slot.generation == 0 && slot.key == 0 && slot.val == 0 {
                self.page_buf[off..off + 8].copy_from_slice(&EMPTY_REC_HEADERS[i]);
            } else {
                encode_record_into(&mut self.page_buf[off..off + REC_SIZE], i, slot);
            }
        }
        let crc = crc32c_page_canonical(&self.page_buf);
        self.page_buf[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&crc.to_le_bytes());
        self.page_buf_seq = seq;
        self.page_buf_crc = crc;
        self.page_buf_synced = true;
    }

    fn read_both_pages(
        &self,
    ) -> (
        ([u8; DURABLE_PAGE_SIZE], Option<u32>),
        ([u8; DURABLE_PAGE_SIZE], Option<u32>),
    ) {
        let mut page_a = [0u8; DURABLE_PAGE_SIZE];
        let mut page_b = [0u8; DURABLE_PAGE_SIZE];
        let seq_a = if self.backend.read_page(PageSlot::A, &mut page_a) {
            durable_page_seq(&page_a)
        } else {
            None
        };
        let seq_b = if self.backend.read_page(PageSlot::B, &mut page_b) {
            durable_page_seq(&page_b)
        } else {
            None
        };
        ((page_a, seq_a), (page_b, seq_b))
    }

    /// Initialize durable backend on first boot (both pages invalid).
    /// Writes current RAM state to page A with `seq = 1`.
    pub fn durable_init(&mut self, sink: &mut dyn EventSink) -> bool {
        let ((_, seq_a), (_, seq_b)) = self.read_both_pages();
        if seq_a.is_none() && seq_b.is_none() {
            let snapshot = durable_build_page(&self.slots, 1);
            let ok = self.backend.write_page(PageSlot::A, &snapshot);
            if ok {
                let crc = u32::from_le_bytes([
                    snapshot[PH_OFF_CRC32],
                    snapshot[PH_OFF_CRC32 + 1],
                    snapshot[PH_OFF_CRC32 + 2],
                    snapshot[PH_OFF_CRC32 + 3],
                ]);
                self.page_buf = snapshot;
                self.page_buf_seq = 1;
                self.page_buf_crc = crc;
                self.page_buf_synced = true;
                self.durable_cache = Some((PageSlot::B, 2));
            } else {
                self.durable_cache = None;
            }
            sink.emit(StoreEvent::DurableInit { ok });
            true
        } else {
            false
        }
    }

    /// Hydrate RAM table from the authoritative durable page.
    /// Falls back to the peer page if the authoritative page fails CRC-32C or has zero valid records.
    pub fn durable_load_into_ram(&mut self, sink: &mut dyn EventSink) -> LoadStats {
        let ((page_a, seq_a), (page_b, seq_b)) = self.read_both_pages();
        let selection = select_pages(seq_a, seq_b);

        let Some((primary_slot, primary_seq)) = selection.active else {
            self.slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
            self.rebuild_index();
            self.page_buf_synced = false;
            self.durable_cache = Some((PageSlot::A, 1));
            return LoadStats {
                seq: 0,
                total: 0,
                valid: 0,
                corrupt: 0,
            };
        };

        let (primary_page, peer_opt) = match primary_slot {
            PageSlot::A => (&page_a, seq_b.map(|s| (&page_b, s))),
            PageSlot::B => (&page_b, seq_a.map(|s| (&page_a, s))),
        };

        let mut stats = decode_page_records(primary_page, primary_seq, &mut self.slots);
        let mut next_write = (selection.next_target, selection.next_seq);

        // If the newer page had a valid page CRC-32C but zero valid records,
        // recover from the valid peer page if it contains usable records.
        if stats.total > 0 && stats.valid == 0 {
            if let Some((peer_page, peer_seq)) = peer_opt {
                let mut peer_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
                let peer_stats = decode_page_records(peer_page, peer_seq, &mut peer_slots);
                if peer_stats.valid > 0 {
                    self.slots = peer_slots;
                    stats = peer_stats;
                    // Overwrite the corrupt newer primary page on next commit rather
                    // than clobbering the good peer page.
                    next_write = (primary_slot, next_seq(peer_seq));
                }
            }
        }

        self.rebuild_index();
        self.page_buf_synced = false;
        self.durable_cache = Some(next_write);

        sink.emit(StoreEvent::DurableLoad {
            seq: stats.seq,
            records: stats.total,
            valid: stats.valid,
            corrupt: stats.corrupt,
        });
        if stats.total > 0 && stats.valid == 0 {
            sink.emit(StoreEvent::DurableAllCorrupt);
        }
        stats
    }

    /// Convenience boot sequence: initialize if blank, then load authoritative page into RAM.
    pub fn init_and_load(&mut self, sink: &mut dyn EventSink) -> LoadStats {
        self.durable_init(sink);
        self.durable_load_into_ram(sink)
    }

    fn resolve_write_target(&self) -> (PageSlot, u32) {
        if let Some(cached) = self.durable_cache {
            return cached;
        }
        let ((page_a, raw_a), (page_b, raw_b)) = self.read_both_pages();
        let usable_a = raw_a.filter(|_| page_has_valid_record(&page_a));
        let usable_b = raw_b.filter(|_| page_has_valid_record(&page_b));
        // Treat a CRC-valid page with 0 valid records as corrupt during write target
        // selection so we overwrite the corrupt page instead of clobbering the good peer.
        // If both pages are CRC-valid yet have 0 valid records, advance past the higher
        // raw sequence so the newly written valid page wins cleanly on reboot.
        let selection = if usable_a.is_some() || usable_b.is_some() {
            select_pages(usable_a, usable_b)
        } else {
            select_pages(raw_a, raw_b)
        };
        (selection.next_target, selection.next_seq)
    }

    /// Persist a single-slot mutation (or unchanged snapshot on `delta == None`) to the
    /// inactive durable page using the incremental shadow page buffer.
    /// Commits `delta` into RAM + index iff write + readback verification succeeds;
    /// otherwise rolls back the shadow record and leaves RAM untouched.
    fn durable_commit_delta(
        &mut self,
        delta: Option<(usize, KvSlot)>,
        sink: &mut dyn EventSink,
    ) -> bool {
        let (target, seq) = self.resolve_write_target();
        let seq = if seq == 0 { 1 } else { seq };

        if !self.page_buf_synced {
            self.sync_page_buf(seq);
        }

        let old_seq = self.page_buf_seq;
        let old_crc = self.page_buf_crc;
        let mut new_crc = old_crc ^ crc32c_delta_seq(old_seq ^ seq);

        let mut saved_rec = [0u8; REC_SIZE];
        if let Some((idx, ref new_slot)) = delta {
            let off = PH_SIZE + idx * REC_SIZE;
            saved_rec.copy_from_slice(&self.page_buf[off..off + REC_SIZE]);
            encode_record_into(&mut self.page_buf[off..off + REC_SIZE], idx, new_slot);
            let mut rec_xor = [0u8; REC_SIZE];
            for j in 0..REC_SIZE {
                rec_xor[j] = saved_rec[j] ^ self.page_buf[off + j];
            }
            new_crc ^= crc32c_delta_record(idx, &rec_xor);
        }

        self.page_buf[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&seq.to_le_bytes());
        self.page_buf[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&new_crc.to_le_bytes());
        debug_assert_eq!(new_crc, crc32c_page_canonical(&self.page_buf));

        if self.backend.write_page(target, &self.page_buf) {
            self.page_buf_seq = seq;
            self.page_buf_crc = new_crc;
            if let Some((idx, new_slot)) = delta {
                self.set_slot(idx, new_slot);
            }
            self.durable_cache = Some((target.other(), next_seq(seq)));
            if take_budget(&mut self.budgets.durable_write) {
                sink.emit(StoreEvent::DurableWrite {
                    first_key: self.slots[0].key,
                    seq,
                    page: target,
                });
            }
            true
        } else {
            if let Some((idx, _)) = delta {
                let off = PH_SIZE + idx * REC_SIZE;
                self.page_buf[off..off + REC_SIZE].copy_from_slice(&saved_rec);
            }
            self.page_buf[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&old_seq.to_le_bytes());
            self.page_buf[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&old_crc.to_le_bytes());
            self.durable_cache = None;
            if take_budget(&mut self.budgets.durable_write_fail) {
                sink.emit(StoreEvent::DurableWriteFail);
            }
            false
        }
    }

    /// Handle a single PDX request and return the u64 reply payload.
    pub fn handle_message(
        &mut self,
        caller: u64,
        type_id: u64,
        arg0: u64,
        arg1: u64,
        _arg2: u64,
        sink: &mut dyn EventSink,
    ) -> u64 {
        match type_id {
            OP_KV_PUT => self.handle_put(caller, arg0, arg1, sink),
            OP_KV_GET => self.handle_get(caller, arg0, sink),
            OP_KV_DEL => self.handle_del(caller, arg0, sink),
            _ => {
                if take_budget(&mut self.budgets.reply_error) {
                    sink.emit(StoreEvent::ReplyError {
                        caller,
                        op: type_id,
                    });
                }
                0
            }
        }
    }

    fn handle_put(
        &mut self,
        caller: u64,
        raw_key: u64,
        val: u64,
        sink: &mut dyn EventSink,
    ) -> u64 {
        let Some(key) = parse_ipc_key(raw_key) else {
            if take_budget(&mut self.budgets.key_invalid) {
                sink.emit(StoreEvent::KeyInvalid { caller, raw_key });
            }
            if take_budget(&mut self.budgets.put_reject) {
                sink.emit(StoreEvent::PutReject {
                    caller,
                    key: raw_key,
                    status: "invalid_key",
                    reason: "key_overflow",
                });
            }
            return REPLY_STATUS_BIT | KV_INVALID_KEY;
        };

        let cls = store_key_owner_class(key);
        if !store_cap_allowed(caller, key) {
            if cls == 0 {
                if take_budget(&mut self.budgets.key_invalid) {
                    sink.emit(StoreEvent::KeyInvalid { caller, raw_key: 0 });
                }
            } else if take_budget(&mut self.budgets.policy_deny) {
                sink.emit(StoreEvent::PolicyDeny {
                    caller,
                    key,
                    class: cls,
                    detailed: true,
                });
            }
            if take_budget(&mut self.budgets.put_reject) {
                let (status, reason) = if cls == 0 {
                    ("invalid_key", "zero_key")
                } else {
                    ("denied", "no_cap")
                };
                sink.emit(StoreEvent::PutReject {
                    caller,
                    key: key as u64,
                    status,
                    reason,
                });
            }
            return REPLY_STATUS_BIT | if cls == 0 { KV_INVALID_KEY } else { KV_DENIED };
        }
        if take_budget(&mut self.budgets.policy_allow) {
            sink.emit(StoreEvent::PolicyAllow {
                caller,
                key,
                op: "PUT",
            });
        }

        if !store_validate_value(key, val) {
            if take_budget(&mut self.budgets.value_invalid) {
                sink.emit(StoreEvent::ValueInvalid { caller, key });
            }
            if take_budget(&mut self.budgets.put_reject) {
                sink.emit(StoreEvent::PutReject {
                    caller,
                    key: key as u64,
                    status: "invalid_value",
                    reason: "envelope_fail",
                });
            }
            return REPLY_STATUS_BIT | KV_INVALID_VALUE;
        }

        // O(1) lookup for existing slot (active or tombstoned).
        let (reply, was_update) = if let Some(idx) = self.find_slot(key) {
            let mut next_slot = self.slots[idx];
            let was_tombstoned = next_slot.state == SLOT_TOMBSTONED;
            let old_gen = next_slot.generation;
            next_slot.val = val;
            if was_tombstoned {
                next_slot.state = SLOT_ACTIVE;
            }
            next_slot.bump_generation();
            let new_gen = next_slot.generation;
            let new_state = next_slot.state;

            if self.durable_commit_delta(Some((idx, next_slot)), sink) {
                if was_tombstoned && take_budget(&mut self.budgets.tombstone_revive) {
                    sink.emit(StoreEvent::TombstoneRevive { key, old_gen });
                }
                if take_budget(&mut self.budgets.generation_bump) {
                    let op = if was_tombstoned { "revive" } else { "put" };
                    sink.emit(StoreEvent::GenerationBump {
                        key,
                        slot: idx,
                        gen: new_gen,
                        op,
                    });
                }
                if take_budget(&mut self.budgets.put_allow) {
                    sink.emit(StoreEvent::PutAllow {
                        caller,
                        key,
                        state: new_state,
                        gen: new_gen,
                    });
                }
                (REPLY_STATUS_BIT | KV_OK, true)
            } else {
                if take_budget(&mut self.budgets.put_reject) {
                    sink.emit(StoreEvent::PutReject {
                        caller,
                        key: key as u64,
                        status: "io_error",
                        reason: "durable_write_fail",
                    });
                }
                (REPLY_STATUS_BIT | KV_IO_ERROR, true)
            }
        } else {
            // O(1) bitmask selection: lowest empty slot, else lowest tombstoned slot.
            let target = if self.empty_mask != 0 {
                Some((self.empty_mask.trailing_zeros() as usize, "insert"))
            } else if self.tombstone_mask != 0 {
                Some((self.tombstone_mask.trailing_zeros() as usize, "reclaim"))
            } else {
                None
            };

            if let Some((idx, op)) = target {
                let next_slot = KvSlot {
                    state: SLOT_ACTIVE,
                    generation: 1,
                    key,
                    val,
                };
                if self.durable_commit_delta(Some((idx, next_slot)), sink) {
                    if take_budget(&mut self.budgets.generation_bump) {
                        sink.emit(StoreEvent::GenerationBump {
                            key,
                            slot: idx,
                            gen: 1,
                            op,
                        });
                    }
                    if take_budget(&mut self.budgets.put_allow) {
                        sink.emit(StoreEvent::PutAllow {
                            caller,
                            key,
                            state: SLOT_ACTIVE,
                            gen: 1,
                        });
                    }
                    (REPLY_STATUS_BIT | KV_OK, false)
                } else {
                    if take_budget(&mut self.budgets.put_reject) {
                        sink.emit(StoreEvent::PutReject {
                            caller,
                            key: key as u64,
                            status: "io_error",
                            reason: "durable_write_fail",
                        });
                    }
                    (REPLY_STATUS_BIT | KV_IO_ERROR, false)
                }
            } else {
                if take_budget(&mut self.budgets.put_reject) {
                    sink.emit(StoreEvent::PutReject {
                        caller,
                        key: key as u64,
                        status: "full",
                        reason: "table_full",
                    });
                }
                (REPLY_STATUS_BIT | KV_FULL, false)
            }
        };

        if take_budget(&mut self.budgets.put) {
            sink.emit(StoreEvent::KvPut { key, was_update });
        }
        reply
    }

    fn handle_get(&mut self, caller: u64, raw_key: u64, sink: &mut dyn EventSink) -> u64 {
        let Some(key) = parse_ipc_key(raw_key) else {
            if take_budget(&mut self.budgets.key_invalid) {
                sink.emit(StoreEvent::KeyInvalid { caller, raw_key });
            }
            if take_budget(&mut self.budgets.get_reject) {
                sink.emit(StoreEvent::GetReject {
                    caller,
                    key: raw_key,
                    status: "invalid_key",
                    reason: "key_overflow",
                });
            }
            return REPLY_STATUS_BIT | KV_INVALID_KEY;
        };

        let cls = store_key_owner_class(key);
        if !store_cap_allowed(caller, key) {
            if cls == 0 {
                if take_budget(&mut self.budgets.key_invalid) {
                    sink.emit(StoreEvent::KeyInvalid { caller, raw_key: 0 });
                }
            } else if take_budget(&mut self.budgets.policy_deny) {
                sink.emit(StoreEvent::PolicyDeny {
                    caller,
                    key,
                    class: cls,
                    detailed: false,
                });
            }
            if take_budget(&mut self.budgets.get_reject) {
                let (status, reason) = if cls == 0 {
                    ("invalid_key", "zero_key")
                } else {
                    ("denied", "no_cap")
                };
                sink.emit(StoreEvent::GetReject {
                    caller,
                    key: key as u64,
                    status,
                    reason,
                });
            }
            return REPLY_STATUS_BIT | if cls == 0 { KV_INVALID_KEY } else { KV_DENIED };
        }
        if take_budget(&mut self.budgets.policy_allow) {
            sink.emit(StoreEvent::PolicyAllow {
                caller,
                key,
                op: "GET",
            });
        }

        let (reply, hit) = match self.find_slot(key) {
            Some(idx) => {
                let slot = self.slots[idx];
                if slot.state == SLOT_ACTIVE {
                    if take_budget(&mut self.budgets.get_allow) {
                        sink.emit(StoreEvent::GetAllow {
                            caller,
                            key,
                            gen: slot.generation,
                        });
                    }
                    (slot.val, true)
                } else {
                    if take_budget(&mut self.budgets.tombstone_get) {
                        sink.emit(StoreEvent::TombstoneGet {
                            key,
                            slot: idx,
                            gen: slot.generation,
                        });
                    }
                    if take_budget(&mut self.budgets.get_reject) {
                        sink.emit(StoreEvent::GetReject {
                            caller,
                            key: key as u64,
                            status: "not_found",
                            reason: "tombstoned",
                        });
                    }
                    (REPLY_STATUS_BIT | KV_NOT_FOUND, false)
                }
            }
            None => {
                if take_budget(&mut self.budgets.get_reject) {
                    sink.emit(StoreEvent::GetReject {
                        caller,
                        key: key as u64,
                        status: "not_found",
                        reason: "missing",
                    });
                }
                (REPLY_STATUS_BIT | KV_NOT_FOUND, false)
            }
        };

        if take_budget(&mut self.budgets.get) {
            sink.emit(StoreEvent::KvGet { key, hit });
        }
        reply
    }

    fn handle_del(&mut self, caller: u64, raw_key: u64, sink: &mut dyn EventSink) -> u64 {
        let Some(key) = parse_ipc_key(raw_key) else {
            if take_budget(&mut self.budgets.key_invalid) {
                sink.emit(StoreEvent::KeyInvalid { caller, raw_key });
            }
            if take_budget(&mut self.budgets.delete_reject) {
                sink.emit(StoreEvent::DeleteReject {
                    caller,
                    key: raw_key,
                    status: "invalid_key",
                    reason: "key_overflow",
                });
            }
            return REPLY_STATUS_BIT | KV_INVALID_KEY;
        };

        let cls = store_key_owner_class(key);
        if !store_cap_allowed(caller, key) {
            if cls == 0 {
                if take_budget(&mut self.budgets.key_invalid) {
                    sink.emit(StoreEvent::KeyInvalid { caller, raw_key: 0 });
                }
            } else if take_budget(&mut self.budgets.policy_deny) {
                sink.emit(StoreEvent::PolicyDeny {
                    caller,
                    key,
                    class: cls,
                    detailed: true,
                });
            }
            if take_budget(&mut self.budgets.delete_reject) {
                let (status, reason) = if cls == 0 {
                    ("invalid_key", "zero_key")
                } else {
                    ("denied", "no_cap")
                };
                sink.emit(StoreEvent::DeleteReject {
                    caller,
                    key: key as u64,
                    status,
                    reason,
                });
            }
            return REPLY_STATUS_BIT | if cls == 0 { KV_INVALID_KEY } else { KV_DENIED };
        }
        if take_budget(&mut self.budgets.policy_allow) {
            sink.emit(StoreEvent::PolicyAllow {
                caller,
                key,
                op: "DEL",
            });
        }

        match self.find_slot(key) {
            Some(idx) if self.slots[idx].state == SLOT_ACTIVE => {
                let mut next_slot = self.slots[idx];
                next_slot.state = SLOT_TOMBSTONED;
                next_slot.bump_generation();
                let new_gen = next_slot.generation;

                if self.durable_commit_delta(Some((idx, next_slot)), sink) {
                    if take_budget(&mut self.budgets.tombstone_record) {
                        sink.emit(StoreEvent::TombstoneRecord {
                            key,
                            slot: idx,
                            gen: new_gen,
                            reason: "delete",
                        });
                    }
                    if take_budget(&mut self.budgets.generation_bump) {
                        sink.emit(StoreEvent::GenerationBump {
                            key,
                            slot: idx,
                            gen: new_gen,
                            op: "tombstone",
                        });
                    }
                    if take_budget(&mut self.budgets.delete_allow) {
                        sink.emit(StoreEvent::DeleteAllow {
                            caller,
                            key,
                            gen: Some(new_gen),
                            reason: "delete",
                        });
                    }
                    REPLY_STATUS_BIT | KV_OK
                } else {
                    if take_budget(&mut self.budgets.delete_reject) {
                        sink.emit(StoreEvent::DeleteReject {
                            caller,
                            key: key as u64,
                            status: "io_error",
                            reason: "durable_write_fail",
                        });
                    }
                    REPLY_STATUS_BIT | KV_IO_ERROR
                }
            }
            Some(idx) => {
                let gen = self.slots[idx].generation;
                if self.durable_commit_delta(None, sink) {
                    if take_budget(&mut self.budgets.tombstone_record) {
                        sink.emit(StoreEvent::TombstoneRecord {
                            key,
                            slot: idx,
                            gen,
                            reason: "delete_idempotent",
                        });
                    }
                    if take_budget(&mut self.budgets.delete_allow) {
                        sink.emit(StoreEvent::DeleteAllow {
                            caller,
                            key,
                            gen: None,
                            reason: "idempotent",
                        });
                    }
                    REPLY_STATUS_BIT | KV_OK
                } else {
                    if take_budget(&mut self.budgets.delete_reject) {
                        sink.emit(StoreEvent::DeleteReject {
                            caller,
                            key: key as u64,
                            status: "io_error",
                            reason: "durable_write_fail",
                        });
                    }
                    REPLY_STATUS_BIT | KV_IO_ERROR
                }
            }
            None => {
                if take_budget(&mut self.budgets.delete_reject) {
                    sink.emit(StoreEvent::DeleteReject {
                        caller,
                        key: key as u64,
                        status: "not_found",
                        reason: "missing",
                    });
                }
                REPLY_STATUS_BIT | KV_NOT_FOUND
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_scene_blob(preset: u8, chrome: u8, access: u8) -> u64 {
        let mut b = [0xAC, 0x01, preset, chrome, access, 0, 0, 0];
        b[7] = (b[0] ^ b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[5] ^ b[6]) & 0x7F;
        u64::from_le_bytes(b)
    }

    struct FaultyBackend {
        inner: RamPageBackend,
        fail_writes: bool,
        fail_read_a: bool,
        fail_read_b: bool,
    }

    impl FaultyBackend {
        fn new() -> Self {
            Self {
                inner: RamPageBackend::new(),
                fail_writes: false,
                fail_read_a: false,
                fail_read_b: false,
            }
        }
    }

    impl PageBackend for FaultyBackend {
        fn read_page(&self, slot: PageSlot, buf: &mut [u8; DURABLE_PAGE_SIZE]) -> bool {
            if matches!(slot, PageSlot::A) && self.fail_read_a {
                return false;
            }
            if matches!(slot, PageSlot::B) && self.fail_read_b {
                return false;
            }
            self.inner.read_page(slot, buf)
        }

        fn write_page(&mut self, slot: PageSlot, buf: &[u8; DURABLE_PAGE_SIZE]) -> bool {
            if self.fail_writes {
                return false;
            }
            self.inner.write_page(slot, buf)
        }
    }

    #[test]
    fn sequence_rollover_never_panics_and_selects_newer_page() {
        assert_eq!(next_seq(0), 1);
        assert_eq!(next_seq(1), 2);
        assert_eq!(next_seq(u32::MAX - 1), u32::MAX);
        assert_eq!(next_seq(u32::MAX), 1);

        // Normal ordering.
        assert!(seq_is_newer(2, 1));
        assert!(!seq_is_newer(1, 2));
        assert!(!seq_is_newer(5, 5));
        assert!(!seq_is_newer(0, 1));
        assert!(!seq_is_newer(1, 0));

        // Rollover across u32::MAX -> 1 -> 2.
        assert!(seq_is_newer(1, u32::MAX));
        assert!(!seq_is_newer(u32::MAX, 1));
        assert!(seq_is_newer(2, u32::MAX));
        assert!(!seq_is_newer(u32::MAX, 2));

        // Antisymmetry across boundary values.
        let samples = [1u32, 2, 3, 0x7FFF_FFFF, 0x8000_0000, u32::MAX - 1, u32::MAX];
        for &a in &samples {
            for &b in &samples {
                if a != b {
                    assert_ne!(
                        seq_is_newer(a, b),
                        seq_is_newer(b, a),
                        "antisymmetry violated for ({a:#x}, {b:#x})"
                    );
                }
            }
        }

        // Dual-page selection across wraparound:
        // Step 1: A = u32::MAX - 1, B = u32::MAX -> B is active, next writes A with seq=1.
        let s1 = select_pages(Some(u32::MAX - 1), Some(u32::MAX));
        assert_eq!(s1.active, Some((PageSlot::B, u32::MAX)));
        assert_eq!(s1.next_target, PageSlot::A);
        assert_eq!(s1.next_seq, 1);

        // Step 2: A = 1 (new!), B = u32::MAX (old!) -> A MUST win, next writes B with seq=2.
        let s2 = select_pages(Some(1), Some(u32::MAX));
        assert_eq!(s2.active, Some((PageSlot::A, 1)));
        assert_eq!(s2.next_target, PageSlot::B);
        assert_eq!(s2.next_seq, 2);

        // Step 3: A = 1, B = 2 -> B wins, next writes A with seq=3.
        let s3 = select_pages(Some(1), Some(2));
        assert_eq!(s3.active, Some((PageSlot::B, 2)));
        assert_eq!(s3.next_target, PageSlot::A);
        assert_eq!(s3.next_seq, 3);

        // Tie-break: equal seq selects A and writes B.
        let tie = select_pages(Some(42), Some(42));
        assert_eq!(tie.active, Some((PageSlot::A, 42)));
        assert_eq!(tie.next_target, PageSlot::B);
        assert_eq!(tie.next_seq, 43);

        // Zero sequence numbers (`Some(0)`) must be normalized to invalid (`None`).
        let z1 = select_pages(Some(5), Some(0));
        assert_eq!(z1.active, Some((PageSlot::A, 5)));
        assert_eq!(z1.next_target, PageSlot::B);
        assert_eq!(z1.next_seq, 6);

        let z2 = select_pages(Some(0), Some(5));
        assert_eq!(z2.active, Some((PageSlot::B, 5)));
        assert_eq!(z2.next_target, PageSlot::A);
        assert_eq!(z2.next_seq, 6);

        let z3 = select_pages(Some(0), None);
        assert_eq!(z3.active, None);
        assert_eq!(z3.next_target, PageSlot::A);
        assert_eq!(z3.next_seq, 1);

        let z4 = select_pages(None, Some(0));
        assert_eq!(z4.active, None);
        assert_eq!(z4.next_target, PageSlot::A);
        assert_eq!(z4.next_seq, 1);

        let z5 = select_pages(Some(0), Some(0));
        assert_eq!(z5.active, None);
        assert_eq!(z5.next_target, PageSlot::A);
        assert_eq!(z5.next_seq, 1);
    }

    #[test]
    fn durable_store_survives_u32_max_rollover_end_to_end() {
        let mut backend = RamPageBackend::new();
        let mut old_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        old_slots[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 10,
            key: 0x02,
            val: 0x1111,
        };
        let mut max_slots = old_slots;
        max_slots[0].val = 0x2222;
        max_slots[0].generation = 11;

        assert!(backend.write_page(PageSlot::A, &durable_build_page(&old_slots, u32::MAX - 1)));
        assert!(backend.write_page(PageSlot::B, &durable_build_page(&max_slots, u32::MAX)));

        let mut store = SexStore::new(backend);
        let mut sink = NullSink;
        let loaded = store.init_and_load(&mut sink);
        assert_eq!(loaded.seq, u32::MAX);
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0x2222
        );

        // Commit 1: wraps to seq=1 in Page A while Page B still holds seq=u32::MAX.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0x3333, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );

        // Simulate reboot from the persisted dual pages right after wraparound!
        let mut reboot_backend = RamPageBackend::new();
        reboot_backend
            .raw_mut()
            .copy_from_slice(store.backend().raw());
        let mut rebooted = SexStore::new(reboot_backend);
        let stats1 = rebooted.init_and_load(&mut sink);
        assert_eq!(stats1.seq, 1);
        assert_eq!(
            rebooted.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0x3333
        );

        // Commit 2: advances to seq=2 in Page B (overwriting old u32::MAX).
        assert_eq!(
            rebooted.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0x4444, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        let mut reboot_backend2 = RamPageBackend::new();
        reboot_backend2
            .raw_mut()
            .copy_from_slice(rebooted.backend().raw());
        let mut rebooted2 = SexStore::new(reboot_backend2);
        let stats2 = rebooted2.init_and_load(&mut sink);
        assert_eq!(stats2.seq, 2);
        assert_eq!(
            rebooted2.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0x4444
        );
    }

    #[test]
    fn checksum_and_corruption_fallback_and_record_validation() {
        let mut slots_a = [KvSlot::EMPTY; KV_SLOT_COUNT];
        slots_a[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 1,
            key: 0x02,
            val: 0xAAAA,
        };
        let mut slots_b = slots_a;
        slots_b[0].val = 0xBBBB;
        slots_b[0].generation = 2;

        let page_a = durable_build_page(&slots_a, 10);
        let mut page_b = durable_build_page(&slots_b, 11);
        assert!(durable_validate_page(&page_a));
        assert!(durable_validate_page(&page_b));

        // Flip 1 bit in newer Page B -> Page B CRC-32C fails, recovery falls back to Page A.
        page_b[PH_SIZE + 5] ^= 0x01;
        assert!(!durable_validate_page(&page_b));
        assert_eq!(durable_page_seq(&page_b), None);

        let mut backend = RamPageBackend::new();
        assert!(backend.write_page(PageSlot::A, &page_a));
        assert!(backend.write_page(PageSlot::B, &page_b));

        let mut store = SexStore::new(backend);
        let mut sink = NullSink;
        let stats = store.init_and_load(&mut sink);
        assert_eq!(stats.seq, 10);
        assert_eq!(stats.valid, 16);
        assert_eq!(stats.corrupt, 0);
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0xAAAA
        );

        // Page with seq == 0 (even with recomputed CRC-32C) must be rejected as invalid.
        let mut zero_seq_page = page_a;
        zero_seq_page[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&0u32.to_le_bytes());
        zero_seq_page[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&[0; 4]);
        let crc = crc32c(&zero_seq_page);
        zero_seq_page[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&crc.to_le_bytes());
        assert!(!durable_validate_page(&zero_seq_page));
        assert_eq!(durable_page_seq(&zero_seq_page), None);

        // Record with bit 63 set in active value (forged with valid CRC-16 + CRC-32C) must be rejected.
        let mut forged_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        forged_slots[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 1,
            key: 0x02,
            val: REPLY_STATUS_BIT | 0x42,
        };
        let forged_page = durable_build_page(&forged_slots, 20);
        assert!(durable_validate_page(&forged_page));
        let mut out = [KvSlot::EMPTY; KV_SLOT_COUNT];
        let dec = decode_page_records(&forged_page, 20, &mut out);
        assert_eq!(dec.corrupt, 1);
        assert_eq!(dec.valid, 15);
        assert_eq!(out[0], KvSlot::EMPTY);

        // Duplicate key across two slots must reject the second record.
        let mut dup_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        dup_slots[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 1,
            key: 0x03,
            val: 100,
        };
        dup_slots[1] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 1,
            key: 0x03,
            val: 200,
        };
        let dup_page = durable_build_page(&dup_slots, 21);
        let dec_dup = decode_page_records(&dup_page, 21, &mut out);
        assert_eq!(dec_dup.corrupt, 1);
        assert_eq!(out[0].val, 100);
        assert_eq!(out[1], KvSlot::EMPTY);
    }

    #[test]
    fn ipc_bounds_policy_and_value_envelope_checks() {
        let mut store = SexStore::new(RamPageBackend::new());
        let mut sink = NullSink;
        store.init_and_load(&mut sink);

        // High 32 bits set in arg0 must NOT truncate to key 0x01 or 0x00!
        let aliased_key = (1u64 << 32) | 0x01;
        let blob = valid_scene_blob(2, 0x05, 0x01);
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, aliased_key, blob, 0, &mut sink),
            REPLY_STATUS_BIT | KV_INVALID_KEY
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, aliased_key, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_INVALID_KEY
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_DEL, aliased_key, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_INVALID_KEY
        );

        // Key 0 rejected as invalid.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0, 123, 0, &mut sink),
            REPLY_STATUS_BIT | KV_INVALID_KEY
        );

        // Reserved key (>= 0x10) and unauthorized caller rejected as KV_DENIED.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x10, 123, 0, &mut sink),
            REPLY_STATUS_BIT | KV_DENIED
        );
        assert_eq!(
            store.handle_message(99, OP_KV_PUT, 0x01, blob, 0, &mut sink),
            REPLY_STATUS_BIT | KV_DENIED
        );

        // Value with REPLY_STATUS_BIT set rejected as KV_INVALID_VALUE.
        assert_eq!(
            store.handle_message(
                KV_SHELL_CALLER,
                OP_KV_PUT,
                0x02,
                REPLY_STATUS_BIT | 0x55,
                0,
                &mut sink
            ),
            REPLY_STATUS_BIT | KV_INVALID_VALUE
        );

        // Key 0x01 bad envelope rejected, valid envelope accepted.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x01, 0x1234, 0, &mut sink),
            REPLY_STATUS_BIT | KV_INVALID_VALUE
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x01, blob, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x01, 0, 0, &mut sink),
            blob
        );

        // Unknown opcode returns 0.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, 0xDEAD, 0x01, 0, 0, &mut sink),
            0
        );
    }

    #[test]
    fn ram_backend_bounds_checks_reject_out_of_range_offsets() {
        let mut backend = RamPageBackend::new();
        let page = [0x5Au8; DURABLE_PAGE_SIZE];
        let mut out = [0u8; DURABLE_PAGE_SIZE];

        assert!(backend.write_at(0, &page));
        assert!(backend.write_at(512, &page));
        assert!(backend.read_at(0, &mut out));
        assert_eq!(out, page);

        // Out-of-bounds and overflow offsets must return false without panicking.
        assert!(!backend.write_at(513, &page));
        assert!(!backend.read_at(513, &mut out));
        assert!(!backend.write_at(usize::MAX, &page));
        assert!(!backend.read_at(usize::MAX - 10, &mut out));
    }

    #[test]
    fn durable_write_failure_preserves_ram_consistency_and_reports_io_error() {
        let mut store = SexStore::new(FaultyBackend::new());
        let mut sink = NullSink;
        store.init_and_load(&mut sink);

        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0xCAFE, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );

        // Inject write failure: PUT and DEL must fail with KV_IO_ERROR and leave RAM intact.
        store.backend_mut().fail_writes = true;
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0xBEEF, 0, &mut sink),
            REPLY_STATUS_BIT | KV_IO_ERROR
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0xCAFE
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_DEL, 0x02, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_IO_ERROR
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0xCAFE
        );

        // Recover backend: DEL succeeds, tombstone hides key, revive bumps generation.
        store.backend_mut().fail_writes = false;
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_DEL, 0x02, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_NOT_FOUND
        );
        // Idempotent delete.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_DEL, 0x02, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        // Revive tombstoned key.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0xD00D, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x02, 0, 0, &mut sink),
            0xD00D
        );
        assert_eq!(store.slots()[0].generation, 3);
    }

    #[test]
    fn peer_page_fallback_on_read_error_or_all_corrupt_records() {
        let mut slots_good = [KvSlot::EMPTY; KV_SLOT_COUNT];
        slots_good[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 5,
            key: 0x04,
            val: 0x7777,
        };
        let page_good = durable_build_page(&slots_good, 10);

        // Build a newer page (seq=11) with valid page CRC-32C but invalid record magic in all 16 slots.
        let mut page_bad_recs = [0u8; DURABLE_PAGE_SIZE];
        page_bad_recs[PH_OFF_PAGE_ID..PH_OFF_PAGE_ID + 4]
            .copy_from_slice(&DURABLE_PAGE_ID_MAGIC.to_le_bytes());
        page_bad_recs[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&11u32.to_le_bytes());
        let crc = crc32c(&page_bad_recs);
        page_bad_recs[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&crc.to_le_bytes());
        assert!(durable_validate_page(&page_bad_recs));

        let mut backend = FaultyBackend::new();
        assert!(backend.inner.write_page(PageSlot::A, &page_good));
        assert!(backend.inner.write_page(PageSlot::B, &page_bad_recs));

        let mut store = SexStore::new(backend);
        let mut sink = NullSink;
        let stats = store.init_and_load(&mut sink);
        assert_eq!(stats.seq, 10);
        assert_eq!(stats.valid, 16);
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x04, 0, 0, &mut sink),
            0x7777
        );

        // Next write must overwrite corrupt Page B (0 valid records) and preserve valid Page A!
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x04, 0x8888, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        let mut raw_a = [0u8; DURABLE_PAGE_SIZE];
        let mut raw_b = [0u8; DURABLE_PAGE_SIZE];
        assert!(store.backend().inner.read_page(PageSlot::A, &mut raw_a));
        assert!(store.backend().inner.read_page(PageSlot::B, &mut raw_b));
        assert_eq!(raw_a, page_good, "valid peer Page A must not be overwritten");
        assert_eq!(durable_page_seq(&raw_b), Some(11));
        let mut dec_b = [KvSlot::EMPTY; KV_SLOT_COUNT];
        let dec_stats = decode_page_records(&raw_b, 11, &mut dec_b);
        assert_eq!(dec_stats.valid, 16);
        assert_eq!(dec_b[0].val, 0x8888);

        // Symmetric check: corrupt Page A (seq=11) + valid Page B (seq=10) -> overwrites Page A.
        let mut backend_sym = RamPageBackend::new();
        assert!(backend_sym.write_page(PageSlot::A, &page_bad_recs));
        assert!(backend_sym.write_page(PageSlot::B, &page_good));
        let mut store_sym = SexStore::new(backend_sym);
        assert_eq!(store_sym.init_and_load(&mut sink).seq, 10);
        assert_eq!(
            store_sym.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x04, 0x9999, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        let mut sym_a = [0u8; DURABLE_PAGE_SIZE];
        let mut sym_b = [0u8; DURABLE_PAGE_SIZE];
        assert!(store_sym.backend().read_page(PageSlot::A, &mut sym_a));
        assert!(store_sym.backend().read_page(PageSlot::B, &mut sym_b));
        assert_eq!(sym_b, page_good, "valid peer Page B must not be overwritten");
        assert_eq!(durable_page_seq(&sym_a), Some(11));
        let mut dec_a = [KvSlot::EMPTY; KV_SLOT_COUNT];
        assert_eq!(decode_page_records(&sym_a, 11, &mut dec_a).valid, 16);
        assert_eq!(dec_a[0].val, 0x9999);

        // Also verify read I/O error on Page B falls back to Page A.
        let mut backend2 = FaultyBackend::new();
        assert!(backend2.inner.write_page(PageSlot::A, &page_good));
        assert!(backend2
            .inner
            .write_page(PageSlot::B, &durable_build_page(&slots_good, 12)));
        backend2.fail_read_b = true;
        let mut store2 = SexStore::new(backend2);
        let stats2 = store2.init_and_load(&mut sink);
        assert_eq!(stats2.seq, 10);
        assert_eq!(
            store2.handle_message(KV_SHELL_CALLER, OP_KV_GET, 0x04, 0, 0, &mut sink),
            0x7777
        );
    }

    #[test]
    fn generation_wraparound_never_hits_zero() {
        let mut slot = KvSlot {
            state: SLOT_ACTIVE,
            generation: 254,
            key: 0x05,
            val: 1,
        };
        slot.bump_generation();
        assert_eq!(slot.generation, 255);
        slot.bump_generation();
        assert_eq!(slot.generation, 1);
    }

    #[test]
    fn table_full_does_not_write_durable_page_and_reclaim_resets_generation() {
        // Preload all 16 slots as active (keys 0x01..=0x0E plus two reserved keys 0x20, 0x21).
        let mut full_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        for i in 0..14 {
            let key = (i + 1) as u32;
            let val = if key == 0x01 {
                valid_scene_blob(1, 0, 0)
            } else {
                0x1000 + i as u64
            };
            full_slots[i] = KvSlot {
                state: SLOT_ACTIVE,
                generation: 4,
                key,
                val,
            };
        }
        full_slots[14] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 7,
            key: 0x20,
            val: 0x2020,
        };
        full_slots[15] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 9,
            key: 0x21,
            val: 0x2121,
        };

        let mut backend = RamPageBackend::new();
        assert!(backend.write_page(PageSlot::A, &durable_build_page(&full_slots, 50)));
        let mut store = SexStore::new(backend);
        let mut sink = NullSink;
        assert_eq!(store.init_and_load(&mut sink).seq, 50);

        // Inserting key 0x0F into a full table must return KV_FULL and leave seq untouched.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x0F, 0x9999, 0, &mut sink),
            REPLY_STATUS_BIT | KV_FULL
        );
        let mut page_b = [0u8; DURABLE_PAGE_SIZE];
        assert!(store.backend().read_page(PageSlot::B, &mut page_b));
        assert_eq!(durable_page_seq(&page_b), None);

        // Delete key 0x02 (tombstones slot 1), then insert key 0x0F -> reclaims slot 1 with gen=1.
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_DEL, 0x02, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        assert_eq!(store.slots()[1].state, SLOT_TOMBSTONED);
        assert_eq!(store.slots()[1].generation, 5);

        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x0F, 0x9999, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        assert_eq!(store.slots()[1].state, SLOT_ACTIVE);
        assert_eq!(store.slots()[1].key, 0x0F);
        assert_eq!(store.slots()[1].val, 0x9999);
        assert_eq!(store.slots()[1].generation, 1);
    }

    #[test]
    fn corrupt_record_clears_stale_ram_and_all_corrupt_emits_marker() {
        let mut slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        slots[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 2,
            key: 0x02,
            val: 0x1234,
        };
        slots[1] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 3,
            key: 0x03,
            val: 0x5678,
        };

        let mut page = durable_build_page(&slots, 15);
        // Corrupt record 0's CRC-16 while recomputing page CRC-32C so page passes page-level check.
        page[PH_SIZE + REC_OFF_CRC16] ^= 0xFF;
        page[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&[0; 4]);
        let page_crc = crc32c(&page);
        page[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&page_crc.to_le_bytes());
        assert!(durable_validate_page(&page));

        // Seed store with pre-existing RAM value in slot 0, then reload from page -> slot 0 must clear.
        let mut store = SexStore::new(RamPageBackend::new());
        let mut sink = NullSink;
        store.init_and_load(&mut sink);
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0x9999, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        assert!(store.backend_mut().write_page(PageSlot::A, &page));
        let stats = store.durable_load_into_ram(&mut sink);
        assert_eq!(stats.seq, 15);
        assert_eq!(stats.valid, 15);
        assert_eq!(stats.corrupt, 1);
        assert_eq!(store.slots()[0], KvSlot::EMPTY);
        assert_eq!(store.slots()[1].val, 0x5678);

        // Now verify sole page with all corrupt records emits DurableAllCorrupt.
        struct CaptureSink {
            saw_all_corrupt: bool,
        }
        impl EventSink for CaptureSink {
            fn emit(&mut self, event: StoreEvent) {
                if matches!(event, StoreEvent::DurableAllCorrupt) {
                    self.saw_all_corrupt = true;
                }
            }
        }
        let mut bad_page = [0u8; DURABLE_PAGE_SIZE];
        bad_page[PH_OFF_PAGE_ID..PH_OFF_PAGE_ID + 4]
            .copy_from_slice(&DURABLE_PAGE_ID_MAGIC.to_le_bytes());
        bad_page[PH_OFF_SEQ..PH_OFF_SEQ + 4].copy_from_slice(&30u32.to_le_bytes());
        let crc = crc32c(&bad_page);
        bad_page[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&crc.to_le_bytes());

        let mut backend2 = RamPageBackend::new();
        assert!(backend2.write_page(PageSlot::A, &bad_page));
        let mut store2 = SexStore::new(backend2);
        let mut cap = CaptureSink {
            saw_all_corrupt: false,
        };
        let stats2 = store2.durable_load_into_ram(&mut cap);
        assert_eq!(stats2.total, 16);
        assert_eq!(stats2.valid, 0);
        assert_eq!(stats2.corrupt, 16);
        assert!(cap.saw_all_corrupt);
    }

    #[test]
    fn checksum_vectors_and_header_reserved_validation() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        let page = durable_build_page(&[KvSlot::EMPTY; KV_SLOT_COUNT], 7);
        assert!(durable_validate_page(&page));

        // Non-zero reserved bytes in header must be rejected even with recomputed CRC-32C.
        let mut bad_res = page;
        bad_res[PH_OFF_RESERVED] = 1;
        bad_res[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&[0; 4]);
        let crc = crc32c(&bad_res);
        bad_res[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&crc.to_le_bytes());
        assert!(!durable_validate_page(&bad_res));

        // Flipping trailing zero padding byte must fail CRC-32C.
        let mut bad_tail = page;
        bad_tail[DURABLE_PAGE_SIZE - 1] ^= 0x80;
        assert!(!durable_validate_page(&bad_tail));
    }

    fn crc32c_reference(buf: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in buf {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0x82F6_3B78
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn crc16_ibm_reference(buf: &[u8]) -> u16 {
        let mut crc = 0x0000u16;
        for &b in buf {
            crc ^= (b as u16) << 8;
            for _ in 0..8 {
                crc = if crc & 0x8000 != 0 {
                    (crc << 1) ^ 0x8005
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    #[test]
    fn slice_by_8_crc32c_and_crc16_ibm_match_bitwise_reference() {
        // Exhaustive single-byte checks.
        for b in 0u8..=255 {
            assert_eq!(crc32c(&[b]), crc32c_reference(&[b]));
            assert_eq!(crc16_ibm(&[b]), crc16_ibm_reference(&[b]));
        }

        // Lengths 0..=128 plus 512-byte deterministic pseudo-random buffers.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut buf = [0u8; 512];
        for b in &mut buf {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (state >> 56) as u8;
        }
        for len in 0..=128 {
            assert_eq!(crc32c(&buf[..len]), crc32c_reference(&buf[..len]));
            assert_eq!(crc16_ibm(&buf[..len]), crc16_ibm_reference(&buf[..len]));
        }
        assert_eq!(crc32c(&buf), crc32c_reference(&buf));
        assert_eq!(crc16_ibm(&buf), crc16_ibm_reference(&buf));

        // Verify canonical zero-tail fold matches full 512-byte CRC-32C.
        let mut canonical = [0u8; DURABLE_PAGE_SIZE];
        canonical[0..ZERO_TAIL_OFFSET].copy_from_slice(&buf[0..ZERO_TAIL_OFFSET]);
        canonical[PH_OFF_CRC32..PH_OFF_CRC32 + 4].fill(0);
        canonical[PH_OFF_RESERVED..PH_OFF_RESERVED + 4].fill(0);
        assert_eq!(crc32c_page_canonical(&canonical), crc32c_reference(&canonical));
        assert_eq!(crc32c_page_full(&canonical), crc32c_reference(&canonical));
    }

    #[test]
    fn incremental_delta_crc_matches_full_page_build_across_all_slots_and_faults() {
        let mut store = SexStore::new(FaultyBackend::new());
        let mut sink = NullSink;
        store.init_and_load(&mut sink);

        // Insert all 15 shell keys, update each, delete, idempotent delete, revive,
        // and verify every single persisted page is bit-identical to `durable_build_page`.
        let mut expected_seq = 1u32;
        let mut expected_page = PageSlot::A;

        for k in 1u64..=15 {
            let v = if k == 1 {
                valid_scene_blob(3, 7, 1)
            } else {
                0x10_0000 + k * 0x111
            };
            assert_eq!(
                store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, k, v, 0, &mut sink),
                REPLY_STATUS_BIT | KV_OK
            );
            expected_seq = next_seq(expected_seq);
            expected_page = expected_page.other();
            let mut raw = [0u8; DURABLE_PAGE_SIZE];
            assert!(store.backend().inner.read_page(expected_page, &mut raw));
            assert_eq!(raw, durable_build_page(store.slots(), expected_seq));
        }

        // Inject write failures mid-stream on PUT, DEL, and idempotent DEL; verify
        // shadow page_buf rolls back cleanly so subsequent writes stay bit-identical.
        store.backend_mut().fail_writes = true;
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x05, 0xDEAD, 0, &mut sink),
            REPLY_STATUS_BIT | KV_IO_ERROR
        );
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_DEL, 0x05, 0, 0, &mut sink),
            REPLY_STATUS_BIT | KV_IO_ERROR
        );
        store.backend_mut().fail_writes = false;

        // Delete key 0x05, idempotent delete key 0x05, then revive key 0x05.
        for &(op, val) in &[(OP_KV_DEL, 0u64), (OP_KV_DEL, 0u64), (OP_KV_PUT, 0xBEEF)] {
            assert_eq!(
                store.handle_message(KV_SHELL_CALLER, op, 0x05, val, 0, &mut sink),
                REPLY_STATUS_BIT | KV_OK
            );
            expected_seq = next_seq(expected_seq);
            expected_page = expected_page.other();
            let mut raw = [0u8; DURABLE_PAGE_SIZE];
            assert!(store.backend().inner.read_page(expected_page, &mut raw));
            assert_eq!(raw, durable_build_page(store.slots(), expected_seq));
        }
    }

    #[test]
    fn corrupt_record_field_mutations_and_large_key_duplicates_rejected() {
        // Test duplicate detection for keys >= 16 (including hash-bucket collisions).
        let mut slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        for i in 0..14 {
            slots[i] = KvSlot {
                state: SLOT_ACTIVE,
                generation: 2,
                key: 0x1000 + (i as u32) * 32,
                val: 0x5000 + i as u64,
            };
        }
        // Duplicate of slot 0 placed at slot 14 and duplicate tombstoned key at slot 15.
        slots[14] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 3,
            key: 0x1000,
            val: 0x9999,
        };
        slots[15] = KvSlot {
            state: SLOT_TOMBSTONED,
            generation: 4,
            key: 0x1000 + 32,
            val: 0,
        };
        let page = durable_build_page(&slots, 99);
        assert!(durable_validate_page(&page));
        let mut out = [KvSlot::EMPTY; KV_SLOT_COUNT];
        let stats = decode_page_records(&page, 99, &mut out);
        assert_eq!(stats.valid, 14);
        assert_eq!(stats.corrupt, 2);
        assert_eq!(out[14], KvSlot::EMPTY);
        assert_eq!(out[15], KvSlot::EMPTY);

        // Single-field corruption sweeps on a valid active record (slot 0):
        // magic, version, flags, slot_id, pad, state=3, active key=0, active gen=0,
        // empty non-zero val, tombstoned gen=0.
        let mut base_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        base_slots[0] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 2,
            key: 0x03,
            val: 0x4242,
        };
        let base_page = durable_build_page(&base_slots, 10);

        let resign = |p: &mut [u8; DURABLE_PAGE_SIZE]| {
            let off = PH_SIZE;
            p[off + REC_OFF_CRC16..off + REC_OFF_CRC16 + 2].fill(0);
            let r_crc = crc16_ibm(&p[off..off + REC_SIZE]);
            p[off + REC_OFF_CRC16..off + REC_OFF_CRC16 + 2].copy_from_slice(&r_crc.to_le_bytes());
            p[PH_OFF_CRC32..PH_OFF_CRC32 + 4].fill(0);
            let p_crc = crc32c(p);
            p[PH_OFF_CRC32..PH_OFF_CRC32 + 4].copy_from_slice(&p_crc.to_le_bytes());
        };

        let mutations: [&dyn Fn(&mut [u8; DURABLE_PAGE_SIZE]); 9] = [
            &|p| p[PH_SIZE + REC_OFF_MAGIC] ^= 1,
            &|p| p[PH_SIZE + REC_OFF_VERSION] = 2,
            &|p| p[PH_SIZE + REC_OFF_FLAGS] = 0x02,
            &|p| p[PH_SIZE + REC_OFF_SLOT_ID] = 1,
            &|p| p[PH_SIZE + REC_OFF_PAD] = 0xFF,
            &|p| p[PH_SIZE + REC_OFF_STATE] = 3,
            &|p| p[PH_SIZE + REC_OFF_GENERATION] = 0,
            &|p| p[PH_SIZE + REC_OFF_KEY..PH_SIZE + REC_OFF_KEY + 4].fill(0),
            &|p| {
                // Corrupt an empty slot (slot 1) with non-zero key while keeping CRC-16 valid.
                let o1 = PH_SIZE + REC_SIZE;
                p[o1 + REC_OFF_KEY] = 7;
                p[o1 + REC_OFF_CRC16..o1 + REC_OFF_CRC16 + 2].fill(0);
                let rc = crc16_ibm(&p[o1..o1 + REC_SIZE]);
                p[o1 + REC_OFF_CRC16..o1 + REC_OFF_CRC16 + 2].copy_from_slice(&rc.to_le_bytes());
            },
        ];

        for (case, mutate) in mutations.iter().enumerate() {
            let mut p = base_page;
            mutate(&mut p);
            resign(&mut p);
            assert!(durable_validate_page(&p), "case {case} page CRC valid");
            let dec = decode_page_records(&p, 10, &mut out);
            assert_eq!(dec.corrupt, 1, "case {case} must reject mutated record");
            assert_eq!(dec.valid, 15, "case {case} must preserve other 15 records");
        }
    }

    #[test]
    fn backend_mut_invalidates_cached_page_selection_and_fuzz_matches_reference() {
        // Verify external backend mutation via backend_mut() invalidates durable_cache.
        let mut store = SexStore::new(RamPageBackend::new());
        let mut sink = NullSink;
        store.init_and_load(&mut sink);
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0x1111, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        ); // Writes Page B (seq=2)

        // Externally inject a higher-seq valid Page A (seq=50) via backend_mut().
        let mut injected = *store.slots();
        injected[0].val = 0x2222;
        assert!(store
            .backend_mut()
            .write_page(PageSlot::A, &durable_build_page(&injected, 50)));

        // Next PUT must detect seq=50 on Page A and write seq=51 to Page B (not clobber Page A!).
        assert_eq!(
            store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, 0x02, 0x3333, 0, &mut sink),
            REPLY_STATUS_BIT | KV_OK
        );
        let mut pa = [0u8; DURABLE_PAGE_SIZE];
        let mut pb = [0u8; DURABLE_PAGE_SIZE];
        assert!(store.backend().read_page(PageSlot::A, &mut pa));
        assert!(store.backend().read_page(PageSlot::B, &mut pb));
        assert_eq!(durable_page_seq(&pa), Some(50));
        assert_eq!(durable_page_seq(&pb), Some(51));

        // Deterministic randomized parity fuzz against a simple reference slot array.
        let mut ref_slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        // Pre-seed two reserved keys at slots 14..16 so table-full and reclaim are exercised!
        ref_slots[14] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 1,
            key: 0x30,
            val: 0x3030,
        };
        ref_slots[15] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 1,
            key: 0x31,
            val: 0x3131,
        };
        let mut fuzz_backend = RamPageBackend::new();
        assert!(fuzz_backend.write_page(PageSlot::A, &durable_build_page(&ref_slots, 1)));
        let mut fuzz_store = SexStore::new(fuzz_backend);
        fuzz_store.init_and_load(&mut sink);

        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        for step in 0..1000u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let op_sel = (rng >> 60) % 4;
            let key = (((rng >> 48) % 15) + 1) as u32;
            let val = if key == 1 {
                valid_scene_blob((step & 7) as u8, ((step >> 3) & 7) as u8, 1)
            } else {
                (rng & 0x7FFF_FFFF_FFFF) ^ step
            };

            match op_sel {
                0 | 1 => {
                    // PUT
                    let got = fuzz_store.handle_message(
                        KV_SHELL_CALLER,
                        OP_KV_PUT,
                        key as u64,
                        val,
                        0,
                        &mut sink,
                    );
                    let expected = if let Some(idx) = ref_slots
                        .iter()
                        .position(|s| s.state != SLOT_EMPTY && s.key == key)
                    {
                        ref_slots[idx].val = val;
                        ref_slots[idx].state = SLOT_ACTIVE;
                        ref_slots[idx].bump_generation();
                        REPLY_STATUS_BIT | KV_OK
                    } else if let Some(idx) = ref_slots
                        .iter()
                        .position(|s| s.state == SLOT_EMPTY)
                        .or_else(|| ref_slots.iter().position(|s| s.state == SLOT_TOMBSTONED))
                    {
                        ref_slots[idx] = KvSlot {
                            state: SLOT_ACTIVE,
                            generation: 1,
                            key,
                            val,
                        };
                        REPLY_STATUS_BIT | KV_OK
                    } else {
                        REPLY_STATUS_BIT | KV_FULL
                    };
                    assert_eq!(got, expected, "PUT mismatch at step {step}");
                }
                2 => {
                    // GET
                    let got = fuzz_store.handle_message(
                        KV_SHELL_CALLER,
                        OP_KV_GET,
                        key as u64,
                        0,
                        0,
                        &mut sink,
                    );
                    let expected = match ref_slots
                        .iter()
                        .find(|s| s.state != SLOT_EMPTY && s.key == key)
                    {
                        Some(s) if s.state == SLOT_ACTIVE => s.val,
                        _ => REPLY_STATUS_BIT | KV_NOT_FOUND,
                    };
                    assert_eq!(got, expected, "GET mismatch at step {step}");
                }
                _ => {
                    // DEL
                    let got = fuzz_store.handle_message(
                        KV_SHELL_CALLER,
                        OP_KV_DEL,
                        key as u64,
                        0,
                        0,
                        &mut sink,
                    );
                    let expected = if let Some(idx) = ref_slots
                        .iter()
                        .position(|s| s.state != SLOT_EMPTY && s.key == key)
                    {
                        if ref_slots[idx].state == SLOT_ACTIVE {
                            ref_slots[idx].state = SLOT_TOMBSTONED;
                            ref_slots[idx].bump_generation();
                        }
                        REPLY_STATUS_BIT | KV_OK
                    } else {
                        REPLY_STATUS_BIT | KV_NOT_FOUND
                    };
                    assert_eq!(got, expected, "DEL mismatch at step {step}");
                }
            }
            assert_eq!(fuzz_store.slots(), &ref_slots, "slot table mismatch at step {step}");

            // Periodically simulate crash & reload from persisted dual pages!
            if step % 100 == 99 {
                let mut rb = RamPageBackend::new();
                rb.raw_mut().copy_from_slice(fuzz_store.backend().raw());
                let mut reloaded = SexStore::new(rb);
                reloaded.init_and_load(&mut sink);
                assert_eq!(
                    reloaded.slots(),
                    &ref_slots,
                    "crash-reload mismatch at step {step}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_sexstore_hotpaths() {
        use std::hint::black_box;
        use std::time::Instant;

        fn bench<F: FnMut() -> u64>(name: &str, iters: u64, mut f: F) -> f64 {
            let mut acc = 0u64;
            for _ in 0..(iters / 10).max(100) {
                acc = acc.wrapping_add(black_box(f()));
            }
            let mut samples = [0.0f64; 5];
            for s in &mut samples {
                let t0 = Instant::now();
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(f()));
                }
                *s = (t0.elapsed().as_nanos() as f64) / (iters as f64);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            black_box(acc);
            println!("{name:<28} median={:8.1} ns/op", samples[2]);
            samples[2]
        }

        let mut slots = [KvSlot::EMPTY; KV_SLOT_COUNT];
        for i in 0..15 {
            let key = (i + 1) as u32;
            let val = if key == 0x01 {
                valid_scene_blob(1, 2, 3)
            } else {
                0x1000 + i as u64
            };
            slots[i] = KvSlot {
                state: SLOT_ACTIVE,
                generation: (i + 1) as u8,
                key,
                val,
            };
        }
        slots[15] = KvSlot {
            state: SLOT_ACTIVE,
            generation: 7,
            key: 0x20,
            val: 0x2020,
        };
        let page = durable_build_page(&slots, 42);

        let crc32_ref = bench("ref_crc32c_512b", 100_000, || {
            crc32c_reference(black_box(&page)) as u64
        });
        let crc32_fast = bench("opt_crc32c_512b", 200_000, || {
            crc32c(black_box(&page)) as u64
        });
        let crc16_ref = bench("ref_crc16_ibm_24b_x16", 100_000, || {
            let mut s = 0u64;
            for i in 0..16 {
                let off = PH_SIZE + i * REC_SIZE;
                s += crc16_ibm_reference(black_box(&page[off..off + REC_SIZE])) as u64;
            }
            s
        });
        let crc16_fast = bench("opt_crc16_ibm_24b_x16", 100_000, || {
            let mut s = 0u64;
            for i in 0..16 {
                let off = PH_SIZE + i * REC_SIZE;
                s += crc16_ibm(black_box(&page[off..off + REC_SIZE])) as u64;
            }
            s
        });
        bench("opt_durable_build_page", 50_000, || {
            durable_build_page(black_box(&slots), black_box(42))[8] as u64
        });
        bench("opt_durable_validate_page", 200_000, || {
            durable_validate_page(black_box(&page)) as u64
        });
        bench("opt_decode_page_records", 50_000, || {
            let mut out = [KvSlot::EMPTY; KV_SLOT_COUNT];
            decode_page_records(black_box(&page), 42, &mut out).valid as u64
        });

        let mut store = SexStore::new(RamPageBackend::new());
        let mut sink = NullSink;
        store.init_and_load(&mut sink);
        for k in 1u64..=15 {
            let v = if k == 1 {
                valid_scene_blob(1, 2, 3)
            } else {
                0x1000 + k
            };
            assert_eq!(
                store.handle_message(KV_SHELL_CALLER, OP_KV_PUT, k, v, 0, &mut sink),
                REPLY_STATUS_BIT | KV_OK
            );
        }
        bench("opt_ipc_get_slot14_key0F", 2_000_000, || {
            store.handle_message(KV_SHELL_CALLER, OP_KV_GET, black_box(0x0F), 0, 0, &mut sink)
        });
        let mut v_cnt = 100u64;
        bench("opt_ipc_put_update_durable", 50_000, || {
            v_cnt = v_cnt.wrapping_add(1) & 0x7FFF_FFFF;
            store.handle_message(
                KV_SHELL_CALLER,
                OP_KV_PUT,
                black_box(0x0F),
                black_box(v_cnt),
                0,
                &mut sink,
            )
        });
        bench("opt_ipc_del_revive_durable", 25_000, || {
            let r1 = store.handle_message(
                KV_SHELL_CALLER,
                OP_KV_DEL,
                black_box(0x0F),
                0,
                0,
                &mut sink,
            );
            let r2 = store.handle_message(
                KV_SHELL_CALLER,
                OP_KV_PUT,
                black_box(0x0F),
                black_box(0x5555),
                0,
                &mut sink,
            );
            r1 ^ r2
        });
        bench("opt_durable_load_into_ram", 50_000, || {
            store.durable_load_into_ram(&mut sink).valid as u64
        });

        assert!(crc32_fast < crc32_ref);
        assert!(crc16_fast < crc16_ref);
    }
}
