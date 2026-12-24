//! Register-only immutable text replacement. Surface numbers are data, never authority.
//! The display must independently check the actual sender, live incarnation and owner.
pub const BEGIN: u64 = 0x276;
pub const CHUNK: u64 = 0x277;
pub const COMMIT: u64 = 0x278;
/// Optional final metadata, after all chunks and before Commit.
pub const SELECT: u64 = 0x28b;
/// Replaces chunks: Display copies the whole text from the sender's BOOT text
/// region. Commit still verifies the hash, on that copy.
pub const FILL: u64 = 0x28c;
pub const CAPACITY: usize = 6144;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Begin {
        sequence: u32,
        len: usize,
        color: u32,
    },
    Fill {
        sequence: u32,
    },
    Chunk {
        sequence: u32,
        offset: usize,
        count: usize,
        bytes: [u8; 8],
    },
    Select {
        sequence: u32,
        start: usize,
        end: usize,
    },
    Commit {
        sequence: u32,
        hash: u64,
    },
}
impl Request {
    pub fn decode(op: u64, a: u64, b: u64) -> Option<Self> {
        match op {
            BEGIN if a >> 48 == 0 && b >> 32 == 0 => {
                let sequence = a as u32;
                let len = (a >> 32) as usize;
                (sequence != 0 && len <= CAPACITY).then_some(Self::Begin {
                    sequence,
                    len,
                    color: b as u32 | 0xff000000,
                })
            }
            FILL if a >> 32 == 0 && a != 0 && b == 0 => Some(Self::Fill { sequence: a as u32 }),
            CHUNK if b & 0x00000000ff000000 == 0 => {
                let sequence = (b >> 32) as u32;
                let offset = ((b >> 8) & 0xffff) as usize;
                let count = (b & 255) as usize;
                let bytes = a.to_le_bytes();
                (sequence != 0
                    && offset < CAPACITY
                    && offset % 8 == 0
                    && (1..=8).contains(&count)
                    && bytes[count..].iter().all(|&v| v == 0))
                .then_some(Self::Chunk {
                    sequence,
                    offset,
                    count,
                    bytes,
                })
            }
            SELECT if a != 0 && a <= u32::MAX as u64 && b >> 32 == 0 => {
                let start = (b & 0xffff) as usize;
                let end = (b >> 16) as usize;
                (start <= end && end <= CAPACITY && (start != end || start == 0))
                    .then_some(Self::Select { sequence: a as u32, start, end })
            }
            COMMIT if a != 0 && a <= u32::MAX as u64 => Some(Self::Commit {
                sequence: a as u32,
                hash: b,
            }),
            _ => None,
        }
    }
    pub fn wire(self) -> (u64, u64, u64) {
        match self {
            Self::Begin {
                sequence,
                len,
                color,
            } => (BEGIN, sequence as u64 | (len as u64) << 32, color as u64),
            Self::Fill { sequence } => (FILL, sequence as u64, 0),
            Self::Chunk {
                sequence,
                offset,
                count,
                bytes,
            } => (
                CHUNK,
                u64::from_le_bytes(bytes),
                (sequence as u64) << 32 | (offset as u64) << 8 | count as u64,
            ),
            Self::Select { sequence, start, end } => (SELECT, sequence as u64, start as u64 | (end as u64) << 16),
            Self::Commit { sequence, hash } => (COMMIT, sequence as u64, hash),
        }
    }
}
pub fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &v| {
        (h ^ v as u64).wrapping_mul(0x100000001b3)
    })
}

/// Integrity binding for an optional Select transaction. This is a corruption
/// check, never authentication. A styled transaction cannot use the legacy hash.
pub fn selected_hash(bytes: &[u8], start: usize, end: usize) -> Option<u64> {
    if bytes.len() > CAPACITY || start > end || end > bytes.len()
        || (start == end && start != 0) { return None; }
    let mut h = hash(bytes);
    for byte in b"SEXOS-TEXT-SELECT-v1".iter().copied()
        .chain((bytes.len() as u16).to_le_bytes())
        .chain((start as u16).to_le_bytes())
        .chain((end as u16).to_le_bytes()) {
        h = (h ^ byte as u64).wrapping_mul(0x100000001b3);
    }
    Some(h)
}

/// Text state was atomically applied by display. This is not a pixel receipt.
pub const APPLIED_TAG: u8 = 0x56;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Applied {
    pub surface: u16,
    pub sequence: u32,
}
impl Applied {
    pub fn encode(self) -> Option<u64> {
        (self.surface != 0 && self.sequence != 0).then_some(
            APPLIED_TAG as u64 | (self.surface as u64) << 8 | (self.sequence as u64) << 24,
        )
    }
    pub fn decode(caller: u32, value: u64) -> Option<Self> {
        if caller != 1 || value as u8 != APPLIED_TAG || value >> 56 != 0 {
            return None;
        }
        let result = Self {
            surface: (value >> 8) as u16,
            sequence: (value >> 24) as u32,
        };
        result.encode().filter(|&v| v == value).map(|_| result)
    }
}

/// IPC wake opcode sent to `SLOT_DISPLAY` ONLY when pushing into an empty bulk-text
/// gate ring (`empty -> non-empty` transition).
pub const GATE_WAKE: u64 = 0x28d;
/// Non-exported gate capability grant handshake between `silk-shell` (`SLOT_DISPLAY`)
/// and `sexdisplay` (`SLOT_SHELL`).
pub const GATE_BIND_REQ: u64 = 0x28e;
/// Delivered from `sexdisplay` (`DISPLAY_PD`) to `silk-shell` (`SLOT_SHELL`) with
/// `arg0 = remote_slot` after `sexdisplay` grants its non-exported Gate capability to `SHELL_PD`.
pub const GATE_SLOT_GRANTED: u64 = 0x28f;
/// Maximum UTF-8 payload bytes carried per register-only `EXPORT_DISPLAY_TEXT` gate call.
pub const GATE_CHUNK_MAX: usize = 24;
/// Low 27 bits of transaction sequence carried in `Data24` packets.
pub const SEQ27_MASK: u32 = (1 << 27) - 1;

const GATE_OP_BEGIN: u64 = 1;
const GATE_OP_DATA24: u64 = 2;
const GATE_OP_SELECT: u64 = 3;
const GATE_OP_COMMIT: u64 = 4;
const GATE_OP_LEGACY_CLEAR: u64 = 5;
const GATE_OP_LEGACY_DRAW24: u64 = 6;

/// Register-packed bulk UTF-8 text packet for `EXPORT_DISPLAY_TEXT` (4 x `u64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatePacket {
    Begin {
        sid: u16,
        sequence: u32,
        len: usize,
        color: u32,
    },
    Data24 {
        sid: u16,
        seq_low27: u32,
        offset: usize,
        count: usize,
        bytes: [u8; GATE_CHUNK_MAX],
    },
    Select {
        sid: u16,
        sequence: u32,
        start: usize,
        end: usize,
    },
    Commit {
        sid: u16,
        sequence: u32,
        hash: u64,
    },
    LegacyClear {
        sid: u16,
    },
    LegacyDraw24 {
        sid: u16,
        offset: usize,
        count: usize,
        color: u32,
        bytes: [u8; GATE_CHUNK_MAX],
    },
}

impl GatePacket {
    #[inline]
    pub fn encode(self) -> (u64, u64, u64, u64) {
        match self {
            Self::Begin { sid, sequence, len, color } => (
                GATE_OP_BEGIN | ((sid as u64) << 8) | ((sequence as u64) << 32),
                len as u64,
                color as u64,
                0,
            ),
            Self::Data24 { sid, seq_low27, offset, count, bytes } => {
                let c = count.saturating_sub(1).min(GATE_CHUNK_MAX - 1) as u64;
                let a0 = GATE_OP_DATA24
                    | (c << 3)
                    | ((sid as u64) << 8)
                    | (((offset as u64) & 0x1FFF) << 24)
                    | (((seq_low27 as u64) & (SEQ27_MASK as u64)) << 37);
                let a1 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let a2 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                let a3 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
                (a0, a1, a2, a3)
            }
            Self::Select { sid, sequence, start, end } => (
                GATE_OP_SELECT | ((sid as u64) << 8) | ((sequence as u64) << 32),
                (start as u64) | ((end as u64) << 16),
                0,
                0,
            ),
            Self::Commit { sid, sequence, hash } => (
                GATE_OP_COMMIT | ((sid as u64) << 8) | ((sequence as u64) << 32),
                hash,
                0,
                0,
            ),
            Self::LegacyClear { sid } => (GATE_OP_LEGACY_CLEAR | ((sid as u64) << 8), 0, 0, 0),
            Self::LegacyDraw24 { sid, offset, count, color, bytes } => {
                let c = count.saturating_sub(1).min(GATE_CHUNK_MAX - 1) as u64;
                let a0 = GATE_OP_LEGACY_DRAW24
                    | (c << 3)
                    | ((sid as u64) << 8)
                    | (((offset as u64) & 0xFFFF) << 24)
                    | (((color as u64) & 0xFF_FFFF) << 40);
                let a1 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let a2 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                let a3 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
                (a0, a1, a2, a3)
            }
        }
    }

    #[inline]
    pub fn decode(a0: u64, a1: u64, a2: u64, a3: u64) -> Option<Self> {
        let op = a0 & 0x7;
        let sid = ((a0 >> 8) & 0xFFFF) as u16;
        if sid == 0 {
            return None;
        }
        match op {
            GATE_OP_BEGIN => {
                if ((a0 >> 3) & 0x1F) != 0 || ((a0 >> 24) & 0xFF) != 0 || a3 != 0 || a2 > u32::MAX as u64 {
                    return None;
                }
                let sequence = (a0 >> 32) as u32;
                let len = a1 as usize;
                (sequence != 0 && a1 <= CAPACITY as u64).then_some(Self::Begin {
                    sid,
                    sequence,
                    len,
                    color: (a2 as u32) | 0xFF00_0000,
                })
            }
            GATE_OP_DATA24 => {
                let count = (((a0 >> 3) & 0x1F) as usize) + 1;
                let offset = ((a0 >> 24) & 0x1FFF) as usize;
                let seq_low27 = ((a0 >> 37) as u32) & SEQ27_MASK;
                if count == 0 || count > GATE_CHUNK_MAX || offset >= CAPACITY || offset % 8 != 0 || offset + count > CAPACITY {
                    return None;
                }
                let mut bytes = [0u8; GATE_CHUNK_MAX];
                bytes[0..8].copy_from_slice(&a1.to_le_bytes());
                bytes[8..16].copy_from_slice(&a2.to_le_bytes());
                bytes[16..24].copy_from_slice(&a3.to_le_bytes());
                Some(Self::Data24 { sid, seq_low27, offset, count, bytes })
            }
            GATE_OP_SELECT => {
                if ((a0 >> 3) & 0x1F) != 0 || ((a0 >> 24) & 0xFF) != 0 || a1 >> 32 != 0 || a2 != 0 || a3 != 0 {
                    return None;
                }
                let sequence = (a0 >> 32) as u32;
                let start = (a1 & 0xFFFF) as usize;
                let end = (a1 >> 16) as usize;
                (sequence != 0 && start <= end && end <= CAPACITY && (start != end || start == 0))
                    .then_some(Self::Select { sid, sequence, start, end })
            }
            GATE_OP_COMMIT => {
                if ((a0 >> 3) & 0x1F) != 0 || ((a0 >> 24) & 0xFF) != 0 || a2 != 0 || a3 != 0 {
                    return None;
                }
                let sequence = (a0 >> 32) as u32;
                (sequence != 0).then_some(Self::Commit { sid, sequence, hash: a1 })
            }
            GATE_OP_LEGACY_CLEAR => {
                if (a0 >> 24) != 0 || ((a0 >> 3) & 0x1F) != 0 || a1 != 0 || a2 != 0 || a3 != 0 {
                    return None;
                }
                Some(Self::LegacyClear { sid })
            }
            GATE_OP_LEGACY_DRAW24 => {
                let count = (((a0 >> 3) & 0x1F) as usize) + 1;
                let offset = ((a0 >> 24) & 0xFFFF) as usize;
                let color = (((a0 >> 40) as u32) & 0xFF_FFFF) | 0xFF00_0000;
                if count == 0 || count > GATE_CHUNK_MAX || offset >= CAPACITY || offset + count > CAPACITY {
                    return None;
                }
                let mut bytes = [0u8; GATE_CHUNK_MAX];
                bytes[0..8].copy_from_slice(&a1.to_le_bytes());
                bytes[8..16].copy_from_slice(&a2.to_le_bytes());
                bytes[16..24].copy_from_slice(&a3.to_le_bytes());
                Some(Self::LegacyDraw24 { sid, offset, count, color, bytes })
            }
            _ => None,
        }
    }
}
