//! Register-only finite RGBA replacement. Coordinates and surface IDs are data;
//! display independently attests the actual sender, surface owner and incarnation.
pub const BEGIN: u64 = 0x27A;
pub const CHUNK: u64 = 0x27B;
pub const COMMIT: u64 = 0x27C;
pub const CLEAR: u64 = 0x27D;
/// Replaces pixel chunks: Display copies `count` little-endian AARRGGBB `u32`
/// pixels from byte offset 0 of the sender's shared region into staging pixels
/// `[offset .. offset + count]`. Commit still verifies the FNV hash over
/// Display's private staging copy.
pub const FILL: u64 = 0x27E;
pub const CAPACITY: usize = 48 * 48;
/// Full 48x48 AARRGGBB bitmap payload size in bytes (9,216 B).
pub const MAX_REGION_BYTES: usize = CAPACITY * core::mem::size_of::<u32>();
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub x: u16,
    pub y: u16,
    pub width: u8,
    pub height: u8,
    pub scale: u8,
}
impl Geometry {
    pub fn valid(self) -> bool {
        (1..=48).contains(&self.width)
            && (1..=48).contains(&self.height)
            && (1..=4).contains(&self.scale)
    }
    pub fn len(self) -> usize {
        self.width as usize * self.height as usize
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Begin {
        sequence: u32,
        geometry: Geometry,
    },
    Chunk {
        sequence: u32,
        offset: usize,
        count: usize,
        pixels: [u32; 2],
    },
    Fill {
        sequence: u32,
        offset: usize,
        count: usize,
    },
    Commit {
        sequence: u32,
        hash: u64,
    },
    Clear {
        sequence: u32,
    },
}
impl Request {
    pub fn decode(op: u64, a: u64, b: u64) -> Option<Self> {
        match op {
            BEGIN if a >> 56 == 0 && b >> 32 == 0 => {
                let sequence = a as u32;
                let geometry = Geometry {
                    x: b as u16,
                    y: (b >> 16) as u16,
                    width: (a >> 32) as u8,
                    height: (a >> 40) as u8,
                    scale: (a >> 48) as u8,
                };
                (sequence != 0 && geometry.valid()).then_some(Self::Begin { sequence, geometry })
            }
            CHUNK if b & 0xff00_0000 == 0 => {
                let sequence = (b >> 32) as u32;
                let offset = (b & 0xffff) as usize;
                let count = ((b >> 16) & 255) as usize;
                let pixels = [a as u32, (a >> 32) as u32];
                (sequence != 0
                    && offset < CAPACITY
                    && offset % 2 == 0
                    && (1..=2).contains(&count)
                    && pixels[count..].iter().all(|&v| v == 0))
                .then_some(Self::Chunk {
                    sequence,
                    offset,
                    count,
                    pixels,
                })
            }
            FILL if a != 0 && a >> 32 == 0 && b >> 32 == 0 => {
                let sequence = a as u32;
                let offset = (b & 0xffff) as usize;
                let count = ((b >> 16) & 0xffff) as usize;
                (offset < CAPACITY
                    && offset % 2 == 0
                    && count != 0
                    && offset.checked_add(count).is_some_and(|end| end <= CAPACITY))
                .then_some(Self::Fill {
                    sequence,
                    offset,
                    count,
                })
            }
            COMMIT if a != 0 && a <= u32::MAX as u64 => Some(Self::Commit {
                sequence: a as u32,
                hash: b,
            }),
            CLEAR if a != 0 && a <= u32::MAX as u64 && b == 0 => {
                Some(Self::Clear { sequence: a as u32 })
            }
            _ => None,
        }
    }
    pub fn wire(self) -> (u64, u64, u64) {
        match self {
            Self::Begin {
                sequence,
                geometry: g,
            } => (
                BEGIN,
                sequence as u64
                    | (g.width as u64) << 32
                    | (g.height as u64) << 40
                    | (g.scale as u64) << 48,
                g.x as u64 | (g.y as u64) << 16,
            ),
            Self::Chunk {
                sequence,
                offset,
                count,
                pixels,
            } => (
                CHUNK,
                pixels[0] as u64 | (pixels[1] as u64) << 32,
                (sequence as u64) << 32 | offset as u64 | (count as u64) << 16,
            ),
            Self::Fill {
                sequence,
                offset,
                count,
            } => (
                FILL,
                sequence as u64,
                (offset as u64) | ((count as u64) << 16),
            ),
            Self::Commit { sequence, hash } => (COMMIT, sequence as u64, hash),
            Self::Clear { sequence } => (CLEAR, sequence as u64, 0),
        }
    }
}
/// Number of `u32` pixels transferable in one `Fill` over a shared byte region
/// of `region_bytes`. When smaller than `pixel_count`, rounded down to an even
/// 2-pixel chunk boundary so any remaining tail starts on a canonical `Chunk`
/// offset without overwriting the shared region.
pub const fn region_fill_count(pixel_count: usize, region_bytes: usize) -> usize {
    if pixel_count == 0 || pixel_count > CAPACITY {
        return 0;
    }
    let max_pixels = region_bytes / core::mem::size_of::<u32>();
    if max_pixels >= pixel_count {
        pixel_count
    } else {
        max_pixels & !1
    }
}

/// Safely copy `count` little-endian `u32` pixels from an untrusted shared byte
/// region into `dst[offset .. offset + count]` using volatile loads. Returns
/// `false` without panicking on any out-of-bounds or overflow condition.
pub fn copy_from_region(region: &[u8], dst: &mut [u32], offset: usize, count: usize) -> bool {
    let Some(end) = offset.checked_add(count) else {
        return false;
    };
    let Some(byte_len) = count.checked_mul(core::mem::size_of::<u32>()) else {
        return false;
    };
    if count == 0 || end > dst.len() || byte_len > region.len() {
        return false;
    }
    let ptr = region.as_ptr();
    if (ptr as usize) & 3 == 0 {
        let words = ptr as *const u32;
        for i in 0..count {
            // SAFETY: `count * 4 <= region.len()` and `ptr` is 4-byte aligned.
            let word = unsafe { core::ptr::read_volatile(words.add(i)) };
            dst[offset + i] = u32::from_le(word);
        }
    } else {
        for i in 0..count {
            let base = i * 4;
            // SAFETY: `base + 3 < count * 4 <= region.len()`.
            let bytes = unsafe {
                [
                    core::ptr::read_volatile(ptr.add(base)),
                    core::ptr::read_volatile(ptr.add(base + 1)),
                    core::ptr::read_volatile(ptr.add(base + 2)),
                    core::ptr::read_volatile(ptr.add(base + 3)),
                ]
            };
            dst[offset + i] = u32::from_le_bytes(bytes);
        }
    }
    true
}

/// Write `pixels` as little-endian `u32` words into a shared byte region using
/// volatile stores. Returns `false` if `region` is null or `pixels.len() * 4`
/// exceeds `region_bytes`.
///
/// # Safety
/// If `region` is non-null, it must be valid for volatile writes of at least
/// `pixels.len() * 4` bytes.
pub unsafe fn write_to_region(region: *mut u8, region_bytes: usize, pixels: &[u32]) -> bool {
    let Some(byte_len) = pixels.len().checked_mul(core::mem::size_of::<u32>()) else {
        return false;
    };
    if region.is_null() || byte_len > region_bytes {
        return false;
    }
    if (region as usize) & 3 == 0 {
        let words = region as *mut u32;
        for (i, &pixel) in pixels.iter().enumerate() {
            core::ptr::write_volatile(words.add(i), pixel.to_le());
        }
    } else {
        for (i, &pixel) in pixels.iter().enumerate() {
            let bytes = pixel.to_le_bytes();
            let base = i * 4;
            for (j, &b) in bytes.iter().enumerate() {
                core::ptr::write_volatile(region.add(base + j), b);
            }
        }
    }
    true
}

/// Byte-order-defined FNV over the complete row-major AARRGGBB pixel words.
/// This checks transaction integrity; it grants no authority or authenticity.
pub fn hash(pixels: &[u32]) -> u64 {
    pixels
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .fold(0xcbf29ce484222325, |h, v| {
            (h ^ v as u64).wrapping_mul(0x100000001b3)
        })
}
/// State publication receipt, never a framebuffer/pixel receipt.
pub const APPLIED_TAG: u8 = 0x57;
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
