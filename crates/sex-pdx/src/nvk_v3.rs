// SPDX-License-Identifier: MIT
//! NVK service contract v3: the plain PD53 calls around the request ring.
//! See ../NVK_V3.md. The C mirror is ports/mesa/winsys/sexos_nvk_wire.h;
//! ports/mesa/check_wire.py keeps the two equal.
//!
//! One opcode, arg0 = (VERSION << 32) | method, two argument words, one
//! reply word. Replies at or above ERROR_FLOOR are errors, as in v2.

pub const OP: u64 = 0x4e56_5303;
pub const VERSION: u64 = 3;

pub const OPEN: u32 = 1;
pub const CLOSE: u32 = 2;
pub const CTX_CREATE: u32 = 3;
pub const CTX_PAGE: u32 = 4;
pub const CTX_DESTROY: u32 = 5;
pub const KICK: u32 = 6;
pub const WAIT_POINT: u32 = 7;
pub const MEM_PIN: u32 = 8;
pub const MEM_UNPIN: u32 = 9;
pub const TIMESTAMP: u32 = 10;
pub const VRAM_ALLOC: u32 = 11;
pub const VRAM_FREE: u32 = 12;
pub const VRAM_USED: u32 = 13;
pub const TELEMETRY: u32 = 14;
pub const RESET: u32 = 15;
/// KICK without an answer: only with `nvk_ring::STATUS_QUIET_KICK`.
pub const KICK_QUIET: u32 = 16;
/// RESET's one argument, so no stray word ends the service.
pub const RESET_FORCED: u64 = 0x5245_5345_5446; // "RESETF"

/// CTX_PAGE selectors.
pub const PAGE_RING: u64 = 0;
pub const PAGE_STATUS: u64 = 1;

/// WAIT_POINT answers.
pub const WAIT_DONE: u64 = 0;
pub const WAIT_AGAIN: u64 = 1;

/// Mesa's nvkmd engine mask, the CTX_CREATE argument.
pub const ENGINE_COPY: u64 = 1;
pub const ENGINE_2D: u64 = 2;
pub const ENGINE_3D: u64 = 4;
pub const ENGINE_M2MF: u64 = 8;
pub const ENGINE_COMPUTE: u64 = 16;
pub const ENGINE_BIND: u64 = 32;
pub const ENGINES: u64 = 63;

/// One MEM_PIN call lends at most this many 4 KiB pages (16 MiB).
pub const PIN_MAX_PAGES: u64 = 4096;

pub const ERROR_FLOOR: u64 = u64::MAX - 15;
pub const INVALID: u64 = u64::MAX - 1;
pub const UNSUPPORTED: u64 = u64::MAX - 2;
pub const BUSY: u64 = u64::MAX - 3;
pub const LOST: u64 = u64::MAX - 4;
pub const STALE: u64 = u64::MAX - 5;
pub const DENIED: u64 = u64::MAX - 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Wire {
    pub opcode: u64,
    pub args: [u64; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Call {
    /// Opens the caller's session: one GPU address space. Reply: the session
    /// epoch (1..2^48). BUSY while the GPU is asleep or held by another
    /// program. Device facts are read with DEVICE_INFO_V2 at that epoch.
    Open,
    Close { epoch: u64 },
    /// Reply: the context token. The service has lent the two pages.
    CtxCreate { epoch: u64, engines: u64 },
    /// Reply: the address, in the caller, of the lent ring or status page.
    CtxPage { context: u64, which: u64 },
    /// The caller made the context idle first. Takes the pages back.
    CtxDestroy { context: u64 },
    /// The ring has records and the status page read awake == 0.
    Kick { context: u64 },
    /// The same without an answer: the caller goes on at once. What goes wrong shows in the
    /// status page (`lost`). Only with `nvk_ring::STATUS_QUIET_KICK`.
    KickQuiet { context: u64 },
    /// Held reply: WAIT_DONE once completed >= point, WAIT_AGAIN after the
    /// service's own bound (the caller re-checks its deadline), LOST.
    WaitPoint { context: u64, point: u64 },
    /// Takes the caller's kernel offer of `pages` pages at `address` (the
    /// offer names PD53 as lender, read and write) and pins it. Reply: the
    /// object handle that BIND records name (1..2^62).
    MemPin { epoch: u64, address: u64, pages: u64 },
    /// BUSY while the GPU may still use the object.
    MemUnpin { epoch: u64, object: u64 },
    /// Reply: GPU time in nanoseconds (below 2^63).
    Timestamp { epoch: u64 },
    /// Allocate `pages` (4 KiB units, rounded up to 64 KiB chunks) of zeroed
    /// local GDDR6 VRAM (`DEVICE_LOCAL`). Reply: object handle (`1..2^62`).
    VramAlloc { epoch: u64, pages: u64 },
    /// Free a local VRAM object once no GPU VA mappings reference it.
    VramFree { epoch: u64, object: u64 },
    /// Reply: total local GDDR6 VRAM bytes currently allocated by the session.
    VramUsed { epoch: u64 },
    /// Read-only live GPU telemetry (die temperature, boost, NVDEC/NVENC/OFA,
    /// VRAM used/total MiB) packed into one `u64` via [`Telemetry::pack`].
    /// `epoch == 0` queries regardless of session ownership (for status tools
    /// such as Spindle `gpu nvidia status`).
    Telemetry { epoch: u64 },
    /// A forced-reset test (Spindle `gpu nvidia reset`): the service answers 0,
    /// then ends as if it had died holding the GPU. The kernel parks the lease
    /// dirty and restarts the service, which waits dormant for the power
    /// broker's cycle (cut, then WAKE at the next generation) and boots fresh.
    /// Only for a GPU the broker manages (booted dormant).
    Reset { magic: u64 },
}

/// The sender rule for the GPU service. Program rows (Vulkan drivers) may make
/// every call; Spindle holds the same route at BOOT for `gpu nvidia status`
/// and `gpu nvidia reset`, so a Spindle incarnation may make the read-only
/// [`Call::Telemetry`] and the forced-reset test [`Call::Reset`], nothing else.
/// Any other sender is refused.
pub fn sender_may(call: &Call, sender: crate::app_catalog::App) -> bool {
    use crate::app_catalog::App;
    match sender {
        App::Program => true,
        App::Spindle => matches!(call, Call::Telemetry { .. } | Call::Reset { .. }),
        _ => false,
    }
}

/// [`sender_may`] for a sender named by its protection domain, as the service
/// sees it. A domain that is no app incarnation is refused.
pub fn pd_may(call: &Call, caller_pd: u32) -> bool {
    crate::app_catalog::by_target(caller_pd).is_some_and(|row| sender_may(call, row.app))
}

/// Packed live GPU telemetry returned by [`Call::Telemetry`] in a single `u64`.
///
/// Bit layout (top 12 bits are always zero, so a packed word never collides
/// with [`ERROR_FLOOR`]):
/// - `0..16`:  `temp_c` (GPU die temperature in °C; `0` if sensor unavailable)
/// - `16..32`: `vram_used_mib` (GDDR6 pool used, in MiB)
/// - `32..48`: `vram_total_mib` (GDDR6 pool total, in MiB)
/// - `48`:     `boosted` (`1` = GSP P0 perf boost active)
/// - `49`:     `nvdec` (`1` = Ampere NVDEC `0xC7B0` present)
/// - `50`:     `nvenc` (`1` = Ampere NVENC `0xC7B7` present)
/// - `51`:     `ofa` (`1` = Ampere OFA `0xC6FA` present)
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Telemetry {
    pub temp_c: u16,
    pub boosted: u8,
    pub nvdec: u8,
    pub nvenc: u8,
    pub ofa: u8,
    pub vram_used_mib: u16,
    pub vram_total_mib: u16,
}

impl Telemetry {
    pub const FLAG_BOOSTED: u64 = 1 << 48;
    pub const FLAG_NVDEC: u64 = 1 << 49;
    pub const FLAG_NVENC: u64 = 1 << 50;
    pub const FLAG_OFA: u64 = 1 << 51;

    pub const fn pack(self) -> u64 {
        let mut word = (self.temp_c as u64)
            | ((self.vram_used_mib as u64) << 16)
            | ((self.vram_total_mib as u64) << 32);
        if self.boosted != 0 {
            word |= Self::FLAG_BOOSTED;
        }
        if self.nvdec != 0 {
            word |= Self::FLAG_NVDEC;
        }
        if self.nvenc != 0 {
            word |= Self::FLAG_NVENC;
        }
        if self.ofa != 0 {
            word |= Self::FLAG_OFA;
        }
        word
    }

    pub const fn unpack(word: u64) -> Option<Self> {
        if word >= ERROR_FLOOR {
            return None;
        }
        Some(Self {
            temp_c: (word & 0xffff) as u16,
            vram_used_mib: ((word >> 16) & 0xffff) as u16,
            vram_total_mib: ((word >> 32) & 0xffff) as u16,
            boosted: if word & Self::FLAG_BOOSTED != 0 { 1 } else { 0 },
            nvdec: if word & Self::FLAG_NVDEC != 0 { 1 } else { 0 },
            nvenc: if word & Self::FLAG_NVENC != 0 { 1 } else { 0 },
            ofa: if word & Self::FLAG_OFA != 0 { 1 } else { 0 },
        })
    }
}

const PIN_PAGES_BITS: u32 = 16;

impl Call {
    pub fn wire(self) -> Wire {
        let (method, a, b) = match self {
            Call::Open => (OPEN, 0, 0),
            Call::Close { epoch } => (CLOSE, epoch, 0),
            Call::CtxCreate { epoch, engines } => (CTX_CREATE, epoch, engines),
            Call::CtxPage { context, which } => (CTX_PAGE, context, which),
            Call::CtxDestroy { context } => (CTX_DESTROY, context, 0),
            Call::Kick { context } => (KICK, context, 0),
            Call::KickQuiet { context } => (KICK_QUIET, context, 0),
            Call::WaitPoint { context, point } => (WAIT_POINT, context, point),
            Call::MemPin { epoch, address, pages } => (MEM_PIN, epoch, (address >> 12 << PIN_PAGES_BITS) | pages),
            Call::MemUnpin { epoch, object } => (MEM_UNPIN, epoch, object),
            Call::Timestamp { epoch } => (TIMESTAMP, epoch, 0),
            Call::VramAlloc { epoch, pages } => (VRAM_ALLOC, epoch, pages),
            Call::VramFree { epoch, object } => (VRAM_FREE, epoch, object),
            Call::VramUsed { epoch } => (VRAM_USED, epoch, 0),
            Call::Telemetry { epoch } => (TELEMETRY, epoch, 0),
            Call::Reset { magic } => (RESET, magic, 0),
        };
        Wire { opcode: OP, args: [(VERSION << 32) | u64::from(method), a, b] }
    }

    /// Shape checks only. Epoch, token, ownership and state checks stay with
    /// the service.
    pub fn decode(wire: Wire) -> Result<Self, u64> {
        if wire.opcode != OP || wire.args[0] >> 32 != VERSION {
            return Err(UNSUPPORTED);
        }
        let (a, b) = (wire.args[1], wire.args[2]);
        let zero = |call| if b == 0 { Ok(call) } else { Err(INVALID) };
        match wire.args[0] as u32 {
            OPEN => if a == 0 { zero(Call::Open) } else { Err(INVALID) },
            CLOSE => zero(Call::Close { epoch: a }),
            CTX_CREATE => {
                if b == 0 || b & !ENGINES != 0 {
                    return Err(INVALID);
                }
                Ok(Call::CtxCreate { epoch: a, engines: b })
            }
            CTX_PAGE => if b <= PAGE_STATUS { Ok(Call::CtxPage { context: a, which: b }) } else { Err(INVALID) },
            CTX_DESTROY => zero(Call::CtxDestroy { context: a }),
            KICK => zero(Call::Kick { context: a }),
            KICK_QUIET => zero(Call::KickQuiet { context: a }),
            WAIT_POINT => if b != 0 { Ok(Call::WaitPoint { context: a, point: b }) } else { Err(INVALID) },
            MEM_PIN => {
                let pages = b & ((1 << PIN_PAGES_BITS) - 1);
                let page = b >> PIN_PAGES_BITS;
                if pages == 0 || pages > PIN_MAX_PAGES || page == 0 || page.checked_add(pages).is_none_or(|end| end > 1 << 36) {
                    return Err(INVALID);
                }
                Ok(Call::MemPin { epoch: a, address: page << 12, pages })
            }
            MEM_UNPIN => if b != 0 && b < 1 << 62 { Ok(Call::MemUnpin { epoch: a, object: b }) } else { Err(INVALID) },
            TIMESTAMP => zero(Call::Timestamp { epoch: a }),
            VRAM_ALLOC => if b != 0 && b <= PIN_MAX_PAGES { Ok(Call::VramAlloc { epoch: a, pages: b }) } else { Err(INVALID) },
            VRAM_FREE => if b != 0 && b < 1 << 62 { Ok(Call::VramFree { epoch: a, object: b }) } else { Err(INVALID) },
            VRAM_USED => zero(Call::VramUsed { epoch: a }),
            TELEMETRY => zero(Call::Telemetry { epoch: a }),
            RESET => if a == RESET_FORCED { zero(Call::Reset { magic: a }) } else { Err(INVALID) },
            _ => Err(UNSUPPORTED),
        }
    }
}

/// Whether the caller of this message waits for an answer. A quiet kick must get none:
/// the program would take it for the answer to its next call.
pub fn wants_answer(opcode: u64, arg0: u64) -> bool {
    opcode != OP || arg0 != (VERSION << 32) | KICK_QUIET as u64
}

pub fn is_error(reply: u64) -> bool {
    reply >= ERROR_FLOOR
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_quiet_kick_wants_no_answer() {
        let wants = |call: Call| { let w = call.wire(); wants_answer(w.opcode, w.args[0]) };
        assert!(!wants(Call::KickQuiet { context: 1 }));
        assert!(wants(Call::Kick { context: 1 }) && wants(Call::Open));
        // The same words under another service's opcode, or in a later version, are answered.
        assert!(wants_answer(OP + 1, Call::KickQuiet { context: 1 }.wire().args[0]));
        assert!(wants_answer(OP, (VERSION + 1) << 32 | u64::from(KICK_QUIET)));
    }

    #[test]
    fn calls_round_trip() {
        for call in [
            Call::Open,
            Call::Close { epoch: 7 },
            Call::CtxCreate { epoch: 7, engines: ENGINE_COPY | ENGINE_3D | ENGINE_COMPUTE },
            Call::CtxCreate { epoch: 7, engines: ENGINE_BIND },
            Call::CtxPage { context: 0x7_0010_0000, which: PAGE_STATUS },
            Call::CtxDestroy { context: 0x7_0010_0000 },
            Call::Kick { context: 0x7_0010_0000 },
            Call::KickQuiet { context: 0x7_0010_0000 },
            Call::WaitPoint { context: 0x7_0010_0000, point: u64::MAX },
            Call::MemPin { epoch: 7, address: 0x7fff_f000_0000, pages: PIN_MAX_PAGES },
            Call::MemPin { epoch: 7, address: 0x1000, pages: 1 },
            Call::MemUnpin { epoch: 7, object: 9 },
            Call::Timestamp { epoch: 7 },
            Call::VramAlloc { epoch: 7, pages: 256 },
            Call::VramFree { epoch: 7, object: 9 },
            Call::VramUsed { epoch: 7 },
            Call::Telemetry { epoch: 0 },
            Call::Telemetry { epoch: 7 },
            Call::Reset { magic: RESET_FORCED },
        ] {
            let wire = call.wire();
            assert_eq!(wire.opcode, OP);
            assert_eq!(wire.args[0] >> 32, VERSION);
            assert_eq!(Call::decode(wire), Ok(call));
        }
    }

    #[test]
    fn bad_shapes() {
        let w = |method: u32, a, b| Wire { opcode: OP, args: [(VERSION << 32) | u64::from(method), a, b] };
        assert_eq!(Call::decode(Wire { opcode: OP - 1, args: [(VERSION << 32) | 1, 0, 0] }), Err(UNSUPPORTED));
        assert_eq!(Call::decode(Wire { opcode: OP, args: [(2 << 32) | 1, 0, 0] }), Err(UNSUPPORTED));
        assert_eq!(Call::decode(w(0, 0, 0)), Err(UNSUPPORTED));
        assert_eq!(Call::decode(w(17, 0, 0)), Err(UNSUPPORTED));
        for bad in [
            w(OPEN, 1, 0),
            w(OPEN, 0, 1),
            w(CLOSE, 7, 1),
            w(CTX_CREATE, 7, 0),
            w(CTX_CREATE, 7, 64),
            w(CTX_PAGE, 1, 2),
            w(CTX_DESTROY, 1, 1),
            w(KICK, 1, 1),
            w(WAIT_POINT, 1, 0),
            w(MEM_PIN, 7, 1 << 16),
            w(MEM_PIN, 7, (1 << 16) | 4097),
            w(MEM_PIN, 7, 1),
            w(MEM_PIN, 7, (((1u64 << 36) - 1) << 16) | 2),
            w(MEM_UNPIN, 7, 0),
            w(MEM_UNPIN, 7, 1 << 62),
            w(TIMESTAMP, 7, 1),
            w(VRAM_ALLOC, 7, 0),
            w(VRAM_USED, 7, 1),
            w(TELEMETRY, 7, 1),
        ] {
            assert_eq!(Call::decode(bad), Err(INVALID), "{bad:?}");
        }
        assert!(is_error(BUSY) && is_error(DENIED) && !is_error(u64::MAX - 16) && !is_error(0));
        assert_eq!(Call::decode(w(RESET, 1, 0)), Err(INVALID));
        assert_eq!(Call::decode(w(RESET, RESET_FORCED, 1)), Err(INVALID));
    }

    #[test]
    fn telemetry_pack_round_trip() {
        let sample = Telemetry {
            temp_c: 58,
            boosted: 1,
            nvdec: 1,
            nvenc: 1,
            ofa: 1,
            vram_used_mib: 128,
            vram_total_mib: 512,
        };
        let word = sample.pack();
        assert!(!is_error(word));
        assert_eq!(Telemetry::unpack(word), Some(sample));

        let max_fields = Telemetry {
            temp_c: u16::MAX,
            boosted: 1,
            nvdec: 1,
            nvenc: 1,
            ofa: 1,
            vram_used_mib: u16::MAX,
            vram_total_mib: u16::MAX,
        };
        assert!(!is_error(max_fields.pack()));
        assert_eq!(Telemetry::unpack(max_fields.pack()), Some(max_fields));
        assert_eq!(Telemetry::unpack(STALE), None);
        assert_eq!(Telemetry::unpack(ERROR_FLOOR), None);
    }
}
