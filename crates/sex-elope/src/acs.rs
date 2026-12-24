// SPDX-License-Identifier: GPL-3.0-only
//! Pure PCIe Access Control Services (ACS, Extended Capability `0x000D`) P2P probe.
//!
//! Walks a 4 KiB PCIe configuration space snapshot (`0x100..=0xFFC`) with zero `unsafe`
//! and strict fail-closed loop/bounds/version guards to classify whether direct BAR1
//! peer-to-peer DMA between two root ports is safe or must fall back to a dual-domain
//! `PinPair` slab.

/// Start offset of PCIe extended capability space.
pub const PCIE_EXT_CAP_START: usize = 0x100;
/// Full PCIe extended configuration space size (4 KiB).
pub const PCIE_CFG_SPACE_LEN: usize = 4096;
/// PCIe Extended Capability ID for Access Control Services (ACS).
pub const PCIE_EXT_CAP_ID_ACS: u16 = 0x000D;
/// PCIe Base Spec §7.7.8.1 ACS Extended Capability Version.
pub const PCIE_ACS_VERSION: u8 = 1;
/// Maximum extended capability dwords in `0x100..0x1000`.
const MAX_EXT_CAPS: usize = (PCIE_CFG_SPACE_LEN - PCIE_EXT_CAP_START) / 4;

/// Decoded PCIe ACS Capability or Control register bits (PCIe Base Spec §7.7.8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcsBits(pub u16);

impl AcsBits {
    /// Bit 0: ACS Source Validation.
    pub const SV: u16 = 1 << 0;
    /// Bit 1: ACS Translation Blocking.
    pub const TB: u16 = 1 << 1;
    /// Bit 2: ACS P2P Request Redirect.
    pub const RR: u16 = 1 << 2;
    /// Bit 3: ACS P2P Completion Redirect.
    pub const CR: u16 = 1 << 3;
    /// Bit 4: ACS Upstream Forwarding.
    pub const UF: u16 = 1 << 4;
    /// Bit 5: ACS P2P Egress Control.
    pub const EC: u16 = 1 << 5;
    /// Bit 6: ACS Direct Translated P2P.
    pub const DT: u16 = 1 << 6;

    pub const fn raw(self) -> u16 {
        self.0
    }
    pub const fn sv(self) -> bool {
        self.0 & Self::SV != 0
    }
    pub const fn tb(self) -> bool {
        self.0 & Self::TB != 0
    }
    pub const fn rr(self) -> bool {
        self.0 & Self::RR != 0
    }
    pub const fn cr(self) -> bool {
        self.0 & Self::CR != 0
    }
    pub const fn uf(self) -> bool {
        self.0 & Self::UF != 0
    }
    pub const fn ec(self) -> bool {
        self.0 & Self::EC != 0
    }
    pub const fn dt(self) -> bool {
        self.0 & Self::DT != 0
    }
    /// True when any ACS control bit redirects or blocks direct peer-to-peer TLPs.
    pub const fn redirects_p2p(self) -> bool {
        self.rr() || self.cr() || self.uf() || self.ec()
    }
}

/// Decoded PCIe ACS Extended Capability (`0x000D`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcsCap {
    /// Byte offset in extended config space (`0x100..=0xFF8`).
    pub offset: u16,
    /// Capability version (bits 19:16 of the extended capability header; always `1`).
    pub version: u8,
    /// ACS Capability Register (offset + 4, low 7 bits).
    pub cap: AcsBits,
    /// Egress Control Vector Size (offset + 4, bits 15:8).
    pub egress_vector_size: u8,
    /// ACS Control Register (offset + 6).
    pub ctl: AcsBits,
}

/// Failure while walking a PCIe extended capability list (always fails closed to dual-pin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcsError {
    /// Config snapshot is too short to hold the extended cap header or ACS registers within 4 KiB.
    TruncatedConfig,
    /// Extended capability chain contains a cycle, unaligned pointer, dangling zero, or out-of-range offset.
    MalformedCapList,
    /// Config read returned all-ones (`0xFFFF_FFFF` / cap ID `0xFFFF`): Master Abort or surprise-removed function.
    DeviceUnresponsive,
    /// ACS Extended Capability header reported an unsupported version (spec §7.7.8.1 requires version 1).
    UnsupportedVersion(u8),
}

/// Why a root-port pair cannot use direct BAR1 P2P and must use `PinPair` dual-domain staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    AcsRequestRedirect,
    AcsCompletionRedirect,
    AcsUpstreamForwarding,
    AcsEgressBlocked,
    AcsProbeError(AcsError),
    UnverifiedHostBridge,
}

/// P2P routing decision for a pair of root ports (e.g. NVMe drive + discrete GPU).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pVerdict {
    /// Both root ports permit direct peer-to-peer TLPs and the host bridge is verified.
    DirectBar1Safe,
    /// Fall back to persistent dual-domain `PinPair` host memory staging.
    FallbackToDualPin(FallbackReason),
}

fn read_u16_le(cfg: &[u8], off: usize) -> Result<u16, AcsError> {
    let end = off.checked_add(2).ok_or(AcsError::TruncatedConfig)?;
    let slice = cfg.get(off..end).ok_or(AcsError::TruncatedConfig)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(cfg: &[u8], off: usize) -> Result<u32, AcsError> {
    let end = off.checked_add(4).ok_or(AcsError::TruncatedConfig)?;
    let slice = cfg.get(off..end).ok_or(AcsError::TruncatedConfig)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Walks PCIe extended config space (`0x100..=0xFFC`) to locate ACS (`0x000D`).
///
/// Enforces the 4 KiB PCIe config space ceiling up front, fails closed on Master Abort
/// (`0xFFFF_FFFF` / cap ID `0xFFFF`), dangling `header == 0` past `0x100`, non-v1 ACS
/// headers, cycles, and unaligned/out-of-range next pointers.
pub fn find_acs_cap(cfg: &[u8]) -> Result<Option<AcsCap>, AcsError> {
    if cfg.len() < PCIE_EXT_CAP_START + 4 {
        return Err(AcsError::TruncatedConfig);
    }
    // Clamp to the 4 KiB PCIe extended configuration space boundary so register reads
    // at `off + 4..off + 8` can never spill past 0x1000 even if given an oversized buffer.
    let cfg = &cfg[..cfg.len().min(PCIE_CFG_SPACE_LEN)];
    let mut visited = [0u64; 16];
    let mut off = PCIE_EXT_CAP_START;

    for _ in 0..MAX_EXT_CAPS {
        if off < PCIE_EXT_CAP_START || off % 4 != 0 || off + 4 > cfg.len() {
            return Err(AcsError::MalformedCapList);
        }
        let dword_idx = off / 4;
        let word = dword_idx / 64;
        let bit = 1u64 << (dword_idx % 64);
        if visited[word] & bit != 0 {
            return Err(AcsError::MalformedCapList);
        }
        visited[word] |= bit;

        let header = read_u32_le(cfg, off)?;
        let cap_id = (header & 0xFFFF) as u16;
        // All-ones indicates Master Abort / surprise-removed function: fail closed!
        if header == u32::MAX || cap_id == 0xFFFF {
            return Err(AcsError::DeviceUnresponsive);
        }
        // Per PCIe Base Spec §7.9.3, header == 0 at 0x100 means "no extended capabilities".
        // Landing on a zero header via a non-zero next pointer (> 0x100) is a dangling chain.
        if header == 0 {
            return if off == PCIE_EXT_CAP_START {
                Ok(None)
            } else {
                Err(AcsError::MalformedCapList)
            };
        }

        let version = ((header >> 16) & 0xF) as u8;
        // PCIe Base Spec §7.9.3: bits 31:20 hold the 12-bit Next Capability Offset;
        // bits 21:20 (bottom 2 bits of the offset) are reserved and must be 00b (dword-aligned).
        // We fail closed if the reserved low bits are set instead of silently masking them.
        let next = ((header >> 20) & 0xFFF) as usize;

        if cap_id == PCIE_EXT_CAP_ID_ACS {
            if version != PCIE_ACS_VERSION {
                return Err(AcsError::UnsupportedVersion(version));
            }
            let cap_raw = read_u16_le(cfg, off + 4)?;
            let ctl_raw = read_u16_le(cfg, off + 6)?;
            return Ok(Some(AcsCap {
                offset: off as u16,
                version,
                cap: AcsBits(cap_raw & 0x007F),
                egress_vector_size: (cap_raw >> 8) as u8,
                ctl: AcsBits(ctl_raw & 0x007F),
            }));
        }

        if next == 0 {
            return Ok(None);
        }
        if next < PCIE_EXT_CAP_START || (next & 3) != 0 || next + 4 > cfg.len() {
            return Err(AcsError::MalformedCapList);
        }
        off = next;
    }

    Err(AcsError::MalformedCapList)
}

/// Checks whether a single root port's ACS control register forces P2P fallback.
pub fn port_fallback_reason(acs: Option<AcsCap>) -> Option<FallbackReason> {
    let ctl = acs?.ctl;
    if ctl.rr() {
        Some(FallbackReason::AcsRequestRedirect)
    } else if ctl.cr() {
        Some(FallbackReason::AcsCompletionRedirect)
    } else if ctl.uf() {
        Some(FallbackReason::AcsUpstreamForwarding)
    } else if ctl.ec() {
        Some(FallbackReason::AcsEgressBlocked)
    } else {
        None
    }
}

/// Classifies whether two root ports allow direct BAR1 P2P or must use `PinPair`.
///
/// `host_bridge_p2p_verified` must be `true` only after an explicit hardware probe or
/// whitelist match confirms the CPU host bridge forwards peer-to-peer writes between
/// root ports (e.g. Tiger Lake bridges do not guarantee cross-root-port P2P).
pub fn classify_root_port_pair(
    port_a_cfg: &[u8],
    port_b_cfg: &[u8],
    host_bridge_p2p_verified: bool,
) -> P2pVerdict {
    let acs_a = match find_acs_cap(port_a_cfg) {
        Ok(cap) => cap,
        Err(e) => return P2pVerdict::FallbackToDualPin(FallbackReason::AcsProbeError(e)),
    };
    let acs_b = match find_acs_cap(port_b_cfg) {
        Ok(cap) => cap,
        Err(e) => return P2pVerdict::FallbackToDualPin(FallbackReason::AcsProbeError(e)),
    };

    if let Some(reason) = port_fallback_reason(acs_a).or_else(|| port_fallback_reason(acs_b)) {
        return P2pVerdict::FallbackToDualPin(reason);
    }
    if !host_bridge_p2p_verified {
        return P2pVerdict::FallbackToDualPin(FallbackReason::UnverifiedHostBridge);
    }
    P2pVerdict::DirectBar1Safe
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn write_ext_cap(cfg: &mut [u8], off: usize, cap_id: u16, version: u8, next: usize) {
        let hdr = (cap_id as u32) | (((version as u32) & 0xF) << 16) | (((next as u32) & 0xFFF) << 20);
        cfg[off..off + 4].copy_from_slice(&hdr.to_le_bytes());
    }

    fn cfg_with_acs(off: usize, cap_bits: u16, egress_size: u8, ctl_bits: u16) -> Vec<u8> {
        let mut cfg = vec![0u8; PCIE_CFG_SPACE_LEN];
        if off > PCIE_EXT_CAP_START {
            write_ext_cap(&mut cfg, PCIE_EXT_CAP_START, 0x0001, 1, off);
        }
        write_ext_cap(&mut cfg, off, PCIE_EXT_CAP_ID_ACS, PCIE_ACS_VERSION, 0);
        let cap_word = (cap_bits & 0x7F) | ((egress_size as u16) << 8);
        cfg[off + 4..off + 6].copy_from_slice(&cap_word.to_le_bytes());
        cfg[off + 6..off + 8].copy_from_slice(&(ctl_bits & 0x7F).to_le_bytes());
        cfg
    }

    #[test]
    fn clean_p2p_capable_root_port_decodes_all_bits() {
        let cap_bits = AcsBits::SV | AcsBits::TB | AcsBits::RR | AcsBits::CR | AcsBits::UF | AcsBits::EC | AcsBits::DT;
        let ctl_bits = AcsBits::SV | AcsBits::DT;
        let cfg = cfg_with_acs(0x220, cap_bits, 8, ctl_bits);
        let acs = find_acs_cap(&cfg).unwrap().expect("ACS cap present");
        assert_eq!(acs.offset, 0x220);
        assert_eq!(acs.version, 1);
        assert_eq!(acs.egress_vector_size, 8);
        assert!(acs.cap.sv() && acs.cap.tb() && acs.cap.rr() && acs.cap.cr() && acs.cap.uf() && acs.cap.ec() && acs.cap.dt());
        assert!(acs.ctl.sv() && acs.ctl.dt());
        assert!(!acs.ctl.redirects_p2p());
        assert_eq!(port_fallback_reason(Some(acs)), None);
        assert_eq!(classify_root_port_pair(&cfg, &cfg, true), P2pVerdict::DirectBar1Safe);
        assert_eq!(
            classify_root_port_pair(&cfg, &cfg, false),
            P2pVerdict::FallbackToDualPin(FallbackReason::UnverifiedHostBridge)
        );
    }

    #[test]
    fn acs_redirected_ports_force_dual_pin_fallback() {
        let clean = cfg_with_acs(0x140, AcsBits::RR | AcsBits::CR | AcsBits::UF | AcsBits::EC, 0, AcsBits::SV);
        for (bit, expected) in [
            (AcsBits::RR, FallbackReason::AcsRequestRedirect),
            (AcsBits::CR, FallbackReason::AcsCompletionRedirect),
            (AcsBits::UF, FallbackReason::AcsUpstreamForwarding),
            (AcsBits::EC, FallbackReason::AcsEgressBlocked),
        ] {
            let redirected = cfg_with_acs(0x180, bit, 0, bit);
            assert!(find_acs_cap(&redirected).unwrap().unwrap().ctl.redirects_p2p());
            assert_eq!(
                classify_root_port_pair(&clean, &redirected, true),
                P2pVerdict::FallbackToDualPin(expected)
            );
            assert_eq!(
                classify_root_port_pair(&redirected, &clean, true),
                P2pVerdict::FallbackToDualPin(expected)
            );
        }
    }

    #[test]
    fn malformed_cap_cycles_dangling_zeros_and_bad_pointers_fail_closed() {
        // Self-loop at 0x100.
        let mut self_loop = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut self_loop, 0x100, 0x0001, 1, 0x100);
        assert_eq!(find_acs_cap(&self_loop), Err(AcsError::MalformedCapList));

        // 2-node cycle 0x100 -> 0x140 -> 0x100.
        let mut cycle = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut cycle, 0x100, 0x0001, 1, 0x140);
        write_ext_cap(&mut cycle, 0x140, 0x0019, 1, 0x100);
        assert_eq!(find_acs_cap(&cycle), Err(AcsError::MalformedCapList));
        assert_eq!(
            classify_root_port_pair(&cycle, &cycle, true),
            P2pVerdict::FallbackToDualPin(FallbackReason::AcsProbeError(AcsError::MalformedCapList))
        );

        // Unaligned next pointer (reserved low bits set: 0x142).
        let mut unaligned = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut unaligned, 0x100, 0x0001, 1, 0x142);
        assert_eq!(find_acs_cap(&unaligned), Err(AcsError::MalformedCapList));

        // Pointer below extended cap space (< 0x100).
        let mut below = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut below, 0x100, 0x0001, 1, 0x080);
        assert_eq!(find_acs_cap(&below), Err(AcsError::MalformedCapList));

        // Dangling header == 0 at off > 0x100 MUST fail closed.
        let mut dangling = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut dangling, 0x100, 0x0001, 1, 0x180);
        assert_eq!(find_acs_cap(&dangling), Err(AcsError::MalformedCapList));
        assert_eq!(
            classify_root_port_pair(&dangling, &dangling, true),
            P2pVerdict::FallbackToDualPin(FallbackReason::AcsProbeError(AcsError::MalformedCapList))
        );
    }

    #[test]
    fn master_abort_bad_version_and_oversized_4k_boundary_fail_closed() {
        // Master Abort / surprise-removed all-ones MUST fail closed (never DirectBar1Safe!).
        let master_abort = vec![0xFFu8; PCIE_CFG_SPACE_LEN];
        assert_eq!(find_acs_cap(&master_abort), Err(AcsError::DeviceUnresponsive));
        assert_eq!(
            classify_root_port_pair(&master_abort, &master_abort, true),
            P2pVerdict::FallbackToDualPin(FallbackReason::AcsProbeError(AcsError::DeviceUnresponsive))
        );

        // Cap ID 0xFFFF in middle of chain also fails closed.
        let mut bad_id = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut bad_id, 0x100, 0x0001, 1, 0x140);
        write_ext_cap(&mut bad_id, 0x140, 0xFFFF, 1, 0);
        assert_eq!(find_acs_cap(&bad_id), Err(AcsError::DeviceUnresponsive));

        // ACS version != 1 (0 or 2) fails closed.
        for bad_ver in [0u8, 2, 15] {
            let mut cfg = vec![0u8; PCIE_CFG_SPACE_LEN];
            write_ext_cap(&mut cfg, 0x100, PCIE_EXT_CAP_ID_ACS, bad_ver, 0);
            assert_eq!(find_acs_cap(&cfg), Err(AcsError::UnsupportedVersion(bad_ver)));
            assert_eq!(
                classify_root_port_pair(&cfg, &cfg, true),
                P2pVerdict::FallbackToDualPin(FallbackReason::AcsProbeError(AcsError::UnsupportedVersion(bad_ver)))
            );
        }

        // Truncated config space (< 0x104) and ACS at 0xFFC even inside >4 KiB buffer!
        let short = vec![0u8; 0x100];
        assert_eq!(find_acs_cap(&short), Err(AcsError::TruncatedConfig));

        let mut oversized = vec![0u8; PCIE_CFG_SPACE_LEN + 64];
        write_ext_cap(&mut oversized, 0x100, 0x0001, 1, 0xFFC);
        write_ext_cap(&mut oversized, 0xFFC, PCIE_EXT_CAP_ID_ACS, PCIE_ACS_VERSION, 0);
        assert_eq!(find_acs_cap(&oversized), Err(AcsError::TruncatedConfig));
    }

    #[test]
    fn missing_acs_cap_returns_none_only_when_chain_is_valid() {
        let zeroed = vec![0u8; PCIE_CFG_SPACE_LEN];
        assert_eq!(find_acs_cap(&zeroed), Ok(None));

        let mut no_acs = vec![0u8; PCIE_CFG_SPACE_LEN];
        write_ext_cap(&mut no_acs, 0x100, 0x0001, 2, 0x160);
        write_ext_cap(&mut no_acs, 0x160, 0x0019, 1, 0);
        assert_eq!(find_acs_cap(&no_acs), Ok(None));
        assert_eq!(classify_root_port_pair(&no_acs, &no_acs, true), P2pVerdict::DirectBar1Safe);
    }
}
