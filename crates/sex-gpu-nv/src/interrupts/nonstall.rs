// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Engine non-stall completion interrupts on the GA104 PF VFN tree.
//!
//! A channel's `NON_STALL_INTERRUPT` host method (after its semaphore
//! release, as Nouveau's gv100_fence emits it) raises the non-stall vector
//! of the engine its runlist feeds. R535 names that vector per engine in
//! INTERNAL_INTR_GET_KERNEL_TABLE (x17: Graphics = 0, CE2 = 7). Nouveau
//! r535 fifo adds one handler per runlist on that vector and signals its
//! fence event; the VFN leaf is acknowledged by writing its bit back.
//!
//! This route owns exactly one leaf bit and the top group that leaf sits in
//! (Nouveau v6.13 tu102_vfn.c: group = leaf / 2). It never touches another
//! group, another leaf bit, or GSP's Falcon causes. The order of one service
//! follows Nouveau core/intr.c: unarm, rearm the single PCI MSI (gp100
//! `0x88704 = 0`, the NV_XVE_CYA_2 write NVIDIA's kbifRearmMSI also does),
//! read, acknowledge the owned bit, rearm the group.
use super::*;

/// One engine's non-stall vector, owned by a single serialized caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineNonstall {
    vector: u8,
}

#[derive(Debug, PartialEq, Eq)]
pub enum NonstallService {
    /// The group was clear: nothing acknowledged, the group is rearmed.
    Spurious,
    /// The owned bit was set; it is acknowledged and the group rearmed.
    /// Completion itself is the caller's semaphore word, read after this.
    Completed,
    /// Another source in the owned group is pending. Nothing acknowledged;
    /// the group stays unarmed for the caller to quiesce.
    Unexpected { top: u32, leaves: [u32; 2] },
}

impl Table<'_> {
    /// The unique Graphics row's non-stall vector.
    pub fn graphics_nonstall(&self) -> Result<EngineNonstall, Error> {
        let mut rows = self.entries().filter(|row| row.engine == Engine::Graphics);
        let route = rows.next().ok_or(Error::Gsp("missing Graphics interrupt table route"))?;
        if rows.next().is_some() {
            return Err(Error::Gsp("duplicate Graphics interrupt table route"));
        }
        EngineNonstall::new(route.nonstall)
    }
}

impl EngineNonstall {
    pub fn new(vector: u32) -> Result<Self, Error> {
        if vector >= 256 {
            return Err(Error::Gsp("engine has no routable non-stall vector"));
        }
        Ok(Self { vector: vector as u8 })
    }

    pub fn vector(&self) -> u8 { self.vector }
    fn leaf(&self) -> u32 { u32::from(self.vector / 32) }
    fn bit(&self) -> u32 { 1 << (self.vector % 32) }
    /// The VFN top group bit this vector's leaf reports through.
    pub fn group(&self) -> u32 { 1 << (self.leaf() / 2) }
    fn pair(&self) -> [u32; 2] { let first = self.leaf() & !1; [first, first + 1] }

    fn read_group(&self, m: &mut impl Mmio) -> Result<(u32, [u32; 2]), Error> {
        let top = m.read(STATUS_TOP);
        let [a, b] = self.pair();
        let leaves = [m.read(STATUS_LEAVES + a * 4), m.read(STATUS_LEAVES + b * 4)];
        if top == u32::MAX || leaves.contains(&u32::MAX) {
            return Err(Error::Gsp("unreadable GA104 VFN state for a non-stall route"));
        }
        Ok((top, leaves))
    }

    /// Mask of the owned bit within the group's two leaves.
    fn owned(&self) -> [u32; 2] {
        let mut owned = [0; 2];
        owned[(self.leaf() & 1) as usize] = self.bit();
        owned
    }

    /// Before arming. The group must be unarmed-clear except for the owned
    /// bit, which earlier releases may have left raw; that one is
    /// acknowledged. Returns whether a stale owned bit was cleared.
    pub fn prepare(&self, m: &mut impl Mmio) -> Result<bool, Error> {
        let (top, leaves) = self.read_group(m)?;
        if top & self.group() != 0 {
            return Err(Error::Gsp("non-stall route group already routed"));
        }
        let owned = self.owned();
        if leaves.iter().zip(owned).any(|(raw, mine)| raw & !mine != 0) {
            return Err(Error::Gsp("non-stall route group holds another raw source"));
        }
        let stale = leaves.iter().zip(owned).any(|(raw, mine)| raw & mine != 0);
        if stale {
            m.write(STATUS_LEAVES + self.leaf() * 4, self.bit());
            let (_, again) = self.read_group(m)?;
            if again.iter().zip(owned).any(|(raw, mine)| raw & mine != 0) {
                return Err(Error::Gsp("stale non-stall bit did not clear"));
            }
        }
        Ok(stale)
    }

    /// Allow the owned bit, rearm the PCI MSI, then route the group.
    pub fn arm(&self, m: &mut impl Mmio) {
        m.write(ALLOW_LEAVES + self.leaf() * 4, self.bit());
        m.write(MSI_REARM, 0);
        m.write(REARM_TOP, self.group());
    }

    /// Service one delivered MSI (or a wake that may have been one).
    pub fn service(&self, m: &mut impl Mmio) -> Result<NonstallService, Error> {
        m.write(UNARM_TOP, self.group());
        m.write(MSI_REARM, 0);
        let (top, leaves) = self.read_group(m)?;
        let owned = self.owned();
        // Other groups are not this route's: it neither routes nor acks them.
        if leaves.iter().zip(owned).any(|(raw, mine)| raw & !mine != 0) {
            return Ok(NonstallService::Unexpected { top, leaves });
        }
        if leaves.iter().zip(owned).all(|(raw, mine)| raw & mine == 0) {
            m.write(REARM_TOP, self.group());
            return Ok(NonstallService::Spurious);
        }
        m.write(STATUS_LEAVES + self.leaf() * 4, self.bit());
        m.write(REARM_TOP, self.group());
        Ok(NonstallService::Completed)
    }

    /// Unroute the group and block the owned bit; never acknowledges.
    pub fn quiesce(&self, m: &mut impl Mmio) {
        m.write(UNARM_TOP, self.group());
        m.write(BLOCK_LEAVES + self.leaf() * 4, self.bit());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    struct Vfn { top: u32, leaves: [u32; 8], writes: Vec<(u32, u32)> }
    impl Mmio for Vfn {
        fn read(&mut self, reg: u32) -> u32 {
            match reg {
                STATUS_TOP => self.top,
                r if (STATUS_LEAVES..STATUS_LEAVES + 32).contains(&r) => self.leaves[((r - STATUS_LEAVES) / 4) as usize],
                _ => panic!("unexpected read {reg:#x}"),
            }
        }
        fn write(&mut self, reg: u32, value: u32) {
            self.writes.push((reg, value));
            if (STATUS_LEAVES..STATUS_LEAVES + 32).contains(&reg) {
                self.leaves[((reg - STATUS_LEAVES) / 4) as usize] &= !value;
            }
        }
    }
    fn vfn(top: u32, leaves: [u32; 8]) -> Vfn { Vfn { top, leaves, writes: Vec::new() } }
    // x17 R535 off-group raw state (v119/v124): GSP stall 155 and others.
    const X17: [u32; 8] = [0, 0, 0, 0, 0x0800_0000, 0x1ee, 0x4, 0];

    #[test]
    fn graphics_vector_zero_owns_bit_zero_of_group_zero() {
        let gr = EngineNonstall::new(0).unwrap();
        assert_eq!((gr.leaf(), gr.bit(), gr.group(), gr.pair()), (0, 1, 1, [0, 1]));
        let ce2 = EngineNonstall::new(7).unwrap();
        assert_eq!(ce2.group(), 1);
        assert_eq!(EngineNonstall::new(155).unwrap().group(), 1 << 2);
        assert!(EngineNonstall::new(u32::MAX).is_err());
    }

    #[test]
    fn prepare_clears_only_a_stale_owned_bit_and_ignores_other_groups() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut leaves = X17;
        leaves[0] = 1;
        let mut m = vfn(0, leaves);
        assert!(gr.prepare(&mut m).unwrap());
        assert_eq!(m.writes, [(STATUS_LEAVES, 1)]);
        assert_eq!(m.leaves, X17);
        let mut clean = vfn(0, X17);
        assert!(!gr.prepare(&mut clean).unwrap());
        assert!(clean.writes.is_empty());
    }

    #[test]
    fn prepare_refuses_foreign_raw_bits_in_the_group_or_a_routed_group() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut leaves = X17;
        leaves[0] = 1 << 7; // CE2's raw bit shares group 0
        assert!(gr.prepare(&mut vfn(0, leaves)).is_err());
        leaves[0] = 0;
        leaves[1] = 4;
        assert!(gr.prepare(&mut vfn(0, leaves)).is_err());
        assert!(gr.prepare(&mut vfn(1, X17)).is_err());
    }

    #[test]
    fn arm_allows_one_bit_rearms_msi_then_routes_one_group() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut m = vfn(0, X17);
        gr.arm(&mut m);
        assert_eq!(m.writes, [(ALLOW_LEAVES, 1), (MSI_REARM, 0), (REARM_TOP, 1)]);
    }

    #[test]
    fn service_follows_nouveau_order_and_acks_only_the_owned_bit() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut leaves = X17;
        leaves[0] = 1;
        let mut m = vfn(1 | 4, leaves);
        assert_eq!(gr.service(&mut m).unwrap(), NonstallService::Completed);
        assert_eq!(m.writes, [(UNARM_TOP, 1), (MSI_REARM, 0), (STATUS_LEAVES, 1), (REARM_TOP, 1)]);
        assert_eq!(m.leaves, X17);
    }

    #[test]
    fn service_without_the_bit_is_spurious_and_rearms() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut m = vfn(0, X17);
        assert_eq!(gr.service(&mut m).unwrap(), NonstallService::Spurious);
        assert_eq!(m.writes, [(UNARM_TOP, 1), (MSI_REARM, 0), (REARM_TOP, 1)]);
    }

    #[test]
    fn service_leaves_a_foreign_source_unacked_and_the_group_unarmed() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut leaves = X17;
        leaves[0] = 1 | 1 << 7;
        let mut m = vfn(1, leaves);
        assert_eq!(gr.service(&mut m).unwrap(),
            NonstallService::Unexpected { top: 1, leaves: [0x81, 0] });
        assert_eq!(m.writes, [(UNARM_TOP, 1), (MSI_REARM, 0)]);
    }

    #[test]
    fn quiesce_unroutes_and_blocks_without_ack() {
        let gr = EngineNonstall::new(0).unwrap();
        let mut m = vfn(1, X17);
        gr.quiesce(&mut m);
        assert_eq!(m.writes, [(UNARM_TOP, 1), (BLOCK_LEAVES, 1)]);
    }
}
