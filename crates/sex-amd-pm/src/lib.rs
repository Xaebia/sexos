// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! AMD laptop power management, without the hardware.
//!
//! Ryzen laptops hand power decisions to the SMU (the MP1 power-management firmware). The
//! OS talks to it through a three-register mailbox (message, argument, response) in a 4 KiB
//! window whose base the root complex reports over SMN. Two OS services use that mailbox:
//!
//! - [`pmc`]: suspend to idle. Before the cores park, the OS sends the "OS hint" message so
//!   the SMU may take the SoC to S0i3 (the deepest idle state, what Windows calls Modern
//!   Standby); after wake it sends the hint again with 0. The FCH keeps S0i3 entry/exit
//!   timestamps, and a scratch register says which IP blocks stopped the last attempt.
//! - [`pmf`]: the Platform Management Framework. Firmware method `APMF` hands out a table
//!   of power limits (sustained/slow/fast package power, skin temperature) for each power
//!   source and slider position; the OS writes the right row to the SMU when the power
//!   profile or AC state changes.
//!
//! Plus [`lps0`]: the low-power S0 `_DSM` calls on an AMD machine (AMD's UUID and
//! Microsoft's, never Intel's) and where the PMC steps fall between them.
//!
//! Everything reaches hardware through [`mailbox::Regs`], [`smn::Config`] and
//! [`pmc::Dram`], so it is tested here against [`sim`] and `servers/sexacpi` supplies the
//! real accesses.
//!
//! Every value and ordering was read from Linux at 007722b8211f (`drivers/platform/x86/amd/
//! pmc`, `amd/pmf`, `drivers/acpi/x86/s2idle.c`, `arch/x86/kernel/amd_node.c`); the code is
//! our own. Where it differs from Linux the module says so (and the ledger
//! `docs/handoff/ledger/2026-12-05-a14-amd-sleep.md` lists it).
#![cfg_attr(not(test), no_std)]

pub mod lps0;
pub mod mailbox;
pub mod pmc;
pub mod pmf;
pub mod sim;
pub mod smn;
pub mod soma_dvfs;
pub mod strix_halo;
