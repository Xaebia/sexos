// SPDX-License-Identifier: GPL-3.0-only
//! Thunderbolt 4 / USB4 in the USB service (stage T1b): BOOT leases Intel's
//! integrated NHI here with force power raised; this runs the firmware connection
//! manager from `sex_thunderbolt` on it and logs what plugs in.
//!
//! DisplayPort and USB tunnels need no approval: the firmware makes them as soon as
//! a dock or monitor connects. PCIe tunnels (eGPU, a dock's network chip) at
//! security level "user" wait for the desktop prompt (stage T2); until then they
//! are logged as waiting, never approved behind the person's back.

use sex_pdx::memory_region::{DMA_ADDRESS, QUERY_VIEW, READ, WRITE};
use sex_pdx::pci_command as c;
use sex_pdx::serial_record as log;
use sex_thunderbolt::dp_mst_dock::{
    DisplayMode, DpLinkRate, DscCompression, MonitorIdentity, MstRelativeAddress, MstTopology,
};
use sex_thunderbolt::icm::{Event, Manager, Phase};
use sex_thunderbolt::mailbox::{self, State};
use sex_thunderbolt::ring::Layout;
use sex_thunderbolt::{regs, Nhi};

struct Hardware { registers: u64, length: u64, pool: u64, pool_length: u64 }

impl Nhi for Hardware {
    fn read(&mut self, register: u32) -> u32 {
        if register as u64 + 4 > self.length { return u32::MAX; }
        // SAFETY: inside the BAR view BOOT granted this service.
        unsafe { core::ptr::read_volatile((self.registers + register as u64) as *const u32) }
    }
    fn write(&mut self, register: u32, value: u32) {
        if register as u64 + 4 > self.length { return; }
        // SAFETY: as above.
        unsafe { core::ptr::write_volatile((self.registers + register as u64) as *mut u32, value) }
    }
    fn load(&self, offset: u64, out: &mut [u8]) {
        if offset + out.len() as u64 > self.pool_length { return; }
        for (i, b) in out.iter_mut().enumerate() {
            // SAFETY: inside this service's Thunderbolt DMA pool.
            *b = unsafe { core::ptr::read_volatile((self.pool + offset + i as u64) as *const u8) };
        }
    }
    fn store(&mut self, offset: u64, bytes: &[u8]) {
        if offset + bytes.len() as u64 > self.pool_length { return; }
        for (i, b) in bytes.iter().enumerate() {
            // SAFETY: as above.
            unsafe { core::ptr::write_volatile((self.pool + offset + i as u64) as *mut u8, *b) }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Idle timeout before putting an unused NHI into D3hot so TCSS/USB4 can sleep.
const IDLE_SLEEP_US: u64 = 5_000_000;

pub struct Thunderbolt {
    hw: Hardware,
    manager: Manager,
    mst: MstTopology,
    phase: Phase,
    asleep: bool,
    veto: u32,
    idle_since: Option<u64>,
}

fn now_us() -> u64 { sex_pdx::get_ticks() * 1000 }

impl Thunderbolt {
    /// The leased NHI, ready to start; None when this machine has none (silent) or
    /// the lease is incomplete (logged).
    pub fn open() -> Option<Thunderbolt> {
        let identity = sex_pdx::device_identity(c::SLOT_THUNDERBOLT).ok()?;
        let name = sex_thunderbolt::known(identity.vendor, identity.product);
        log!("[tb.nhi] vendor={:#06x} device={:#06x} name=\"{}\"", identity.vendor, identity.product, name.unwrap_or("unknown"));
        if name.is_none() {
            log!("[tb.unsupported] device={:#06x} reason=no_firmware_connection_manager_known", identity.product);
            return None;
        }
        let bar = match sex_pdx::memory_region_full_view(c::SLOT_THUNDERBOLT, QUERY_VIEW | READ | WRITE) {
            Ok(v) if v.dma_address.is_none() && v.length >= regs::REGISTERS_END as u64 => v,
            other => { log!("[tb.failed] step=lease bar_bytes={}", other.map_or(0, |v| v.length)); return None; }
        };
        let pool = match sex_pdx::memory_region_info(c::SLOT_THUNDERBOLT_DMA) {
            Ok(i) if i.region_id == c::THUNDERBOLT_DMA_REGION_ID && i.length == c::THUNDERBOLT_DMA_BYTES && i.peer_pd.is_none() =>
                sex_pdx::memory_region_full_view(c::SLOT_THUNDERBOLT_DMA, QUERY_VIEW | READ | WRITE | DMA_ADDRESS).ok(),
            _ => None,
        };
        let Some((pool, bus)) = pool.and_then(|v| v.dma_address.map(|a| (v, a))) else {
            log!("[tb.failed] step=dma reason=no_pool"); return None;
        };
        let layout = Layout::control(bus);
        if layout.end > pool.length { log!("[tb.failed] step=dma reason=small_pool bytes={}", pool.length); return None; }
        match sex_pdx::device_command(c::SLOT_THUNDERBOLT, c::NIC_BITS as u64, 0) {
            Ok(r) if r.after & c::NIC_BITS == c::NIC_BITS => {}
            other => { log!("[tb.failed] step=command ok={}", other.is_ok() as u8); return None; }
        }
        let mut hw = Hardware { registers: bar.virtual_address, length: bar.length, pool: pool.virtual_address, pool_length: pool.length };
        let status = hw.read(regs::FW_STS);
        log!("[tb.prepared] bar_bytes={} pool={} bus={:#x} fw_sts={:#x} caps={:#x}", bar.length, pool.length, bus, status, hw.read(regs::CAPS));
        let mst = MstTopology::new(DpLinkRate::Hbr3, 4).ok()?;
        Some(Thunderbolt {
            hw,
            manager: Manager::new(layout, now_us()),
            mst,
            phase: Phase::Firmware,
            asleep: false,
            veto: 0,
            idle_since: None,
        })
    }

    /// Approve or deny a pending Thunderbolt PCIe device tunnel from silk-shell (`OP_TBT_APPROVAL (0x34B)`).
    pub fn handle_approval(&mut self, route: u64, approve: bool) -> bool {
        if !approve {
            log!("[tb.approve.request] route={:#x} approve=0 denied=1", route);
            return true;
        }
        let ok = self.manager.approve(route);
        log!("[tb.approve.request] route={:#x} approve=1 queued={}", route, ok as u8);
        ok
    }

    /// The desktop is going to sleep (true) or woke. Going down: the firmware hears
    /// the driver unload, then BOOT sends the link controller GO2SX (wake on plug)
    /// and puts the NHI in D3hot. Coming up: D0, BOOT raises force power and waits
    /// for the firmware, and a new manager says DRIVER_READY; the firmware reports
    /// again whatever is still plugged in.
    pub fn sleep(&mut self, asleep: bool) {
        if asleep == self.asleep { return; }
        self.asleep = asleep;
        self.idle_since = None;
        if asleep {
            let dropped = self.mst.disconnect_dock();
            if !dropped.is_empty() {
                log!("[tb.mst.sleep] detached={}", dropped.len());
            }
            self.manager.unload(&mut self.hw);
            let start = now_us();
            let unload = loop {
                match mailbox::state(&mut self.hw) {
                    State::Busy if now_us().saturating_sub(start) < mailbox::TIMEOUT_US => core::hint::spin_loop(),
                    s => break s,
                }
            };
            let power = sex_pdx::device::set_power(c::SLOT_THUNDERBOLT, sex_pdx::device::D3HOT);
            log!("[tb.sleep] unload={:?} ms={} d3hot={} devices_forgotten=1", unload, (now_us() - start) / 1000, power.is_ok() as u8);
        } else {
            let power = sex_pdx::device::set_power(c::SLOT_THUNDERBOLT, sex_pdx::device::D0);
            self.manager = Manager::new(self.manager.layout, now_us());
            self.phase = Phase::Firmware;
            self.veto = 0;
            log!("[tb.wake] d0={} from=d{} fw_sts={:#x}", power.is_ok() as u8, power.unwrap_or(9), self.hw.read(regs::FW_STS));
        }
    }

    /// True while the connection manager is still initializing (firmware/handshake/root router).
    pub fn active(&self) -> bool {
        !self.asleep && !matches!(self.phase, Phase::Ready | Phase::Failed(_))
    }

    /// True when the connection manager is ready and settled (coarse poll for hot-plug).
    pub fn ready(&self) -> bool {
        !self.asleep && self.phase == Phase::Ready
    }

    /// Runs the connection manager once; true if something happened.
    pub fn poll(&mut self) -> bool {
        if self.asleep || matches!(self.phase, Phase::Failed(_)) { return false; }
        let now = if self.phase == Phase::Ready { 0 } else { now_us() };
        let before = (self.manager.frames_in, self.manager.frames_out);
        let manager = &mut self.manager;
        let mst = &mut self.mst;
        let mut veto = self.veto;
        manager.poll(&mut self.hw, now, |e| match e {
            Event::Ready(r) => {
                let (major, minor) = r.nvm();
                log!("[tb.ready] nvm={:x}.{:02x} protocol={} boot_acl={} security={}", major, minor, r.proto_version, r.boot_acl, r.security);
            }
            Event::Connected(d) => {
                log!("[tb.device.connected] route={:#x} depth={} link={} gbps={}x{} security={:?} authorized={} boot={}",
                    d.route, d.depth, d.link, d.gbps(), if d.dual_lane { 2 } else { 1 }, d.security, d.authorized as u8, d.boot as u8);
                if d.depth > 0 {
                    let rate = if d.gbps() >= 40 { DpLinkRate::Hbr3 } else { DpLinkRate::Hbr2 };
                    let lanes = if d.dual_lane { 4 } else { 2 };
                    let _ = mst.reconnect_dock(rate, lanes);
                    let id = MonitorIdentity {
                        edid_manufacturer: 0x5442, // "TB"
                        edid_product: (d.route & 0xffff) as u16,
                        serial_number: ((d.route >> 16) as u32) ^ (d.link as u32),
                    };
                    let addr = MstRelativeAddress::new(&[d.depth.max(1), d.link.max(1)]);
                    if let Ok(mon) = mst.attach_monitor(id, addr, DisplayMode::UHD_4K_60HZ_8BPC, DscCompression::Ratio3x) {
                        log!("[tb.mst.attach] route={:#x} mon_id={} vc_slots={}..{} used={}/63 cap_mbps={}",
                            d.route, mon.id.0, mon.vc_allocation.start_slot,
                            mon.vc_allocation.start_slot + mon.vc_allocation.slot_count,
                            mst.vc_table().used_slots(), mst.link_capacity_mbps());
                    }
                }
                if !d.authorized && d.security.needs_approval() {
                    let (status, _) = sex_pdx::pdx_call(sex_pdx::SLOT_SHELL, sex_pdx::usb_auth::OP_TBT_PROMPT, d.route, d.link as u64, d.gbps() as u64);
                    log!("[tb.device.waiting] route={:#x} prompt_sent={} pcie=0 displayport=1 usb=1", d.route, (status == 0) as u8);
                }
            }
            Event::Rejected { route } => log!("[tb.device.rejected] route={:#x} reason=topology_limit", route),
            Event::Disconnected(d) => {
                let removed = mst.disconnect_dock();
                log!("[tb.device.disconnected] route={:#x} mst_detached={}", d.route, removed.len());
            }
            Event::Approved { route, ok } => log!("[tb.device.approved] route={:#x} ok={}", route, ok as u8),
            Event::Veto(reason) => {
                veto = reason;
                log!("[tb.rtd3.veto] reason={:#x}", reason);
            }
            Event::XDomain { connected } => log!("[tb.xdomain] connected={}", connected as u8),
            Event::Failed(f) => log!("[tb.failed] step=manager reason={:?}", f),
        });
        self.veto = veto;
        if self.manager.phase != self.phase {
            self.phase = self.manager.phase;
            log!("[tb.phase] {:?} hops={} devices={}", self.phase, self.manager.hops, self.manager.count());
        }
        if self.manager.phase == Phase::Ready && self.manager.count() == 0 && self.veto == 0 {
            let since = *self.idle_since.get_or_insert(now);
            if now.saturating_sub(since) >= IDLE_SLEEP_US {
                self.sleep(true);
                log!("[sexusb.tb.idle_sleep] d3hot=1");
                return false;
            }
        } else {
            self.idle_since = None;
        }
        (self.manager.frames_in, self.manager.frames_out) != before
    }
}
