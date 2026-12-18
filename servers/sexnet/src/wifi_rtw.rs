//! The Realtek RTL8852CE (10ec:c852, ASUS TUF A14) as sexnet's Wi-Fi: the
//! lease (BAR2 window, the 8 MiB DMA pool), the firmware file from the
//! wifi pack, `sex_wifi_rtw::driver` (the chip) under `sex_wifi::rtw_sta`
//! (MLME, the WPA2 supplicant, the data path), and the same desktop status
//! (`sex_pdx::wifi_status`) and Ethernet link calls as the Intel path
//! (`wifi.rs`), which is untouched.

use sex_pdx::lease_kind as lk;
use sex_pdx::wifi_status as ws;
use sex_pdx::{memory_region as m, pci_command as c};
use sex_wifi::ieee80211::Security;
use sex_wifi::pack::Pack;
use sex_wifi::rtw_sta::{self, Phase, Station};
use sex_wifi_rtw::chan::{Band, Bw, Chan};
use sex_wifi_rtw::driver::{self, Driver, Probe, Stage};
use sex_wifi_rtw::fw::{Container, FwType, Image};
use sex_wifi_rtw::phy::Tables;
use sex_wifi_rtw::scan::ScanChannel;
use sex_wifi_rtw::scan_chan::{self, Policy};
use sex_wifi_rtw::seq::Progress;
use sex_wifi_rtw::txpwr;

/// The firmware files Linux tries for the 8852C, newest format first
/// (`RTW8852C_FW_BASENAME "-" RTW8852C_FW_FORMAT_MAX` down to the plain one).
const FIRMWARE: [&str; 3] = ["rtw8852c_fw-2.bin", "rtw8852c_fw-1.bin", "rtw8852c_fw.bin"];
const DEVICE: u16 = 0xc852;
/// Frames from the air waiting for the IP stack.
const RX_FRAMES: usize = 64;

/// The BAR2 window. Offsets past the view read as all ones and are not written.
struct Mmio { base: u64, length: u64 }
impl Mmio {
    fn ok(&self, offset: u32, n: u64) -> bool { (offset as u64).checked_add(n).is_some_and(|e| e <= self.length) }
}
impl sex_wifi_rtw::Mmio for Mmio {
    fn read32(&mut self, offset: u32) -> u32 {
        if offset % 4 != 0 || !self.ok(offset, 4) { return u32::MAX; }
        // SAFETY: inside the leased register view (checked above).
        unsafe { ((self.base + offset as u64) as *const u32).read_volatile() }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        if offset % 4 != 0 || !self.ok(offset, 4) { return; }
        unsafe { ((self.base + offset as u64) as *mut u32).write_volatile(value) }
    }
    fn write8(&mut self, offset: u32, value: u8) {
        if !self.ok(offset, 1) { return; }
        unsafe { ((self.base + offset as u64) as *mut u8).write_volatile(value) }
    }
    fn write16(&mut self, offset: u32, value: u16) {
        if offset % 2 != 0 || !self.ok(offset, 2) { return; }
        unsafe { ((self.base + offset as u64) as *mut u16).write_volatile(value) }
    }
}

/// The DMA pool by byte offset; out-of-range accesses are dropped or read as zero.
struct Pool { base: u64, length: u64 }
impl sex_wifi_rtw::pcie::Dma for Pool {
    fn write(&mut self, offset: u64, bytes: &[u8]) {
        if offset.checked_add(bytes.len() as u64).is_none_or(|e| e > self.length) { return; }
        for (i, b) in bytes.iter().enumerate() {
            // SAFETY: inside the pool (checked above), which this service maps alone.
            unsafe { ((self.base + offset + i as u64) as *mut u8).write_volatile(*b) }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
    fn read(&mut self, offset: u64, out: &mut [u8]) {
        if offset.checked_add(out.len() as u64).is_none_or(|e| e > self.length) { out.fill(0); return; }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        for (i, b) in out.iter_mut().enumerate() {
            *b = unsafe { ((self.base + offset + i as u64) as *const u8).read_volatile() };
        }
    }
}

// The firmware file, its image and the driver borrow each other for the
// service's life; sexnet runs one thread and opens the chip once.
static mut CONTAINER: Option<Container<'static>> = None;
static mut IMAGE: Option<Image<'static>> = None;
static mut DRIVER: Option<Driver<'static>> = None;
/// The frames block-ack sessions hold back for reordering (`rtw_agg`).
static mut REORDER: sex_wifi::rtw_agg::ReorderStore = sex_wifi::rtw_agg::ReorderStore::new();
static mut CHANNELS: [ScanChannel; scan_chan::ALL] = [ScanChannel { band: Band::G2, ch: 0, no_ir: false, radar: false }; scan_chan::ALL];
static mut LINK_RX: [[u8; rtw_sta::MAX_ETHERNET]; RX_FRAMES] = [[0; rtw_sta::MAX_ETHERNET]; RX_FRAMES];

pub struct Wifi {
    mmio: Mmio,
    pool: Pool,
    bus: u64,
    cut: u8,
    file: &'static [u8],
    name: &'static str,
    probe: Option<Probe>,
    drv: Option<&'static mut Driver<'static>>,
    sta: Station<'static>,
    enabled: bool,
    password: [u8; ws::PASSWORD_MAX],
    password_len: usize,
    /// A join asked for before the scan it names finished.
    want_join: Option<u64>,
    rx_head: usize,
    rx_count: usize,
    rx_len: [u16; RX_FRAMES],
    rx_overflow: u32,
    last_phase: Phase,
    why: &'static str,
    /// DHCPv4 address seen in a `DHCPACK` on this link (the status line's IPv4).
    dhcp_ip: Option<[u8; 4]>,
}

fn view(slot: u64, rights: u8) -> Result<m::RegionView, u64> {
    let info = sex_pdx::memory_region_info(slot)?;
    if info.rights & rights != rights { return Err(c::DENIED); }
    sex_pdx::memory_region_full_view(slot, rights)
}

fn random32() -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    let plan = sex_pdx::browser_sources::PLANS[0];
    for chunk in out.chunks_exact_mut(8) {
        let mut word = None;
        for _ in 0..64 { if let Ok(w) = sex_pdx::entropy_word(plan.entropy_slot()) { word = Some(w.value); break; } }
        chunk.copy_from_slice(&word?.to_le_bytes());
    }
    Some(out)
}

const fn security_to_ws(s: Security) -> u8 {
    match s {
        Security::Open => ws::OPEN,
        Security::Wpa2Personal => ws::WPA2,
        Security::Wpa3Personal => ws::WPA3,
        Security::Wpa3Transition => ws::WPA2_WPA3,
        Security::Unsupported => ws::UNSUPPORTED,
    }
}

impl Wifi {
    /// The leased Realtek chip, its firmware found; None when the lease is
    /// not a Realtek one (silent) or something is missing (a log line).
    pub fn open(_now_ticks: u64) -> Option<Wifi> {
        let identity = sex_pdx::device_identity(c::SLOT_WIFI).ok()?;
        if identity.vendor != lk::REALTEK { return None; }
        if identity.product != DEVICE {
            sex_pdx::serial_record!("[wifi.rtw.unsupported] device={:#06x}", identity.product);
            return None;
        }
        let bar = match view(c::SLOT_WIFI, m::QUERY_VIEW | m::READ | m::WRITE) {
            Ok(v) if v.dma_address.is_none() && v.length > lk::RTW_INDIR_ACCESS_ENTRY => v,
            other => { sex_pdx::serial_record!("[wifi.rtw.lease.bad] view={}", other.is_ok() as u8); return None; }
        };
        match sex_pdx::device_command(c::SLOT_WIFI, c::NIC_BITS as u64, 0) {
            Ok(r) if r.after & c::NIC_BITS == c::NIC_BITS => {}
            other => { sex_pdx::serial_record!("[wifi.failed] step=command ok={}", other.is_ok() as u8); return None; }
        }
        let mut mmio = Mmio { base: bar.virtual_address, length: bar.length };
        let sys_cfg1 = sex_wifi_rtw::Mmio::read32(&mut mmio, sex_wifi_rtw::regs::SYS_CFG1);
        if sys_cfg1 == u32::MAX { sex_pdx::serial_record!("[wifi.failed] step=identify reason=chip_reads_all_ones"); return None; }
        let cut = sex_wifi_rtw::devices::chip_cut(sys_cfg1);
        let (name, file) = match view(c::SLOT_WIFI_FIRMWARE, m::QUERY_VIEW | m::READ) {
            Ok(v) => {
                let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(v.virtual_address as *const u8, v.length as usize) };
                let pack = match Pack::parse(bytes) { Ok(p) => p, Err(e) => { sex_pdx::serial_record!("[wifi.failed] step=firmware reason={:?}", e); return None; } };
                // Stored, not compressed (make_wifi_firmware_pack.py): used in place.
                match FIRMWARE.iter().find_map(|n| pack.file(n).ok().map(|f| (*n, f))) {
                    Some(f) => f,
                    None => { sex_pdx::serial_record!("[wifi.failed] step=firmware file=rtw8852c_fw reason=missing hint=run_scripts/fetch_rtw_firmware.sh_before_building"); return None; }
                }
            }
            Err(e) => { sex_pdx::serial_record!("[wifi.failed] step=firmware reason=no_pack status={}", e); return None; }
        };
        let dma = match sex_pdx::memory_region_info(c::SLOT_WIFI_DMA) {
            Ok(i) if i.region_id == c::WIFI_DMA_REGION_ID && i.length == c::RTW_DMA_BYTES && i.peer_pd.is_none() =>
                sex_pdx::memory_region_full_view(c::SLOT_WIFI_DMA, m::QUERY_VIEW | m::READ | m::WRITE | m::DMA_ADDRESS).ok(),
            _ => None,
        };
        let Some((dma, bus)) = dma.and_then(|v| v.dma_address.map(|a| (v, a))) else {
            sex_pdx::serial_record!("[wifi.failed] step=dma reason=no_pool"); return None;
        };
        let Some(plan) = driver::Pool::plan(dma.length) else {
            sex_pdx::serial_record!("[wifi.failed] step=layout pool={}", dma.length); return None;
        };
        sex_pdx::serial_record!("[wifi.chip] vendor={:#06x} device={:#06x} cut={} bar_bytes={} firmware={} bytes={} pool={} used={} bus={:#x}",
            identity.vendor, identity.product, cut, bar.length, name, file.len(), dma.length, plan.end(), bus);
        // SAFETY: one thread; written once here, before any reference to it exists.
        let chs = unsafe { &mut *core::ptr::addr_of_mut!(CHANNELS) };
        let n = scan_chan::default_channels(&scan_chan::WORLD, Policy::WORLDWIDE, chs);
        let chs: &'static [ScanChannel] = &chs[..n];
        // SAFETY: one thread; the station is made once and keeps the only reference.
        let reorder = unsafe { &mut *core::ptr::addr_of_mut!(REORDER) };
        Some(Wifi {
            mmio, pool: Pool { base: dma.virtual_address, length: dma.length }, bus, cut, file, name, probe: Some(Probe::new(cut)),
            drv: None, sta: Station::new([0; 6], chs, reorder), enabled: true, password: [0; ws::PASSWORD_MAX], password_len: 0,
            want_join: None, rx_head: 0, rx_count: 0, rx_len: [0; RX_FRAMES], rx_overflow: 0, last_phase: Phase::Starting, why: "", dhcp_ip: None,
        })
    }

    fn fail(&mut self, why: &'static str) {
        sex_pdx::serial_record!("[wifi.failed] step=rtw reason={}", why);
        self.why = why;
        self.sta.phase = Phase::Failed;
        self.probe = None;
    }

    /// The probe done: the image parsed with its secure-boot setting, the driver made.
    fn make_driver(&mut self, secure: Option<sex_wifi_rtw::fw::SecureBoot>) {
        // SAFETY: one thread; these statics are written once, here.
        let container = unsafe { &mut *core::ptr::addr_of_mut!(CONTAINER) };
        let Ok(cnt) = Container::parse(self.file) else { return self.fail("firmware_container") };
        let container: &'static Container<'static> = container.insert(cnt);
        let Ok(sel) = container.select(FwType::Normal, self.cut) else { return self.fail("firmware_no_normal_image") };
        let image = unsafe { &mut *core::ptr::addr_of_mut!(IMAGE) };
        let Ok(img) = Image::parse(sel, secure) else { return self.fail("firmware_image") };
        let img: &'static Image<'static> = image.insert(img);
        sex_pdx::serial_record!("[wifi.firmware] file={} version={}.{}.{}.{} secure={}", self.name, img.version[0], img.version[1],
            img.version[2], img.version[3], secure.is_some() as u8);
        // G4 (guess): LTR taken as enabled; Linux reads the PCIe LTR
        // capability from config space, which the lease does not offer.
        let cfg = driver::Config { base: self.bus, region_bytes: self.pool.length, cut: self.cut, ltr_enabled: true, one_ant: false,
            secure_boot: secure.is_some() };
        // rtw89_entity_init / rtw89_config_default_chandef: the default
        // channel is rtw89_get_default_chandef's, rtw89_channels_2ghz[0]
        // (2412 MHz, channel 1) without HT (core.c at 007722b8211f).
        let Ok(first) = Chan::new(Band::G2, 1, Bw::B20, 1) else { return self.fail("first_channel") };
        let Ok(d) = Driver::new(img, Tables::builtin_8852c(), txpwr::Rfe::builtin(), [0; 6], first, cfg) else { return self.fail("pool") };
        let slot = unsafe { &mut *core::ptr::addr_of_mut!(DRIVER) };
        self.drv = Some(slot.insert(d.with_container(container)));
    }

    /// True while the chip is busy (probing, starting, scanning, joining).
    pub fn pending(&self) -> bool {
        self.enabled && (self.probe.is_some()
            || matches!(self.sta.phase, Phase::Starting | Phase::Scanning | Phase::Joining | Phase::Authenticating
                | Phase::Associating | Phase::Handshake)
            || self.drv.as_ref().is_some_and(|d| d.busy()))
    }

    pub fn advance(&mut self, now_ticks: u64) {
        let now_us = now_ticks * 1000;
        if let Some(p) = self.probe.as_mut() {
            match p.advance(&mut self.mmio, now_us) {
                Ok(Progress::More { .. }) => return,
                Ok(Progress::Done) => {
                    let secure = p.secure_boot();
                    self.probe = None;
                    self.make_driver(secure);
                }
                Err(e) => { sex_pdx::serial_record!("[wifi.failed] step=probe reason={:?}", e); return self.fail("probe"); }
            }
        }
        self.turn(now_us);
    }

    /// Runs the chip and the station; frames for the stack go to the queue.
    fn turn(&mut self, now_us: u64) {
        let Some(drv) = self.drv.as_mut() else { return };
        let (q_head, q_count, q_len, overflow) = (&mut self.rx_head, &mut self.rx_count, &mut self.rx_len, &mut self.rx_overflow);
        self.sta.poll(drv, &mut self.mmio, &mut self.pool, now_us, &mut |eth| {
            if *q_count == RX_FRAMES { *overflow += 1; return; }
            let at = (*q_head + *q_count) % RX_FRAMES;
            // SAFETY: one thread, and only this queue touches LINK_RX.
            unsafe { (&mut *core::ptr::addr_of_mut!(LINK_RX))[at][..eth.len()].copy_from_slice(eth); }
            q_len[at] = eth.len() as u16;
            *q_count += 1;
        });
        if let Stage::Failed(e) = drv.stage() {
            if self.why != "chip_failed" { sex_pdx::serial_record!("[wifi.failed] step=chip reason={:?}", e); self.why = "chip_failed"; }
        }
        if self.sta.phase != self.last_phase {
            sex_pdx::serial_record!("[wifi.rtw.phase] from={:?} to={:?} why={} channel={} rssi={:?} rate={:?}", self.last_phase, self.sta.phase,
                self.sta.why, drv.operating_channel().map_or(0, |c| c.primary_channel), drv.rssi_dbm(), drv.tx_rate());
            if self.sta.phase == Phase::Failed { self.why = self.sta.why; }
            // Up: the first scan.
            if self.last_phase == Phase::Starting && self.sta.phase == Phase::Idle { let _ = self.sta.scan(drv); }
            self.last_phase = self.sta.phase;
        }
        if let Some(index) = self.want_join {
            if self.sta.phase == Phase::Idle { self.want_join = None; self.join(index); }
        }
    }

    fn join(&mut self, index: u64) {
        let Some(drv) = self.drv.as_mut() else { return };
        let Some(snonce) = random32() else { return self.fail("no_entropy") };
        let r = self.sta.join(drv, index as usize, &self.password[..self.password_len], snonce);
        self.password = [0; ws::PASSWORD_MAX];
        self.password_len = 0;
        if let Err(why) = r { sex_pdx::serial_record!("[wifi.failed] step=join reason={}", why); self.why = why; }
    }

    pub fn link_up(&self) -> bool { self.sta.up() }
    pub fn link_mac(&self) -> Option<[u8; 6]> { self.sta.up().then(|| self.sta.me()) }
    pub fn link_ready(&self) -> bool { self.sta.up() && self.drv.as_ref().is_some_and(|d| d.running()) }
    pub fn has_rx_queued(&self) -> bool { self.rx_count > 0 }

    /// Arms Realtek PCIe interrupts (IMR registers in BAR2) after link-up.
    pub fn arm_interrupts(&mut self, _msix: bool) -> bool {
        use sex_wifi_rtw::Mmio as _;
        let masks = sex_wifi_rtw::ps::intr_masks(false);
        for (reg, mask) in sex_wifi_rtw::ps::INTR_REGS.into_iter().zip(masks) {
            let pending = self.mmio.read32(reg + 4);
            if pending != 0 && pending != u32::MAX { self.mmio.write32(reg + 4, pending); }
            self.mmio.write32(reg, mask);
        }
        true
    }
    /// Masks and clears Realtek PCIe interrupts.
    pub fn disarm_interrupts(&mut self) {
        use sex_wifi_rtw::Mmio as _;
        for reg in sex_wifi_rtw::ps::INTR_REGS {
            self.mmio.write32(reg, 0);
            let pending = self.mmio.read32(reg + 4);
            if pending != 0 && pending != u32::MAX { self.mmio.write32(reg + 4, pending); }
        }
    }
    /// Acknowledges pending Realtek PCIe interrupt status bits (HISR = HIMR + 4).
    pub fn acknowledge_interrupts(&mut self) {
        use sex_wifi_rtw::Mmio as _;
        for reg in sex_wifi_rtw::ps::INTR_REGS {
            let pending = self.mmio.read32(reg + 4);
            if pending != 0 && pending != u32::MAX { self.mmio.write32(reg + 4, pending); }
        }
    }

    pub fn log_link_now(&self) {
        let k = &self.sta.counts;
        let (rssi, rate) = self.drv.as_ref().map_or((None, None), |d| (d.rssi_dbm(), d.tx_rate()));
        sex_pdx::serial_record!("[wifi.link.now] chip=rtw8852c phase={:?} rx={} tx={} tx_failed={} acked={} lost={} replays={} not_decrypted={} overflow={} rssi={:?} rate_100k={:?}",
            self.sta.phase, k.rx_data, k.tx_data, k.tx_failed, k.tx_acked, k.tx_lost, k.replays, k.not_decrypted, self.rx_overflow, rssi, rate);
    }

    pub fn link_send(&mut self, ethernet: &[u8]) -> bool {
        let Some(drv) = self.drv.as_mut() else { return false };
        self.sta.send(drv, &mut self.mmio, &mut self.pool, ethernet)
    }

    /// Runs the chip (the periodic track work too), then offers queued
    /// frames to `submit` until it refuses one.
    pub fn link_receive(&mut self, now_ticks: u64, mut submit: impl FnMut(&[u8]) -> bool) -> bool {
        self.turn(now_ticks * 1000);
        let mut took = false;
        while self.rx_count > 0 {
            let at = self.rx_head;
            let frame = unsafe { &(&*core::ptr::addr_of!(LINK_RX))[at][..self.rx_len[at] as usize] };
            if let Some(ip) = crate::wifi::dhcp_ack_ip(frame) { self.dhcp_ip = Some(ip); }
            if !submit(frame) { break; }
            self.rx_head = (self.rx_head + 1) % RX_FRAMES;
            self.rx_count -= 1;
            took = true;
        }
        took
    }

    // ---- the desktop's status protocol (as wifi.rs answers it) ----

    fn state(&self) -> ws::State {
        let networks = self.sta.networks().count().min(255) as u8;
        let scans = self.sta.scans;
        let channels = unsafe { (*core::ptr::addr_of!(CHANNELS)).iter().filter(|c| c.ch != 0).count() } as u8;
        if !self.enabled { return ws::State { phase: ws::OFF, networks: 0, scans, channels: 0 }; }
        let phase = match self.sta.phase {
            Phase::Starting => ws::STARTING,
            Phase::Scanning => ws::SCANNING,
            Phase::Idle => if self.want_join.is_some() { ws::JOINING } else { ws::READY },
            Phase::Joining => ws::JOINING,
            Phase::Authenticating | Phase::Associating => ws::ASSOCIATING,
            Phase::Handshake => if self.sta.target().is_some_and(|t| t.bss.security == Security::Open) { ws::ASSOCIATED } else { ws::HANDSHAKE },
            Phase::Connected => if self.sta.protected() { ws::CONNECTED } else { ws::ASSOCIATED },
            Phase::Failed => ws::FAILED,
            Phase::Off => ws::OFF,
        };
        ws::State { phase, networks, scans, channels }
    }

    fn needs_password(&self, index: u64) -> bool {
        self.password_len == 0 && self.sta.networks().nth(index as usize).is_some_and(|n| n.bss.security != Security::Open)
    }

    fn rescan(&mut self) {
        if !self.enabled { return; }
        if let Some(d) = self.drv.as_mut() { let _ = self.sta.scan(d); }
    }

    fn set_enabled(&mut self, on: bool) {
        if on == self.enabled { return; }
        let Some(d) = self.drv.as_mut() else { self.enabled = on; return };
        if !on && self.sta.target().is_some() { self.sta.leave(d, &mut self.mmio, &mut self.pool); }
        if d.set_radio(on).is_ok() {
            self.enabled = on;
            self.sta.phase = if on { Phase::Idle } else { Phase::Off };
            self.last_phase = self.sta.phase;
            sex_pdx::serial_record!("[wifi.radio] on={}", on as u8);
        }
    }

    fn request_join(&mut self, index: u64) {
        if self.sta.phase == Phase::Idle || self.sta.phase == Phase::Failed && self.drv.as_ref().is_some_and(|d| d.running()) {
            self.join(index);
        } else {
            self.want_join = Some(index);
        }
    }

    fn leave(&mut self) {
        let Some(d) = self.drv.as_mut() else { return };
        self.sta.leave(d, &mut self.mmio, &mut self.pool);
    }

    fn password_part(&mut self, a: u64, b: u64) -> bool {
        let (k, len) = ((a & 0xff) as usize, ((a >> 8) & 0xff) as usize);
        if k >= ws::PASSWORD_PARTS as usize || !(ws::PASSWORD_MIN..=ws::PASSWORD_MAX).contains(&len) { return false; }
        let mut bytes = [0u8; 7];
        ws::word_bytes(b, &mut bytes);
        let from = k * 7;
        let n = (len.saturating_sub(from)).min(7);
        self.password[from..from + n].copy_from_slice(&bytes[..n]);
        self.password_len = len;
        true
    }

    fn why_part(&self, part: u64) -> u64 {
        let why = self.why.as_bytes();
        let from = (part as usize).saturating_mul(7);
        if part >= ws::WHY_PARTS || from >= why.len() { return ws::MISSING; }
        ws::bytes_word(&why[from..why.len().min(ws::WHY_BYTES)])
    }

    fn active_info(&self) -> u64 {
        let Some(t) = self.sta.target() else { return ws::MISSING };
        if !self.enabled { return ws::MISSING; }
        let rssi = self.drv.as_ref().and_then(|d| d.rssi_dbm()).unwrap_or(t.rssi);
        ws::Info { channel: t.heard_on, rssi, security: security_to_ws(t.bss.security), ssid_len: t.bss.ssid_len.min(32), beacons: 0 }.word()
    }

    fn active_ssid_part(&self, part: u64) -> u64 {
        let Some(t) = self.sta.target() else { return ws::MISSING };
        let ssid = t.bss.ssid();
        if !self.enabled || part >= ws::SSID_PARTS { return ws::MISSING; }
        let from = (part * 7) as usize;
        if from >= ssid.len() { return ws::MISSING; }
        ws::bytes_word(&ssid[from..])
    }

    fn network(&self, index: u64, part: u64) -> u64 {
        let Some(n) = self.sta.networks().nth(index as usize) else { return ws::MISSING };
        let b = &n.bss;
        let info = ws::Info { channel: if b.channel != 0 { b.channel } else { n.heard_on }, rssi: n.rssi,
            security: security_to_ws(b.security), ssid_len: b.ssid().len() as u8, beacons: n.frames };
        ws::network_part(info, &b.bssid, b.ssid(), part)
    }
}

/// `wifi::request` for this chip: the same callers, actions and answers.
pub fn request(wifi: &mut Wifi, caller: u32, action: u64, a: u64, b: u64, _now_ticks: u64) -> u64 {
    let spindle = sex_pdx::app_catalog::SPINDLE_TARGETS.contains(&caller);
    if !(caller == 3 || caller == 6 || spindle) {
        sex_pdx::serial_record!("[wifi.status.denied] caller_pd={}", caller);
        return ws::REFUSED;
    }
    let w = wifi;
    match action {
        ws::STATE => { if spindle { w.log_link_now(); } w.state().word() }
        ws::SCAN if caller != 6 => { w.rescan(); w.state().word() }
        ws::RADIO if caller != 6 => { w.set_enabled(a != 0); w.state().word() }
        ws::NETWORK => w.network(a, b),
        ws::ACTIVE => match a {
            ws::ACTIVE_INFO => w.active_info(),
            ws::ACTIVE_IP4 => ws::ip4_word(w.dhcp_ip.unwrap_or([0; 4]), w.dhcp_ip.is_some() || w.link_up()),
            p if (ws::ACTIVE_SSID..ws::ACTIVE_SSID + ws::SSID_PARTS).contains(&p) => w.active_ssid_part(p - ws::ACTIVE_SSID),
            _ => ws::MISSING,
        },
        ws::JOIN if caller != 6 => {
            if w.needs_password(a) { return ws::NEEDS_PASSWORD; }
            w.request_join(a);
            w.state().word()
        }
        ws::LEAVE if caller != 6 => { w.leave(); w.state().word() }
        ws::TUNE if spindle => w.state().word(),
        ws::WHY => w.why_part(a),
        ws::PASSWORD if caller != 6 => if w.password_part(a, b) { w.state().word() } else { ws::REFUSED },
        _ => ws::REFUSED,
    }
}
