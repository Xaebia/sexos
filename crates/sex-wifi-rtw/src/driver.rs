// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The RTL8852CE as one object: the steppers of this crate run in Linux's
//! order behind one `poll`, so a host (sexnet) drives the chip with a few
//! commands and gets events back.
//!
//! Bring-up, in the order of rtw89 at 007722b8211f (`rtw89_core_init`,
//! `rtw89_chip_info_setup`, `rtw89_core_start`, `rtw89_ops_add_interface`,
//! the first `rtw89_set_channel`), with the R6a collapse of the probe's
//! boot cycle (one firmware boot reads the efuse and phycap and then
//! starts):
//!
//! 1. `Probe` (before the firmware image is parsed): power on, the
//!    secure-boot efuse bytes (DDV 0x5EC, two bytes), power off. The caller
//!    parses the `fw::Image` with `Probe::secure_boot` and makes the
//!    `Driver` from it.
//! 2. `Driver`: `boot::Boot` -> `efuse::Reader` -> `phycap::Phycap` ->
//!    `start::Start` (coex power-on / init where Linux makes them) ->
//!    `vif::AddInterface` (coex role START) -> `channel::SetChannel` on the
//!    first channel (coex band switch) -> `Event::Ready`.
//!
//! After that: `scan` (`scan::HwScan`, coex scan start / finish, the
//! operating channel restored); `connect` (the channel when it differs,
//! `join` set_bss + bssid_changed, sta_add with its channel calibration);
//! `associated` (sta_assoc); `add_key` (security CAM, address CAM);
//! `disconnect` (sta_disassoc, sta_disconnect, sta_remove, the BSSID
//! cleared); `send` (`tx::Tx` on the data / management rings); every frame
//! received comes out as `Event::Frame`. The 2 s track work
//! (`rtw89_track_work`) runs with its requests: LPS enter / leave (`ps`),
//! the RA update, and the RX DCK re-run (`rxdck`) with coex told around it
//! (`rtw89_btc_ntfy_wl_rfk`). The 100 ms PS track (`rtw89_track_ps_work`)
//! and the CFO work run when due. `set_radio(false / true)` is IPS
//! (`ps::Op::EnterIps` / `LeaveIps`), the core started again on leave.
//!
//! DMA memory (one region, `Pool`): the rings and RX buffers
//! (`pcie::Layout::standard`), the WD pages (`tx::WdLayout::standard`),
//! then `TX_BUFS` frame buffers of `TX_BUF_BYTES`. 8 MiB holds all three
//! (6,455,296 + 786,432 bytes, then 256 x 2 KiB).

use crate::boot::{self, Boot};
use crate::c2h;
use crate::chan::Chan;
use crate::channel::{self, ChannelState, SetChannel};
use crate::coex::{self, Coex, LinkInfo, Notice, RoleState};
use crate::dm;
use crate::efuse::{self, Efuse};
use crate::fw::{Container, Image, SecureBoot};
use crate::init_regs::DEFAULT_AX_RX_FLTR;
use crate::join::{self, Bss, FwFeatures, Join, StaInfo};
use crate::qos::{self, Ampdu, TxQueueParams, NUM_ACS};
use crate::link::Rx;
use crate::pcie::{self, Dma, Layout};
use crate::phy::{Store, Tables};
use crate::phycap::{self, Phycap};
use crate::ppdu;
use crate::ps::{self, Ps};
use crate::ra;
use crate::rx::RxDesc;
use crate::rxdck::RxDckTrack;
use crate::scan::{self, ChipState, HwScan};
use crate::seq::{self, Progress, Sequence};
use crate::start::{self, Start};
use crate::track::{self, Track};
use crate::tx::{self, Cipher, Tx, TxBuf, TxMeta, TxPeer, TxSta, WdLayout};
use crate::txpwr;
use crate::vif::{self, AddInterface, Vif};
use crate::Mmio;

/// One TX frame buffer: an MPDU up to 2304 bytes of body does not fit, but
/// sexnet's frames (1500-byte MTU + 802.11 / LLC headers) do.
pub const TX_BUF_BYTES: u64 = 2048;
/// TX frame buffers, at most.
pub const TX_BUFS: usize = 256;
/// `rtw89_track_work`'s period (RTW89_TRACK_WORK_PERIOD).
pub const TRACK_PERIOD_MS: u64 = 2000;
/// `rtw89_track_ps_work`'s period (RTW89_TRACK_PS_WORK_PERIOD).
pub const TRACK_PS_PERIOD_MS: u64 = 100;
/// The firmware's download part size (`rtw89_fw_download`'s
/// FWDL_SECTION_PER_PKT_LEN).
pub const FWDL_PART: u32 = 2020;
/// RTW89_BCN_TRACK_TARGET_BCN.
const BCN_TRACK_TARGET_BCN: u32 = 80;
/// BIT(BTC_WL_MODE_HT / VHT / HE).
const BTC_WL_MODE_HT: u8 = 1 << 0;
const BTC_WL_MODE_VHT: u8 = 1 << 1;
const BTC_WL_MODE_HE: u8 = 1 << 2;
/// RX PPDU reports one poll keeps for `Join::rx_rssi` (applied after it).
const RSSI_KEEP: usize = 64;

// ---- probe ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbePhase { PowerOn, Secure, PowerOff, Done }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeError {
    Power(seq::Error),
    Secure(efuse::DumpFailure),
}

/// What `rtw89_chip_info_setup` reads before the firmware image is chosen:
/// the secure-boot bytes (`rtw89_efuse_read_fw_secure_ax`), with the MAC
/// powered on for it and off again.
pub struct Probe {
    phase: ProbePhase,
    cut: u8,
    seq: Sequence,
    dump: efuse::Dump,
    bytes: [u8; efuse::SECURE_LEN],
}

impl Probe {
    pub fn new(cut: u8) -> Self {
        Self { phase: ProbePhase::PowerOn, cut, seq: Sequence::for_cut(crate::power::RTL8852C_PCIE, cut),
            dump: efuse::Dump::new(efuse::Path::Ddv, efuse::SECURE_ADDR), bytes: [0xff; efuse::SECURE_LEN] }
    }

    pub fn done(&self) -> bool { self.phase == ProbePhase::Done }

    /// What to parse the image with (`Image::parse(.., secure)`).
    pub fn secure_boot(&self) -> Option<SecureBoot> {
        if !self.done() { return None; }
        efuse::secure_boot(self.bytes[0], self.bytes[1])
    }

    pub fn advance(&mut self, m: &mut impl Mmio, now_us: u64) -> Result<Progress, ProbeError> {
        loop {
            match self.phase {
                ProbePhase::PowerOn | ProbePhase::PowerOff => match self.seq.advance(m, now_us).map_err(ProbeError::Power)? {
                    Progress::More { wait_us } => return Ok(Progress::More { wait_us }),
                    Progress::Done if self.phase == ProbePhase::PowerOn => self.phase = ProbePhase::Secure,
                    Progress::Done => self.phase = ProbePhase::Done,
                },
                ProbePhase::Secure => match self.dump.advance(m, &mut self.bytes, now_us).map_err(ProbeError::Secure)? {
                    Progress::More { wait_us } => return Ok(Progress::More { wait_us }),
                    Progress::Done => {
                        self.seq = Sequence::for_cut(ps::POWER_OFF, self.cut);
                        self.phase = ProbePhase::PowerOff;
                    }
                },
                ProbePhase::Done => return Ok(Progress::Done),
            }
        }
    }
}

// ---- the pool ----

/// Where everything sits in the DMA region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    pub layout: Layout,
    pub wd: WdLayout,
    /// First TX frame buffer (offset in the region) and how many there are.
    pub tx_bufs: u64,
    pub tx_count: usize,
}

impl Pool {
    pub fn plan(region_bytes: u64) -> Option<Self> {
        let layout = Layout::standard(region_bytes).ok()?;
        let wd = WdLayout::standard(layout.bytes, region_bytes).ok()?;
        let tx_bufs = (wd.end + 63) & !63;
        let tx_count = (region_bytes.saturating_sub(tx_bufs) / TX_BUF_BYTES).min(TX_BUFS as u64) as usize;
        if tx_count == 0 { return None; }
        Some(Self { layout, wd, tx_bufs, tx_count })
    }

    pub fn end(&self) -> u64 { self.tx_bufs + self.tx_count as u64 * TX_BUF_BYTES }
}

// ---- the driver ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The bus address of the DMA region, and its size.
    pub base: u64,
    pub region_bytes: u64,
    /// `devices::chip_cut` of SYS_CFG1.
    pub cut: u8,
    /// The device has LTR on (`start::Config::ltr_enabled`).
    pub ltr_enabled: bool,
    /// RTW89_QUIRK_1ANT (machine quirk; false on the TUF A14).
    pub one_ant: bool,
    /// The efuse says secure boot (`Probe::secure_boot().is_some()`,
    /// Linux's `fw.sec.secure_boot`).
    pub secure_boot: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The region is too small for the pool.
    Pool,
    Boot(boot::Error),
    Efuse(efuse::Error),
    Phycap(phycap::Error),
    Start(start::Error),
    AddInterface(vif::Error),
    Channel(channel::Error),
    Scan(scan::Error),
    Join(join::Error),
    Ps(ps::Error),
    Track(track::Error),
    Coex(coex::Error),
    Link(crate::link::LinkError),
}

/// Why a command was not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Not up yet, failed, or the radio is off.
    NotRunning,
    /// Another command is still running (`Driver::busy`).
    Busy,
    /// Not connected (no station).
    NotConnected,
    Join(join::Error),
    Tx(tx::TxError),
    /// No free frame buffer, or the frame is longer than one.
    NoBuffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Boot,
    Efuse,
    Phycap,
    Start,
    AddInterface,
    FirstChannel,
    Running,
    /// The radio is off (IPS).
    Off,
    Failed(Error),
}

/// What the host is told.
#[derive(Debug)]
pub enum Event<'b> {
    /// Up: the station interface added, on the first channel.
    Ready,
    Failed(Error),
    /// A frame heard during a scan.
    ScanFrame(scan::ScanFrame<'b>),
    ScanDone(scan::Outcome),
    /// Every command given so far (connect, associated, add_key,
    /// disconnect, set_radio) has run.
    Settled,
    /// A key got security CAM entries but no address CAM slot
    /// (`join::Outcome::KeyNoSlot`): it is not installed.
    KeyFailed,
    /// An 802.11 frame received (header first, FCS last).
    Frame(&'b RxDesc, &'b [u8]),
    /// A frame given to `send` was released (`cookie` as given).
    TxDone { cookie: u32, acked: bool },
}

/// A join operation waiting its turn.
#[derive(Clone, Copy, Debug)]
enum JoinCmd {
    Channel(Chan),
    Bssid([u8; 6]),
    StaAdd(StaInfo),
    StaAssoc,
    StaDisassoc,
    StaDisconnect,
    StaRemove,
    /// `conf_tx` for AC 0..3, with `bss_conf->use_short_slot`.
    ConfTx([TxQueueParams; NUM_ACS], bool),
    Ampdu(Ampdu),
}

impl JoinCmd {
    /// The calls rtw89 starts with `rtw89_leave_ps_mode` (`rtw89_ops_conf_tx`,
    /// the TX cases of `rtw89_ops_ampdu_action`).
    fn leaves_ps(&self) -> bool {
        matches!(self, JoinCmd::ConfTx(..) | JoinCmd::Ampdu(Ampdu::TxOperational { .. } | Ampdu::TxStop { .. }))
    }
}

/// Queued join commands: a disconnect with every BA session of the 16 TIDs
/// to stop still fits.
const QUEUE: usize = 24;

/// Who waits for coex to drain its queue, or for `ps` to finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who { Start, Scan, Join, Ps, Coex, Track, Init, None }

/// A channel switch, and what it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum After { Init, ScanRestore, JoinRfk, Connect, Ps }

#[allow(clippy::large_enum_variant)] // lives inside the driver, which the host keeps in a static
enum Child {
    None,
    SetChannel(SetChannel, After),
    AddIf(AddInterface, bool),
    RxDck(RxDckTrack),
}

/// Counts for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub boots: u32,
    pub tracks: u32,
    pub rx_dck_runs: u32,
    pub lps_enters: u32,
    pub lps_leaves: u32,
    pub frames_rx: u32,
    pub frames_tx: u32,
    pub tx_done: u32,
    pub coex_notices: u32,
    /// ps requests Linux would act on that are passed without action here
    /// (SER assertion, the VIF deinit of IPS).
    pub ps_passed: u32,
}

pub struct Driver<'a> {
    img: &'a Image<'a>,
    tables: Tables<'a>,
    rfe: txpwr::Rfe<'a>,
    container: Option<&'a Container<'a>>,
    cfg: Config,
    pub pool: Pool,
    stage: Stage,
    first: Chan,
    boot: Option<Boot<'a>>,
    efuse_rd: efuse::Reader,
    maps: efuse::Maps,
    efuse: Option<Efuse>,
    phycap: Phycap,
    hal: Option<phycap::Hal>,
    start: Option<Start<'a>>,
    store: Store,
    pub vif: Vif,
    chan_state: Option<ChannelState>,
    op_chan: Option<Chan>,
    chip: ChipState,
    coex: Option<Coex>,
    btc_for: Who,
    ps: Ps,
    ps_for: Who,
    ps_req: bool,
    /// An operation was begun and its `Done` not yet seen.
    ps_on: bool,
    /// `bss_conf->use_short_slot` (kept across connections, as mac80211 does).
    use_short_slot: bool,
    track: Option<Track>,
    track_req: bool,
    next_track_ms: u64,
    next_ps_track_ms: u64,
    tx: Option<Tx>,
    tx_used: [u64; TX_BUFS / 64],
    tx_cookie: [u32; TX_BUFS],
    tx_len: [u16; TX_BUFS],
    scan: Option<HwScan<'a>>,
    join: Option<Join>,
    queue: [Option<JoinCmd>; QUEUE],
    child: Child,
    restart: bool,
    radio_cmd: Option<bool>,
    settle: bool,
    basic_rates: u32,
    announce_ready: bool,
    buf: [u8; pcie::RX_BUF_BYTES as usize],
    pub report: Report,
}

/// Whole-version helpers of the image (`major, minor, sub, idx`).
fn ver(img: &Image<'_>) -> (u8, u8, u8, u8) {
    let v = img.version;
    (v[0], v[1], v[2], v[3])
}

impl<'a> Driver<'a> {
    /// `img` parsed with `Probe::secure_boot`; `tables` / `rfe` from the
    /// firmware file's elements (`Tables::with_firmware`,
    /// `txpwr::Rfe::with_firmware`) or built in; `first` the channel the
    /// interface is put on once added. Nothing touches the chip until
    /// `poll`.
    pub fn new(img: &'a Image<'a>, tables: Tables<'a>, rfe: txpwr::Rfe<'a>, mac: [u8; 6], first: Chan, cfg: Config)
        -> Result<Self, Error>
    {
        let pool = Pool::plan(cfg.region_bytes).ok_or(Error::Pool)?;
        let (a, b, c, d) = ver(img);
        Ok(Self {
            img, tables, rfe, container: None, cfg, pool, stage: Stage::Boot, first, boot: None, efuse_rd: efuse::Reader::new(),
            maps: efuse::Maps::default(), efuse: None, phycap: Phycap::new(cfg.one_ant), hal: None, start: None,
            store: Store::new(), vif: Vif::station(mac), chan_state: None, op_chan: None,
            chip: ChipState::initial(DEFAULT_AX_RX_FLTR), coex: None, btc_for: Who::None,
            ps: Ps::new(ps::Features::rtl8852c(a, b, c, d), cfg.ltr_enabled, 0), ps_for: Who::None, ps_req: false, ps_on: false, use_short_slot: false,
            track: None, track_req: false, next_track_ms: 0, next_ps_track_ms: 0, tx: None,
            tx_used: [0; TX_BUFS / 64], tx_cookie: [0; TX_BUFS], tx_len: [0; TX_BUFS], scan: None, join: None,
            queue: [None; QUEUE], child: Child::None, restart: false, radio_cmd: None, settle: false, basic_rates: 0, announce_ready: false,
            buf: [0; pcie::RX_BUF_BYTES as usize], report: Report::default(),
        })
    }

    /// The tables and TX power elements of the firmware file (`Tables::with_firmware`
    /// now; `txpwr::Rfe::with_firmware` once the efuse names the RFE type),
    /// as `rtw89_fw_recognize_elements` takes them. Chip AID 0: the 8852C
    /// sets none.
    pub fn with_container(mut self, c: &'a Container<'a>) -> Self {
        self.tables = Tables::with_firmware(c, 0);
        self.container = Some(c);
        self
    }

    pub fn stage(&self) -> Stage { self.stage }
    pub fn running(&self) -> bool { self.stage == Stage::Running }
    /// The MAC address of the efuse (once read), else the one given.
    pub fn efuse(&self) -> Option<&Efuse> { self.efuse.as_ref() }
    pub fn operating_channel(&self) -> Option<Chan> { self.op_chan }
    pub fn coex(&self) -> Option<&Coex> { self.coex.as_ref() }
    pub fn ps(&self) -> &Ps { &self.ps }
    pub fn track(&self) -> Option<&Track> { self.track.as_ref() }
    pub fn join(&self) -> Option<&Join> { self.join.as_ref() }
    pub fn channel_state(&self) -> Option<&ChannelState> { self.chan_state.as_ref() }

    /// A command is running (or queued).
    pub fn busy(&self) -> bool {
        self.scan.is_some() || self.queue[0].is_some() || self.join.as_ref().is_some_and(|j| j.busy())
            || !matches!(self.child, Child::None) || self.ps.busy() || self.ps_on || self.radio_cmd.is_some()
    }

    /// Connected: the station added (sta_add done).
    pub fn connected(&self) -> bool { self.join.as_ref().is_some_and(|j| j.sta.is_some()) && self.queue[0].is_none() }

    /// The AP's signal in dBm (RTW89_RSSI_RAW_TO_DBM of `avg_rssi`).
    pub fn rssi_dbm(&self) -> Option<i8> {
        let j = self.join.as_ref()?;
        j.sta?;
        let raw = j.avg_rssi.read();
        if raw == 0 { return None; }
        Some(((raw >> 1) as i16 - 110) as i8)
    }

    /// The TX rate of the last RA report, in 100 kbit/s
    /// (`rtw89_ra_report::bit_rate`).
    pub fn tx_rate(&self) -> Option<u32> { self.join.as_ref()?.ra_report.map(|r| r.bit_rate) }

    // ---- commands ----

    fn idle(&self) -> Result<(), Refused> {
        if self.stage != Stage::Running { return Err(Refused::NotRunning); }
        if self.busy() { return Err(Refused::Busy); }
        Ok(())
    }

    /// `rtw89_ops_hw_scan` with `req`.
    pub fn scan(&mut self, req: scan::Request<'a>) -> Result<(), Refused> {
        self.idle()?;
        let op = self.op_chan.ok_or(Refused::NotRunning)?;
        let mut chip = self.chip;
        chip.tssi_mode = self.chan_state.map_or([false; 2], |s| s.rfk.is_tssi_mode);
        // Its BSSID says whether it is connected.
        let vif = self.join.as_ref().map_or(self.vif, |j| j.vif);
        self.scan = Some(HwScan::new(vif, op, req, chip).map_err(|_| Refused::Busy)?);
        Ok(())
    }

    /// The BSS chosen: its channel (switched to when it differs), the BSS
    /// (`bss_info_changed` BSSID), the AP station (`sta_state` NONE, with
    /// its channel calibration). `basic_rates` is mac80211's
    /// `bss_conf.basic_rates` for frames to the AP. Authentication and
    /// association frames go out with `send` after `Event::Settled`.
    pub fn connect(&mut self, ch: Chan, bss: Bss, sta: StaInfo, basic_rates: u32) -> Result<(), Refused> {
        self.idle()?;
        let (a, b, c, d) = ver(self.img);
        let tx_nss = self.hal.map_or(2, |h| h.tx_nss);
        let mut chip = self.chip;
        chip.tssi_mode = self.chan_state.map_or([false; 2], |s| s.rfk.is_tssi_mode);
        let mut jn = Join::new(self.vif, ch.band, tx_nss, FwFeatures::rtl8852c(a, b, c, d), chip).map_err(Refused::Join)?;
        jn.set_bss(bss);
        jn.chan_width = ch.bw as u8;
        self.join = Some(jn);
        self.basic_rates = basic_rates;
        let mut q = [None; QUEUE];
        let mut n = 0;
        if self.op_chan != Some(ch) { q[n] = Some(JoinCmd::Channel(ch)); n += 1; }
        q[n] = Some(JoinCmd::Bssid(bss.bssid));
        q[n + 1] = Some(JoinCmd::StaAdd(sta));
        self.queue = q;
        self.settle = true;
        Ok(())
    }

    /// Associated, in mac80211's order (`ieee80211_assoc_success`): the AP's
    /// WMM parameters or the defaults (`conf_tx` for AC 0..3, with the slot
    /// time `bss_conf` still has), BSS_CHANGED_ASSOC with `aid` and the
    /// station ASSOC, then BSS_CHANGED_ERP_SLOT when `use_short_slot`
    /// (`ieee80211_handle_bss_capability`) changed it (`rtw89_conf_tx` again).
    /// `he`: the HE BSS (`bss_conf.he_support` with the BSS colour and
    /// ER-SU disable of the AP's HE operation), None without HE.
    pub fn associated(&mut self, aid: u16, sta: StaInfo, he: Option<(u8, bool)>, wmm: [TxQueueParams; NUM_ACS],
        use_short_slot: bool) -> Result<(), Refused>
    {
        self.idle()?;
        let jn = self.join.as_mut().ok_or(Refused::NotConnected)?;
        if jn.sta.is_none() { return Err(Refused::NotConnected); }
        let mut bss = jn.bss;
        bss.aid = aid;
        bss.he_support = he.is_some();
        if let Some((color, er_su_disable)) = he {
            bss.bss_color = color;
            bss.he_er_su_disable = er_su_disable;
        }
        jn.set_bss(bss);
        jn.update_sta(sta);
        self.queue[0] = Some(JoinCmd::ConfTx(wmm, self.use_short_slot));
        self.queue[1] = Some(JoinCmd::StaAssoc);
        if use_short_slot != self.use_short_slot {
            self.use_short_slot = use_short_slot;
            self.queue[2] = Some(JoinCmd::ConfTx(wmm, use_short_slot));
        }
        self.settle = true;
        Ok(())
    }

    /// `ampdu_action` for the AP, run after what is queued. RX start / stop
    /// send the BA CAM command; TX operational / stop set the A-MPDU limit.
    pub fn ampdu(&mut self, a: Ampdu) -> Result<(), Refused> {
        if self.stage != Stage::Running { return Err(Refused::NotRunning); }
        let jn = self.join.as_ref().ok_or(Refused::NotConnected)?;
        if jn.sta.is_none() { return Err(Refused::NotConnected); }
        let at = self.queue.iter().position(|c| c.is_none()).ok_or(Refused::Busy)?;
        self.queue[at] = Some(JoinCmd::Ampdu(a));
        Ok(())
    }

    /// `hal->tx_nss`, `hal->rx_nss` (the chip's 2x2 until the firmware's
    /// capability report is read).
    pub fn nss(&self) -> (u8, u8) {
        self.hal.map_or((phycap::CHIP_TX_NSS, phycap::CHIP_RX_NSS), |h| (h.tx_nss, h.rx_nss))
    }

    /// IEEE80211_TX_CTL_AMPDU for a data frame of `tid`: the session's buffer
    /// size while a TX BA session is operational (RTW89_TXQ_F_AMPDU).
    pub fn tx_ampdu(&self, tid: u8) -> Option<u16> { self.join.as_ref().and_then(|j| j.tx_ampdu(tid)) }

    /// `set_key(SET_KEY)`: the hardware key index (for `TxKey`).
    pub fn add_key(&mut self, cipher: Cipher, keyidx: u8, pairwise: bool, key: &[u8]) -> Result<u8, Refused> {
        self.idle()?;
        let jn = self.join.as_mut().ok_or(Refused::NotConnected)?;
        let idx = jn.key_add(cipher, keyidx, pairwise, key).map_err(Refused::Join)?;
        self.settle = true;
        Ok(idx)
    }

    /// Leaves the BSS the way mac80211 takes a station down.
    pub fn disconnect(&mut self) -> Result<(), Refused> {
        if self.stage != Stage::Running { return Err(Refused::NotRunning); }
        if let Some(sc) = self.scan.as_mut() { sc.abort(); }
        let jn = self.join.as_ref().ok_or(Refused::NotConnected)?;
        let mut q = [None; QUEUE];
        let mut n = 0;
        if jn.sta.is_some() {
            // ieee80211_sta_tear_down_BA_sessions: RX of every TID, then TX.
            let mut rx = [0u8; crate::h2c::BACAM_NUM as usize];
            let mut nrx = 0;
            for t in jn.ba_cam.tids() { rx[nrx] = t; nrx += 1; }
            rx[..nrx].sort_unstable();
            for &tid in &rx[..nrx] { q[n] = Some(JoinCmd::Ampdu(Ampdu::RxStop { tid })); n += 1; }
            for tid in 0..qos::NUM_TIDS as u8 {
                if jn.ampdu_map & (1 << tid) != 0 { q[n] = Some(JoinCmd::Ampdu(Ampdu::TxStop { tid })); n += 1; }
            }
            if jn.total_sta_assoc > 0 { q[n] = Some(JoinCmd::StaDisassoc); n += 1; }
            q[n] = Some(JoinCmd::StaDisconnect);
            q[n + 1] = Some(JoinCmd::StaRemove);
            n += 2;
        }
        q[n] = Some(JoinCmd::Bssid([0; 6]));
        // Behind whatever is queued.
        let mut at = self.queue.iter().position(|c| c.is_none()).unwrap_or(QUEUE);
        for c in q.into_iter().flatten() {
            if at < QUEUE { self.queue[at] = Some(c); at += 1; }
        }
        self.settle = true;
        Ok(())
    }

    /// The radio on or off (`rtw89_leave_ips` / `rtw89_enter_ips`).
    pub fn set_radio(&mut self, on: bool) -> Result<(), Refused> {
        match (self.stage, on) {
            (Stage::Running, false) | (Stage::Off, true) => {}
            (Stage::Running, true) | (Stage::Off, false) => return Ok(()),
            _ => return Err(Refused::NotRunning),
        }
        if self.busy() { return Err(Refused::Busy); }
        if !on && self.join.as_ref().is_some_and(|j| j.sta.is_some()) { return Err(Refused::Busy); }
        self.radio_cmd = Some(on);
        self.settle = true;
        Ok(())
    }

    /// Queues one 802.11 frame (header first, no FCS) to the BSS / AP.
    /// `meta.key` with the pairwise / group key's `hw_key_idx` has the
    /// chip encrypt it (it inserts the CCMP header: `hw_sec_hdr`).
    pub fn send(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, frame: &[u8], meta: &TxMeta, cookie: u32)
        -> Result<(), Refused>
    {
        if self.stage != Stage::Running { return Err(Refused::NotRunning); }
        if frame.len() as u64 > TX_BUF_BYTES { return Err(Refused::NoBuffer); }
        let band = self.op_chan.ok_or(Refused::NotRunning)?.band;
        let slot = (0..self.pool.tx_count).find(|&i| self.tx_used[i / 64] & (1 << (i % 64)) == 0).ok_or(Refused::NoBuffer)?;
        let tx = self.tx.as_mut().ok_or(Refused::NotRunning)?;
        let sta = self.join.as_ref().and_then(|j| j.sta.map(|s| TxSta {
            mac_id: j.vif.mac_id, supp_rates: s.supp_rates, er_cap: j.er_cap, stbc: j.ra.stbc_cap, ldpc: j.ra.ldpc_cap,
            ampdu_factor: s.ampdu_factor, ampdu_density: s.ampdu_density,
        }));
        let v = self.join.as_ref().map_or(self.vif, |j| j.vif);
        let peer = TxPeer { mac_id: v.mac_id, port: v.port, mac_idx: v.mac_idx, band, p2p: false,
            basic_rates: self.basic_rates, sta };
        let off = self.pool.tx_bufs + slot as u64 * TX_BUF_BYTES;
        dma.write(off, frame);
        tx.submit(m, dma, self.cfg.base, &self.pool.layout, &peer, meta, TxBuf { offset: off, len: frame.len() }, slot as u32)
            .map_err(Refused::Tx)?;
        self.tx_used[slot / 64] |= 1 << (slot % 64);
        self.tx_cookie[slot] = cookie;
        self.tx_len[slot] = frame.len() as u16;
        self.report.frames_tx += 1;
        if let Some(t) = self.track.as_mut() { t.on_tx_data(frame.len() as u32); }
        Ok(())
    }

    // ---- the engine ----

    fn fail(&mut self, e: Error, on: &mut impl FnMut(Event<'_>)) -> u32 {
        self.stage = Stage::Failed(e);
        on(Event::Failed(e));
        0
    }

    /// Hands a coex notification to coex; `who` is resumed once coex has
    /// drained (at once without coex).
    fn notice(&mut self, n: Notice, who: Who) -> Result<(), Error> {
        self.report.coex_notices += 1;
        self.btc_for = who;
        let Some(cx) = self.coex.as_mut() else { return Ok(()) };
        let r = match n {
            Notice::Radio(r) => cx.radio_state(r),
            Notice::PowerOff => cx.power_off(),
            Notice::Init => { cx.power_on(); cx.init(coex::Mode::Normal) }
            Notice::ScanStart(b) => cx.scan_start(b),
            Notice::ScanFinish => cx.scan_finish(),
            Notice::Role(st) => {
                let ch = self.op_chan.unwrap_or(self.first);
                let mode = self.join.as_ref().and_then(|j| j.sta).map_or(0, |s| {
                    (if s.ht.is_some() { BTC_WL_MODE_HT } else { 0 }) | (if s.vht.is_some() { BTC_WL_MODE_VHT } else { 0 })
                        | (if s.has_he { BTC_WL_MODE_HE } else { 0 })
                });
                cx.role_info(LinkInfo::station(self.vif.mac_id, ch.band, ch.primary_channel, ch.bw, mode), st)
            }
        };
        r.map_err(Error::Coex)
    }

    fn resume_btc(&mut self, who: Who) {
        match who {
            Who::Start => if let Some(s) = self.start.as_mut() { s.btc_done() },
            Who::Scan => if let Some(s) = self.scan.as_mut() { s.btc_done() },
            Who::Join => if let Some(j) = self.join.as_mut() { j.btc_done() },
            Who::Ps => self.ps.pass(),
            _ => {}
        }
    }

    fn track_inputs(&self) -> track::Inputs {
        let ch = self.op_chan.unwrap_or(self.first);
        let jn = self.join.as_ref();
        let sta = jn.and_then(|j| j.sta.map(|_| j.avg_rssi.read()));
        let infra = jn.is_some_and(|j| j.total_sta_assoc > 0);
        let (a, b, c, d) = ver(self.img);
        let beacon_tracking = ps::Features::rtl8852c(a, b, c, d).beacon_tracking;
        track::Inputs {
            scanning: self.scan.is_some(), band: ch.band, channel: ch.primary_channel, chan_width: ch.bw as u8,
            total_sta_assoc: jn.map_or(0, |j| j.total_sta_assoc), sta_rssi: sta,
            vif: Some(track::VifInfo { mac_id: self.vif.mac_id, infra, offchan: false }),
            cv_cav: self.cfg.cut == 0,
            dpk: self.chan_state.map_or(track::DpkTrack::default(), |s| track::DpkTrack::from_state(&s.dpk)),
            thermal_trim: self.efuse.map(|e| dm::Inputs::from_efuse(&e)).and_then(|i| i.thermal_trim),
            lps: track::Lps { enabled: infra, btc_ctrl_lps: self.coex.as_ref().is_some_and(|c| c.ctrl_lps()),
                // rtw89_core_bcn_track_can_lps: no beacon statistics here, so
                // never ready with BEACON_TRACKING firmware.
                bcn_track_can_lps: !beacon_tracking },
        }
    }

    fn channel_inputs(&self) -> Option<channel::Inputs> {
        let e = self.efuse.as_ref()?;
        let s = self.start.as_ref()?;
        let d = &s.dm().state;
        let avg = match self.track.as_ref() {
            Some(t) => [t.avg_thermal[0].read(), t.avg_thermal[1].read()],
            None => [d.avg_thermal[0].read(), d.avg_thermal[1].read()],
        };
        Some(channel::Inputs::new(e, d.rpl_offset_base[0], self.hal.map_or(0, |h| h.antenna_tx), self.cfg.cut, avg, &self.rfe))
    }

    fn set_channel(&mut self, ch: Chan, calibrate: bool, after: After) -> Result<(), Error> {
        let inputs = self.channel_inputs().ok_or(Error::Start(start::Error::NotReady(start::Stage::Boot)))?;
        let state = self.chan_state.ok_or(Error::Start(start::Error::NotReady(start::Stage::Boot)))?;
        let sc = SetChannel::new(ch, inputs, &self.store.gain, state, calibrate, &self.rfe);
        self.child = Child::SetChannel(sc, after);
        Ok(())
    }

    /// Runs everything that can run now. Returns how long the caller may
    /// wait before calling again (it should call earlier when the chip
    /// interrupts). `now_us` is monotonic.
    pub fn poll(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now_us: u64, on: &mut impl FnMut(Event<'_>)) -> u32 {
        let mut budget = 256u32;
        loop {
            budget -= 1;
            match self.step(m, dma, now_us, on) {
                Ok(Some(wait)) => return wait,
                Ok(None) if budget == 0 => return 0,
                Ok(None) => {}
                Err(e) => return self.fail(e, on),
            }
        }
    }

    /// One piece of work; `Some(wait)` when nothing more can run now.
    fn step(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now: u64, on: &mut impl FnMut(Event<'_>))
        -> Result<Option<u32>, Error>
    {
        if let Stage::Failed(_) = self.stage { return Ok(Some(u32::MAX)); }
        // Coex first: what it queued goes out before anything waiting on it.
        if let (Some(cx), Some(st)) = (self.coex.as_mut(), self.start.as_mut()) {
            if cx.busy() {
                let link = st.link();
                match cx.advance(m, dma, link, now).map_err(Error::Coex)? {
                    coex::Step::More { wait_us } => return Ok(Some(wait_us)),
                    coex::Step::LeaveLps => {
                        let mac_id = self.vif.mac_id;
                        self.ps.begin(ps::Op::LeaveLps { mac_id, station: true }).map_err(Error::Ps)?;
                        self.ps_for = Who::Coex;
                        self.report.lps_leaves += 1;
                    }
                    coex::Step::Done => {}
                }
                return Ok(None);
            }
        }
        if self.btc_for != Who::None {
            let who = core::mem::replace(&mut self.btc_for, Who::None);
            self.resume_btc(who);
            return Ok(None);
        }
        if matches!(self.stage, Stage::Boot | Stage::Efuse | Stage::Phycap | Stage::Start) && !self.restart {
            return self.bring_up(m, dma, now, on);
        }
        // Power save, unless it waits on something the caller runs.
        if self.ps.busy() { self.ps_on = true; }
        if self.ps_on && !self.ps_req {
            let link = self.start.as_mut().expect("running").link();
            match self.ps.advance(m, dma, link, now).map_err(Error::Ps)? {
                ps::Step::More { wait_us } => return Ok(Some(wait_us)),
                ps::Step::Request(r) => self.ps_request(r)?,
                ps::Step::Done => {
                    self.ps_on = false;
                    let who = core::mem::replace(&mut self.ps_for, Who::None);
                    match who {
                        Who::Coex => if let Some(c) = self.coex.as_mut() { c.pass() },
                        Who::Track => if let Some(t) = self.track.as_mut() { t.pass(); self.track_req = false },
                        _ => {}
                    }
                    if self.radio_cmd.take().is_some() { self.stage = if self.ps.inactive() { Stage::Off } else { Stage::Running }; }
                }
            }
            return Ok(None);
        }
        if self.ps_req && matches!(self.child, Child::None) && !self.restart {
            return Ok(Some(u32::MAX));
        }
        if self.restart { return self.bring_up(m, dma, now, on); }
        if !matches!(self.child, Child::None) { return self.child(m, dma, now); }
        if self.stage == Stage::Off {
            if let Some(true) = self.radio_cmd {
                self.ps.begin(ps::Op::LeaveIps { vif: true }).map_err(Error::Ps)?;
                return Ok(None);
            }
            if self.settle {
                self.settle = false;
                on(Event::Settled);
            }
            return Ok(Some(u32::MAX));
        }
        if self.stage == Stage::AddInterface {
            self.child = Child::AddIf(AddInterface::new(self.vif, self.cfg.secure_boot).map_err(Error::AddInterface)?, false);
            return Ok(None);
        }
        if self.stage == Stage::FirstChannel {
            self.set_channel(self.first, false, After::Init)?;
            return Ok(None);
        }
        self.tx_release(m, dma, on);
        // The scan, when one runs: it reads RX itself.
        if self.scan.is_some() { return self.scan_step(m, dma, now, on); }
        if let Some(t) = self.track.as_ref() {
            if t.busy() || self.track_req { return self.track_step(m, dma, now); }
        }
        // The join operation running, or the next one queued; RX either way.
        let wait = self.rx_step(m, dma, now, on)?;
        if let Some(w) = wait { if w != u32::MAX { return Ok(Some(w)); } }
        if self.join.as_ref().is_some_and(|j| j.busy()) { return Ok(None); }
        if let Some(cmd) = self.queue[0] {
            if cmd.leaves_ps() && self.ps.leisure() {
                self.ps.begin(ps::Op::LeavePsMode).map_err(Error::Ps)?;
                self.report.lps_leaves += 1;
                return Ok(None);
            }
            self.queue.rotate_left(1);
            self.queue[QUEUE - 1] = None;
            self.join_cmd(cmd)?;
            return Ok(None);
        }
        if let Some(false) = self.radio_cmd {
            self.ps.begin(ps::Op::EnterIps { vif: true }).map_err(Error::Ps)?;
            return Ok(None);
        }
        if self.announce_ready {
            self.announce_ready = false;
            on(Event::Ready);
        }
        if self.settle {
            self.settle = false;
            on(Event::Settled);
        }
        // The periodic work.
        let now_ms = now / 1000;
        if now_ms >= self.next_track_ms {
            self.next_track_ms = now_ms + TRACK_PERIOD_MS;
            let inputs = self.track_inputs();
            if let Some(t) = self.track.as_mut() {
                t.track(now_ms, inputs).map_err(Error::Track)?;
                self.report.tracks += 1;
                return Ok(None);
            }
        }
        if now_ms >= self.next_ps_track_ms {
            self.next_ps_track_ms = now_ms + TRACK_PS_PERIOD_MS;
            let inputs = self.track_inputs();
            if let Some(track::Request::EnterLps) = self.track.as_mut().and_then(|t| t.ps_track(&inputs)) {
                if !self.ps.leisure() { self.enter_lps()?; return Ok(None); }
            }
        }
        if self.track.as_ref().is_some_and(|t| t.cfo_work_due(now_ms)) {
            let inputs = self.track_inputs();
            if self.track.as_mut().is_some_and(|t| t.cfo_work(now_ms, inputs)) { return Ok(None); }
        }
        let until_track = (self.next_ps_track_ms.min(self.next_track_ms).saturating_sub(now_ms) * 1000).min(u32::MAX as u64) as u32;
        Ok(Some(until_track.max(1)))
    }

    fn enter_lps(&mut self) -> Result<(), Error> {
        let bcn_timeout = (BCN_TRACK_TARGET_BCN * self.join.as_ref().map_or(100, |j| j.bss.beacon_int as u32) / 100) as u16;
        self.ps.begin(ps::Op::EnterLps { mac_id: self.vif.mac_id, bcn_timeout, p2p_client: false }).map_err(Error::Ps)?;
        self.report.lps_enters += 1;
        Ok(())
    }

    /// Boot -> efuse -> phycap -> start (and, again, on `ps::Request::CoreStart`).
    fn bring_up(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now: u64, on: &mut impl FnMut(Event<'_>))
        -> Result<Option<u32>, Error>
    {
        let stage = if self.restart && self.stage != Stage::Start && self.boot.as_ref().is_none_or(|b| !b.ready()) {
            Stage::Boot
        } else if self.restart { Stage::Start } else { self.stage };
        match stage {
            Stage::Boot => {
                if self.boot.is_none() {
                    pcie::post_rx_buffers(dma, &self.pool.layout, self.cfg.base);
                    self.boot = Some(Boot::new(self.img, FWDL_PART, self.pool.layout, self.cfg.base, self.cfg.cut));
                    self.report.boots += 1;
                }
                match self.boot.as_mut().unwrap().advance(m, dma, now).map_err(Error::Boot)? {
                    Progress::More { wait_us } => Ok(Some(wait_us)),
                    Progress::Done => {
                        if self.restart { self.begin_start()?; } else { self.stage = Stage::Efuse; }
                        Ok(None)
                    }
                }
            }
            Stage::Efuse => match self.efuse_rd.advance(m, &mut self.maps, now).map_err(Error::Efuse)? {
                Progress::More { wait_us } => Ok(Some(wait_us)),
                Progress::Done => {
                    self.efuse = self.efuse_rd.efuse().copied();
                    if let Some(e) = self.efuse {
                        if let Some(c) = self.container { self.rfe = txpwr::Rfe::with_firmware(c, e.info.rfe_type, 0); }
                        // No address given: the card's own (efuse MAC_ADDR).
                        if self.vif.mac_addr == [0; 6] { self.vif = Vif::station(e.info.mac_addr); }
                    }
                    self.stage = Stage::Phycap;
                    Ok(None)
                }
            },
            Stage::Phycap => match self.phycap.advance(m, now).map_err(Error::Phycap)? {
                Progress::More { wait_us } => Ok(Some(wait_us)),
                Progress::Done => {
                    self.hal = self.phycap.hal();
                    let (a, b, c, d) = ver(self.img);
                    self.ps = Ps::new(ps::Features::rtl8852c(a, b, c, d), self.cfg.ltr_enabled,
                        self.phycap.c2h_counter);
                    if let (Some(v), Some(e)) = (coex::Version::rtl8852c(a, b, c, d), self.efuse) {
                        let scan_offload = (a, b, c, d) >= (0, 27, 36, 0);
                        self.coex = Some(Coex::new(coex::Config { version: v, rfe_type: e.info.rfe_type, cv: self.cfg.cut,
                            scan_offload }));
                    }
                    self.begin_start()?;
                    Ok(None)
                }
            },
            Stage::Start => {
                let s = self.start.as_mut().unwrap();
                match s.advance(m, dma, &mut self.store, now).map_err(Error::Start)? {
                    start::Step::More { wait_us } => {
                        let link = s.link();
                        while link.poll_rx(m, dma, &mut self.buf, 64, |_| {}) > 0 {}
                        Ok(Some(wait_us))
                    }
                    start::Step::Btc(n) => {
                        self.notice(n, Who::Start)?;
                        self.stage_after_btc();
                        Ok(None)
                    }
                    start::Step::Done => {
                        let s = self.start.as_ref().unwrap();
                        let rfk = s.dm().rfk().state;
                        let mut cs = ChannelState::new(rfk);
                        if let Some(old) = self.chan_state { cs.band = old.band; }
                        self.chan_state = Some(cs);
                        let inputs = self.track_inputs();
                        if self.track.is_none() { self.track = Some(Track::new(&s.dm().state, &rfk, inputs)); }
                        self.tx = Some(Tx::new(&self.pool.layout, self.pool.wd));
                        self.tx_used = [0; TX_BUFS / 64];
                        self.boot = None;
                        if self.restart {
                            self.restart = false;
                            self.stage = Stage::Running;
                            self.ps_req = false;
                            self.ps.pass();
                        } else {
                            self.stage = Stage::AddInterface;
                        }
                        let _ = on;
                        Ok(None)
                    }
                }
            }
            _ => Ok(None),
        }
    }

    /// Coex runs between a start step and the next; the stage stays.
    fn stage_after_btc(&mut self) {
        if !self.restart { self.stage = Stage::Start; }
    }

    fn begin_start(&mut self) -> Result<(), Error> {
        let boot = self.boot.as_ref().expect("booted");
        let cfg = start::Config { ltr_enabled: self.cfg.ltr_enabled, fw_log: false };
        self.start = Some(Start::new(boot, self.efuse.as_ref(), self.hal.as_ref(), self.tables, self.cfg.cut, cfg)
            .map_err(Error::Start)?);
        self.stage = Stage::Start;
        Ok(())
    }

    fn ps_request(&mut self, r: ps::Request) -> Result<(), Error> {
        use ps::Request as R;
        match r {
            R::PauseTx | R::ResumeTx { .. } | R::StopCore | R::FlushTx => self.ps.pass(),
            R::SwitchTxRings { low_power } => {
                if let Some(t) = self.tx.as_mut() { t.set_low_power(low_power); }
                self.ps.pass();
            }
            R::DmReinit => {
                if let Some(t) = self.track.as_mut() { t.dm_reinit(); }
                self.ps.pass();
            }
            R::SerAssert | R::VifDeinit => { self.report.ps_passed += 1; self.ps.pass(); }
            R::ResetRings => { self.tx = None; self.ps.pass(); }
            R::CoreStart => {
                self.restart = true;
                self.ps_req = true;
                self.boot = None;
                self.stage = Stage::Boot;
            }
            R::SetChannel => {
                let ch = self.op_chan.unwrap_or(self.first);
                self.ps_req = true;
                self.set_channel(ch, false, After::Ps)?;
            }
            R::VifInit => {
                self.ps_req = true;
                self.child = Child::AddIf(AddInterface::new(self.vif, self.cfg.secure_boot).map_err(Error::AddInterface)?, true);
            }
            R::Btc(n) => self.notice(n, Who::Ps)?,
        }
        Ok(())
    }

    fn child(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now: u64) -> Result<Option<u32>, Error> {
        let link = self.start.as_mut().expect("running").link();
        match &mut self.child {
            Child::None => Ok(None),
            Child::SetChannel(sc, after) => {
                let after = *after;
                let step = sc.advance(m, dma, link, now).map_err(Error::Channel)?;
                while link.poll_rx(m, dma, &mut self.buf, 64, |_| {}) > 0 {}
                match step {
                    channel::Step::More { wait_us } => Ok(Some(wait_us)),
                    channel::Step::Done => {
                        let st = *sc.state();
                        let ch = *sc.chan();
                        let band_changed = self.op_chan.is_none_or(|o| o.band != ch.band);
                        self.chan_state = Some(st);
                        self.op_chan = Some(ch);
                        self.child = Child::None;
                        match after {
                            After::Init => {
                                self.stage = Stage::Running;
                                self.next_track_ms = now / 1000 + TRACK_PERIOD_MS;
                                self.next_ps_track_ms = now / 1000 + TRACK_PS_PERIOD_MS;
                                self.settle = false;
                                if band_changed { self.switch_band()?; }
                                self.announce_ready = true;
                                return Ok(None);
                            }
                            After::ScanRestore => if let Some(s) = self.scan.as_mut() { s.channel_restored() },
                            After::JoinRfk => if let Some(j) = self.join.as_mut() { j.rfk_done() },
                            After::Connect => {
                                if let Some(j) = self.join.as_mut() { j.band = ch.band; }
                                if band_changed { self.switch_band()?; }
                            }
                            After::Ps => { self.ps_req = false; self.ps.pass(); }
                        }
                        Ok(None)
                    }
                }
            }
            Child::AddIf(add, for_ps) => {
                let for_ps = *for_ps;
                let step = add.advance(m, dma, link, now).map_err(Error::AddInterface)?;
                while link.poll_rx(m, dma, &mut self.buf, 64, |_| {}) > 0 {}
                match step {
                    Progress::More { wait_us } => Ok(Some(wait_us)),
                    Progress::Done => {
                        self.child = Child::None;
                        if for_ps {
                            self.ps_req = false;
                            self.ps.pass();
                        } else {
                            self.stage = Stage::FirstChannel;
                            // rtw89_ops_add_interface -> rtw89_btc_ntfy_role_info(START).
                            self.notice(Notice::Role(RoleState::Start), Who::Init)?;
                        }
                        Ok(None)
                    }
                }
            }
            Child::RxDck(r) => match r.advance(m, now) {
                crate::rfk::RfkStep::More { wait_us } => Ok(Some(wait_us)),
                crate::rfk::RfkStep::Done => {
                    let st = r.state;
                    self.child = Child::None;
                    if let Some(cs) = self.chan_state.as_mut() { cs.rfk = st; }
                    let ch = self.op_chan.unwrap_or(self.first);
                    if let Some(cx) = self.coex.as_mut() {
                        cx.wl_rfk(coex::rfk_phy_map(phycap::RF_AB, 0, ch.band), false).map_err(Error::Coex)?;
                    }
                    if let Some(t) = self.track.as_mut() { t.pass(); }
                    self.track_req = false;
                    self.report.rx_dck_runs += 1;
                    Ok(None)
                }
            },
        }
    }

    /// rtw89_btc_ntfy_switch_band on a band change.
    fn switch_band(&mut self) -> Result<(), Error> {
        if let Some(cx) = self.coex.as_mut() { cx.switch_band().map_err(Error::Coex)?; }
        Ok(())
    }

    fn join_cmd(&mut self, cmd: JoinCmd) -> Result<(), Error> {
        if let JoinCmd::Channel(ch) = cmd { return self.set_channel(ch, false, After::Connect); }
        let jn = self.join.as_mut().expect("connect made it");
        match cmd {
            JoinCmd::Channel(_) => unreachable!(),
            JoinCmd::Bssid(b) => {
                jn.bssid_changed(b).map_err(Error::Join)?;
                if b == [0; 6] { /* the BSS left: dropped once this ran */ }
            }
            JoinCmd::StaAdd(s) => jn.sta_add(s).map_err(Error::Join)?,
            JoinCmd::StaAssoc => jn.sta_assoc().map_err(Error::Join)?,
            JoinCmd::StaDisassoc => jn.sta_disassoc().map_err(Error::Join)?,
            JoinCmd::StaDisconnect => jn.sta_disconnect().map_err(Error::Join)?,
            JoinCmd::StaRemove => jn.sta_remove().map_err(Error::Join)?,
            JoinCmd::ConfTx(p, slot) => jn.conf_tx(p, slot).map_err(Error::Join)?,
            JoinCmd::Ampdu(a) => jn.ampdu_action(a).map_err(Error::Join)?,
        }
        Ok(())
    }

    /// RX (through the join when there is one, which also runs its
    /// operation); `Some(wait)` while the join operation waits.
    fn rx_step(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now: u64, on: &mut impl FnMut(Event<'_>))
        -> Result<Option<u32>, Error>
    {
        let mut rssi = [(0u8, false, 0u8); RSSI_KEEP];
        let mut nr = 0usize;
        let (track, coex, report) = (&mut self.track, &mut self.coex, &mut self.report);
        let mut coex_err = None;
        let mut handle = |rx: Rx<'_>| match rx {
            Rx::Frame(d, b) => {
                report.frames_rx += 1;
                if let Some(t) = track.as_mut() { t.on_rx_data(b.len() as u32, true); }
                on(Event::Frame(d, b));
            }
            Rx::PpduStatus(d, b) => {
                let p = ppdu::parse(d, b);
                if p.valid {
                    if let Some(t) = track.as_mut() { t.on_ppdu(&p); }
                    if nr < RSSI_KEEP { rssi[nr] = (p.mac_id, p.to_self, p.rssi_avg); nr += 1; }
                }
            }
            Rx::C2h(c2h::Event::Other(h, body)) if h.category == c2h::CAT_OUTSRC => {
                if let Some(c) = coex.as_mut() { if let Err(e) = c.c2h(h.class, h.func, body) { coex_err = Some(e); } }
            }
            _ => {}
        };
        let link = self.start.as_mut().expect("running").link();
        let res = match self.join.as_mut() {
            Some(jn) => {
                // With no operation it only reads RX and repeats the last outcome.
                let was_busy = jn.busy();
                let step = jn.advance(m, dma, link, &mut self.buf, now, &mut handle).map_err(Error::Join)?;
                Some(if was_busy { step } else { join::Step::Done(join::Outcome::Ok) })
            }
            None => {
                while link.poll_rx(m, dma, &mut self.buf, 64, &mut handle) > 0 {}
                None
            }
        };
        if let Some(jn) = self.join.as_mut() {
            for &(id, me, r) in &rssi[..nr] { jn.rx_rssi(id, me, r); }
        }
        if let Some(e) = coex_err { return Err(Error::Coex(e)); }
        match res {
            None | Some(join::Step::Done(join::Outcome::Ok)) => {
                // The BSS left: the join object goes once its last command ran.
                if self.join.as_ref().is_some_and(|j| !j.busy() && j.vif.bssid == [0; 6] && j.sta.is_none())
                    && self.queue[0].is_none()
                {
                    self.chip = self.join.as_ref().unwrap().chip;
                    self.join = None;
                }
                Ok(Some(u32::MAX))
            }
            Some(join::Step::Done(join::Outcome::KeyNoSlot)) => { on(Event::KeyFailed); Ok(Some(u32::MAX)) }
            Some(join::Step::More { wait_us }) => Ok(Some(wait_us)),
            Some(join::Step::RfkChannel) => {
                let ch = self.op_chan.unwrap_or(self.first);
                self.set_channel(ch, true, After::JoinRfk)?;
                Ok(None)
            }
            Some(join::Step::Btc(n)) => { self.notice(n, Who::Join)?; Ok(None) }
        }
    }

    fn scan_step(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now: u64, on: &mut impl FnMut(Event<'_>))
        -> Result<Option<u32>, Error>
    {
        let link = self.start.as_mut().expect("running").link();
        let sc = self.scan.as_mut().unwrap();
        let coex = &mut self.coex;
        let mut coex_err = None;
        let step = sc.advance(m, dma, link, &mut self.buf, now, |o| match o {
            scan::Out::Frame(f) => on(Event::ScanFrame(f)),
            scan::Out::C2h(c2h::Event::Other(h, body)) if h.category == c2h::CAT_OUTSRC => {
                if let Some(c) = coex.as_mut() { if let Err(e) = c.c2h(h.class, h.func, body) { coex_err = Some(e); } }
            }
            _ => {}
        }).map_err(Error::Scan)?;
        if let Some(e) = coex_err { return Err(Error::Coex(e)); }
        match step {
            scan::Step::More { wait_us } => Ok(Some(wait_us)),
            scan::Step::SetChannel(ch) => {
                let last = sc.band_before_restore();
                if let Some(cs) = self.chan_state.as_mut() { cs.band = Some(last); }
                self.set_channel(ch, false, After::ScanRestore)?;
                Ok(None)
            }
            scan::Step::Btc(n) => { self.notice(n, Who::Scan)?; Ok(None) }
            scan::Step::Done(o) => {
                self.chip = sc.chip;
                if let Some(j) = self.join.as_mut() { j.chip = self.chip; }
                self.scan = None;
                on(Event::ScanDone(o));
                Ok(None)
            }
        }
    }

    fn track_step(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, now: u64) -> Result<Option<u32>, Error> {
        if self.track_req { return Ok(Some(u32::MAX)); }
        let link = self.start.as_mut().expect("running").link();
        let t = self.track.as_mut().unwrap();
        let avg = [t.avg_thermal[0].read(), t.avg_thermal[1].read()];
        match t.advance(m, dma, link, &mut self.chip, now).map_err(Error::Track)? {
            track::Step::More { wait_us } => Ok(Some(wait_us)),
            track::Step::Done => {
                if let Some(j) = self.join.as_mut() { j.chip = self.chip; }
                Ok(None)
            }
            track::Step::Request(r) => {
                self.track_req = true;
                match r {
                    track::Request::LeaveLps => {
                        if self.ps.leisure() {
                            self.ps.begin(ps::Op::LeaveLps { mac_id: self.vif.mac_id, station: true }).map_err(Error::Ps)?;
                            self.ps_for = Who::Track;
                            self.report.lps_leaves += 1;
                        } else { self.track_pass(); }
                    }
                    track::Request::LeavePsMode => {
                        self.ps.begin(ps::Op::LeavePsMode).map_err(Error::Ps)?;
                        self.ps_for = Who::Track;
                    }
                    track::Request::EnterLps => {
                        if !self.ps.leisure() { self.enter_lps()?; self.ps_for = Who::Track; } else { self.track_pass(); }
                    }
                    track::Request::RaUpdate => {
                        match self.join.as_mut() {
                            Some(j) if j.sta.is_some() => {
                                j.ra_update(ra::RC_SUPP_RATES_CHANGED).map_err(Error::Join)?;
                                // The update is one command: run it out here.
                                let link = self.start.as_mut().unwrap().link();
                                for _ in 0..10_000 {
                                    match j.advance(m, dma, link, &mut self.buf, now, |_| {}).map_err(Error::Join)? {
                                        join::Step::Done(_) => break,
                                        join::Step::More { .. } | join::Step::RfkChannel => {}
                                        join::Step::Btc(_) => j.btc_done(),
                                    }
                                }
                            }
                            _ => {}
                        }
                        self.track_pass();
                    }
                    track::Request::RxDck { channel } => {
                        // rtw8852c_rx_dck_track: coex told, the re-run, coex told.
                        let ch = self.op_chan.unwrap_or(self.first);
                        if let Some(cx) = self.coex.as_mut() {
                            cx.wl_rfk(coex::rfk_phy_map(phycap::RF_AB, 0, ch.band), true).map_err(Error::Coex)?;
                        }
                        let st = self.chan_state.map(|s| s.rfk).unwrap_or(rfk_state_default());
                        self.child = Child::RxDck(RxDckTrack::new(ch.band, ch.primary_channel, channel, avg, st));
                        // track_req stays set until the child is done (`child`).
                    }
                }
                Ok(None)
            }
        }
    }

    fn track_pass(&mut self) {
        if let Some(t) = self.track.as_mut() { t.pass(); }
        self.track_req = false;
    }

    /// Release reports: the frame buffers back, `Event::TxDone`.
    fn tx_release(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, on: &mut impl FnMut(Event<'_>)) {
        let Some(tx) = self.tx.as_mut() else { return };
        let (used, cookies, report) = (&mut self.tx_used, &self.tx_cookie, &mut self.report);
        tx.poll_release(m, dma, &self.pool.layout, |c| {
            let slot = c.cookie as usize;
            if slot < TX_BUFS {
                used[slot / 64] &= !(1 << (slot % 64));
                report.tx_done += 1;
                on(Event::TxDone { cookie: cookies[slot], acked: c.acked() });
            }
        });
    }
}

fn rfk_state_default() -> crate::rfk::State { crate::rfk::Rfk::new([0; 2]).state }
