// SPDX-License-Identifier: GPL-3.0-only
//! Sound on AMD's Audio Coprocessor 7.0 (ACP, `1022:15e2` revision `0x70`): the
//! speakers, headphone jack and built-in microphones of Strix laptops such as the
//! ASUS TUF A14, all on one Realtek RT721 SDCA codec on SoundWire link 1.
//!
//! BOOT leases Bell the ACP (`sex_pdx::amd_acp`); `sound.rs` maps it and hands this
//! back end the register view and a DMA pool. Everything here is pure (the register
//! and memory windows are traits), so `tests/bell_acp.rs` runs it against a model of
//! the ACP, its SoundWire manager and the codec. It follows Linux step by step
//! (the `sound/soc/amd/ps` driver, `drivers/soundwire/amd_manager.c`, the SoundWire
//! bus core, `sound/soc/codecs/rt721-sdca*`, the AMD SoundWire machine driver and
//! its `acp70_rt721_only` table, and ALSA's UCM profile for the RT721), through the
//! crates `sex_acp` (the ACP, SoundWire, streams, DMA) and `sex_rt721` (the codec):
//!
//! - [`Card::open`]: `acp70_init` (tiles on, host control, reset, interrupts), manager
//!   1 started (`amd_sdw_manager_start`), the RT721 numbered and checked, the bus
//!   core's setup of it (`sdw_initialize_slave`), then the codec's own setup and the
//!   UCM boot mixer (`Rt721::attach`). Playback then starts on the speakers.
//! - A playback or capture path opens the way ALSA's PCM calls run (`soc-pcm.c`):
//!   hw_params (codec sample rate, then the DMA ring), prepare (the SoundWire stream
//!   placed and switched in, then DAPM powers the codec path up), trigger start (the
//!   stream's channels on, then its DMA). Closing runs the same backwards.
//! - Pins as the machine driver maps them on ACP 7.0 (`get_acp70_cpu_pin_id`):
//!   headphones (jack out) on manager port 0, speakers (amp out) on port 1, the
//!   built-in microphones (DMIC) on port 5; the codec's ports 1, 3 and 6.
//! - The jack: the codec raises a SoundWire alert, `sdw_handle_slave_alerts` hands it
//!   to `Rt721::interrupt`, and `Rt721::jack_detect` runs when its delay has passed.
//!   Headphones in moves playback from the speakers to them (UCM: Headphones has the
//!   higher priority and its jack control), out moves it back.
//! - Headset buttons: each codec report is a press and release of the key the
//!   SoundWire machine driver assigns (play/pause, voice command, volume up/down);
//!   Bell hands them to Input as keys ([`key_usage`]).
//! - Capture: the built-in microphones (UCM "Mic", the codec's AIF3 on port 6,
//!   manager port 5) or the headset's microphone (UCM "Headset", AIF1 capture on
//!   port 2, manager port 3), one at a time through one ring. The jack's detected
//!   mode tells a headset (it has a microphone) from headphones; UCM's capture
//!   priority makes a plugged-in headset mic the default, and moving between them
//!   runs UCM's Disable/EnableSequence (the FU 1E / FU 0F capture switches).
//!
//! Bell polls: no interrupt is unmasked here (Linux takes the ACP's INTx line).
use sex_acp::sdw::{self, DeviceId, Link, Manager, Peripheral, PeripheralSetup, Reply, Status};
use sex_acp::stream::{Config, Stream, Streams};
use sex_acp::{dma, Acp, Generation, Mmio};
use sex_rt721 as rt;

/// Bell's period: 2048 frames of 16-bit stereo, Linux's largest SoundWire period
/// (`SDW_PLAYBACK_MAX_PERIOD_SIZE`).
pub const PERIOD_BYTES: usize = 8192;
/// Periods around each ring: Linux's most (`SDW_PLAYBACK_MAX_NUM_PERIODS`), 64 KiB.
pub const PERIODS: usize = 8;
pub const RING_BYTES: usize = PERIOD_BYTES * PERIODS;
/// Where each ring sits in the DMA pool.
pub const SPEAKERS_AT: usize = 0;
pub const HEADPHONES_AT: usize = RING_BYTES;
/// The capture ring: the built-in mics or the headset mic, whichever records.
pub const MICS_AT: usize = 2 * RING_BYTES;
pub const POOL_BYTES: usize = 3 * RING_BYTES;
/// The format every path runs: what Bell mixes, and what the ACP's SoundWire DMA and
/// the RT721's DAIs both take (48 kHz, two channels, `S16_LE`).
pub const RATE: u32 = 48_000;
pub const CHANNELS: u32 = 2;
pub const BITS: u32 = 16;

/// SoundWire manager the A14's codec hangs off (`acp70_rt721_only`: link mask BIT(1)).
pub const LINK: u32 = 1;
/// The RT721 (`_ADR 0x000130025D072101`): Realtek's manufacturer id and the part.
pub const RT721_MFG: u16 = 0x025d;
pub const RT721_PART: u16 = 0x0721;

/// Manager data ports (= DMA stream ids) on ACP 7.0, `get_acp70_cpu_pin_id`.
pub const PIN_JACK_OUT: usize = 0;
pub const PIN_AMP_OUT: usize = 1;
pub const PIN_JACK_IN: usize = 3;
pub const PIN_DMIC: usize = 5;

/// Ping attempts while waiting for the codec to attach, `ATTACH_WAIT_US` apart (our
/// own bound: Linux waits for the manager's state-change interrupt instead).
pub const ATTACH_TRIES: u32 = 100;
pub const ATTACH_WAIT_US: u32 = 10_000;

/// The DMA pool Bell gives the back end: physically contiguous, `bus()` is the
/// address the ACP's translator is given. Reads and writes go through here so Bell
/// can keep its caches out of the way.
pub trait Dma {
    fn bus(&self) -> u64;
    fn len(&self) -> usize;
    fn write(&mut self, at: usize, data: &[u8]);
    fn read(&mut self, at: usize, out: &mut [u8]);
    fn zero(&mut self, at: usize, len: usize);
}

/// The RT721's registers over the manager's command port, for `sex_rt721`.
pub struct CodecBus<M: Mmio> { m: M, mgr: Manager, device: u8 }

impl<M: Mmio> rt::Bus for CodecBus<M> {
    fn read(&mut self, addr: u32) -> Result<u8, rt::Error> {
        match self.mgr.read(&mut self.m, self.device, addr) { Ok(Reply::Ack(v)) => Ok(v), _ => Err(rt::Error::Bus) }
    }
    fn write(&mut self, addr: u32, value: u8) -> Result<(), rt::Error> {
        match self.mgr.write(&mut self.m, self.device, addr, value) { Ok(Reply::Ack(_)) => Ok(()), _ => Err(rt::Error::Bus) }
    }
    fn delay_us(&mut self, us: u32) { self.m.delay_us(us) }
}

/// Every headset button bit.
pub const BUTTONS: u32 = rt::JACK_BTN_0 | rt::JACK_BTN_1 | rt::JACK_BTN_2 | rt::JACK_BTN_3;

/// The keyboard usage Input takes for a headset key (`sex_pdx::touchpad::BELL_HOTKEYS`:
/// the reserved usages keyboards and Cufflinks send, which Input turns into
/// KEY_PLAY_PAUSE, KEY_VOLUME_UP and KEY_VOLUME_DOWN). Linux's KEY_VOICECOMMAND
/// (button 1) has no key on SexOS: None.
pub const fn key_usage(key: rt::Key) -> Option<u8> {
    match key {
        rt::Key::PlayPause => Some(0xE8),
        rt::Key::VolumeUp => Some(0x80),
        rt::Key::VolumeDown => Some(0x81),
        rt::Key::VoiceCommand => None,
    }
}

/// Where a step stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fail {
    Acp(sex_acp::Error),
    Codec(rt::Error),
    /// Firmware wired no SoundWire to the ACP's pins (its `PIN_CONFIG`).
    NoSoundWire(u32),
    /// Nothing attached on the link, or not the RT721 (its id).
    NoCodec(Option<DeviceId>),
    Pool,
}
impl From<sex_acp::Error> for Fail { fn from(e: sex_acp::Error) -> Fail { Fail::Acp(e) } }
impl From<rt::Error> for Fail { fn from(e: rt::Error) -> Fail { Fail::Codec(e) } }

impl Fail {
    pub fn name(self) -> &'static str {
        match self {
            Fail::Acp(sex_acp::Error::Timeout(_)) => "acp_timeout",
            Fail::Acp(sex_acp::Error::Absent) => "acp_absent",
            Fail::Acp(sex_acp::Error::Nak) => "sdw_nak",
            Fail::Acp(_) => "acp",
            Fail::Codec(_) => "codec",
            Fail::NoSoundWire(_) => "no_soundwire",
            Fail::NoCodec(None) => "no_codec",
            Fail::NoCodec(Some(_)) => "not_rt721",
            Fail::Pool => "pool",
        }
    }
}

/// One running path: its SoundWire stream, its DMA ring and the ring's periods.
struct Path {
    path: rt::Path,
    stream: usize,
    ring: dma::Ring,
    at: usize,
    head: usize,
    tail: usize,
    pending: usize,
    queued: [bool; PERIODS],
}

/// What a poll found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// The jack changed (`rt::JACK_*` bits) and playback now runs on `playing`.
    Jack { state: u32, playing: rt::Path },
}

pub struct Card<M: Mmio + Clone, D: Dma> {
    acp: Acp<M>,
    mgr: Manager,
    link: Link,
    streams: Streams,
    pub codec: rt::Rt721<CodecBus<M>>,
    pub device: u8,
    pub id: DeviceId,
    dma: D,
    out: Option<Path>,
    mic: Option<Path>,
    /// Jack state as last reported (`rt::JACK_*`).
    pub jack: u32,
    /// Follow the jack (the person has not picked an output).
    pub auto: bool,
    /// When (ms) to run the codec's jack check, and its button check.
    jack_due: Option<u64>,
    button_due: Option<u64>,
    /// Headset buttons pressed since [`Card::take_buttons`] (`rt::JACK_BTN_*`).
    pressed: u32,
    /// The capture device Bell asked for (the person's or a program's pick, else
    /// UCM's priority), and the UCM capture device whose EnableSequence ran last.
    want_headset_mic: bool,
    ucm_capture: Option<rt::Capture>,
}

impl<M: Mmio + Clone, D: Dma> Card<M, D> {
    /// Brings the ACP, SoundWire link 1 and the RT721 up and starts playback on the
    /// speakers. `revision` is the PCI revision BOOT leased (0x70).
    pub fn open(mmio: M, dma: D, revision: u8) -> Result<Self, Fail> {
        if dma.len() < POOL_BYTES || dma.bus() % dma::PAGE != 0 { return Err(Fail::Pool); }
        let mut acp = Acp::new(mmio, revision)?;
        // `acp70_init`, then the platform devices' check of `PIN_CONFIG` (`acp70_get_config`).
        let pins = acp.init()?;
        if !pins.soundwire { return Err(Fail::NoSoundWire(pins.config)); }
        // The firmware's DisCo values for the link are not read here: AMD's usual
        // 12 MHz, 48 kHz frames of 50 rows (a guess until the A14's tables are read).
        let link = Link::amd_default(LINK);
        let mut mgr = Manager::new(acp.generation, LINK)?;
        mgr.start(&mut acp.mmio, &link)?;
        // The codec attaches as device 0 once the bus runs.
        let mut attached = false;
        for _ in 0..ATTACH_TRIES {
            if mgr.ping(&mut acp.mmio)?[0] == Status::Attached { attached = true; break; }
            acp.mmio.delay_us(ATTACH_WAIT_US);
        }
        if !attached { return Err(Fail::NoCodec(None)); }
        let mut found = [Peripheral { number: 0, id: DeviceId::from_bytes([0; 6]) }; 4];
        let n = mgr.enumerate(&mut acp.mmio, &mut found)?;
        let Some(p) = found[..n.min(found.len())].iter().copied().find(|p| p.id.manufacturer == RT721_MFG && p.id.part == RT721_PART) else {
            return Err(Fail::NoCodec(found[..n.min(found.len())].first().map(|p| p.id)));
        };
        // `sdw_initialize_slave`: what the RT721 driver's properties ask of the bus.
        let setup = PeripheralSetup { clock_scaling: p.id.class != 0, scp_int1_mask: rt::SCP_INT1_MASK,
            invalid_initial_parity: rt::INVALID_INITIAL_PARITY, dp0_imp_def: None };
        mgr.initialize(&mut acp.mmio, p.number, &link, &setup)?;
        let mut streams = Streams::new();
        if setup.clock_scaling {
            let (_, index) = sdw::clock_scale(sdw::MCLK_HZ, link.max_clock_hz).ok_or(Fail::Acp(sex_acp::Error::Unsupported(0)))?;
            streams.scaled[0] = Some((p.number, index));
        }
        let bus = CodecBus { m: acp.mmio.clone(), mgr: Manager::new(acp.generation, LINK)?, device: p.number };
        // The machine driver wires the jack (`rt721_sdca_set_jack_detect`).
        let mut codec = rt::Rt721::new(bus, true);
        codec.attach()?;
        let mut card = Card { acp, mgr, link, streams, codec, device: p.number, id: p.id, dma, out: None, mic: None,
            jack: 0, auto: true, jack_due: None, button_due: None, want_headset_mic: true, ucm_capture: None, pressed: 0 };
        card.play(rt::Path::Speakers)?;
        Ok(card)
    }

    pub fn generation(&self) -> Generation { self.acp.generation }
    pub fn playing(&self) -> Option<rt::Path> { self.out.as_ref().map(|o| o.path) }

    fn pages(&self, at: usize) -> [u64; RING_BYTES / dma::PAGE as usize] {
        core::array::from_fn(|i| self.dma.bus() + (at + i * dma::PAGE as usize) as u64)
    }

    /// Opens one path: hw_params, prepare, trigger start.
    fn open_path(&mut self, path: rt::Path) -> Result<Path, Fail> {
        let (pin, at) = match path {
            rt::Path::Speakers => (PIN_AMP_OUT, SPEAKERS_AT),
            rt::Path::Headphones => (PIN_JACK_OUT, HEADPHONES_AT),
            rt::Path::Mics => (PIN_DMIC, MICS_AT),
            rt::Path::HeadsetMic => (PIN_JACK_IN, MICS_AT),
        };
        // hw_params: the codec DAI (its sample rate), then the ACP's DMA ring, silent.
        self.codec.set_rate(path, RATE, CHANNELS)?;
        self.dma.zero(at, RING_BYTES);
        let pages = self.pages(at);
        let mut ring = dma::Ring::new(&mut self.acp, LINK, pin as u32, &pages, PERIOD_BYTES as u32)?;
        // prepare: the stream placed, switched in and its port prepared; then DAPM.
        let config = Config { manager_port: pin, device: self.device, port: path.port(), rate: RATE, bits: BITS,
            channels: CHANNELS, simple_prepare: rt::PORT_SIMPLE_PREPARE, prepare_timeout_ms: rt::PORT_PREPARE_TIMEOUT_MS };
        let st = Stream::new(config, &self.link)?;
        let stream = self.streams.prepare(&mut self.mgr, &mut self.acp.mmio, &self.link, st)?;
        self.codec.power_up(path)?;
        // trigger start: channels on, then the DMA.
        self.streams.enable(&mut self.mgr, &mut self.acp.mmio, &self.link, stream)?;
        ring.start(&mut self.acp)?;
        Ok(Path { path, stream, ring, at, head: 0, tail: 0, pending: 0, queued: [false; PERIODS] })
    }

    /// Closes a path: trigger stop (DMA, then channels), hw_free (stream removed),
    /// DAPM powers the codec path down, the period interrupt goes off.
    fn close_path(&mut self, mut p: Path) -> Result<(), Fail> {
        p.ring.stop(&mut self.acp)?;
        self.streams.disable(&mut self.mgr, &mut self.acp.mmio, &self.link, p.stream)?;
        self.streams.deprepare(&mut self.mgr, &mut self.acp.mmio, &self.link, p.stream)?;
        self.codec.power_down(p.path)?;
        p.ring.close(&mut self.acp);
        Ok(())
    }

    /// Moves playback to `path` (speakers or headphones). Periods queued on the old
    /// path are dropped and count as played.
    pub fn play(&mut self, path: rt::Path) -> Result<(), Fail> {
        if !path.playback() { return Err(Fail::Codec(rt::Error::Unsupported)); }
        if self.playing() == Some(path) { return Ok(()); }
        if let Some(old) = self.out.take() { self.close_path(old)?; }
        let p = self.open_path(path)?;
        self.out = Some(p);
        Ok(())
    }

    /// The period the DMA is in now, for the playback or capture ring.
    fn period_now(acp: &mut Acp<M>, p: &Path) -> usize { p.ring.position(acp) as usize / PERIOD_BYTES % PERIODS }

    /// Marks every period the DMA has finished as played and zeroes it, so a ring
    /// that runs dry plays silence instead of old sound (as Bell's HD Audio ring).
    fn advance(&mut self) {
        let Some(p) = self.out.as_mut() else { return };
        let now = Self::period_now(&mut self.acp, p);
        while p.tail != now {
            let t = p.tail;
            self.dma.zero(p.at + t * PERIOD_BYTES, PERIOD_BYTES);
            if p.queued[t] { p.queued[t] = false; p.pending -= 1; }
            p.tail = (t + 1) % PERIODS;
        }
        if p.pending == 0 { p.head = (now + 1) % PERIODS; }
    }

    pub fn room(&mut self) -> bool {
        self.advance();
        self.out.as_ref().is_some_and(|p| p.pending + 2 < PERIODS && p.head != p.tail)
    }

    /// Queues one period; the token names it for [`Card::done`].
    pub fn submit(&mut self, period: &[u8]) -> Option<u16> {
        if period.len() != PERIOD_BYTES { return None; }
        self.advance();
        let p = self.out.as_mut()?;
        // Keep the period being played, and the one before it, out of reach.
        if p.pending + 2 >= PERIODS || p.head == p.tail { return None; }
        let slot = p.head;
        self.dma.write(p.at + slot * PERIOD_BYTES, period);
        p.queued[slot] = true;
        p.pending += 1;
        p.head = (slot + 1) % PERIODS;
        Some(slot as u16)
    }

    pub fn done(&mut self, token: u16) -> bool {
        self.advance();
        self.out.as_ref().is_none_or(|p| !p.queued[token as usize % PERIODS])
    }

    // ── Outputs ──

    /// Bit 0 speakers, bit 1 headphones: the one playing.
    pub fn on(&self) -> u32 {
        match self.playing() { Some(rt::Path::Speakers) => 1, Some(rt::Path::Headphones) => 2, _ => 0 }
    }

    /// The person's pick: exactly one output. Stops following the jack.
    pub fn select(&mut self, mask: u32) -> bool {
        let path = match mask { 1 => rt::Path::Speakers, 2 => rt::Path::Headphones, _ => return false };
        if self.play(path).is_err() { return false; }
        self.auto = false;
        true
    }

    /// Back to following the jack.
    pub fn follow(&mut self) -> Result<(), Fail> {
        self.auto = true;
        self.play(if self.jack & rt::JACK_HEADPHONE != 0 { rt::Path::Headphones } else { rt::Path::Speakers })
    }

    /// Looks at the codec: a SoundWire alert is handled as the bus core does and
    /// passed to the codec; a jack check whose delay has passed runs, and a changed
    /// jack moves playback while Bell follows it. `now_ms` is Bell's clock.
    pub fn poll(&mut self, now_ms: u64) -> Result<Option<Event>, Fail> {
        let status = self.mgr.ping(&mut self.acp.mmio)?;
        if status[self.device as usize] == Status::Alert {
            let mut delay = None;
            let codec = &mut self.codec;
            self.mgr.alert(&mut self.acp.mmio, self.device, self.id.class, rt::SCP_INT1_MASK, |_, cascade| {
                delay = codec.interrupt(cascade).map_err(|_| sex_acp::Error::Nak)?;
                Ok(())
            })?;
            if let Some(ms) = delay { self.jack_due = Some(now_ms + ms as u64); }
        }
        let mut event = None;
        if self.button_due.is_some_and(|t| now_ms >= t) {
            self.button_due = None;
            let r = self.codec.button_check()?;
            event = self.report(r, now_ms)?;
        }
        if !self.jack_due.is_some_and(|t| now_ms >= t) { return Ok(event); }
        self.jack_due = None;
        let Some(r) = self.codec.jack_detect()? else { return Ok(event) };
        Ok(self.report(r, now_ms)?.or(event))
    }

    /// What the codec reported (Linux `snd_soc_jack_report`): buttons pressed (each
    /// report is a press and its release; a held button reports again after the
    /// codec's 200 ms check), and the plug.
    fn report(&mut self, report: rt::JackReport, now_ms: u64) -> Result<Option<Event>, Fail> {
        if let Some(ms) = report.button_check_ms { self.button_due = Some(now_ms + ms as u64); }
        self.pressed |= report.state & BUTTONS;
        let state = report.state & rt::JACK_HEADSET;
        if state == self.jack { return Ok(None); }
        self.jack = state;
        if self.auto { self.follow()?; }
        // The "Headset Mic" pin went with the plug: capture moves to the built-in mics
        // (and back to the headset when one with a microphone comes).
        self.mic_follow()?;
        Ok(self.playing().map(|playing| Event::Jack { state, playing }))
    }

    /// The headset buttons pressed since last asked (`rt::JACK_BTN_*`); see [`key_usage`].
    pub fn take_buttons(&mut self) -> u32 { core::mem::take(&mut self.pressed) }

    // ── Capture: built-in microphones (AIF3) or the headset mic (AIF1) ──

    pub fn mic_on(&self) -> bool { self.mic.is_some() }

    /// The capture device recording now.
    pub fn mic_source(&self) -> Option<rt::Capture> {
        self.mic.as_ref().map(|p| if p.path == rt::Path::HeadsetMic { rt::Capture::Headset } else { rt::Capture::Mic })
    }

    /// The jack reports a microphone (a headset, not headphones).
    pub fn headset_mic(&self) -> bool { self.jack & rt::JACK_MICROPHONE != 0 }

    /// The capture device to use now: the headset mic when asked for and plugged in.
    fn capture(&self) -> rt::Capture {
        if self.want_headset_mic && self.headset_mic() { rt::Capture::Headset } else { rt::Capture::Mic }
    }

    /// UCM moving capture to `dev`: the old device's DisableSequence, then the new one's
    /// EnableSequence (each the device's capture switch).
    fn ucm_switch(&mut self, dev: rt::Capture) -> Result<(), Fail> {
        if self.ucm_capture == Some(dev) { return Ok(()); }
        if let Some(old) = self.ucm_capture.take() { self.codec.ucm_capture(old, false)?; }
        self.codec.ucm_capture(dev, true)?;
        self.ucm_capture = Some(dev);
        Ok(())
    }

    pub fn mic_start(&mut self) -> Result<(), Fail> {
        if self.mic.is_some() { return Ok(()); }
        let dev = self.capture();
        self.ucm_switch(dev)?;
        let p = self.open_path(dev.path())?;
        self.mic = Some(p);
        Ok(())
    }

    pub fn mic_stop(&mut self) -> Result<(), Fail> {
        match self.mic.take() { Some(p) => self.close_path(p), None => Ok(()) }
    }

    /// Bell's pick between the headset mic (`true`, used while one is plugged in) and
    /// the built-in mics. A running capture moves at once. Returns whether it moved.
    pub fn mic_select(&mut self, headset: bool) -> Result<bool, Fail> {
        self.want_headset_mic = headset;
        self.mic_follow()
    }

    /// Moves a running capture to the device [`Card::capture`] names.
    fn mic_follow(&mut self) -> Result<bool, Fail> {
        let want = self.capture();
        if self.mic_source().is_none_or(|now| now == want) { return Ok(false); }
        self.mic_stop()?;
        self.mic_start()?;
        Ok(true)
    }

    /// Copies the next period the microphones filled into `out`; false while the DMA
    /// is still filling it.
    pub fn mic_take(&mut self, out: &mut [u8]) -> bool {
        let Some(p) = self.mic.as_mut() else { return false };
        if out.len() < PERIOD_BYTES { return false; }
        let now = Self::period_now(&mut self.acp, p);
        if p.tail == now { return false; }
        self.dma.read(p.at + p.tail * PERIOD_BYTES, &mut out[..PERIOD_BYTES]);
        p.tail = (p.tail + 1) % PERIODS;
        true
    }
}
