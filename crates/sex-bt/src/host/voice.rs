// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The headset's microphone: HFP Audio Gateway on RFCOMM, and the SCO/eSCO audio link.
//!
//! Once a headset's A2DP stream is ready we look for its Hands-Free record with SDP,
//! open L2CAP PSM 3, start an RFCOMM session and open the headset's Hands-Free channel.
//! A headset may instead open our channel (`sdp::AG_CHANNEL`), which our SDP record
//! names. Its AT commands then go to `hfp::Ag`, and the Service Level Connection comes
//! up as [`Note::VoiceReady`].
//!
//! [`Host::start_voice`] opens the microphone as a "call": the `call` indicator goes
//! to 1, the codec is agreed (CVSD for now, as 16-bit linear PCM at 8 kHz), and we set
//! up the synchronous link. We try eSCO (HFP's S3 settings) first and fall back once
//! to SCO with HV3 (D1). The headset may also set the link up itself, which we accept
//! only on a link whose Service Level Connection is up.
//! [`Note::VoiceOpen`] says the link is up; SexUSB then has to pick the alternate
//! setting of the controller's isochronous interface. Microphone samples come in SCO
//! packets and wait in a bounded buffer ([`Host::mic`]). [`Host::speak`] sends audio
//! to the headset's speaker in 48-byte SCO packets, the framing of USB alternate setting 2.
//!
//! Only on an encrypted link to a bonded device, as for AVDTP and AVRCP.

use super::*;
use crate::hfp::{self, Ag};
use crate::msbc::{self, H2StreamDecoder, MsbcEncoder};
use crate::rfcomm::{self, Session};

pub mod code {
    pub const SETUP_SYNCHRONOUS_CONNECTION: u16 = 0x0428;
    pub const ACCEPT_SYNCHRONOUS_CONNECTION: u16 = 0x0429;
    pub const REJECT_SYNCHRONOUS_CONNECTION: u16 = 0x042A;
    pub const EV_SYNCHRONOUS_CONNECTION_COMPLETE: u8 = 0x2C;
}

/// HCI packet type of synchronous data.
pub const SCO: u8 = 0x03;
/// Voice Setting: CVSD on the air, 16-bit two's complement linear PCM to the host.
pub const VOICE_SETTING_CVSD: u16 = 0x0060;
/// Voice Setting: transparent air mode (mSBC wide-band speech frames).
pub const VOICE_SETTING_MSBC: u16 = 0x0003;
/// Microphone samples kept for the reader: one second at 8 kHz (CVSD).
pub const MIC_BUFFER: usize = 8000;
/// Microphone samples kept for the reader in wideband mode: one second at 16 kHz (mSBC).
pub const MSBC_MIC_BUFFER: usize = 16_000;
/// Speaker data per CVSD SCO packet (24 samples, 3 ms), as USB alternate setting 2 frames it.
pub const SCO_PAYLOAD: usize = 48;
/// SCO packets queued for the controller at most (60 ms CVSD / 150 ms mSBC).
pub const SCO_QUEUE: usize = 20;

/// Per-link HFP voice codec & packet-loss concealment telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceStats {
    pub codec: u8,
    pub sample_rate_hz: u32,
    pub tx_frames: u64,
    pub rx_frames: u64,
    pub plc_concealed: u64,
    pub h2_resyncs: u64,
}
/// Reason for ending the audio link: remote user terminated... from our side, 0x13.
const USER_ENDED: u8 = 0x13;

/// eSCO, HFP S3: EV3 or 2-EV3, 10 ms latency, retransmit for power. Then SCO, D1: HV3.
const SETTINGS: [(u16, u16, u8); 2] = [(0x0388, 0x000A, 0x01), (0x03C4, 0xFFFF, 0xFF)];
/// eSCO for mSBC: HFP 1.8 T2 (EV3/2-EV3, 13 ms, retransmit for quality), then T1 (EV3, 8 ms).
const MSBC_SETTINGS: [(u16, u16, u8); 2] = [(0x0388, 0x000D, 0x02), (0x03C8, 0x0008, 0x02)];

/// One link's Hands-Free state.
pub(super) struct Voice {
    /// Our SDP search for the Hands-Free record (our cid).
    sdp: Option<(u16, sdp::Client)>,
    /// The L2CAP channel RFCOMM runs on (our cid).
    l2cap: Option<u16>,
    mux: Session,
    /// The headset's server channel we open, from SDP.
    hf_channel: Option<u8>,
    /// The RFCOMM L2CAP channel we opened ourselves (our cid): its opener starts the
    /// RFCOMM session, whichever side paged the ACL link.
    outgoing: Option<u16>,
    /// The DLC the AT commands use (the first that opened).
    dlc: Option<u8>,
    ag: Ag,
    /// Negotiated HFP codec (`hfp::CVSD` or `hfp::MSBC`).
    codec: u8,
    /// The desktop wants the microphone.
    pub(super) wanted: bool,
    /// The synchronous link's handle, once up.
    pub(super) sco: Option<u16>,
    /// Setup Synchronous Connection sent: which of `SETTINGS` / `MSBC_SETTINGS`.
    pub(super) attempt: Option<usize>,
    mic: VecDeque<i16>,
    msbc_enc: MsbcEncoder,
    msbc_dec: H2StreamDecoder,
    tx_frames: u64,
}

impl Voice {
    fn new(initiator: bool) -> Voice {
        Voice {
            sdp: None,
            l2cap: None,
            mux: Session::new(initiator, l2cap::DEFAULT_MTU),
            hf_channel: None,
            outgoing: None,
            dlc: None,
            ag: Ag::new(true),
            codec: hfp::CVSD,
            wanted: false,
            sco: None,
            attempt: None,
            mic: VecDeque::new(),
            msbc_enc: MsbcEncoder::new(),
            msbc_dec: H2StreamDecoder::new(),
            tx_frames: 0,
        }
    }
}

/// The SDP records we serve: A2DP Source, AVRCP both ways, the HFP Audio Gateway.
pub(super) fn our_records() -> Vec<sdp::Record> {
    alloc::vec![sdp::a2dp_source_record(), sdp::avrcp_target_record(), sdp::avrcp_controller_record(), sdp::handsfree_ag_record(0)]
}

impl Host {
    /// Look for the headset's Hands-Free unit (after its A2DP stream is ready).
    pub(super) fn voice_search(&mut self, handle: u16) {
        let Some(c) = self.conn(handle) else { return };
        if c.le || c.voice.is_some() { return; }
        let p = c.chans.connect(sdp::PSM);
        let local = c.chans.chans.last().map(|ch| ch.local).unwrap_or(0);
        let mut v = Box::new(Voice::new(true));
        v.sdp = Some((local, sdp::Client::handsfree()));
        c.voice = Some(v);
        self.send_l2cap(handle, l2cap::CID_SIGNALING, &p);
    }

    /// Whether `local` is our Hands-Free SDP search.
    pub(super) fn voice_sdp(&self, handle: u16, local: u16) -> bool {
        self.conns.iter().find(|c| c.handle == handle)
            .and_then(|c| c.voice.as_ref()).and_then(|v| v.sdp.as_ref()).is_some_and(|(l, _)| *l == local)
    }

    pub(super) fn voice_sdp_open(&mut self, handle: u16, local: u16) {
        let Some(c) = self.conn(handle) else { return };
        let Some(remote) = c.chans.by_local(local).map(|ch| ch.remote) else { return };
        let req = c.voice.as_mut().and_then(|v| v.sdp.as_mut()).map(|(_, client)| client.start());
        if let Some(r) = req { self.send_l2cap(handle, remote, &r); }
    }

    pub(super) fn voice_sdp_closed(&mut self, handle: u16) {
        let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) else { return };
        if v.sdp.take().is_some() && v.l2cap.is_none() { self.voice_failed(handle, sdp::error::INVALID_SYNTAX); }
    }

    /// An answer to our Hands-Free search.
    pub(super) fn voice_sdp_pdu(&mut self, handle: u16, cid: u16, remote: u16, payload: &[u8]) {
        let Some(c) = self.conn(handle) else { return };
        let Some((_, client)) = c.voice.as_mut().and_then(|v| v.sdp.as_mut()) else { return };
        match client.on_pdu(payload) {
            sdp::Progress::Send(r) => self.send_l2cap(handle, remote, &r),
            sdp::Progress::Done(records) => {
                let found = sdp::handsfree(&records);
                if let Some(v) = c.voice.as_mut() { v.sdp = None; v.hf_channel = found.map(|h| h.channel); }
                self.close_chan(handle, cid);
                match found {
                    Some(_) => {
                        // A headset that already opened RFCOMM to us keeps that channel.
                        let Some(c) = self.conn(handle) else { return };
                        if c.chans.by_psm(rfcomm::PSM).is_some() { return; }
                        let p = c.chans.connect(rfcomm::PSM);
                        let local = c.chans.chans.last().map(|ch| ch.local);
                        if let Some(v) = c.voice.as_mut() { v.outgoing = local; }
                        self.send_l2cap(handle, l2cap::CID_SIGNALING, &p);
                    }
                    None => self.voice_failed(handle, sdp::error::INVALID_SYNTAX),
                }
            }
            sdp::Progress::Failed(code) => {
                if let Some(v) = c.voice.as_mut() { v.sdp = None; }
                self.close_chan(handle, cid);
                self.voice_failed(handle, code);
            }
        }
    }

    fn voice_failed(&mut self, handle: u16, code: u16) {
        // A headset without Hands-Free keeps its A2DP; only the microphone is missing.
        if let Some(c) = self.conn(handle) { if c.voice.as_ref().is_some_and(|v| v.l2cap.is_none()) { c.voice = None; } }
        self.notes.push_back(Note::VoiceFailed { handle, code });
    }

    /// The RFCOMM channel opened (ours, or the headset's to us).
    pub(super) fn voice_chan_open(&mut self, handle: u16, local: u16) {
        let Some(c) = self.conn(handle) else { return };
        let Some(mtu) = c.chans.by_local(local).map(|ch| ch.mtu) else { return };
        let v = c.voice.get_or_insert_with(|| Box::new(Voice::new(false)));
        if v.l2cap.is_some_and(|l| l != local) { return; }
        v.l2cap = Some(local);
        // Whoever opened the L2CAP channel starts the session.
        let ours = v.outgoing == Some(local) && v.hf_channel.is_some();
        v.mux = Session::new(ours, mtu);
        let mut out = Vec::new();
        if ours {
            out = v.mux.start();
            let ch = v.hf_channel.unwrap_or(0);
            out.extend(v.mux.open(ch));
        }
        self.rfcomm_out(handle, out);
    }

    pub(super) fn voice_chan_closed(&mut self, handle: u16, local: u16) {
        let Some(c) = self.conn(handle) else { return };
        if !c.voice.as_ref().is_some_and(|v| v.l2cap == Some(local)) { return; }
        let sco = c.voice.take().and_then(|v| v.sco);
        if let Some(s) = sco { self.disconnect_sco(s); }
        self.notes.push_back(Note::VoiceClosed { handle });
        self.resume_audio_after_voice(handle);
    }

    /// RFCOMM data from the headset.
    pub(super) fn voice_data(&mut self, handle: u16, cid: u16, payload: &[u8]) {
        let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()).filter(|v| v.l2cap == Some(cid)) else { return };
        let out = v.mux.on_payload(payload, &|ch| ch == sdp::AG_CHANNEL);
        self.rfcomm_out(handle, out);
    }

    fn rfcomm_out(&mut self, handle: u16, out: Vec<rfcomm::Event>) {
        for e in out {
            let Some(c) = self.conn(handle) else { return };
            let Some(v) = c.voice.as_mut() else { return };
            match e {
                rfcomm::Event::Send(p) => {
                    let Some(remote) = v.l2cap.and_then(|l| c.chans.by_local(l)).map(|ch| ch.remote) else { continue };
                    self.send_l2cap(handle, remote, &p);
                }
                rfcomm::Event::Open { channel } => { if v.dlc.is_none() { v.dlc = Some(channel); } }
                rfcomm::Event::Data { channel, data } => {
                    if v.dlc != Some(channel) { continue; }
                    let events = v.ag.on_data(&data);
                    self.hfp_out(handle, events);
                }
                rfcomm::Event::Closed { channel } => {
                    if v.dlc == Some(channel) {
                        v.dlc = None;
                        v.ag = Ag::new(true);
                        v.codec = hfp::CVSD;
                        v.wanted = false;
                        v.attempt = None;
                        let sco = v.sco.take();
                        if let Some(s) = sco { self.disconnect_sco(s); }
                        self.notes.push_back(Note::VoiceClosed { handle });
                        self.resume_audio_after_voice(handle);
                    }
                }
                rfcomm::Event::SessionClosed => {
                    let l = v.l2cap;
                    if let Some(l) = l { self.close_chan(handle, l); }
                }
            }
        }
    }

    fn hfp_out(&mut self, handle: u16, events: Vec<hfp::Event>) {
        for e in events {
            let Some(c) = self.conn(handle) else { return };
            let addr = c.addr;
            let Some(v) = c.voice.as_mut() else { return };
            match e {
                hfp::Event::Send(bytes) => {
                    let Some(ch) = v.dlc else { continue };
                    let out = v.mux.send(ch, &bytes);
                    self.rfcomm_out(handle, out);
                }
                hfp::Event::Connected { .. } => {
                    let wanted = v.wanted;
                    self.notes.push_back(Note::VoiceReady { handle, addr });
                    if wanted { self.start_voice(handle); }
                }
                hfp::Event::SpeakerGain(g) => self.notes.push_back(Note::VoiceGain { handle, mic: false, gain: g }),
                hfp::Event::MicGain(g) => self.notes.push_back(Note::VoiceGain { handle, mic: true, gain: g }),
                hfp::Event::CodecReady(codec) => {
                    v.codec = codec;
                    let can_setup = v.sco.is_none() && v.attempt.is_none();
                    self.preempt_audio_for_voice(handle);
                    if can_setup { self.setup_sco(handle, 0); }
                }
                hfp::Event::AudioWanted => {
                    // The headset asking for audio (AT+BCC) wants the link kept, too.
                    v.wanted = true;
                    let negotiate_msbc = v.ag.best_codec() == hfp::MSBC && v.ag.codec.is_none();
                    let can_setup = v.sco.is_none() && v.attempt.is_none();
                    self.preempt_audio_for_voice(handle);
                    if negotiate_msbc {
                        let out = self.conn(handle).and_then(|c| c.voice.as_mut()).map(|v| v.ag.start_call()).unwrap_or_default();
                        self.hfp_out(handle, out);
                    } else if can_setup {
                        self.setup_sco(handle, 0);
                    }
                }
                hfp::Event::Button(button) => self.notes.push_back(Note::VoiceButton { handle, button }),
            }
        }
    }

    fn setup_sco(&mut self, handle: u16, attempt: usize) {
        let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) else { return };
        v.attempt = Some(attempt);
        let msbc = v.codec == hfp::MSBC;
        let (packets, latency, retransmit) = if msbc { MSBC_SETTINGS[attempt] } else { SETTINGS[attempt] };
        let voice_setting = if msbc { VOICE_SETTING_MSBC } else { VOICE_SETTING_CVSD };
        let mut p = handle.to_le_bytes().to_vec();
        p.extend_from_slice(&8000u32.to_le_bytes());
        p.extend_from_slice(&8000u32.to_le_bytes());
        p.extend_from_slice(&latency.to_le_bytes());
        p.extend_from_slice(&voice_setting.to_le_bytes());
        p.push(retransmit);
        p.extend_from_slice(&packets.to_le_bytes());
        self.send_command(hci::command(code::SETUP_SYNCHRONOUS_CONNECTION, &p));
    }

    fn disconnect_sco(&mut self, sco: u16) {
        let mut p = sco.to_le_bytes().to_vec();
        p.push(USER_ENDED);
        self.send_command(hci::command(super::code::DISCONNECT, &p));
    }

    /// Whether HFP voice/SCO is currently active or being established on this link.
    pub(super) fn voice_active(&self, handle: u16) -> bool {
        self.conns.iter().find(|c| c.handle == handle)
            .and_then(|c| c.voice.as_ref())
            .is_some_and(|v| v.wanted || v.sco.is_some() || v.attempt.is_some())
    }

    /// Negotiated HFP codec (`hfp::CVSD` or `hfp::MSBC`), once the SLC is up.
    pub fn voice_codec(&self, handle: u16) -> Option<u8> {
        let v = self.conns.iter().find(|c| c.handle == handle)?.voice.as_ref()?;
        v.ag.connected().then_some(v.codec)
    }

    /// Sample rate (Hz) of the negotiated HFP voice path (`16000` for mSBC, `8000` for CVSD).
    pub fn voice_sample_rate(&self, handle: u16) -> Option<u32> {
        self.voice_codec(handle).map(|c| if c == hfp::MSBC { msbc::SAMPLE_RATE } else { 8_000 })
    }

    /// HFP voice codec and H2/PLC telemetry for `handle`, if a voice state exists.
    pub fn voice_stats(&self, handle: u16) -> Option<VoiceStats> {
        let v = self.conns.iter().find(|c| c.handle == handle)?.voice.as_ref()?;
        Some(VoiceStats {
            codec: v.codec,
            sample_rate_hz: if v.codec == hfp::MSBC { msbc::SAMPLE_RATE } else { 8_000 },
            tx_frames: v.tx_frames,
            rx_frames: v.msbc_dec.rx_frames,
            plc_concealed: v.msbc_dec.plc_concealed,
            h2_resyncs: v.msbc_dec.h2_resyncs,
        })
    }

    /// The desktop starts listening to the headset's microphone. With the Service Level
    /// Connection not up yet, it opens as soon as it is.
    pub fn start_voice(&mut self, handle: u16) {
        if !self.secure(handle) { return; }
        let out = {
            let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) else { return };
            v.wanted = true;
            if !v.ag.connected() || v.sco.is_some() || v.attempt.is_some() { return; }
            v.ag.start_call()
        };
        self.preempt_audio_for_voice(handle);
        self.hfp_out(handle, out);
    }

    /// The desktop stopped listening: the call ends and the audio link goes.
    pub fn stop_voice(&mut self, handle: u16) {
        let (sco, out) = {
            let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) else { return };
            v.wanted = false;
            v.mic.clear();
            (v.sco, v.ag.end_call())
        };
        self.hfp_out(handle, out);
        if let Some(s) = sco {
            self.disconnect_sco(s);
        } else {
            self.resume_audio_after_voice(handle);
        }
    }

    /// Links whose Service Level Connection is up.
    pub fn voice_ready(&self, handle: u16) -> bool {
        self.conns.iter().find(|c| c.handle == handle).and_then(|c| c.voice.as_ref()).is_some_and(|v| v.ag.connected())
    }

    /// The synchronous link's handle, while it is up.
    pub fn voice_link(&self, handle: u16) -> Option<u16> {
        self.conns.iter().find(|c| c.handle == handle).and_then(|c| c.voice.as_ref()).and_then(|v| v.sco)
    }

    /// Microphone samples (8 kHz mono) received from the headset, oldest first.
    pub fn mic(&mut self, handle: u16, out: &mut [i16]) -> usize {
        let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) else { return 0 };
        let n = out.len().min(v.mic.len());
        for s in out.iter_mut().take(n) { *s = v.mic.pop_front().unwrap_or(0); }
        n
    }

    /// Audio for the headset's speaker (8 kHz mono CVSD in 24-sample packets, or 16 kHz
    /// mono mSBC in 120-sample H2-framed 60-byte transparent SCO packets). Returns the
    /// number of input samples consumed (remainder waits for the next call).
    pub fn speak(&mut self, handle: u16, pcm: &[i16]) -> usize {
        let Some(sco) = self.voice_link(handle) else { return 0 };
        if !self.secure(handle) { return 0; }
        let msbc = self.conn(handle).and_then(|c| c.voice.as_ref()).is_some_and(|v| v.codec == hfp::MSBC);
        let mut taken = 0;
        if msbc {
            for chunk in pcm.chunks_exact(msbc::FRAME_SAMPLES) {
                if self.sco_out.len() >= SCO_QUEUE { break; }
                let arr: &[i16; msbc::FRAME_SAMPLES] = chunk.try_into().unwrap();
                let pkt = {
                    let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) else { break };
                    let pkt = v.msbc_enc.encode_packet(arr);
                    v.tx_frames = v.tx_frames.saturating_add(1);
                    pkt
                };
                let mut p = Vec::with_capacity(4 + msbc::PACKET_BYTES);
                p.push(SCO);
                p.extend_from_slice(&(sco & 0xFFF).to_le_bytes());
                p.push(msbc::PACKET_BYTES as u8);
                p.extend_from_slice(&pkt);
                self.sco_out.push_back(p);
                taken += msbc::FRAME_SAMPLES;
            }
            return taken;
        }
        let per = SCO_PAYLOAD / 2;
        for chunk in pcm.chunks_exact(per) {
            if self.sco_out.len() >= SCO_QUEUE { break; }
            let mut p = Vec::with_capacity(4 + SCO_PAYLOAD);
            p.push(SCO);
            p.extend_from_slice(&(sco & 0xFFF).to_le_bytes());
            p.push(SCO_PAYLOAD as u8);
            for s in chunk { p.extend_from_slice(&s.to_le_bytes()); }
            self.sco_out.push_back(p);
            taken += per;
            if let Some(v) = self.conn(handle).and_then(|c| c.voice.as_mut()) {
                v.tx_frames = v.tx_frames.saturating_add(1);
            }
        }
        taken
    }

    /// The controller refused Setup Synchronous Connection outright (Command Status):
    /// no Synchronous Connection Complete follows, so fall back or give up here.
    pub(super) fn sco_setup_refused(&mut self, status: u8) {
        let Some(c) = self.conns.iter_mut().find(|c| c.voice.as_ref().is_some_and(|v| v.attempt.is_some())) else { return };
        let handle = c.handle;
        let Some(v) = c.voice.as_mut() else { return };
        let Some(a) = v.attempt.take() else { return };
        let limit = if v.codec == hfp::MSBC { MSBC_SETTINGS.len() } else { SETTINGS.len() };
        if a + 1 < limit {
            self.setup_sco(handle, a + 1);
        } else {
            v.wanted = false;
            let out = v.ag.end_call();
            self.hfp_out(handle, out);
            self.notes.push_back(Note::VoiceFailed { handle, code: status as u16 });
            self.resume_audio_after_voice(handle);
        }
    }

    /// A synchronous data packet (with its type byte) from the controller.
    pub(super) fn on_sco(&mut self, p: &[u8]) {
        if p.len() < 4 || p.len() != 4 + p[3] as usize { return; }
        let h = u16::from_le_bytes([p[1], p[2]]);
        let (sco, status) = (h & 0xFFF, (h >> 12) & 3);
        let Some(v) = self.conns.iter_mut().filter_map(|c| c.voice.as_mut()).find(|v| v.sco == Some(sco)) else { return };
        if !v.wanted { return; }
        let data = &p[4..];
        if v.codec == hfp::MSBC {
            let mic = &mut v.mic;
            v.msbc_dec.push(data, status != 0, |frame| {
                for &s in frame {
                    if mic.len() >= MSBC_MIC_BUFFER { mic.pop_front(); }
                    mic.push_back(s);
                }
            });
            return;
        }
        for b in data.chunks_exact(2) {
            // Non-zero packet status (1=possibly invalid, 2=nothing received, 3=missing): silence.
            let s = if status != 0 { 0 } else { i16::from_le_bytes([b[0], b[1]]) };
            if v.mic.len() >= MIC_BUFFER { v.mic.pop_front(); }
            v.mic.push_back(s);
        }
    }

    /// Synchronous Connection Complete.
    pub(super) fn sco_complete(&mut self, params: &[u8]) {
        if params.len() < 17 { return; }
        let (status, sco) = (params[0], u16::from_le_bytes([params[1], params[2]]) & 0xFFF);
        let addr = Addr(params[3..9].try_into().unwrap());
        let air = params[16];
        let Some(c) = self.conns.iter_mut().find(|c| c.addr == addr && !c.le) else { return };
        let handle = c.handle;
        let Some(v) = c.voice.as_mut() else {
            // Nothing asked for it: hang it up.
            if status == 0 { self.disconnect_sco(sco); }
            return;
        };
        let attempt = v.attempt.take();
        let limit = if v.codec == hfp::MSBC { MSBC_SETTINGS.len() } else { SETTINGS.len() };
        if status != 0 {
            match attempt {
                Some(a) if a + 1 < limit => self.setup_sco(handle, a + 1),
                _ => {
                    v.wanted = false;
                    let out = v.ag.end_call();
                    self.hfp_out(handle, out);
                    self.notes.push_back(Note::VoiceFailed { handle, code: status as u16 });
                    self.resume_audio_after_voice(handle);
                }
            }
            return;
        }
        if !v.wanted { self.disconnect_sco(sco); return; }
        v.sco = Some(sco);
        v.mic.clear();
        v.msbc_enc.reset();
        v.msbc_dec.reset();
        v.tx_frames = 0;
        self.notes.push_back(Note::VoiceOpen { handle, sco, air_mode: air });
    }

    /// A Disconnection Complete for a synchronous link: true when it was one.
    pub(super) fn sco_gone(&mut self, sco: u16) -> bool {
        let Some(c) = self.conns.iter_mut().find(|c| c.voice.as_ref().is_some_and(|v| v.sco == Some(sco))) else { return false };
        let handle = c.handle;
        let out = if let Some(v) = c.voice.as_mut() {
            v.sco = None;
            v.wanted = false;
            v.mic.clear();
            v.ag.end_call()
        } else {
            Vec::new()
        };
        self.sco_out.retain(|p| p.len() < 3 || u16::from_le_bytes([p[1], p[2]]) & 0xFFF != sco);
        self.hfp_out(handle, out);
        self.notes.push_back(Note::VoiceClosed { handle });
        self.resume_audio_after_voice(handle);
        true
    }

    /// A headset asking for a synchronous link (link type 0 SCO, 2 eSCO): only on a
    /// bonded, encrypted link whose Service Level Connection is up. True when handled.
    pub(super) fn sco_request(&mut self, addr: Addr, link_type: u8) -> bool {
        if link_type != 0 && link_type != 2 { return false; }
        let handle = self.conns.iter().find(|c| c.addr == addr && !c.le).map(|c| c.handle);
        let ok = handle.is_some_and(|h| self.secure(h) && self.voice_ready(h));
        let mut p = addr.0.to_vec();
        if ok {
            let h = handle.unwrap();
            let voice_setting = self.conn(h).and_then(|c| c.voice.as_mut()).map(|v| {
                v.wanted = true;
                if v.codec == hfp::MSBC { VOICE_SETTING_MSBC } else { VOICE_SETTING_CVSD }
            }).unwrap_or(VOICE_SETTING_CVSD);
            self.preempt_audio_for_voice(h);
            p.extend_from_slice(&8000u32.to_le_bytes());
            p.extend_from_slice(&8000u32.to_le_bytes());
            p.extend_from_slice(&0xFFFFu16.to_le_bytes());
            p.extend_from_slice(&voice_setting.to_le_bytes());
            p.push(0xFF);
            p.extend_from_slice(&0x03BFu16.to_le_bytes());
            self.send_command(hci::command(code::ACCEPT_SYNCHRONOUS_CONNECTION, &p));
        } else {
            p.push(0x0D); // limited resources
            self.send_command(hci::command(code::REJECT_SYNCHRONOUS_CONNECTION, &p));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msbc::MsbcEncoder;
    use alloc::vec;

    #[test]
    fn on_sco_treats_nonzero_status_as_lost_for_msbc_and_silence_for_cvsd() {
        let mut host = Host::new(Box::new(|_| {}));
        let addr = Addr([0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);
        let handle = 0x0040u16;
        let sco = 0x0050u16;
        let mut conn = super::super::Conn::new(handle, addr, 0, false, true, false);
        let mut v = Voice::new(false);
        v.wanted = true;
        v.sco = Some(sco);
        v.codec = hfp::MSBC;
        conn.voice = Some(Box::new(v));
        host.conns.push(conn);

        // Status=1 (possibly invalid) on mSBC triggers PLC rather than decoding garbage.
        let mut enc = MsbcEncoder::new();
        let pkt = enc.encode_packet(&[6_000i16; msbc::FRAME_SAMPLES]);
        let mut sco_pkt = Vec::with_capacity(4 + pkt.len());
        sco_pkt.push(0x03);
        sco_pkt.extend_from_slice(&(sco | (1 << 12)).to_le_bytes());
        sco_pkt.push(pkt.len() as u8);
        sco_pkt.extend_from_slice(&pkt);
        host.on_sco(&sco_pkt);
        let v = host.conn(handle).unwrap().voice.as_ref().unwrap();
        assert_eq!(v.msbc_dec.plc_concealed, 1);
        assert_eq!(v.msbc_dec.rx_frames, 0);

        // Status=1 on CVSD writes silence (0) rather than corrupted PCM.
        let v = host.conn(handle).unwrap().voice.as_mut().unwrap();
        v.codec = hfp::CVSD;
        v.mic.clear();
        let mut cvsd_pkt = vec![0x03u8];
        cvsd_pkt.extend_from_slice(&(sco | (1 << 12)).to_le_bytes());
        cvsd_pkt.push(4);
        cvsd_pkt.extend_from_slice(&[0x7F, 0x7F, 0x80, 0x80]);
        host.on_sco(&cvsd_pkt);
        let v = host.conn(handle).unwrap().voice.as_ref().unwrap();
        assert_eq!(v.mic.iter().copied().collect::<Vec<_>>(), vec![0, 0]);
    }
}
