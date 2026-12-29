//! End-to-end M1 L16 Bluetooth Audio pipeline tests:
//!
//! - Normal A2DP SBC/RTP playback and encoder reset on resume;
//! - AVDTP stream state machine recovery (`ABORT`, unexpected media drop, glare);
//! - AVRCP absolute volume (including reject recovery), Play/Pause keys, `GET_PLAY_STATUS`,
//!   and `EVENT_PLAYBACK_STATUS_CHANGED` synced with A2DP state;
//! - HFP CVSD and wide-band mSBC call-audio handoff preempting and auto-resuming A2DP
//!   without wedging (desktop-initiated, headset `AT+BCC`, incoming SCO, failure fallback,
//!   and user manual suspend/resume overrides);
//! - Disconnect and reconnect recovery (host-initiated and headset-initiated).

mod common;
use common::sbc_ref::Decoder;
use sex_bt::a2dp;
use sex_bt::aac::{self, AacFrameEncoder, OUR_AAC};
use sex_bt::avdtp::{self, kind, signal, MediaCodec, Source, State};
use sex_bt::avrcp::{self, ctype, op, opcode, pdu, Key, PlaybackStatus, Remote};
use sex_bt::hci::{self, op as hop, Addr};
use sex_bt::hfp;
use sex_bt::host::{code, Host, Note, VOICE_SETTING_MSBC};
use sex_bt::l2cap::{self, ChanEvent, Channels, Reassembly};
use sex_bt::msbc;
use sex_bt::report::{Found, Transport};
use sex_bt::rfcomm::{self, Session};
use sex_bt::sbc;
use sex_bt::sdp;
use std::cell::Cell;
use std::collections::VecDeque;
use std::rc::Rc;

const HOST_ADDR: [u8; 6] = [0x01, 0x00, 0x5e, 0x10, 0x87, 0x81];
const HEADSET: Addr = Addr([0x20, 0x30, 0x40, 0x50, 0x60, 0x70]);
const ACL_BUFFERS: usize = 4;
const HF_CHANNEL: u8 = 3;
const SCO_HANDLE: u16 = 0x0102;

const SINK_RECORD: &[u8] = &[
    0x35, 0x32,
    0x35, 0x30,
    0x09, 0x00, 0x01, 0x35, 0x03, 0x19, 0x11, 0x0B,
    0x09, 0x00, 0x04, 0x35, 0x10, 0x35, 0x06, 0x19, 0x01, 0x00, 0x09, 0x00, 0x19, 0x35, 0x06, 0x19, 0x00, 0x19, 0x09, 0x01, 0x03,
    0x09, 0x00, 0x09, 0x35, 0x08, 0x35, 0x06, 0x19, 0x11, 0x0D, 0x09, 0x01, 0x03,
    0x09, 0x03, 0x11, 0x09, 0x00, 0x01,
];

fn hf_record() -> sdp::Record {
    use sdp::Element as E;
    sdp::Record(vec![
        (sdp::attr::SERVICE_RECORD_HANDLE, E::u32(0x0001_0002)),
        (sdp::attr::SERVICE_CLASS_ID_LIST, E::Seq(vec![E::uuid(sdp::uuid::HANDSFREE), E::uuid(sdp::uuid::GENERIC_AUDIO)])),
        (sdp::attr::PROTOCOL_DESCRIPTOR_LIST, E::Seq(vec![
            E::Seq(vec![E::uuid(sdp::uuid::L2CAP)]),
            E::Seq(vec![E::uuid(sdp::uuid::RFCOMM), E::Uint(HF_CHANNEL as u64, 1)]),
        ])),
        (sdp::attr::PROFILE_DESCRIPTOR_LIST, E::Seq(vec![E::Seq(vec![E::uuid(sdp::uuid::HANDSFREE), E::u16(0x0108)])])),
        (sdp::attr::SUPPORTED_FEATURES, E::u16(0x00BF)),
    ])
}

struct Hf {
    mux: Session,
    msbc: bool,
    open: bool,
    lines: Vec<String>,
    partial: Vec<u8>,
    script: VecDeque<String>,
    setups: Vec<Vec<u8>>,
    sco: Option<u16>,
    speaker: Vec<i16>,
    speaker_raw: Vec<u8>,
    refuse_setups: usize,
    reject_first_esco: bool,
}

impl Hf {
    fn new(msbc: bool) -> Hf {
        Hf {
            mux: Session::new(false, 672),
            msbc,
            open: false,
            lines: vec![],
            partial: vec![],
            script: VecDeque::new(),
            setups: vec![],
            sco: None,
            speaker: vec![],
            speaker_raw: vec![],
            refuse_setups: 0,
            reject_first_esco: false,
        }
    }
}

struct Headset {
    chans: Channels,
    link_key: Option<[u8; 16]>,
    signal: Option<u16>,
    media: Option<u16>,
    avctp: Option<u16>,
    commands: Vec<u8>,
    streaming: bool,
    decoder: Decoder,
    frames: usize,
    seqs: Vec<u16>,
    stamps: Vec<u32>,
    initiator: bool,
    label: u8,
    avrcp_volume: u8,
    avrcp_register: Option<u8>,
    avrcp_sets: Vec<u8>,
    avrcp_responses: Vec<Vec<u8>>,
    hf: Option<Hf>,
    offer_aac: bool,
    reject_aac: bool,
    configured_aac: bool,
    aac_packets: Vec<Vec<u8>>,
}

impl Headset {
    fn new(hf: Option<Hf>) -> Headset {
        Headset {
            chans: Channels::default(),
            link_key: None,
            signal: None,
            media: None,
            avctp: None,
            commands: vec![],
            streaming: false,
            decoder: Decoder::new(),
            frames: 0,
            seqs: vec![],
            stamps: vec![],
            initiator: false,
            label: 0,
            avrcp_volume: 64,
            avrcp_register: None,
            avrcp_sets: vec![],
            avrcp_responses: vec![],
            hf,
            offer_aac: false,
            reject_aac: false,
            configured_aac: false,
            aac_packets: vec![],
        }
    }
}

struct Controller {
    out: VecDeque<Vec<u8>>,
    opcodes: Vec<u16>,
    hs: Headset,
    rx: Reassembly,
    handle: u16,
    hold: bool,
    outstanding: usize,
    held: usize,
}

impl Controller {
    fn new(hf: Option<Hf>) -> Controller {
        Controller {
            out: VecDeque::new(),
            opcodes: vec![],
            hs: Headset::new(hf),
            rx: Reassembly::default(),
            handle: 0x000b,
            hold: false,
            outstanding: 0,
            held: 0,
        }
    }
    fn cc(&mut self, opcode: u16, ret: &[u8]) { self.out.push_back(hci::command_complete(opcode, ret)); }
    fn status(&mut self, opcode: u16) { self.out.push_back(hci::command_status(opcode, 0)); }
    fn ev(&mut self, code: u8, p: &[u8]) { self.out.push_back(hci::event(code, p)); }
    fn send(&mut self, cid: u16, pdu: &[u8]) {
        for p in l2cap::fragment(self.handle, &l2cap::frame(cid, pdu), 1021) { self.out.push_back(p); }
    }
    fn completed(&mut self, n: usize) {
        let h = self.handle;
        self.ev(hci::ev::NUMBER_OF_COMPLETED_PACKETS, &[1, h as u8, (h >> 8) as u8, n as u8, 0]);
    }
    fn signal_remote(&self) -> u16 { self.hs.chans.by_local(self.hs.signal.unwrap()).unwrap().remote }
    fn avdtp(&mut self, label: u8, k: u8, sig: u8, params: &[u8]) {
        let mut p = vec![label << 4 | k, sig];
        p.extend_from_slice(params);
        let r = self.signal_remote();
        self.send(r, &p);
    }
    fn hs_command(&mut self, sig: u8, params: &[u8]) {
        self.hs.label = (self.hs.label + 1) & 0x0F;
        let l = self.hs.label;
        self.avdtp(l, kind::COMMAND, sig, params);
    }
    fn avctp_send(&mut self, p: &[u8]) {
        let remote = self.hs.chans.by_local(self.hs.avctp.expect("avctp open")).unwrap().remote;
        self.send(remote, p);
    }
    fn hs_press(&mut self, label: u8, id: u8, pressed: bool) {
        let m = [ctype::CONTROL, opcode::PANEL, opcode::PASS_THROUGH, id | (!pressed as u8) << 7, 0];
        self.avctp_send(&avrcp::packet(label, false, false, avrcp::PID, &m));
    }
    fn hs_send_at(&mut self, at: &[u8]) {
        let remote = self.hs.chans.by_psm(rfcomm::PSM).map(|ch| ch.remote).expect("RFCOMM open");
        let out = self.hs.hf.as_mut().unwrap().mux.send(HF_CHANNEL, at);
        for e in out { if let rfcomm::Event::Send(p) = e { self.send(remote, &p); } }
    }

    fn chan_events(&mut self, events: Vec<ChanEvent>) {
        for e in events {
            match e {
                ChanEvent::Send(p) => self.send(l2cap::CID_SIGNALING, &p),
                ChanEvent::Open { psm: avdtp::PSM, local } => {
                    if self.hs.signal.is_none() || self.hs.signal == Some(local) {
                        self.hs.signal = Some(local);
                        if self.hs.initiator { self.hs_command(signal::DISCOVER, &[]); }
                    } else {
                        self.hs.media = Some(local);
                        if self.hs.initiator { self.hs_command(signal::START, &[1 << 2]); }
                    }
                }
                ChanEvent::Open { psm: avrcp::PSM, local } => self.hs.avctp = Some(local),
                ChanEvent::Closed { local, .. } => {
                    if self.hs.media == Some(local) { self.hs.media = None; self.hs.streaming = false; }
                    if self.hs.signal == Some(local) { self.hs.signal = None; }
                    if self.hs.avctp == Some(local) { self.hs.avctp = None; }
                }
                _ => {}
            }
        }
    }

    fn sdp(&mut self, remote: u16, req: &[u8]) {
        let tid = [req[1], req[2]];
        if req[5..10] == [0x35, 0x03, 0x19, 0x11, 0x1E] {
            if self.hs.hf.is_some() {
                let r = sdp::serve(req, &[hf_record()]);
                self.send(remote, &r);
            } else {
                let r = vec![sdp::pdu::SERVICE_SEARCH_ATTRIBUTE_RSP, tid[0], tid[1], 0, 5, 0, 2, 0x35, 0x00, 0];
                self.send(remote, &r);
            }
            return;
        }
        let mut params = (SINK_RECORD.len() as u16).to_be_bytes().to_vec();
        params.extend_from_slice(SINK_RECORD);
        params.push(0);
        let mut r = vec![sdp::pdu::SERVICE_SEARCH_ATTRIBUTE_RSP, tid[0], tid[1]];
        r.extend_from_slice(&(params.len() as u16).to_be_bytes());
        r.extend_from_slice(&params);
        self.send(remote, &r);
    }

    fn hs_signal(&mut self, p: &[u8]) {
        let (label, k, sig) = (p[0] >> 4, p[0] & 3, p[1] & 0x3F);
        if k != kind::COMMAND {
            match sig {
                signal::DISCOVER => self.hs_command(signal::GET_CAPABILITIES, &[1 << 2]),
                signal::GET_CAPABILITIES => {
                    self.hs_command(signal::SET_CONFIGURATION, &[1 << 2, 5 << 2, 1, 0, 7, 6, 0x00, 0x00, 0x11, 0x15, 2, 53]);
                }
                signal::SET_CONFIGURATION => self.hs_command(signal::OPEN, &[1 << 2]),
                signal::OPEN => {
                    let p = self.hs.chans.connect(avdtp::PSM);
                    self.send(l2cap::CID_SIGNALING, &p);
                }
                signal::START => self.hs.streaming = true,
                _ => {}
            }
            return;
        }
        self.hs.commands.push(sig);
        match sig {
            signal::DISCOVER => {
                if self.hs.offer_aac {
                    self.avdtp(label, kind::ACCEPT, sig, &[5 << 2, 0x08, 6 << 2, 0x08]);
                } else {
                    self.avdtp(label, kind::ACCEPT, sig, &[5 << 2, 0x08]);
                }
            }
            signal::GET_CAPABILITIES | signal::GET_ALL_CAPABILITIES => {
                if self.hs.offer_aac && (p.get(2).copied().unwrap_or(0) >> 2) == 6 {
                    let mut cap = vec![1, 0, 7, 8];
                    cap.extend_from_slice(&OUR_AAC.codec());
                    self.avdtp(label, kind::ACCEPT, sig, &cap);
                } else {
                    self.avdtp(label, kind::ACCEPT, sig, &[1, 0, 7, 6, 0x00, 0x00, 0xFF, 0xFF, 2, 53]);
                }
            }
            signal::SET_CONFIGURATION => {
                let target = p.get(2).copied().unwrap_or(0) >> 2;
                if self.hs.offer_aac && target == 6 {
                    if self.hs.reject_aac {
                        self.avdtp(label, kind::REJECT, sig, &[7, avdtp::error::UNSUPPORTED_CONFIGURATION]);
                    } else {
                        self.hs.configured_aac = true;
                        self.avdtp(label, kind::ACCEPT, sig, &[]);
                    }
                } else {
                    self.hs.configured_aac = false;
                    self.avdtp(label, kind::ACCEPT, sig, &[]);
                }
            }
            signal::OPEN => self.avdtp(label, kind::ACCEPT, sig, &[]),
            signal::START => { self.hs.streaming = true; self.avdtp(label, kind::ACCEPT, sig, &[]); }
            signal::SUSPEND => { self.hs.streaming = false; self.avdtp(label, kind::ACCEPT, sig, &[]); }
            signal::CLOSE | signal::ABORT => {
                self.hs.streaming = false;
                self.avdtp(label, kind::ACCEPT, sig, &[]);
            }
            _ => self.avdtp(label, kind::GENERAL_REJECT, sig, &[]),
        }
    }

    fn hs_media(&mut self, p: &[u8]) {
        assert!(self.hs.streaming, "media only while streaming");
        if self.hs.configured_aac {
            self.hs.aac_packets.push(p.to_vec());
            let (seq, ts, _, _) = a2dp::parse_aac_rtp(p).expect("valid AAC LATM RTP");
            self.hs.seqs.push(seq);
            self.hs.stamps.push(ts);
            self.hs.frames += 1;
            return;
        }
        let (seq, ts, n, mut data) = a2dp::parse(p).expect("valid RTP");
        self.hs.seqs.push(seq);
        self.hs.stamps.push(ts);
        for _ in 0..n {
            assert!(sbc::check_crc(data));
            let (info, _) = self.hs.decoder.decode(data).expect("valid SBC");
            self.hs.frames += 1;
            data = &data[info.bytes..];
        }
        assert!(data.is_empty());
    }

    fn on_avctp(&mut self, p: &[u8]) {
        let m = avrcp::parse(p).expect("single AVCTP");
        if m.response {
            self.hs.avrcp_responses.push(p.to_vec());
            return;
        }
        let reply = |c: &mut Controller, msg: &[u8]| {
            let r = avrcp::packet(m.label, true, false, avrcp::PID, msg);
            c.avctp_send(&r);
        };
        match avrcp::parse_vendor(m.msg) {
            Some((ctype::NOTIFY, pdu::REGISTER_NOTIFICATION, params)) if params[0] == pdu::EVENT_VOLUME_CHANGED => {
                self.hs.avrcp_register = Some(m.label);
                let v = self.hs.avrcp_volume;
                reply(self, &avrcp::vendor(ctype::INTERIM, pdu::REGISTER_NOTIFICATION, &[pdu::EVENT_VOLUME_CHANGED, v]));
            }
            Some((ctype::CONTROL, pdu::SET_ABSOLUTE_VOLUME, &[v])) => {
                self.hs.avrcp_sets.push(v);
                self.hs.avrcp_volume = v;
                reply(self, &avrcp::vendor(ctype::ACCEPTED, pdu::SET_ABSOLUTE_VOLUME, &[v]));
            }
            _ => {}
        }
    }

    fn hf_rfcomm(&mut self, remote: u16, payload: &[u8]) {
        let Some(hf) = self.hs.hf.as_mut() else { return };
        let mut todo = hf.mux.on_payload(payload, &|ch| ch == HF_CHANNEL);
        while let Some(e) = (!todo.is_empty()).then(|| todo.remove(0)) {
            let hf = self.hs.hf.as_mut().unwrap();
            match e {
                rfcomm::Event::Send(p) => self.send(remote, &p),
                rfcomm::Event::Open { channel } => {
                    assert_eq!(channel, HF_CHANNEL);
                    hf.open = true;
                    let mut features = hfp::hf::EC_NR | hfp::hf::CLI | hfp::hf::VOICE_RECOGNITION | hfp::hf::REMOTE_VOLUME;
                    if hf.msbc { features |= hfp::hf::CODEC_NEGOTIATION | hfp::hf::ESCO_S4; }
                    let first = format!("AT+BRSF={features}\r");
                    if hf.msbc { hf.script.push_back("AT+BAC=1,2\r".into()); }
                    hf.script.push_back("AT+CIND=?\r".into());
                    hf.script.push_back("AT+CIND?\r".into());
                    hf.script.push_back("AT+CMER=3,0,0,1\r".into());
                    todo.extend(hf.mux.send(HF_CHANNEL, first.as_bytes()));
                }
                rfcomm::Event::Data { data, .. } => {
                    hf.partial.extend_from_slice(&data);
                    while let Some(at) = hf.partial.windows(2).position(|w| w == b"\r\n") {
                        let line = String::from_utf8(hf.partial[..at].to_vec()).unwrap();
                        hf.partial.drain(..at + 2);
                        if line.is_empty() { continue; }
                        let ok = line == "OK";
                        let bcs = line.strip_prefix("+BCS: ").map(|s| s.trim().to_string());
                        hf.lines.push(line);
                        if let Some(c) = bcs {
                            let resp = format!("AT+BCS={c}\r");
                            todo.extend(hf.mux.send(HF_CHANNEL, resp.as_bytes()));
                        } else if ok {
                            if let Some(next) = hf.script.pop_front() {
                                todo.extend(hf.mux.send(HF_CHANNEL, next.as_bytes()));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn take(&mut self, p: &[u8]) {
        if p[0] == 0x03 {
            let hf = self.hs.hf.as_mut().expect("SCO");
            hf.speaker_raw.extend_from_slice(&p[4..]);
            for b in p[4..].chunks(2) { hf.speaker.push(i16::from_le_bytes([b[0], b[1]])); }
            return;
        }
        if let Some((h, pb, data)) = hci::parse_acl(p) {
            assert_eq!(h, self.handle);
            self.outstanding += 1;
            assert!(self.outstanding <= ACL_BUFFERS);
            if self.hold { self.held += 1; } else { self.outstanding -= 1; self.completed(1); }
            let Some(f) = self.rx.push(pb, data) else { return };
            let (cid, payload) = l2cap::parse_frame(&f).unwrap();
            if cid == l2cap::CID_SIGNALING {
                for (c, id, d) in l2cap::commands(payload) {
                    let allow = |psm: u16| if matches!(psm, avdtp::PSM | sdp::PSM | avrcp::PSM | rfcomm::PSM) { Ok(()) } else { Err(l2cap::PSM_NOT_SUPPORTED) };
                    let e = self.hs.chans.on_command(c, id, d, &allow).unwrap_or_default();
                    self.chan_events(e);
                }
                return;
            }
            let ch = *self.hs.chans.by_local(cid).expect("channel");
            match ch.psm {
                sdp::PSM => self.sdp(ch.remote, payload),
                avdtp::PSM if Some(cid) == self.hs.signal => self.hs_signal(payload),
                avdtp::PSM => self.hs_media(payload),
                avrcp::PSM => self.on_avctp(payload),
                rfcomm::PSM => self.hf_rfcomm(ch.remote, payload),
                psm => panic!("psm {psm:#x}"),
            }
            return;
        }
        let (opcode, params) = hci::parse_command(p).expect("command");
        self.opcodes.push(opcode);
        let params = params.to_vec();
        let h = self.handle;
        let complete = |c: &mut Controller| {
            let mut r = vec![0, h as u8, (h >> 8) as u8];
            r.extend_from_slice(&HEADSET.0);
            r.extend_from_slice(&[0x01, 0x00]);
            c.ev(hci::ev::CONNECTION_COMPLETE, &r);
        };
        match opcode {
            hop::READ_LOCAL_VERSION => self.cc(opcode, &[0, 0x0c, 0x00, 0x01, 0x0c, 0x02, 0x00, 0x00, 0x01]),
            hop::READ_LOCAL_FEATURES => self.cc(opcode, &[0, 0xff, 0xfe, 0x8f, 0xfe, 0xd8, 0x3f, 0x5b, 0x87]),
            hop::READ_BUFFER_SIZE => self.cc(opcode, &[0, 0xfd, 0x03, 0x40, ACL_BUFFERS as u8, 0x00, 0x00, 0x00]),
            hop::READ_BD_ADDR => { let mut r = vec![0]; r.extend_from_slice(&HOST_ADDR); self.cc(opcode, &r); }
            hop::LE_READ_LOCAL_FEATURES => self.cc(opcode, &[0, 0xff, 0x59, 0, 0, 0, 0, 0, 0]),
            hop::LE_READ_BUFFER_SIZE => self.cc(opcode, &[0, 0x00, 0x00, 0x00]),
            hop::CREATE_CONNECTION | code::ACCEPT_CONNECTION_REQUEST => { self.status(opcode); complete(self); }
            hop::AUTHENTICATION_REQUESTED => { self.status(opcode); self.ev(hci::ev::LINK_KEY_REQUEST, &HEADSET.0); }
            hop::LINK_KEY_REQUEST_NEGATIVE_REPLY => { self.cc(opcode, &[0]); self.ev(hci::ev::IO_CAPABILITY_REQUEST, &HEADSET.0); }
            hop::LINK_KEY_REQUEST_REPLY => {
                self.cc(opcode, &[0]);
                assert_eq!(Some(params[6..22].try_into().unwrap()), self.hs.link_key);
                self.ev(code::EV_AUTHENTICATION_COMPLETE, &[0, h as u8, (h >> 8) as u8]);
            }
            hop::IO_CAPABILITY_REQUEST_REPLY => {
                self.cc(opcode, &[0]);
                let mut r = HEADSET.0.to_vec();
                r.extend_from_slice(&[0x03, 0x00, 0x04]);
                self.ev(hci::ev::IO_CAPABILITY_RESPONSE, &r);
                let mut u = HEADSET.0.to_vec();
                u.extend_from_slice(&123456u32.to_le_bytes());
                self.ev(hci::ev::USER_CONFIRMATION_REQUEST, &u);
            }
            hop::USER_CONFIRMATION_REQUEST_REPLY => {
                self.cc(opcode, &[0]);
                let mut s = vec![0];
                s.extend_from_slice(&HEADSET.0);
                self.ev(hci::ev::SIMPLE_PAIRING_COMPLETE, &s);
                let key = [0xb3; 16];
                self.hs.link_key = Some(key);
                let mut n = HEADSET.0.to_vec();
                n.extend_from_slice(&key);
                n.push(0x04);
                self.ev(hci::ev::LINK_KEY_NOTIFICATION, &n);
                self.ev(code::EV_AUTHENTICATION_COMPLETE, &[0, h as u8, (h >> 8) as u8]);
            }
            code::SET_CONNECTION_ENCRYPTION => {
                self.status(opcode);
                self.ev(hci::ev::ENCRYPTION_CHANGE, &[0, h as u8, (h >> 8) as u8, 1]);
                if self.hs.initiator {
                    self.hs.chans = Channels::default();
                    self.hs.signal = None;
                    self.hs.media = None;
                    self.hs.avctp = None;
                    let p = self.hs.chans.connect(avdtp::PSM);
                    self.send(l2cap::CID_SIGNALING, &p);
                }
            }
            0x0428 => {
                let hf = self.hs.hf.as_mut().expect("HF");
                hf.setups.push(params.clone());
                if hf.refuse_setups > 0 {
                    hf.refuse_setups -= 1;
                    self.out.push_back(hci::command_status(opcode, 0x0D));
                    return;
                }
                self.status(opcode);
                let hf = self.hs.hf.as_mut().unwrap();
                let voice_setting = u16::from_le_bytes([params[12], params[13]]);
                let air = if voice_setting == VOICE_SETTING_MSBC { 3 } else { 2 };
                let fail_first = hf.reject_first_esco && hf.setups.len() == 1;
                let mut r = vec![if fail_first { 0x1A } else { 0 }];
                r.extend_from_slice(&SCO_HANDLE.to_le_bytes());
                r.extend_from_slice(&HEADSET.0);
                r.extend_from_slice(&[2, 6, 2, 30, 0, 30, 0, air]);
                if r[0] == 0 { hf.sco = Some(SCO_HANDLE); }
                self.ev(0x2C, &r);
            }
            0x0429 => {
                // Accept Synchronous Connection (incoming from headset).
                self.status(opcode);
                let voice_setting = u16::from_le_bytes([params[16], params[17]]);
                let air = if voice_setting == VOICE_SETTING_MSBC { 3 } else { 2 };
                if let Some(hf) = self.hs.hf.as_mut() { hf.sco = Some(SCO_HANDLE); }
                let mut r = vec![0];
                r.extend_from_slice(&SCO_HANDLE.to_le_bytes());
                r.extend_from_slice(&HEADSET.0);
                r.extend_from_slice(&[2, 6, 2, 30, 0, 30, 0, air]);
                self.ev(0x2C, &r);
            }
            code::DISCONNECT if u16::from_le_bytes([params[0], params[1]]) == SCO_HANDLE => {
                self.status(opcode);
                if let Some(hf) = self.hs.hf.as_mut() { hf.sco = None; }
                self.ev(hci::ev::DISCONNECTION_COMPLETE, &[0, SCO_HANDLE as u8, (SCO_HANDLE >> 8) as u8, 0x16]);
            }
            _ => self.cc(opcode, &[0]),
        }
    }
}

fn new_host() -> Host {
    let n = Rc::new(Cell::new(1u8));
    Host::new(Box::new(move |b: &mut [u8]| {
        for x in b.iter_mut() { *x = n.get(); n.set(n.get().wrapping_mul(31).wrapping_add(7)); }
    }))
}

fn pump(h: &mut Host, c: &mut Controller) -> Vec<Note> {
    let mut notes = vec![];
    for _ in 0..100_000 {
        let mut moved = false;
        while let Some(p) = h.poll() { c.take(&p); moved = true; }
        while let Some(p) = c.out.pop_front() { h.on_packet(&p); moved = true; }
        while let Some(n) = h.note() {
            if let Note::Compare { handle, .. } = n { h.confirm(handle, true); }
            notes.push(n);
            moved = true;
        }
        if !moved { return notes; }
    }
    panic!("did not settle");
}

fn headset_found() -> Found {
    Found {
        addr: HEADSET,
        transport: Transport::Classic,
        addr_type: 0,
        rssi: Some(-42),
        class: Some(0x240404),
        name: Some("Daily Driver Buds".into()),
        appearance: None,
        flags: None,
        connectable: true,
        hybrid: None,
    }
}

fn tone(n: usize) -> Vec<[i16; 2]> {
    (0..n).map(|i| {
        let t = i as f64 / 48_000.0;
        [((2.0 * std::f64::consts::PI * 1000.0 * t).sin() * 8000.0) as i16,
         ((2.0 * std::f64::consts::PI * 1500.0 * t).sin() * 6000.0) as i16]
    }).collect()
}

fn connect_streaming(hf: Option<Hf>) -> (Host, Controller, u16) {
    let mut h = new_host();
    let mut c = Controller::new(hf);
    let n = pump(&mut h, &mut c);
    assert!(matches!(n.first(), Some(Note::Ready(_))));
    h.connect_audio(&headset_found());
    let notes = pump(&mut h, &mut c);
    let handle = c.handle;
    assert!(notes.contains(&Note::AudioStreaming { handle }), "{notes:?}");
    assert_eq!(h.audio_state(handle), Some(State::Streaming));
    (h, c, handle)
}

#[test]
fn avdtp_abort_and_glare_recovery() {
    // 1. Source::abort() recovers from Opening / Starting / Streaming / Suspending.
    let mut src = Source::new(672);
    let _ = src.start();
    assert_eq!(src.state, State::Discovering);
    // No remote SEID yet: abort resets locally immediately.
    let out = src.abort();
    assert_eq!(src.state, State::Idle);
    assert_eq!(out, vec![avdtp::Out::Closed]);

    // 2. Initiator/acceptor SET_CONFIGURATION glare during State::Configuring:
    // we started configuring, peer sends SET_CONFIGURATION -> we yield cleanly!
    let mut src = Source::new(672);
    let _ = src.start();
    // Discover accept -> GET_CAPABILITIES
    let _ = src.on_packet(&[0x10 | kind::ACCEPT, signal::DISCOVER, 5 << 2, 0x08]);
    // Capabilities accept -> SET_CONFIGURATION (now in State::Configuring)
    let _ = src.on_packet(&[0x20 | kind::ACCEPT, signal::GET_CAPABILITIES, 1, 0, 7, 6, 0, 0, 0xFF, 0xFF, 2, 53]);
    assert_eq!(src.state, State::Configuring);
    // Peer simultaneously sends SET_CONFIGURATION to our SEID 1: we accept & yield!
    let out = src.on_packet(&[0x50 | kind::COMMAND, signal::SET_CONFIGURATION, 1 << 2, 5 << 2, 1, 0, 7, 6, 0, 0, 0x11, 0x15, 2, 53]);
    assert_eq!(src.state, State::Configured);
    assert!(!src.initiator);
    assert!(out.iter().any(|o| matches!(o, avdtp::Out::Configured(_))));
    assert!(out.iter().any(|o| matches!(o, avdtp::Out::Send(p) if p[0] & 3 == kind::ACCEPT && p[1] == signal::SET_CONFIGURATION)));

    // 3. End-to-end Host::abort_audio + start_audio recovery on the same signaling channel.
    let (mut h, mut c, handle) = connect_streaming(None);
    assert!(h.play(handle, &tone(1280)) > 0);
    pump(&mut h, &mut c);
    let frames_before = c.hs.frames;
    assert!(frames_before > 0);

    h.abort_audio(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioClosed { handle }), "{notes:?}");
    assert_eq!(c.hs.commands.last(), Some(&signal::ABORT));
    assert_eq!(h.audio_state(handle), Some(State::Idle));
    assert_eq!(h.play(handle, &tone(1280)), 0);

    // Re-establish the stream cleanly on the existing signaling channel!
    h.start_audio(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioStreaming { handle }), "{notes:?}");
    assert!(h.play(handle, &tone(1280)) > 0);
    pump(&mut h, &mut c);
    assert!(c.hs.frames > frames_before);

    // 4. Unexpected media L2CAP disconnect triggers AVDTP ABORT (not a wedged SEP).
    let media = c.hs.media.expect("media open");
    let disc = c.hs.chans.disconnect(media).unwrap();
    c.send(l2cap::CID_SIGNALING, &disc);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioClosed { handle }), "{notes:?}");
    assert_eq!(c.hs.commands.last(), Some(&signal::ABORT));
    assert_eq!(h.audio_state(handle), Some(State::Idle));
}

#[test]
fn avrcp_volume_reject_and_playback_status_sync() {
    // 1. Unit check: SetAbsoluteVolume REJECTED restores previous volume so retries work.
    let mut r = Remote::new();
    let _ = r.start();
    let _ = r.on_packet(&avrcp::packet(1, true, false, avrcp::PID,
        &avrcp::vendor(ctype::INTERIM, pdu::REGISTER_NOTIFICATION, &[pdu::EVENT_VOLUME_CHANGED, 50])));
    assert_eq!(r.absolute_volume(), Some(50));
    let out = r.set_volume(90);
    assert_eq!(out.len(), 1);
    let label = match &out[0] { avrcp::Out::Send(p) => avrcp::parse(p).unwrap().label, _ => panic!() };
    // Headset rejects SetAbsoluteVolume: volume reverts to 50 so setting 90 again is not dropped.
    let _ = r.on_packet(&avrcp::packet(label, true, false, avrcp::PID,
        &avrcp::vendor(ctype::REJECTED, pdu::SET_ABSOLUTE_VOLUME, &[pdu::ERR_INVALID_PARAMETER])));
    assert_eq!(r.absolute_volume(), Some(50));
    assert_eq!(r.set_volume(90).len(), 1);

    // 2. End-to-end: A2DP Streaming/Suspended/Closed syncs AVRCP GET_PLAY_STATUS and
    //    EVENT_PLAYBACK_STATUS_CHANGED (when enabled), alongside volume & Play/Pause keys.
    let (mut h, mut c, handle) = connect_streaming(None);
    assert_eq!(h.remote_playback_status(handle), Some(PlaybackStatus::Playing));
    assert_eq!(h.remote_volume(handle), Some(64));

    // Query GET_PLAY_STATUS while streaming -> Playing (0x01).
    c.hs.avrcp_responses.clear();
    c.avctp_send(&avrcp::packet(2, false, false, avrcp::PID, &avrcp::vendor(ctype::STATUS, pdu::GET_PLAY_STATUS, &[])));
    pump(&mut h, &mut c);
    let rsp = avrcp::parse(c.hs.avrcp_responses.last().unwrap()).unwrap();
    assert_eq!(avrcp::parse_vendor(rsp.msg), Some((ctype::STABLE, pdu::GET_PLAY_STATUS, &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01][..])));

    // Enable playback events, headset checks CAP_EVENTS and registers for playback status.
    h.enable_remote_playback_events(handle);
    c.hs.avrcp_responses.clear();
    c.avctp_send(&avrcp::packet(3, false, false, avrcp::PID, &avrcp::vendor(ctype::STATUS, pdu::GET_CAPABILITIES, &[pdu::CAP_EVENTS])));
    c.avctp_send(&avrcp::packet(4, false, false, avrcp::PID, &avrcp::vendor(ctype::NOTIFY, pdu::REGISTER_NOTIFICATION, &[pdu::EVENT_PLAYBACK_STATUS_CHANGED, 0, 0, 0, 0])));
    pump(&mut h, &mut c);
    let cap = avrcp::parse(&c.hs.avrcp_responses[0]).unwrap();
    assert_eq!(avrcp::parse_vendor(cap.msg), Some((ctype::STABLE, pdu::GET_CAPABILITIES, &[pdu::CAP_EVENTS, 1, pdu::EVENT_PLAYBACK_STATUS_CHANGED][..])));
    let interim = avrcp::parse(&c.hs.avrcp_responses[1]).unwrap();
    assert_eq!(avrcp::parse_vendor(interim.msg), Some((ctype::INTERIM, pdu::REGISTER_NOTIFICATION, &[pdu::EVENT_PLAYBACK_STATUS_CHANGED, PlaybackStatus::Playing as u8][..])));

    // Headset presses Play/Pause -> desktop suspends A2DP -> AVRCP pushes CHANGED(Paused)!
    c.hs.avrcp_responses.clear();
    c.hs_press(5, op::PAUSE, true);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::RemoteKey { handle, key: Key::PlayPause, pressed: true }), "{notes:?}");
    h.suspend_audio(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioSuspended { handle }));
    assert_eq!(h.remote_playback_status(handle), Some(PlaybackStatus::Paused));
    let changed = c.hs.avrcp_responses.iter().find_map(|p| {
        let m = avrcp::parse(p)?;
        (m.label == 4).then(|| avrcp::parse_vendor(m.msg))?
    });
    assert_eq!(changed, Some((ctype::CHANGED, pdu::REGISTER_NOTIFICATION, &[pdu::EVENT_PLAYBACK_STATUS_CHANGED, PlaybackStatus::Paused as u8][..])));

    // Absolute volume adjustment works alongside playback status.
    h.set_remote_volume(handle, 96);
    pump(&mut h, &mut c);
    assert_eq!(c.hs.avrcp_sets, [96]);
    assert_eq!(h.remote_volume(handle), Some(96));
}

#[test]
fn hfp_cvsd_call_preempts_and_auto_resumes_a2dp() {
    let (mut h, mut c, handle) = connect_streaming(Some(Hf::new(false)));
    assert!(h.voice_ready(handle));
    assert_eq!(h.voice_codec(handle), Some(hfp::CVSD));
    assert!(h.play(handle, &tone(1280)) > 0);
    pump(&mut h, &mut c);
    let frames_before = c.hs.frames;

    // Starting voice preempts A2DP cleanly (AVDTP SUSPEND) and opens CVSD eSCO.
    h.start_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioSuspended { handle }), "{notes:?}");
    assert!(notes.contains(&Note::VoiceOpen { handle, sco: SCO_HANDLE, air_mode: 2 }), "{notes:?}");
    assert_eq!(h.audio_state(handle), Some(State::Open));
    assert_eq!(h.remote_playback_status(handle), Some(PlaybackStatus::Paused));
    assert_eq!(h.play(handle, &tone(1280)), 0, "A2DP media blocked during active voice call");

    // Speak audio over SCO while A2DP is suspended.
    let pcm: Vec<i16> = (0..48).map(|i| i * 5).collect();
    assert_eq!(h.speak(handle, &pcm), 48);
    pump(&mut h, &mut c);
    assert_eq!(c.hs.hf.as_ref().unwrap().speaker.len(), 48);

    // Ending voice disconnects SCO and automatically resumes A2DP!
    h.stop_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::VoiceClosed { handle }), "{notes:?}");
    assert!(notes.contains(&Note::AudioStreaming { handle }), "{notes:?}");
    assert_eq!(h.audio_state(handle), Some(State::Streaming));
    assert_eq!(h.remote_playback_status(handle), Some(PlaybackStatus::Playing));
    assert!(h.play(handle, &tone(1280)) > 0, "A2DP playback resumes cleanly");
    pump(&mut h, &mut c);
    assert!(c.hs.frames > frames_before);
}

#[test]
fn hfp_msbc_wideband_call_handoff_and_t1_fallback() {
    let mut hf = Hf::new(true);
    hf.reject_first_esco = true; // Force T2 -> T1 fallback
    let (mut h, mut c, handle) = connect_streaming(Some(hf));
    assert!(h.voice_ready(handle));

    // Desktop starts voice -> +BCS: 2 / AT+BCS=2 -> mSBC transparent eSCO (T2 then T1).
    h.start_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioSuspended { handle }), "{notes:?}");
    assert!(notes.contains(&Note::VoiceOpen { handle, sco: SCO_HANDLE, air_mode: 3 }), "{notes:?}");
    assert_eq!(h.voice_codec(handle), Some(hfp::MSBC));
    let hf = c.hs.hf.as_ref().unwrap();
    assert_eq!(hf.setups.len(), 2, "T2 rejected, fell back to T1");
    assert_eq!(u16::from_le_bytes([hf.setups[0][12], hf.setups[0][13]]), VOICE_SETTING_MSBC);
    assert_eq!(u16::from_le_bytes([hf.setups[0][15], hf.setups[0][16]]), 0x0388, "T2");
    assert_eq!(u16::from_le_bytes([hf.setups[1][12], hf.setups[1][13]]), VOICE_SETTING_MSBC);
    assert_eq!(u16::from_le_bytes([hf.setups[1][15], hf.setups[1][16]]), 0x03C8, "T1");
    assert_eq!(h.play(handle, &tone(1280)), 0);

    // Stop voice -> SCO closes -> A2DP auto-resumes without wedging.
    h.stop_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::VoiceClosed { handle }), "{notes:?}");
    assert!(notes.contains(&Note::AudioStreaming { handle }), "{notes:?}");
    assert_eq!(h.audio_state(handle), Some(State::Streaming));
    assert!(h.play(handle, &tone(1280)) > 0);
    pump(&mut h, &mut c);
}

#[test]
fn hfp_headset_initiated_and_override_edge_cases() {
    // 1. Headset AT+BCC preempts A2DP, and headset dropping SCO auto-resumes A2DP.
    let (mut h, mut c, handle) = connect_streaming(Some(Hf::new(false)));
    c.hs_send_at(b"AT+BCC\r");
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioSuspended { handle }), "{notes:?}");
    assert!(notes.contains(&Note::VoiceOpen { handle, sco: SCO_HANDLE, air_mode: 2 }), "{notes:?}");
    assert_eq!(h.play(handle, &tone(1280)), 0);

    // Headset disconnects SCO directly.
    c.ev(hci::ev::DISCONNECTION_COMPLETE, &[0, SCO_HANDLE as u8, (SCO_HANDLE >> 8) as u8, 0x13]);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::VoiceClosed { handle }), "{notes:?}");
    assert!(notes.contains(&Note::AudioStreaming { handle }), "{notes:?}");
    assert!(h.play(handle, &tone(1280)) > 0);
    pump(&mut h, &mut c);

    // 2. Incoming SCO request from headset preempts A2DP; user manually suspends A2DP
    //    during the call -> must NOT auto-resume when SCO ends!
    let mut req = HEADSET.0.to_vec();
    req.extend_from_slice(&[0x04, 0x04, 0x24, 2]);
    c.ev(code::EV_CONNECTION_REQUEST, &req);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioSuspended { handle }), "{notes:?}");
    assert!(notes.contains(&Note::VoiceOpen { handle, sco: SCO_HANDLE, air_mode: 2 }), "{notes:?}");

    h.suspend_audio(handle);
    h.stop_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::VoiceClosed { handle }), "{notes:?}");
    assert!(!notes.contains(&Note::AudioStreaming { handle }), "respects explicit user suspend");
    assert_eq!(h.audio_state(handle), Some(State::Open));

    // 3. SCO setup failure automatically resumes A2DP so audio isn't left stranded.
    h.resume_audio(handle);
    pump(&mut h, &mut c);
    assert_eq!(h.audio_state(handle), Some(State::Streaming));
    c.hs.hf.as_mut().unwrap().refuse_setups = 2;
    h.start_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.iter().any(|n| matches!(n, Note::VoiceFailed { handle: h2, .. } if *h2 == handle)), "{notes:?}");
    assert!(notes.contains(&Note::AudioStreaming { handle }), "A2DP auto-resumes after SCO failure: {notes:?}");
    assert_eq!(h.audio_state(handle), Some(State::Streaming));
}

#[test]
fn disconnect_and_reconnect_recovery() {
    let (mut h, mut c, handle) = connect_streaming(Some(Hf::new(false)));
    assert!(h.voice_ready(handle));
    assert!(h.play(handle, &tone(1280)) > 0);
    pump(&mut h, &mut c);

    // Link drops mid-stream (supervision timeout 0x08): all profiles report closed cleanly.
    c.ev(hci::ev::DISCONNECTION_COMPLETE, &[0, handle as u8, (handle >> 8) as u8, 0x08]);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioClosed { handle }), "{notes:?}");
    assert!(notes.contains(&Note::RemoteClosed { handle }), "{notes:?}");
    assert!(notes.contains(&Note::VoiceClosed { handle }), "{notes:?}");
    assert!(notes.contains(&Note::Disconnected { handle, reason: 0x08 }), "{notes:?}");
    assert_eq!(h.play(handle, &tone(1280)), 0);

    // 1. Host-initiated reconnect using stored classic bond (no re-pairing).
    c.handle = 0x000c;
    c.hs.chans = Channels::default();
    c.hs.signal = None;
    c.hs.media = None;
    c.hs.avctp = None;
    c.hs.streaming = false;
    c.hs.hf = Some(Hf::new(false));
    h.connect_audio(&headset_found());
    let notes = pump(&mut h, &mut c);
    assert!(!notes.iter().any(|n| matches!(n, Note::Paired { .. })), "reuses stored bond");
    assert!(notes.contains(&Note::AudioStreaming { handle: 0x000c }), "{notes:?}");
    assert!(notes.iter().any(|n| matches!(n, Note::RemoteReady { handle: 0x000c, .. })));
    assert!(h.voice_ready(0x000c));
    let frames_before = c.hs.frames;
    assert!(h.play(0x000c, &tone(1280)) > 0);
    pump(&mut h, &mut c);
    assert!(c.hs.frames > frames_before);

    // 2. Drop again, then headset pages us and initiates A2DP itself.
    c.ev(hci::ev::DISCONNECTION_COMPLETE, &[0, 0x0c, 0x00, 0x13]);
    pump(&mut h, &mut c);
    c.handle = 0x000d;
    c.hs.initiator = true;
    c.hs.hf = Some(Hf::new(true));
    let mut req = HEADSET.0.to_vec();
    req.extend_from_slice(&[0x04, 0x04, 0x24, 0x01]);
    c.ev(code::EV_CONNECTION_REQUEST, &req);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::AudioStreaming { handle: 0x000d }), "{notes:?}");
    assert!(h.voice_ready(0x000d));
    let frames_before = c.hs.frames;
    assert!(h.play(0x000d, &tone(1280)) > 0);
    pump(&mut h, &mut c);
    assert!(c.hs.frames > frames_before);
}

#[test]
fn hfp_msbc_two_way_wideband_audio_and_plc_recovery() {
    let (mut h, mut c, handle) = connect_streaming(Some(Hf::new(true)));
    assert!(h.voice_ready(handle));

    h.start_voice(handle);
    let notes = pump(&mut h, &mut c);
    assert!(notes.contains(&Note::VoiceOpen { handle, sco: SCO_HANDLE, air_mode: 3 }), "{notes:?}");
    assert_eq!(h.voice_codec(handle), Some(hfp::MSBC));
    assert_eq!(h.voice_sample_rate(handle), Some(16_000));

    // AG -> headset earpiece TX: real 16 kHz wideband sine encoded into H2-framed 60-byte mSBC packets.
    let tx_pcm: Vec<i16> = (0..msbc::FRAME_SAMPLES * 6)
        .map(|i| (((i as f64) * 1000.0 * 2.0 * std::f64::consts::PI / 16_000.0).sin() * 12_000.0) as i16)
        .collect();
    assert_eq!(h.speak(handle, &tx_pcm), tx_pcm.len());
    pump(&mut h, &mut c);
    let raw = &c.hs.hf.as_ref().unwrap().speaker_raw;
    assert_eq!(raw.len(), 6 * msbc::PACKET_BYTES);
    let mut hs_dec = msbc::H2StreamDecoder::new();
    let mut hs_pcm = Vec::new();
    hs_dec.push(raw, false, |frame| hs_pcm.extend_from_slice(frame));
    assert_eq!(hs_dec.rx_frames, 6);
    assert_eq!(hs_dec.plc_concealed, 0);
    let peak_tx = hs_pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak_tx > 8_000, "expected strong decoded wideband earpiece signal, got peak {peak_tx}");

    // Headset mic -> AG RX: feed valid mSBC packets in 48-byte SCO chunks + drop 1 packet + inject status=2 loss.
    let mut hs_enc = msbc::MsbcEncoder::new();
    let pkts: Vec<[u8; msbc::PACKET_BYTES]> = tx_pcm
        .chunks_exact(msbc::FRAME_SAMPLES)
        .map(|ch| hs_enc.encode_packet(ch.try_into().unwrap()))
        .collect();
    let send_sco = |h: &mut Host, status: u16, bytes: &[u8]| {
        let mut p = Vec::with_capacity(4 + bytes.len());
        p.push(0x03);
        p.extend_from_slice(&((SCO_HANDLE & 0xFFF) | (status << 12)).to_le_bytes());
        p.push(bytes.len() as u8);
        p.extend_from_slice(bytes);
        h.on_packet(&p);
    };
    send_sco(&mut h, 0, &pkts[0]);
    // Skip pkt[1] to exercise sequence-gap PLC inside Host::on_sco.
    send_sco(&mut h, 0, &pkts[2]);
    // Explicit HCI lost-packet flag (status=2).
    send_sco(&mut h, 2, &[]);
    // Split pkt[4] across two arbitrary chunks (17 + 43 bytes).
    send_sco(&mut h, 0, &pkts[4][..17]);
    send_sco(&mut h, 0, &pkts[4][17..]);

    let mut mic_out = vec![0i16; msbc::FRAME_SAMPLES * 8];
    let got = h.mic(handle, &mut mic_out);
    assert_eq!(got, msbc::FRAME_SAMPLES * 5, "3 decoded + 2 PLC-concealed frames");
    let peak_rx = mic_out[..got].iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak_rx > 8_000, "expected strong decoded wideband mic signal, got peak {peak_rx}");
    let stats = h.voice_stats(handle).unwrap();
    assert_eq!(stats.codec, hfp::MSBC);
    assert_eq!(stats.sample_rate_hz, 16_000);
    assert_eq!(stats.tx_frames, 6);
    assert_eq!(stats.rx_frames, 3);
    assert_eq!(stats.plc_concealed, 2);
}

/// Test-only adapter feeding real pre-encoded AAC-LC access units produced by `ffmpeg`.
struct PreencodedAac {
    frames: Vec<Vec<u8>>,
    idx: usize,
    configured: Option<aac::Config>,
    resets: usize,
}

impl AacFrameEncoder for PreencodedAac {
    fn configure(&mut self, config: aac::Config) -> bool {
        self.configured = Some(config);
        config.rate == 48_000 && config.channels == 2
    }
    fn encode(&mut self, pcm: &[[i16; 2]], out: &mut Vec<u8>) -> bool {
        if pcm.len() != aac::SAMPLES_PER_FRAME || self.frames.is_empty() {
            return false;
        }
        out.extend_from_slice(&self.frames[self.idx % self.frames.len()]);
        self.idx += 1;
        true
    }
    fn reset(&mut self) {
        self.resets += 1;
    }
}

fn ffmpeg_real_aac_frames() -> Option<Vec<Vec<u8>>> {
    use std::process::Command;
    let out = Command::new("ffmpeg")
        .args([
            "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.3",
            "-af", "volume=5.0", "-ac", "2", "-c:a", "aac", "-profile:a", "aac_low", "-b:a", "192k", "-f", "adts", "pipe:1",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mut frames = Vec::new();
    let mut at = 0;
    while let Some((raw, total)) = aac::strip_adts_frame(&out.stdout[at..]) {
        frames.push(raw.to_vec());
        at += total;
    }
    (!frames.is_empty()).then_some(frames)
}

#[test]
fn a2dp_aac_negotiation_ffmpeg_roundtrip_and_sbc_fallback() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let Some(real_frames) = ffmpeg_real_aac_frames() else {
        eprintln!("[skip] ffmpeg not available; skipping real AAC round-trip");
        return;
    };
    let n_frames = 6usize.min(real_frames.len());

    // 1. Peer offers AAC + SBC and accepts AAC -> Host negotiates AAC-LC and emits LATM-in-RTP.
    let mut h = Host::new(Box::new(|b| b.fill(0x55)));
    h.set_aac_encoder(Some(Box::new(PreencodedAac {
        frames: real_frames.clone(),
        idx: 0,
        configured: None,
        resets: 0,
    })));
    let mut c = Controller::new(None);
    c.hs.offer_aac = true;
    while !h.ready() { pump(&mut h, &mut c); }
    h.connect_audio(&headset_found());
    let notes = pump(&mut h, &mut c);
    let handle = notes.iter().find_map(|n| if let Note::Connected { handle, .. } = *n { Some(handle) } else { None }).unwrap();
    let ready_aac = notes.iter().find_map(|n| if let Note::AudioReadyAac { handle: h2, config, .. } = *n { (h2 == handle).then_some(config) } else { None });
    let aac_cfg = ready_aac.expect("expected AudioReadyAac when peer offers AAC and real encoder attached");
    assert_eq!(h.audio_codec(handle), Some(MediaCodec::Aac(aac_cfg)));
    assert_eq!(h.audio_state(handle), Some(State::Streaming));

    let pcm = tone(aac::SAMPLES_PER_FRAME * n_frames);
    let used = h.play(handle, &pcm);
    assert!(used >= aac::SAMPLES_PER_FRAME);
    pump(&mut h, &mut c);
    assert!(!c.hs.aac_packets.is_empty());

    // Re-wrap received RFC 3016 LATM-in-RTP access units back into ADTS and decode via ffmpeg!
    let mut adts_stream = Vec::new();
    for (i, rtp) in c.hs.aac_packets.iter().enumerate() {
        let (seq, ts, marker, latm) = a2dp::parse_aac_rtp(rtp).expect("valid LATM RTP");
        assert_eq!((seq, ts, marker), (i as u16, (i * 1024) as u32, true));
        if i == 0 {
            assert_eq!(latm.stream_config, Some((48_000, 2)));
        }
        let hdr = aac::adts_header(aac_cfg, latm.raw_access_unit.len()).unwrap();
        adts_stream.extend_from_slice(&hdr);
        adts_stream.extend_from_slice(&latm.raw_access_unit);
    }
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "aac", "-i", "pipe:0", "-f", "s16le", "-ac", "2", "-ar", "48000", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg decoder");
    child.stdin.as_mut().unwrap().write_all(&adts_stream).unwrap();
    let dec_out = child.wait_with_output().unwrap();
    assert!(dec_out.status.success(), "ffmpeg failed to decode round-tripped ADTS");
    let peak = dec_out.stdout.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs()).max().unwrap_or(0);
    assert!(peak > 5_000, "decoded AAC tone peak too quiet: {peak}");

    // 2. Peer offers AAC + SBC but rejects AAC SET_CONFIGURATION -> automatic fallback to SBC!
    let mut h2 = Host::new(Box::new(|b| b.fill(0x55)));
    h2.set_aac_encoder(Some(Box::new(PreencodedAac {
        frames: real_frames,
        idx: 0,
        configured: None,
        resets: 0,
    })));
    let mut c2 = Controller::new(None);
    c2.hs.offer_aac = true;
    c2.hs.reject_aac = true;
    while !h2.ready() { pump(&mut h2, &mut c2); }
    h2.connect_audio(&headset_found());
    let notes2 = pump(&mut h2, &mut c2);
    let handle2 = notes2.iter().find_map(|n| if let Note::Connected { handle, .. } = *n { Some(handle) } else { None }).unwrap();
    assert!(matches!(h2.audio_codec(handle2), Some(MediaCodec::Sbc(_))), "must fall back to SBC");
    assert_eq!(h2.audio_state(handle2), Some(State::Streaming));
}
