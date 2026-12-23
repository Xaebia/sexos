// SPDX-License-Identifier: GPL-3.0-only
//! WebRTC for pages (`RTCPeerConnection`): the sockets and the codecs around sex-rtc.
//!
//! sex-rtc keeps every peer connection's JSEP, ICE, DTLS-SRTP and RTP state and answers
//! the page's op::RTC calls itself (shared with the page's Document, like the capture
//! choices). Here the browser does what needs the machine: a UDP socket per peer
//! (`sex_app::net::UdpSocket`, host candidates on the machine's addresses), STUN and
//! TURN server names resolved, datagrams in and out each tick; the camera's pictures
//! and the microphone's sound handed to the senders (VP8 and G.711 from sex-rtc); and
//! what arrives decoded with sex-media (VP8, VP9, H.264, Opus; G.711 here) into the
//! live pictures `rtc:ID:N` that stream elements show, and remote sound played.
//! TURN over TCP, TLS and UDP are all wired through `sex-ice::Route`.
//! Microphone capture passes through `sex_webaudio::voice_aec_jitter` (NLMS AEC + VAD +
//! NoiseSuppressor) and remote decoded audio plays through `AdaptiveJitterBuffer` + PLC.
//! Lip sync (`sex_rtc::lipsync`): remote pictures wait, still encoded, until the sound
//! captured with them plays (the sender's RTCP reports give both tracks one clock), and
//! every 10 s a `[web.call]` line per remote picture says how far apart they were.
use alloc::format;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use sex_app::net::{self, TcpStream, UdpSocket};
use sex_app::Window;
use sex_ice::turn::Transport;
use sex_rtc::peer::ServerKind;
use sex_rtc::lipsync::{Due, LipSync};
use sex_rtc::peer::Received;
use sex_rtc::Codec;
use sex_web::Image;
use sex_webaudio::voice_aec_jitter::{
    AdaptiveJitterBuffer, AudioPacket, JitterBufferConfig, NlmsAecConfig, NlmsEchoCanceller,
    NoiseSuppressor, NoiseSuppressorConfig, PlayoutFrame, VadConfig, VadDecision,
    VoiceActivityDetector,
};

const MAX_W: usize = crate::media::MAX_W;
const MAX_H: usize = crate::media::MAX_H;
const FAR_END_MAX_SAMPLES: usize = 24_000;

struct Socket { peer: u32, socket: UdpSocket, hosts: Vec<SocketAddr>, sent: u32, unsent: u32, got: u32, dropped: u32 }

struct TurnStream {
    peer: u32,
    server: usize,
    stream: TcpStream,
    sent: u32,
    got: u32,
}

enum Decoder { Media(sex_media::frames::FrameDecoder), Ulaw, Alaw, None }

struct Remote {
    key: String,
    codec: Codec,
    decoder: Decoder,
    jitter: Option<AdaptiveJitterBuffer>,
    jitter_next_ms: u64,
    pixels: Vec<u32>,
    pub frames: u32,
    errors: u32,
    /// Pictures waiting for their sound (lip sync), oldest first, with when each came.
    held: VecDeque<(Received, u64)>,
    sync: LipSync,
    /// Sound: RTP timestamps of recent packets by sequence number, and the one playing.
    ts_by_seq: VecDeque<(u16, u32)>,
    played: Option<(u32, u64)>,
    /// Frames at the last `[web.call]` line.
    frames_logged: u32,
}

/// At most this many pictures wait for their sound; more are shown at once.
const MAX_HELD: usize = 30;
/// At most 200 ms of microphone sound (48 kHz) is encoded per turn.
const MAX_MIC_FRAMES: usize = 9_600;
/// How often the `[web.call]` lines go out (ms).
const CALL_LOG_MS: u64 = 10_000;

pub struct VoiceDsp {
    pub aec_enabled: bool,
    pub aec: NlmsEchoCanceller,
    pub vad: VoiceActivityDetector,
    pub ns: NoiseSuppressor,
    pub far_end_ref: Vec<f32>,
    pub last_vad: VadDecision,
}

impl VoiceDsp {
    pub fn new() -> Self {
        Self {
            aec_enabled: true,
            aec: NlmsEchoCanceller::with_config(NlmsAecConfig::default()),
            vad: VoiceActivityDetector::new(VadConfig::default()),
            ns: NoiseSuppressor::new(NoiseSuppressorConfig::default()),
            far_end_ref: Vec::new(),
            last_vad: VadDecision::Silence,
        }
    }

    pub fn push_far_end(&mut self, stereo: &[[i16; 2]]) {
        for &[l, r] in stereo {
            let s = ((l as f32) + (r as f32)) * 0.5 / 32768.0;
            self.far_end_ref.push(s);
        }
        if self.far_end_ref.len() > FAR_END_MAX_SAMPLES {
            let excess = self.far_end_ref.len() - FAR_END_MAX_SAMPLES;
            self.far_end_ref.drain(..excess);
        }
    }

    pub fn process_mic(&mut self, mic: &[[i16; 2]], out: &mut Vec<[i16; 2]>) {
        out.clear();
        if mic.is_empty() {
            return;
        }
        if !self.aec_enabled {
            out.extend_from_slice(mic);
            return;
        }
        let n = mic.len();
        let mut near = Vec::with_capacity(n);
        for &[l, r] in mic {
            near.push(((l as f32) + (r as f32)) * 0.5 / 32768.0);
        }
        let take = n.min(self.far_end_ref.len());
        let mut far = vec![0.0f32; n];
        if take > 0 {
            far[..take].copy_from_slice(&self.far_end_ref[..take]);
            self.far_end_ref.drain(..take);
        }
        let mut cleaned = vec![0.0f32; n];
        self.aec.process_frame(&far, &near, &mut cleaned);
        let vad = self.vad.process_frame(&cleaned);
        self.last_vad = vad;
        self.ns.process_frame_with_vad(&mut cleaned, vad);
        out.reserve(n);
        for s in cleaned {
            let q = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            out.push([q, q]);
        }
    }
}

pub struct Rtc {
    pub shared: Rc<RefCell<sex_rtc::Rtc>>,
    pub dsp: Rc<RefCell<VoiceDsp>>,
    entropy_ok: bool,
    sockets: Vec<Socket>,
    turn_streams: Vec<TurnStream>,
    remotes: Vec<Remote>,
    /// The newest picture of each remote video track: (source, picture, seq).
    pub pictures: Vec<(String, Rc<Image>, u32)>,
    /// Remote sound waiting to play, 48 kHz stereo, mixed.
    sound_out: Vec<[i16; 2]>,
    /// Microphone frames skipped because a turn fell behind, until next logged.
    mic_dropped: u64,
    speaker: Option<sex_app::sound::Sound>,
    /// Remote sound sources a shown, unmuted element plays.
    pub audible: Vec<String>,
    buf: Vec<u8>,
    mic_buf: Vec<[i16; 2]>,
    logged: u64,
    /// When remote media first came, and the last `[web.call]` lines.
    call_since: Option<u64>,
    call_logged: u64,
}

fn to_core(ip: &net::IpAddr) -> IpAddr {
    match ip { net::IpAddr::V4(a) => IpAddr::V4(Ipv4Addr::from(*a)), net::IpAddr::V6(a) => IpAddr::V6(Ipv6Addr::from(*a)) }
}
fn to_app(ip: IpAddr) -> net::IpAddr {
    match ip { IpAddr::V4(a) => net::IpAddr::V4(a.octets()), IpAddr::V6(a) => net::IpAddr::V6(a.octets()) }
}

/// Real hardware CSPRNG seed for WebRTC DTLS certificates, ICE credentials and SSRCs.
/// Prefers `RDSEED` with `RDRAND` fallback via inline `asm!`; never uses `_rdrand64_step`
/// or timer fallbacks and fails closed (`None`) if hardware entropy is unavailable.
fn try_seed() -> Option<[u8; 32]> {
    let mut s = [0u8; 32];
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let has_rdseed = core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 18) != 0;
        let has_rdrand = core::arch::x86_64::__cpuid(1).ecx & (1 << 30) != 0;
        if !has_rdseed && !has_rdrand {
            return None;
        }
        for c in s.chunks_mut(8) {
            let mut word = 0u64;
            let mut ok_word = false;
            for _ in 0..128 {
                let ok: u8;
                if has_rdseed {
                    core::arch::asm!(
                        "rdseed {w}",
                        "setc {ok}",
                        w = out(reg) word,
                        ok = out(reg_byte) ok,
                        options(nomem, nostack),
                    );
                } else {
                    core::arch::asm!(
                        "rdrand {w}",
                        "setc {ok}",
                        w = out(reg) word,
                        ok = out(reg_byte) ok,
                        options(nomem, nostack),
                    );
                }
                if ok != 0 {
                    ok_word = true;
                    break;
                }
                core::ptr::write_volatile(&mut word, 0);
                core::hint::spin_loop();
            }
            if !ok_word {
                for b in s.iter_mut() { core::ptr::write_volatile(b, 0); }
                return None;
            }
            c.copy_from_slice(&word.to_le_bytes());
        }
        return Some(s);
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

impl Rtc {
    pub fn new() -> Rtc {
        let seeded = try_seed();
        Rtc {
            shared: Rc::new(RefCell::new(sex_rtc::Rtc::new(seeded.unwrap_or([0; 32])))),
            dsp: Rc::new(RefCell::new(VoiceDsp::new())),
            entropy_ok: seeded.is_some(),
            sockets: Vec::new(),
            turn_streams: Vec::new(),
            remotes: Vec::new(),
            pictures: Vec::new(),
            sound_out: Vec::new(), mic_dropped: 0,
            speaker: None,
            audible: Vec::new(),
            buf: alloc::vec![0; 2048],
            mic_buf: Vec::new(),
            logged: 0,
            call_since: None,
            call_logged: 0,
        }
    }

    /// What a page's Document calls for op::RTC.
    pub fn hook(&self) -> Rc<dyn Fn(u64, &[&str]) -> Option<String>> {
        let shared = self.shared.clone();
        let dsp = self.dsp.clone();
        let entropy_ok = self.entropy_ok;
        Rc::new(move |owner, args: &[&str]| {
            if args.first().copied() == Some("aec") {
                let mut d = dsp.borrow_mut();
                if let Some(v) = args.get(1).copied() {
                    if v == "1" || v == "true" { d.aec_enabled = true; }
                    else if v == "0" || v == "false" { d.aec_enabled = false; }
                }
                let speech = matches!(d.last_vad, VadDecision::Speech);
                return Some(format!(
                    "{{\"enabled\":{},\"erleDb\":{:.2},\"doubleTalk\":{},\"speech\":{},\"noiseFloor\":{:.5}}}",
                    d.aec_enabled, d.aec.erle_db(), d.aec.is_double_talk(), speech, d.ns.noise_floor_rms()
                ));
            }
            if !entropy_ok {
                return Some(String::from("!NotSupportedError\tHardware CSPRNG (RDSEED/RDRAND) unavailable"));
            }
            let mut r = shared.borrow_mut();
            r.now = sex_pdx::get_ticks();
            let out = r.call(owner, args);
            if args.first().is_some_and(|v| *v != "stats" && *v != "desc") {
                sex_pdx::serial_record!("[web.rtc.call] verb={} ok={}", args[0], out.as_ref().is_some_and(|o| !o.starts_with('!')) as u8);
            }
            out
        })
    }

    pub fn idle(&self) -> bool { self.shared.borrow().peers.is_empty() }

    /// The page went away: its peers close (their last datagrams still go out).
    pub fn page_left(&mut self, owner: u64) {
        let mut r = self.shared.borrow_mut();
        r.now = sex_pdx::get_ticks();
        r.page_left(owner);
    }

    fn bind(&mut self, window: &mut Window, id: u32) {
        let servers = self.shared.borrow_mut().peer(id).map(|p| p.config().servers.clone()).unwrap_or_default();
        let socket = match UdpSocket::bind(window, 0) {
            Ok(s) => s,
            Err(e) => {
                sex_pdx::serial_record!("[web.rtc.socket] peer={} ok=0 error={:?}", id, e);
                let mut r = self.shared.borrow_mut();
                r.now = sex_pdx::get_ticks();
                r.start_transport(id, &[], &[]);
                return;
            }
        };
        let port = socket.local_port();
        let mut hosts: Vec<SocketAddr> = Vec::new();
        for (ip, _) in net::addresses(window).unwrap_or_default() {
            let ip = to_core(&ip);
            let usable = match ip {
                IpAddr::V4(a) => !a.is_unspecified() && !a.is_loopback(),
                // Link-local IPv6 needs a scope the candidate cannot carry.
                IpAddr::V6(a) => !a.is_unspecified() && !a.is_loopback() && (a.segments()[0] & 0xffc0) != 0xfe80,
            };
            if usable { hosts.push(SocketAddr::new(ip, port)); }
        }
        // ICE servers by name: the first address of the family the sockets have.
        let mut resolved: Vec<Option<SocketAddr>> = Vec::new();
        for s in &servers {
            let got = net::resolve(window, s.host.as_bytes()).ok().and_then(|list| {
                let list: Vec<IpAddr> = list.iter().map(to_core).collect();
                list.iter().find(|a| hosts.iter().any(|h| h.is_ipv4() == a.is_ipv4())).or(list.first()).copied()
            });
            resolved.push(got.map(|ip| SocketAddr::new(ip, s.port)));
        }
        sex_pdx::serial_record!("[web.rtc.socket] peer={} ok=1 port={} hosts={} servers={}/{}", id, port, hosts.len(), resolved.iter().filter(|r| r.is_some()).count(), servers.len());
        let turn_indices = {
            let mut r = self.shared.borrow_mut();
            r.now = sex_pdx::get_ticks();
            r.start_transport(id, &hosts, &resolved)
        };
        let mut turn_cursor = 0usize;
        for (si, srv) in servers.iter().enumerate() {
            let Some(addr) = resolved.get(si).copied().flatten() else { continue };
            let ServerKind::Turn(tr) = srv.kind else { continue };
            let Some(&agent_turn_idx) = turn_indices.get(turn_cursor) else { break };
            turn_cursor += 1;
            if matches!(tr, Transport::Tcp | Transport::Tls) {
                match TcpStream::connect_to(window, &to_app(addr.ip()), addr.port()) {
                    Ok(mut stream) => {
                        let tls_ok = if tr == Transport::Tls {
                            stream.start_tls(window, srv.host.as_bytes(), false)
                        } else {
                            Ok(())
                        };
                        match tls_ok {
                            Ok(()) => {
                                sex_pdx::serial_record!("[web.rtc.turn_stream] peer={} server={} transport={:?} addr={} ok=1", id, agent_turn_idx, tr, addr);
                                self.turn_streams.push(TurnStream { peer: id, server: agent_turn_idx, stream, sent: 0, got: 0 });
                            }
                            Err(e) => {
                                sex_pdx::serial_record!("[web.rtc.turn_stream] peer={} server={} tls=fail error={:?}", id, agent_turn_idx, e);
                                stream.close(window);
                            }
                        }
                    }
                    Err(e) => {
                        sex_pdx::serial_record!("[web.rtc.turn_stream] peer={} server={} connect=fail error={:?}", id, agent_turn_idx, e);
                    }
                }
            }
        }
        self.sockets.push(Socket { peer: id, socket, hosts, sent: 0, unsent: 0, got: 0, dropped: 0 });
    }

    /// Moves everything along. `camera`: a new camera picture to send, if one came;
    /// `mic`: microphone sound since the last tick. Returns the dispatches for pages
    /// (owner, text) and how soon to come back.
    pub fn tick(&mut self, window: &mut Window, camera: Option<&Rc<Image>>, screen: Option<&Rc<Image>>, mic: &[[i16; 2]]) -> (Vec<(u64, String)>, Option<u64>) {
        if self.idle() && self.sockets.is_empty() { return (Vec::new(), None); }
        let now = sex_pdx::get_ticks();
        let want = { let mut r = self.shared.borrow_mut(); r.now = now; r.wants_transport() };
        for id in want { self.bind(window, id); }
        // Datagrams in.
        for k in 0..self.sockets.len() {
            for _ in 0..256 {
                let s = &mut self.sockets[k];
                let (n, from, port) = match s.socket.recv_from(window, &mut self.buf) {
                    Ok(Some(d)) => d,
                    Ok(None) => break,
                    Err(e) => { s.dropped += 1; if s.dropped <= 4 { sex_pdx::serial_record!("[web.rtc.recv] peer={} error={:?}", s.peer, e); } break }
                };
                let from = SocketAddr::new(to_core(&from), port);
                let Some(local) = s.hosts.iter().find(|h| h.is_ipv4() == from.is_ipv4()).copied() else { s.dropped += 1; continue };
                s.got += 1;
                let id = s.peer;
                let mut r = self.shared.borrow_mut();
                r.now = sex_pdx::get_ticks();
                r.receive(id, local, from, &self.buf[..n]);
            }
        }
        // TURN TCP/TLS streams in.
        let mut dead_turns = Vec::new();
        for k in 0..self.turn_streams.len() {
            let mut closed = false;
            for _ in 0..64 {
                let ts = &mut self.turn_streams[k];
                let n = match ts.stream.read(window, &mut self.buf) {
                    Ok(0) => {
                        if ts.stream.is_closed(window).unwrap_or(true) { closed = true; }
                        break;
                    }
                    Ok(n) => n,
                    Err(e) => {
                        sex_pdx::serial_record!("[web.rtc.turn_stream] peer={} server={} read=fail error={:?}", ts.peer, ts.server, e);
                        closed = true;
                        break;
                    }
                };
                ts.got += 1;
                let (peer, server) = (ts.peer, ts.server);
                let mut r = self.shared.borrow_mut();
                r.now = sex_pdx::get_ticks();
                r.receive_stream(peer, server, &self.buf[..n]);
                if r.turn_stream_corrupted(peer, server) {
                    sex_pdx::serial_record!("[web.rtc.turn_stream] peer={} server={} corrupt=1", peer, server);
                    closed = true;
                    break;
                }
            }
            if closed { dead_turns.push(k); }
        }
        for k in dead_turns.into_iter().rev() {
            let ts = self.turn_streams.swap_remove(k);
            sex_pdx::serial_record!("[web.rtc.turn_stream] peer={} server={} closed=1 sent={} got={}", ts.peer, ts.server, ts.sent, ts.got);
            ts.stream.close(window);
        }
        // Real time: after a slow turn only the newest sound is sent. Encoding a backlog
        // would make the next turn slower still (a CI VM fell 7 s behind this way and
        // stopped answering its window, Close included).
        let mic = if mic.len() > MAX_MIC_FRAMES {
            self.mic_dropped += (mic.len() - MAX_MIC_FRAMES) as u64;
            if self.mic_dropped >= 48_000 {
                sex_pdx::serial_record!("[web.rtc.mic.behind] dropped_ms={}", self.mic_dropped / 48);
                self.mic_dropped = 0;
            }
            &mic[mic.len() - MAX_MIC_FRAMES..]
        } else { mic };
        if !mic.is_empty() {
            let mut dsp = self.dsp.borrow_mut();
            let mut mic_buf = core::mem::take(&mut self.mic_buf);
            dsp.process_mic(mic, &mut mic_buf);
            self.mic_buf = mic_buf;
        } else {
            self.mic_buf.clear();
        }
        {
            let mut r = self.shared.borrow_mut();
            r.now = sex_pdx::get_ticks();
            r.handle_timeout();
            if let Some(pic) = camera { r.send_picture("camera", &pic.pixels, pic.width, pic.height); }
            if let Some(pic) = screen { r.send_picture("screen", &pic.pixels, pic.width, pic.height); }
            if !self.mic_buf.is_empty() { r.send_sound("mic", &self.mic_buf); }
        }
        self.flush(window);
        self.receive_frames(now);
        self.drain_audio_jitter(now);
        let held_due = self.release_video(now);
        self.play();
        if self.remotes.is_empty() { self.call_since = None; } else {
            let since = *self.call_since.get_or_insert(now);
            if now >= self.call_logged + CALL_LOG_MS {
                if self.call_logged != 0 { self.log_call((now - since) / 1000); }
                self.call_logged = now;
            }
        }
        // Closed peers with nothing left to send let their sockets go.
        let gone = self.shared.borrow_mut().take_closed();
        for id in gone {
            self.shared.borrow_mut().remove(id);
            while let Some(i) = self.sockets.iter().position(|s| s.peer == id) { let s = self.sockets.swap_remove(i); s.socket.close(window); }
            while let Some(i) = self.turn_streams.iter().position(|s| s.peer == id) { let s = self.turn_streams.swap_remove(i); s.stream.close(window); }
            let prefix = alloc::format!("rtc:{id}:");
            self.remotes.retain(|r| !r.key.starts_with(&prefix));
            self.pictures.retain(|p| !p.0.starts_with(&prefix));
            sex_pdx::serial_record!("[web.rtc.closed] peer={}", id);
        }
        if now >= self.logged + 2000 {
            self.logged = now;
            let r = self.shared.borrow();
            for e in &r.peers {
                let p = &e.peer;
                let v = |send: bool| p.transceivers.iter().filter(|t| t.kind == sex_rtc::Kind::Video).map(|t| if send { t.sent.bytes } else { t.received.bytes }).sum::<u64>();
                sex_pdx::serial_record!("[web.rtc.stats] peer={} connection={} ice={} sent={} received={} video_sent={} video_received={} target={}",
                    e.id, p.connection, p.ice_state, p.bytes_sent, p.bytes_received, v(true), v(false), p.bwe.target_bps());
                let (locals, remotes, pairs) = p.ice_counts().unwrap_or((0, 0, [0; 4]));
                let (dg_out, dg_unsent, dg_in, dg_dropped) = self.sockets.iter().filter(|s| s.peer == e.id).fold((0, 0, 0, 0), |a, s| (a.0 + s.sent, a.1 + s.unsent, a.2 + s.got, a.3 + s.dropped));
                sex_pdx::serial_record!("[web.rtc.ice] peer={} locals={} remotes={} waiting={} checking={} succeeded={} failed={} datagrams_out={} unsent={} in={} dropped={} last={}",
                    e.id, locals, remotes, pairs[0], pairs[1], pairs[2], pairs[3], dg_out, dg_unsent, dg_in, dg_dropped, p.log.last().map_or("-", |l| l.as_str()));
            }
        }
        let mut r = self.shared.borrow_mut();
        r.collect();
        let events = core::mem::take(&mut r.events);
        for (_, e) in &events {
            if e.contains("\tconnection\t") || e.contains("\tice\t") || e.contains("\tunmute\t") { sex_pdx::serial_record!("[web.rtc.event] {}", e.replace('\t', " ")); }
        }
        let mut next = r.poll_timeout().map(|t| t.saturating_sub(sex_pdx::get_ticks()).clamp(1, 20)).or(if r.peers.is_empty() { None } else { Some(20) });
        // A picture waiting for its sound wakes the browser when it is due.
        if let Some(due) = held_due { let d = due.saturating_sub(sex_pdx::get_ticks()).clamp(1, 20); next = Some(next.map_or(d, |n| n.min(d))); }
        (events, next)
    }

    fn flush(&mut self, window: &mut Window) {
        let ids: Vec<u32> = self.shared.borrow().peers.iter().map(|e| e.id).collect();
        for id in ids {
            loop {
                let t = self.shared.borrow_mut().peer(id).and_then(|p| p.poll_transmit());
                let Some((route, data)) = t else { break };
                match route {
                    sex_ice::Route::Udp { to, .. } => {
                        if let Some(s) = self.sockets.iter_mut().find(|s| s.peer == id) {
                            match s.socket.send_to(window, &data, &to_app(to.ip()), to.port()) {
                                Ok(true) => s.sent += 1,
                                r => { s.unsent += 1; if s.unsent <= 4 { sex_pdx::serial_record!("[web.rtc.unsent] peer={} to={} bytes={} result={:?}", id, to, data.len(), r); } }
                            }
                        }
                    }
                    sex_ice::Route::Stream { server } => {
                        if let Some(pos) = self.turn_streams.iter().position(|s| s.peer == id && s.server == server) {
                            let res = self.turn_streams[pos].stream.write_all(window, &data);
                            match res {
                                Ok(()) => self.turn_streams[pos].sent += 1,
                                Err(e) => {
                                    let ts = self.turn_streams.swap_remove(pos);
                                    sex_pdx::serial_record!("[web.rtc.turn_unsent] peer={} server={} bytes={} err={:?}", id, server, data.len(), e);
                                    ts.stream.close(window);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn receive_frames(&mut self, now_ms: u64) {
        loop {
            let f = self.shared.borrow_mut().poll_frame();
            let Some((_, key, f)) = f else { break };
            let i = match self.remotes.iter().position(|r| r.key == key && r.codec == f.codec) {
                Some(i) => i,
                None => {
                    self.remotes.retain(|r| r.key != key);
                    let decoder = match f.codec {
                        Codec::Pcmu => Decoder::Ulaw,
                        Codec::Pcma => Decoder::Alaw,
                        c => {
                            let mc = match c { Codec::Vp8 => sex_media::frames::Codec::Vp8, Codec::Vp9 => sex_media::frames::Codec::Vp9, Codec::H264 => sex_media::frames::Codec::H264, _ => sex_media::frames::Codec::Opus };
                            match sex_media::frames::FrameDecoder::new(mc) {
                                Ok(d) => Decoder::Media(d),
                                Err(e) => { sex_pdx::serial_record!("[web.rtc.decoder] key={} codec={:?} ok=0 error={}", key, c, e.0); Decoder::None }
                            }
                        }
                    };
                    let jitter = f.codec.is_audio().then(|| AdaptiveJitterBuffer::new(JitterBufferConfig::default()));
                    self.remotes.push(Remote { key: key.clone(), codec: f.codec, decoder, jitter, jitter_next_ms: now_ms, pixels: Vec::new(), frames: 0, errors: 0,
                        held: VecDeque::new(), sync: LipSync::new(), ts_by_seq: VecDeque::new(), played: None, frames_logged: 0 });
                    self.remotes.len() - 1
                }
            };
            let r = &mut self.remotes[i];
            if !f.codec.is_audio() {
                r.held.push_back((f, now_ms));
                continue;
            }
            if r.ts_by_seq.len() >= 256 { r.ts_by_seq.pop_front(); }
            r.ts_by_seq.push_back((f.seq, f.timestamp));
            match &mut r.decoder {
                Decoder::Media(_) if !f.codec.is_audio() => unreachable!(),
                Decoder::Media(d) => {
                    let mut pcm = Vec::new();
                    if d.sound(&f.data, &mut pcm).is_ok() && !pcm.is_empty() {
                        r.frames += 1;
                        // Same line as G.711 below: the WebRTC gate waits for the first packet.
                        if r.frames == 1 || r.frames.is_power_of_two() && r.frames >= 64 { sex_pdx::serial_record!("[web.rtc.sound] key={} packets={}", key, r.frames); }
                        if let Some(jb) = r.jitter.as_mut() {
                            let mono: Vec<f32> = pcm.iter().map(|&[l, rw]| ((l as f32) + (rw as f32)) * 0.5 / 32768.0).collect();
                            let _ = jb.push(AudioPacket { seq: f.seq, timestamp: f.timestamp, arrival_ms: now_ms as f64, samples: mono });
                        } else if self.audible.contains(&key) {
                            mix(&mut self.sound_out, &pcm);
                        }
                    }
                }
                Decoder::Ulaw | Decoder::Alaw => {
                    let u = matches!(r.decoder, Decoder::Ulaw);
                    let s: Vec<i16> = f.data.iter().map(|&b| if u { sex_rtc::g711::ulaw_decode(b) } else { sex_rtc::g711::alaw_decode(b) }).collect();
                    let mut pcm = Vec::new();
                    let mut last = 0;
                    sex_rtc::g711::upsample(&s, &mut last, &mut pcm);
                    r.frames += 1;
                    if r.frames == 1 || r.frames.is_power_of_two() && r.frames >= 64 { sex_pdx::serial_record!("[web.rtc.sound] key={} packets={}", key, r.frames); }
                    if let Some(jb) = r.jitter.as_mut() {
                        let mono: Vec<f32> = pcm.iter().map(|&[l, rw]| ((l as f32) + (rw as f32)) * 0.5 / 32768.0).collect();
                        let _ = jb.push(AudioPacket { seq: f.seq, timestamp: f.timestamp, arrival_ms: now_ms as f64, samples: mono });
                    } else if self.audible.contains(&key) {
                        mix(&mut self.sound_out, &pcm);
                    }
                }
                Decoder::None => {}
            }
        }
    }

    /// Drains 20 ms playout frames (or PLC) from each audible audio track's AdaptiveJitterBuffer.
    fn drain_audio_jitter(&mut self, now_ms: u64) {
        for r in &mut self.remotes {
            let Some(jb) = r.jitter.as_mut() else { continue };
            while now_ms >= r.jitter_next_ms {
                if jb.buffered_packets() == 0 && !self.audible.contains(&r.key) {
                    r.jitter_next_ms = now_ms + 20;
                    break;
                }
                let frame = jb.pop_frame();
                r.jitter_next_ms = r.jitter_next_ms.saturating_add(20);
                if now_ms.saturating_sub(r.jitter_next_ms) > 200 {
                    r.jitter_next_ms = now_ms + 20;
                }
                if matches!(frame, PlayoutFrame::Audio(_)) {
                    if let Some(seq) = jb.last_played_seq() {
                        if let Some(&(_, ts)) = r.ts_by_seq.iter().rev().find(|x| x.0 == seq) { r.played = Some((ts, now_ms)); }
                    }
                }
                match frame {
                    PlayoutFrame::Audio(s) | PlayoutFrame::PlcConcealed(s) => {
                        if self.audible.contains(&r.key) {
                            let stereo: Vec<[i16; 2]> = s.iter().map(|&v| { let q = (v.clamp(-1.0, 1.0) * 32767.0) as i16; [q, q] }).collect();
                            mix(&mut self.sound_out, &stereo);
                        }
                    }
                    PlayoutFrame::Silence(_) => {
                        if jb.buffered_packets() == 0 {
                            r.jitter_next_ms = now_ms + 20;
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Shows the pictures whose sound has come (or that waited long enough), decoding
    /// them in order. Returns the soonest local time a held picture is due, if any.
    fn release_video(&mut self, now_ms: u64) -> Option<u64> {
        let mut soonest: Option<u64> = None;
        for i in 0..self.remotes.len() {
            if self.remotes[i].codec.is_audio() || self.remotes[i].held.is_empty() { continue; }
            // The clocks from the sender's reports, and the sound playing on the paired track.
            let clocks = self.shared.borrow().sync_clocks(&self.remotes[i].key);
            if let Some((v, audio)) = clocks {
                let played = audio.as_ref().and_then(|(k, _)| self.remotes.iter().find(|r| &r.key == k)).and_then(|r| r.played);
                let r = &mut self.remotes[i];
                r.sync.video = v;
                r.sync.audio = audio.and_then(|a| a.1);
                if let Some((ts, at)) = played { r.sync.sound_played(ts, at); }
            }
            loop {
                let r = &mut self.remotes[i];
                let Some((f, since)) = r.held.front() else { break };
                let due = if r.held.len() > MAX_HELD { Due::Show { skew_ms: None } } else { r.sync.due(f.timestamp, *since, now_ms) };
                match due {
                    Due::Hold { until } => { soonest = Some(soonest.map_or(until, |s| s.min(until))); break }
                    Due::Show { skew_ms } => {
                        let (f, since) = r.held.pop_front().unwrap();
                        r.sync.shown(skew_ms, now_ms > since);
                        self.decode_picture(i, f);
                    }
                }
            }
        }
        soonest
    }

    fn decode_picture(&mut self, i: usize, f: Received) {
        let r = &mut self.remotes[i];
        let key = r.key.clone();
        let Decoder::Media(d) = &mut r.decoder else { return };
        match d.picture(&f.data, &mut r.pixels, MAX_W, MAX_H) {
        Ok(Some(p)) => {
            r.frames += 1;
            let img = Rc::new(Image { width: p.shown_w, height: p.shown_h, pixels: core::mem::take(&mut r.pixels) });
            if r.frames <= 3 || r.frames.is_power_of_two() { sex_pdx::serial_record!("[web.rtc.frame] key={} n={} w={} h={} key_frame={}", key, r.frames, p.width, p.height, f.keyframe as u8); }
            self.shared.borrow_mut().decoded(&key, p.width as u32, p.height as u32);
            match self.pictures.iter_mut().find(|x| x.0 == key) {
                Some(x) => { x.1 = img; x.2 = x.2.wrapping_add(1); }
                None => self.pictures.push((key.clone(), img, 1)),
            }
        }
        Ok(None) => {}
        Err(_) => {
            r.errors += 1;
            let mut s = self.shared.borrow_mut();
            s.now = sex_pdx::get_ticks();
            s.request_keyframe(&key);
        }
        }
    }

    /// One `[web.call]` line per remote picture (frame rate, lip sync) and one
    /// `[web.call.sound]` per remote sound track (jitter buffer), every CALL_LOG_MS.
    fn log_call(&mut self, secs: u64) {
        for r in &mut self.remotes {
            let frames = r.frames.wrapping_sub(core::mem::replace(&mut r.frames_logged, r.frames));
            let fps10 = frames as u64 * 10_000 / CALL_LOG_MS; // tenths of a frame per second
            if let Some(jb) = r.jitter.as_ref() {
                let st = jb.stats();
                sex_pdx::serial_record!("[web.call.sound] key={} t={}s packets={} played={} concealed={} late={} jitter_ms={} delay_ms={}",
                    r.key, secs, frames, st.packets_played, st.plc_frames_emitted, st.late_packets_discarded, jb.jitter_ms() as u32, jb.target_delay_ms() as u32);
                continue;
            }
            let w = r.sync.take_window();
            let drift = r.sync.drift_ms();
            let sync = if w.measured == 0 { "unmeasured" } else if w.in_sync() { "ok" } else { "off" };
            sex_pdx::serial_record!("[web.call] key={} t={}s fps={}.{} shown={} waited={} measured={} skew_p50_ms={} skew_p95_ms={} skew_max_ms={} drift_ms={} noticeable={} errors={} sync={}",
                r.key, secs, fps10 / 10, fps10 % 10, w.shown, w.held, w.measured, w.p50_ms, w.p95_abs_ms, w.max_abs_ms, drift, w.noticeable, r.errors, sync);
        }
    }

    /// Remote sound to the speakers, when the page shows (and has not muted) it.
    fn play(&mut self) {
        if self.sound_out.is_empty() { return; }
        if self.speaker.is_none() { self.speaker = sex_app::sound::Sound::open(); }
        let out = core::mem::take(&mut self.sound_out);
        if let Some(s) = self.speaker.as_mut() {
            let room = s.room().min(out.len());
            if room > 0 {
                self.dsp.borrow_mut().push_far_end(&out[..room]);
                s.write(&out[..room]);
            }
            s.kick();
        }
    }

    /// The remote picture `key` shows now, if one came: (picture, seq).
    pub fn picture(&self, key: &str) -> Option<(Rc<Image>, u32)> {
        self.pictures.iter().find(|p| p.0 == key).map(|p| (p.1.clone(), p.2))
    }
}

/// Adds `pcm` into `out`, sample by sample from the start.
fn mix(out: &mut Vec<[i16; 2]>, pcm: &[[i16; 2]]) {
    if out.len() < pcm.len() { out.resize(pcm.len(), [0; 2]); }
    for (o, p) in out.iter_mut().zip(pcm) {
        o[0] = o[0].saturating_add(p[0]);
        o[1] = o[1].saturating_add(p[1]);
    }
}
