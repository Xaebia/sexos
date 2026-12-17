// SPDX-License-Identifier: GPL-3.0-only
//! Lurk: a remote desktop viewer for SexOS.
//!
//! Primary native fast path (no legacy VNC/RFB/DES):
//! - `run +net lurk sxrd://HOST[:PORT]` (default port `7178`, delta-XOR+RLE `SXRD` + 24-byte `SXIN`)
//! - `run +net lurk x9://HOST[:PORT]` (default port `7178`, `SXP9`-multiplexed `SXRD`/`SXIN`)
//! - `run +net lurk HOST[:PORT]` (defaults to `SXRD`/`X9` on port `7178`; activates legacy RFB
//!   compatibility only if the peer greets with `RFB `)
//!
//! Explicit legacy VNC/RFB 3.8 fallback:
//! - `run +net lurk --rfb HOST[:PORT] [PASSWORD]`
//! - `run +net lurk rfb://HOST[:PORT] [PASSWORD]`
//! - `HOST:N` with N under 100 is display N (port `5900 + N`); no port is `5900`.
//!
//! VNC Authentication is DES-based and weak; prefer native `sxrd://` / `x9://` over
//! X9/Tether for SexOS peers and reserve `--rfb` / `rfb://` for legacy VNC hosts.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec::Vec;
use sex_app::net::{self, TcpStream};
use sex_app::{files, Event, Window};
use sex_pdx::app_key::{us_char, Key, KEY_TEXT};
use sex_pdx::app_pointer::{Kind, Pointer};
use sex_rfb::client::{Client as RfbClient, Event as RfbEvent};
use sex_rfb::sxrd::{SxrdClient, SxrdError, SxrdEvent, SxrdFraming};
use sex_rfb::target::{parse_args, Target, Transport};
use sex_rfb::{keysym, Framebuffer, Rect};

const BACK: u32 = 0x0010_1418;
const USAGE: &str =
    "Usage: run +net lurk [sxrd://|x9://]HOST[:PORT] | --rfb|rfb://HOST[:PORT] [PASSWORD]";

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[lurk.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn text(b: &[u8]) -> &str {
    core::str::from_utf8(b).unwrap_or("?")
}

fn transport_name(t: Transport) -> &'static str {
    match t {
        Transport::Sxrd(SxrdFraming::Raw) => "sxrd",
        Transport::Sxrd(SxrdFraming::Sxp9) => "x9",
        Transport::SxrdPrimary => "sxrd-primary",
        Transport::Rfb => "rfb",
    }
}

fn framing_name(f: SxrdFraming) -> &'static str {
    match f {
        SxrdFraming::Raw => "raw",
        SxrdFraming::Sxp9 => "sxp9",
    }
}

/// Where the remote screen sits in the window: offset and scaled size.
#[derive(Clone, Copy, Default)]
struct Fit {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// Draws the remote screen fitted (aspect kept) into the window's pixels.
fn draw(window: &mut Window, fb: &Framebuffer, xmap: &mut Vec<usize>) -> Fit {
    let out = window.pixels();
    let (mut aw, mut ah) = window.size();
    aw = aw.max(1);
    ah = ah.max(1).min(out.len() / aw);
    if fb.width == 0 || fb.height == 0 {
        out[..aw * ah].fill(BACK);
        window.show_pixels(aw, ah);
        return Fit::default();
    }
    let (w, h) = if fb.width * ah > fb.height * aw {
        (aw, (fb.height * aw / fb.width).max(1))
    } else {
        ((fb.width * ah / fb.height).max(1), ah)
    };
    let fit = Fit {
        x: (aw - w) / 2,
        y: (ah - h) / 2,
        w,
        h,
    };
    xmap.clear();
    xmap.extend((0..w).map(|x| x * fb.width / w));
    for row in 0..ah {
        let line = &mut out[row * aw..row * aw + aw];
        if row < fit.y || row >= fit.y + h {
            line.fill(BACK);
            continue;
        }
        let src = &fb.pixels[(row - fit.y) * fb.height / h * fb.width..][..fb.width];
        line[..fit.x].fill(BACK);
        for (d, &sx) in line[fit.x..fit.x + w].iter_mut().zip(xmap.iter()) {
            *d = src[sx];
        }
        line[fit.x + w..].fill(BACK);
    }
    window.show_pixels(aw, ah);
    fit
}

/// The remote position under a window position.
fn remote(fit: Fit, fb: &Framebuffer, p: &Pointer) -> (u16, u16) {
    if fit.w == 0 || fit.h == 0 {
        return (0, 0);
    }
    let x =
        (p.x as isize - fit.x as isize).clamp(0, fit.w as isize - 1) as usize * fb.width / fit.w;
    let y =
        (p.y as isize - fit.y as isize).clamp(0, fit.h as isize - 1) as usize * fb.height / fit.h;
    (x as u16, y as u16)
}

/// SexOS buttons (bit 0 left, 1 right, 2 middle) as RFB's (0 left, 1 middle, 2 right).
fn rfb_buttons(b: u8) -> u8 {
    (b & 1) | ((b & 4) >> 1) | ((b & 2) << 1)
}

fn rfb_key(client: &mut RfbClient, k: Key) {
    // Control letters type nothing; the US letter under the key is what the remote wants.
    let typed = k.char().or_else(|| {
        if k.control {
            us_char(Key {
                control: false,
                ..k
            })
            .map(|b| b as char)
        } else {
            None
        }
    });
    let Some(sym) = keysym::from_key(k.code, typed) else {
        return;
    };
    client.tap(sym, k.control);
    sex_pdx::serial_record!("[lurk.key] keysym=0x{:x} control={}", sym, k.control as u8);
}

fn rfb_pointer(client: &mut RfbClient, fit: Fit, p: Pointer) {
    let (x, y) = remote(fit, &client.fb, &p);
    let held = rfb_buttons(p.buttons);
    match p.kind {
        Kind::Wheel { steps } => {
            let bit = if steps > 0 { 8 } else { 16 };
            for _ in 0..steps.unsigned_abs() {
                client.pointer(held | bit, x, y);
                client.pointer(held, x, y);
            }
        }
        Kind::Leave => {}
        _ => client.pointer(held, x, y),
    }
}

fn sxin_timestamp_us() -> u64 {
    sex_pdx::get_ticks().saturating_mul(1000)
}

fn sxin_modifiers(k: Key) -> u16 {
    (k.shift as u16)
        | ((k.control as u16) << 1)
        | ((k.alt as u16) << 2)
        | ((k.keypad as u16) << 3)
}

fn sxin_key_down(client: &mut SxrdClient, k: Key) {
    let ts = sxin_timestamp_us();
    if k.code == KEY_TEXT {
        if let Some(ch) = k.char() {
            let mut utf8 = [0u8; 4];
            let s = ch.encode_utf8(&mut utf8);
            let _ = client.text_utf8(ts, s);
            sex_pdx::serial_record!("[lurk.key] protocol=sxin text_bytes={}", s.len());
        }
        return;
    }
    let mods = sxin_modifiers(k);
    client.key_down(ts, k.code as u32, mods, false);
    sex_pdx::serial_record!(
        "[lurk.key] protocol=sxin code=0x{:x} mods=0x{:x} down=1",
        k.code,
        mods
    );
}

fn sxin_key_up(client: &mut SxrdClient, k: Key) {
    if k.code == KEY_TEXT {
        return;
    }
    let ts = sxin_timestamp_us();
    let mods = sxin_modifiers(k);
    client.key_up(ts, k.code as u32, mods);
    sex_pdx::serial_record!(
        "[lurk.key] protocol=sxin code=0x{:x} mods=0x{:x} down=0",
        k.code,
        mods
    );
}

fn sxin_pointer(client: &mut SxrdClient, fit: Fit, p: Pointer) {
    let ts = sxin_timestamp_us();
    let (x, y) = remote(fit, &client.fb, &p);
    match p.kind {
        Kind::Move => client.pointer_move(ts, x as i32, y as i32, p.buttons),
        Kind::Down { button } => client.pointer_button(ts, x as i32, y as i32, button, true),
        Kind::Up { button } => client.pointer_button(ts, x as i32, y as i32, button, false),
        Kind::Wheel { steps } => client.pointer_scroll(ts, 0, steps as i16),
        Kind::Leave => {}
    }
}

/// Shows why Lurk stopped and waits for the window to close.
fn stop(window: &mut Window, why: &str) -> ! {
    sex_pdx::serial_record!("[lurk.failed] {}", why);
    let mut s = alloc::string::String::from("Lurk. F11 closes.\n\n");
    s.push_str(why);
    window.show(s.as_bytes());
    loop {
        if let Event::Close = window.next() {
            window_close()
        }
    }
}

fn run_sxrd(
    window: &mut Window,
    mut stream: TcpStream,
    framing: SxrdFraming,
    initial: &[u8],
) -> Result<(), &'static str> {
    let mut client = SxrdClient::new(framing);
    if !initial.is_empty() {
        client.feed(initial);
    }
    let mut buf = alloc::vec![0u8; 32 * 1024];
    let mut xmap = Vec::new();
    let (mut fit, mut dirty, mut shown) = (Fit::default(), false, 0u64);
    loop {
        let mut busy = false;
        for _ in 0..64 {
            let n = stream
                .read(window, &mut buf)
                .map_err(|e| text(net::message(e)))?;
            if n == 0 {
                break;
            }
            client.feed(&buf[..n]);
            busy = true;
        }
        loop {
            let event = match client.next_event() {
                Ok(Some(e)) => e,
                Ok(None) => break,
                Err(e) => {
                    sex_pdx::serial_record!("[lurk.protocol] sxrd={:?}", e);
                    return Err(match e {
                        SxrdError::UnexpectedLegacyRfb => {
                            "Peer speaks legacy RFB/VNC; retry with --rfb or rfb://"
                        }
                        SxrdError::TooLarge => "Remote SXRD screen exceeds 4096x4096.",
                        SxrdError::ChecksumMismatch => "Corrupt SXP9/SXRD checksum from peer.",
                        SxrdError::DeltaWithoutKeyframe => {
                            "Peer sent delta-XOR frame before an initial keyframe."
                        }
                        _ => "The peer broke the SXRD protocol.",
                    });
                }
            };
            match event {
                SxrdEvent::Connected { width, height } => {
                    sex_pdx::serial_record!(
                        "[lurk.connected] protocol=sxrd framing={} size={}x{}",
                        framing_name(client.framing),
                        width,
                        height
                    );
                    dirty = true;
                }
                SxrdEvent::Resized { width, height } => {
                    sex_pdx::serial_record!("[lurk.resized] size={}x{}", width, height);
                    dirty = true;
                }
                SxrdEvent::Frame {
                    frame_seq,
                    keyframe,
                    dirty_tiles,
                    area,
                    ..
                } => {
                    let n = client.updates;
                    if n <= 5 || n % 100 == 0 {
                        let a = area.unwrap_or(Rect {
                            x: 0,
                            y: 0,
                            w: 0,
                            h: 0,
                        });
                        sex_pdx::serial_record!(
                            "[lurk.frame] protocol=sxrd updates={} seq={} keyframe={} tiles={} area={},{},{}x{}",
                            n,
                            frame_seq,
                            keyframe as u8,
                            dirty_tiles,
                            a.x,
                            a.y,
                            a.w,
                            a.h
                        );
                    }
                    dirty |= area.is_some();
                }
            }
        }
        while let Some(event) = window.poll() {
            busy = true;
            match event {
                Event::Close => {
                    sex_pdx::serial_record!(
                        "[lurk.closed] protocol=sxrd updates={}",
                        client.updates
                    );
                    stream.close(window);
                    window_close()
                }
                Event::Resize { .. } => dirty = true,
                Event::Key(k) if client.connected() => sxin_key_down(&mut client, k),
                Event::KeyUp(k) if client.connected() => sxin_key_up(&mut client, k),
                Event::Pointer(p) if client.connected() => sxin_pointer(&mut client, fit, p),
                _ => {}
            }
        }
        let out = client.take_output();
        if !out.is_empty() {
            stream
                .write_all(window, &out)
                .map_err(|e| text(net::message(e)))?;
        }
        if dirty && client.connected() {
            fit = draw(window, &client.fb, &mut xmap);
            dirty = false;
            shown += 1;
            if shown <= 3 {
                sex_pdx::serial_record!(
                    "[lurk.shown] n={} fit={}x{} at={},{} window={}x{}",
                    shown,
                    fit.w,
                    fit.h,
                    fit.x,
                    fit.y,
                    window.size().0,
                    window.size().1
                );
            }
        }
        if !busy {
            if stream.is_closed(window).unwrap_or(true) {
                return Err("The peer closed the SXRD connection.");
            }
            let _ = sex_pdx::sys_wait_self_ticks(2);
        }
    }
}

fn run_rfb(
    window: &mut Window,
    mut stream: TcpStream,
    password: Option<&[u8]>,
    initial: &[u8],
) -> Result<(), &'static str> {
    let mut client = RfbClient::new(password);
    if !initial.is_empty() {
        client.feed(initial);
    }
    let mut buf = alloc::vec![0u8; 32 * 1024];
    let mut xmap = Vec::new();
    let (mut fit, mut dirty, mut shown) = (Fit::default(), false, 0u64);
    loop {
        let mut busy = false;
        for _ in 0..64 {
            let n = stream
                .read(window, &mut buf)
                .map_err(|e| text(net::message(e)))?;
            if n == 0 {
                break;
            }
            client.feed(&buf[..n]);
            busy = true;
        }
        loop {
            let event = match client.next_event() {
                Ok(Some(e)) => e,
                Ok(None) => break,
                Err(e) => {
                    sex_pdx::serial_record!("[lurk.protocol] {:?}", e);
                    return Err(match e {
                        sex_rfb::Error::NeedPassword => {
                            "The server wants a password: lurk --rfb HOST:PORT PASSWORD"
                        }
                        sex_rfb::Error::AuthFailed(_) => "The server refused the password.",
                        sex_rfb::Error::Refused(_) => "The server refused the connection.",
                        sex_rfb::Error::NoSecurity => {
                            "The server wants a kind of security Lurk doesn't know yet."
                        }
                        _ => "The server broke the RFB protocol.",
                    });
                }
            };
            match event {
                RfbEvent::Connected => {
                    sex_pdx::serial_record!(
                        "[lurk.connected] name={} size={}x{} version=3.{} security={}",
                        text(&client.name),
                        client.fb.width,
                        client.fb.height,
                        client.minor,
                        client.security
                    );
                    dirty = true;
                }
                RfbEvent::Updated { area, rects } => {
                    let n = client.updates;
                    if n <= 5 || n % 100 == 0 {
                        let a = area.unwrap_or(Rect {
                            x: 0,
                            y: 0,
                            w: 0,
                            h: 0,
                        });
                        sex_pdx::serial_record!(
                            "[lurk.frame] updates={} rects={} area={},{},{}x{}",
                            n,
                            rects,
                            a.x,
                            a.y,
                            a.w,
                            a.h
                        );
                    }
                    dirty |= area.is_some();
                    client.request_update(true);
                }
                RfbEvent::Resized { width, height } => {
                    sex_pdx::serial_record!("[lurk.resized] size={}x{}", width, height);
                    dirty = true;
                }
                RfbEvent::Bell => sex_pdx::serial_record!("[lurk.bell]"),
                RfbEvent::CutText(t) => sex_pdx::serial_record!("[lurk.cut] bytes={}", t.len()),
                RfbEvent::Cursor => {}
            }
        }
        while let Some(event) = window.poll() {
            busy = true;
            match event {
                Event::Close => {
                    sex_pdx::serial_record!("[lurk.closed] updates={}", client.updates);
                    stream.close(window);
                    window_close()
                }
                Event::Resize { .. } => dirty = true,
                Event::Key(k) if client.connected() => rfb_key(&mut client, k),
                Event::Pointer(p) if client.connected() => rfb_pointer(&mut client, fit, p),
                _ => {}
            }
        }
        let out = client.take_output();
        if !out.is_empty() {
            stream
                .write_all(window, &out)
                .map_err(|e| text(net::message(e)))?;
        }
        if dirty && client.connected() {
            fit = draw(window, &client.fb, &mut xmap);
            dirty = false;
            shown += 1;
            if shown <= 3 {
                sex_pdx::serial_record!(
                    "[lurk.shown] n={} fit={}x{} at={},{} window={}x{}",
                    shown,
                    fit.w,
                    fit.h,
                    fit.x,
                    fit.y,
                    window.size().0,
                    window.size().1
                );
            }
        }
        if !busy {
            if stream.is_closed(window).unwrap_or(true) {
                return Err("The server closed the connection.");
            }
            let _ = sex_pdx::sys_wait_self_ticks(2);
        }
    }
}

/// Peeks the first 4 bytes of a bare `HOST[:PORT]` connection so native `SXRD`/`SXP9`
/// peers run on the zero-VNC fast path while legacy RFB servers greeting with `RFB `
/// still fall back cleanly.
fn run_sxrd_primary(
    window: &mut Window,
    mut stream: TcpStream,
    password: Option<&[u8]>,
) -> Result<(), &'static str> {
    let mut initial = Vec::new();
    let mut chunk = [0u8; 4096];
    while initial.len() < 4 {
        let n = stream
            .read(window, &mut chunk)
            .map_err(|e| text(net::message(e)))?;
        if n > 0 {
            initial.extend_from_slice(&chunk[..n]);
            continue;
        }
        while let Some(event) = window.poll() {
            if let Event::Close = event {
                stream.close(window);
                window_close()
            }
        }
        if stream.is_closed(window).unwrap_or(true) {
            return Err("The peer closed the connection before sending a header.");
        }
        let _ = sex_pdx::sys_wait_self_ticks(2);
    }

    if &initial[..4] == b"RFB " {
        sex_pdx::serial_record!("[lurk.fallback] protocol=rfb");
        run_rfb(window, stream, password, &initial)
    } else {
        let framing = if &initial[..4] == b"SXP9" {
            SxrdFraming::Sxp9
        } else {
            SxrdFraming::Raw
        };
        run_sxrd(window, stream, framing, &initial)
    }
}

fn run(window: &mut Window, target: Target<'_>) -> Result<(), &'static str> {
    // An address skips the name lookup, which is what waits for the network; a run
    // started right after boot would ask for a connection before the DHCP lease and
    // be refused. So wait for the network first (thirty seconds at most).
    let failed = |stage: &str, e: net::Error| {
        sex_pdx::serial_record!("[lurk.net] stage={} error={:?}", stage, e);
        text(net::message(e))
    };
    net::up(window).map_err(|e| failed("up", e))?;
    let stream = TcpStream::connect(window, target.host, target.port)
        .map_err(|e| failed("connect", e))?;
    sex_pdx::serial_record!(
        "[lurk.tcp] transport={} host={} port={}",
        transport_name(target.transport),
        text(target.host),
        target.port
    );
    match target.transport {
        Transport::Sxrd(framing) => run_sxrd(window, stream, framing, &[]),
        Transport::SxrdPrimary => run_sxrd_primary(window, stream, target.password),
        Transport::Rfb => run_rfb(window, stream, target.password, &[]),
    }
}

fn window_close() -> ! {
    sex_pdx::task_finish(0)
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let mut window = Window::open();
    window.title(b"Lurk");
    let mut args = [0u8; sex_pdx::fs::ARGS_MAX];
    let args = files::args(&mut window, &mut args).to_vec();
    let Some(target) = parse_args(&args) else {
        stop(&mut window, USAGE)
    };
    let mut s = alloc::string::String::from("Lurk (");
    s.push_str(transport_name(target.transport));
    s.push_str("). Connecting to ");
    s.push_str(text(target.host));
    window.show(s.as_bytes());
    sex_pdx::serial_record!(
        "[lurk.start] transport={} host={} port={} password={}",
        transport_name(target.transport),
        text(target.host),
        target.port,
        target.password.is_some() as u8
    );
    match run(&mut window, target) {
        Ok(()) => window.close(),
        Err(why) => stop(&mut window, why),
    }
}
