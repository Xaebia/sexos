// SPDX-License-Identifier: GPL-3.0-only
//! Video and sound for pages: the engine's media host, on the player Stream Tube uses
//! (its own source, taken in as it is: pieces fetched by range ahead of the decoder,
//! sex-media's FFmpeg inside this program, sound to the program's sound ring, the sound
//! card's clock pacing the pictures). The engine asks; nothing here waits.
//!
//! The engine calls in (`open`, `play`, `seek`, ...) from inside calls this program
//! makes to it, on the same thread; [`Media::step`] moves every open stream on, from
//! the window's loop.
use crate::player::{Playback, Update};
use core::ffi::{c_char, c_int, c_void, CStr};
use sex_app::Window;
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct sexos_web_media_state {
    ready: c_int, failed: c_int, ended: c_int, has_video: c_int, has_audio: c_int, width: c_int, height: c_int,
    duration: f64, time: f64, buffered: f64, frame: u64,
}

#[repr(C)]
pub struct sexos_web_media_host {
    context: *mut c_void,
    open: Option<extern "C" fn(*mut c_void, *const c_char, *const c_char) -> u64>,
    close: Option<extern "C" fn(*mut c_void, u64)>,
    play: Option<extern "C" fn(*mut c_void, u64, c_int)>,
    seek: Option<extern "C" fn(*mut c_void, u64, f64)>,
    volume: Option<extern "C" fn(*mut c_void, u64, f32, c_int)>,
    rate: Option<extern "C" fn(*mut c_void, u64, f64)>,
    state: Option<extern "C" fn(*mut c_void, u64, *mut sexos_web_media_state)>,
    frame: Option<extern "C" fn(*mut c_void, u64, *mut u8, c_int, c_int, c_int) -> c_int>,
}
unsafe extern "C" { fn sexos_web_set_media(host: *const sexos_web_media_host); }

/// Streams open at once; a page that asks for more is told the next cannot play.
const MAX_STREAMS: usize = 8;

/// `asked` counts the engine's play and pause calls: the first dozen go to the log.
struct Stream { playback: Playback, state: sexos_web_media_state, wants_play: bool, asked: u32, rests: bool }

pub struct Media { window: *mut Window, streams: HashMap<u64, Stream>, next: u64, pub opened: u64, pub failed: u64 }

fn media<'a>(context: *mut c_void) -> &'a mut Media { unsafe { &mut *(context as *mut Media) } }

extern "C" fn open(context: *mut c_void, url: *const c_char, _referrer: *const c_char) -> u64 {
    let m = media(context);
    if url.is_null() || m.streams.len() >= MAX_STREAMS { return 0; }
    let url = unsafe { CStr::from_ptr(url) }.to_string_lossy().into_owned();
    if !(url.starts_with("http://") || url.starts_with("https://")) { return 0; }
    let mut playback = match Playback::open(unsafe { &mut *m.window }, &url, None, false) {
        Ok(p) => p,
        Err(why) => { m.failed += 1; sex_std::record(&format!("[prism.media] open failed: {why}")); return 0; }
    };
    // The engine's streams start paused; this player starts playing.
    if !playback.paused() { playback.toggle_pause(); }
    m.next += 1;
    m.opened += 1;
    m.streams.insert(m.next, Stream { playback, state: sexos_web_media_state { has_audio: 1, ..Default::default() }, wants_play: false, asked: 0, rests: false });
    sex_std::record(&format!("[prism.media] open stream={}", m.next));
    m.next
}

extern "C" fn close(context: *mut c_void, stream: u64) {
    let m = media(context);
    if let Some(mut s) = m.streams.remove(&stream) { s.playback.cancel(unsafe { &mut *m.window }); }
}

extern "C" fn play(context: *mut c_void, stream: u64, playing: c_int) {
    if let Some(s) = media(context).streams.get_mut(&stream) {
        s.wants_play = playing != 0;
        if s.wants_play { s.rests = false; }
        s.asked += 1;
        if s.asked <= 12 { sex_std::record(&format!("[prism.media] stream={stream} play={playing} at_ms={} ready={} thread={:#x}", s.playback.position_ms(), s.state.ready, sex_app::tls::pointer())); }
        if s.playback.paused() == s.wants_play { s.playback.toggle_pause(); }
    }
}

extern "C" fn seek(context: *mut c_void, stream: u64, seconds: f64) {
    if let Some(s) = media(context).streams.get_mut(&stream) {
        s.playback.seek((seconds.max(0.0) * 1000.0) as u64);
        s.state.ended = 0;
        s.rests = false;
    }
}

extern "C" fn volume(context: *mut c_void, stream: u64, volume: f32, muted: c_int) {
    if let Some(s) = media(context).streams.get_mut(&stream) {
        s.playback.set_volume((volume.clamp(0.0, 1.0) * 100.0 + 0.5) as u8);
        s.playback.set_muted(muted != 0);
    }
}

extern "C" fn rate(context: *mut c_void, stream: u64, rate: f64) {
    if let Some(s) = media(context).streams.get_mut(&stream) { s.playback.set_speed((rate * 100.0 + 0.5) as u32); }
}

extern "C" fn state(context: *mut c_void, stream: u64, out: *mut sexos_web_media_state) {
    if out.is_null() { return; }
    let found = media(context).streams.get(&stream).map(|s| s.state);
    // A stream this side no longer has cannot play on.
    unsafe { *out = found.unwrap_or(sexos_web_media_state { failed: 1, ..Default::default() }) };
}

extern "C" fn frame(context: *mut c_void, stream: u64, pixels: *mut u8, width: c_int, height: c_int, stride: c_int) -> c_int {
    let Some(s) = media(context).streams.get(&stream) else { return 0 };
    let Some((picture, w, h)) = s.playback.picture() else { return 0 };
    if pixels.is_null() || w != width as usize || h != height as usize || (stride as usize) < w * 4 { return 0; }
    // A picture is 0x00RRGGBB a pixel: in memory the blue, green, red the engine wants.
    for y in 0..h {
        unsafe { core::ptr::copy_nonoverlapping(picture.as_ptr().add(y * w) as *const u8, pixels.add(y * stride as usize), w * 4) };
    }
    1
}

impl Media {
    /// Gives the engine its media host. The box lives as long as the program.
    pub fn install(window: *mut Window) -> Box<Media> {
        let mut media = Box::new(Media { window, streams: HashMap::new(), next: 0, opened: 0, failed: 0 });
        let host = Box::leak(Box::new(sexos_web_media_host {
            context: &mut *media as *mut Media as *mut c_void,
            open: Some(open), close: Some(close), play: Some(play), seek: Some(seek), volume: Some(volume), rate: Some(rate), state: Some(state), frame: Some(frame),
        }));
        unsafe { sexos_web_set_media(host) };
        media
    }

    /// One turn of every open stream. True while any is open and not paused, ended or
    /// failed: the window's loop then turns again soon.
    pub fn step(&mut self, window: &mut Window) -> bool {
        let mut busy = false;
        for (id, s) in self.streams.iter_mut() {
            // An ended stream rests until the page plays or seeks it again: the player
            // would say "ended" (and write its totals to the log) on every turn.
            if s.state.failed != 0 || s.rests { continue; }
            let update = s.playback.step(window);
            let st = &mut s.state;
            let short = matches!(update, Update::Buffering);
            match update {
                Update::Failed(why) => {
                    st.failed = 1;
                    self.failed += 1;
                    sex_std::record(&format!("[prism.media] stream={id} failed: {why}"));
                    continue;
                }
                Update::Frame => { st.frame += 1; st.ready = 3; st.ended = 0; }
                Update::Ended => { if st.ended == 0 { sex_std::record(&format!("[prism.media] stream={id} ended frames={} at_ms={} thread={:#x}", st.frame, s.playback.position_ms(), sex_app::tls::pointer())); } st.ended = 1; s.rests = true; }
                // Short of bytes: what is shown stays, playing on waits.
                Update::Buffering => { if st.ready > 2 { st.ready = 2; } }
                Update::Waiting | Update::Paused => {}
            }
            let duration = s.playback.duration_ms();
            // The decoder is open: the page learns the length and the picture's size together.
            let size = s.playback.size();
            if let Some((w, h)) = size.filter(|&(w, h)| w > 0 && h > 0) {
                if st.has_video == 0 { sex_std::record(&format!("[prism.media] stream={id} size={w}x{h} duration_ms={duration}")); }
                st.width = w as c_int; st.height = h as c_int; st.has_video = 1;
            }
            if duration > 0 && size.is_some() && st.ready == 0 { st.ready = 1; }
            // The engine only asks a stream to play once it is told there is enough to
            // begin, and this player only shows a picture once it plays: a paused stream
            // that is open and not short of bytes has enough.
            if st.ready >= 1 && !s.wants_play && !short && st.ready < 3 { st.ready = 3; }
            st.duration = duration as f64 / 1000.0;
            // A stream that ended is at its end, wherever the last picture's clock stood.
            st.time = if st.ended != 0 && duration > 0 { duration as f64 / 1000.0 } else { s.playback.position_ms() as f64 / 1000.0 };
            // The player does not say how far its pieces reach: no further than is played.
            st.buffered = if st.ended != 0 { st.duration } else { st.time };
            if let Some((_, w, h)) = s.playback.picture() {
                if st.width != w as c_int || st.height != h as c_int {
                    sex_std::record(&format!("[prism.media] stream={id} picture={w}x{h} duration_ms={duration}"));
                }
                st.width = w as c_int; st.height = h as c_int; st.has_video = 1;
                if st.frame == 0 { st.frame = 1; }
                if st.ready < 2 { st.ready = 2; }
            } else if duration > 0 && st.time > 0.0 && st.ready < 3 {
                // Sound alone: playing is the sign that there is enough.
                st.ready = 3;
            }
            busy |= st.ended == 0 && (s.wants_play || st.ready < 2);
        }
        busy
    }
}
