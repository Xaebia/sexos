// SPDX-License-Identifier: GPL-3.0-only
//! Wayland & X11-subset Window / SHM Surface / Input Event Bridge for Crossdress Linux apps.
//!
//! Maps `wl_display`, `wl_registry`, `wl_compositor`, `wl_surface`, `wl_shm`, `wl_shm_pool`,
//! `wl_buffer`, `xdg_wm_base`, `xdg_surface`, `xdg_toplevel`, `wl_seat`, `wl_keyboard`,
//! `wl_pointer`, `wl_data_device_manager`, `wl_data_device`, `wl_data_source`, plus an
//! X11-subset (`CreateWindow` / `MapWindow` / `PutImage` / `ConfigureNotify`) into
//! clipped `0x00RRGGBB` pixel frames ready for `sexdisplay` & `silk-shell` tiling.

use crate::bridge::{ClipboardBridge, HostClipboard};
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

pub const MAX_SURFACE_DIM: u32 = 4096;
pub const MAX_SHM_POOL_BYTES: usize = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Argb8888 = 0,
    Xrgb8888 = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputEvent {
    Focus { focused: bool },
    Key { scancode: u32, pressed: bool },
    PointerMove { x: i32, y: i32 },
    PointerButton { button: u32, pressed: bool },
    Scroll { delta_y: i32 },
    Configure { width: u32, height: u32 },
    /// Explicit user-initiated paste gesture (e.g., Ctrl+V inside the focused cell).
    UserPaste,
}

/// Committed `0x00RRGGBB` pixel surface owned by a Crossdress Linux GUI window.
#[derive(Clone, Debug, Default)]
pub struct SurfaceFrame {
    pub surface_id: u32,
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub mapped: bool,
    pub commits: u64,
    pub pixels: Vec<u32>,
}

impl SurfaceFrame {
    /// Blits this guest surface into a host `0x00RRGGBB` framebuffer inside `clip`,
    /// guaranteeing zero out-of-bounds or cross-tile pixel corruption.
    pub fn blit_clipped(&self, fb: &mut [u32], fb_w: usize, fb_h: usize, clip: TileRect) {
        if !self.mapped || self.width == 0 || self.height == 0 || fb_w == 0 || fb_h == 0 {
            return;
        }
        let x0 = clip.x.max(0) as usize;
        let y0 = clip.y.max(0) as usize;
        let x1 = (clip.x as i64)
            .checked_add(clip.w as i64)
            .unwrap_or(i64::MAX)
            .min(fb_w as i64)
            .max(0) as usize;
        let y1 = (clip.y as i64)
            .checked_add(clip.h as i64)
            .unwrap_or(i64::MAX)
            .min(fb_h as i64)
            .max(0) as usize;
        let copy_w = (self.width as usize).min(x1.saturating_sub(x0));
        let copy_h = (self.height as usize).min(y1.saturating_sub(y0));
        for row in 0..copy_h {
            let src_off = row * self.width as usize;
            let dst_off = (y0 + row) * fb_w + x0;
            if src_off + copy_w <= self.pixels.len() && dst_off + copy_w <= fb.len() {
                fb[dst_off..dst_off + copy_w].copy_from_slice(&self.pixels[src_off..src_off + copy_w]);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShmPool {
    pub fd: i32,
    pub size: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ShmBuffer {
    pub pool_id: u32,
    pub offset: usize,
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub format: PixelFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjKind {
    Display,
    Registry,
    Compositor,
    Shm,
    XdgWmBase,
    Seat,
    DataDeviceManager,
    Surface(u32),
    ShmPool(u32),
    Buffer(u32),
    XdgSurface(u32),
    XdgToplevel(u32),
    Keyboard,
    Pointer,
    DataDevice,
    DataSource,
    Callback,
}

#[derive(Clone, Debug, Default)]
struct SurfaceState {
    title: String,
    attached_buffer: Option<u32>,
    mapped: bool,
    configured: bool,
    configure_serial: u32,
    frame_callback_id: Option<u32>,
    width: u32,
    height: u32,
}

/// Wire protocol server for Wayland + X11-subset guest connections.
pub struct DisplayBridge {
    objects: BTreeMap<u32, ObjKind>,
    pools: BTreeMap<u32, ShmPool>,
    buffers: BTreeMap<u32, ShmBuffer>,
    surfaces: BTreeMap<u32, SurfaceState>,
    committed: BTreeMap<u32, SurfaceFrame>,
    source_mimes: Vec<String>,
    rx_buf: Vec<u8>,
    pub tx_events: VecDeque<u8>,
    next_serial: u32,
    next_server_obj: u32,
    keyboard_obj: Option<u32>,
    pointer_obj: Option<u32>,
    data_device_obj: Option<u32>,
    x11_handshaked: bool,
    x11_rx: Vec<u8>,
    pub x11_tx: VecDeque<u8>,
    pub total_commits: u64,
    pub total_inputs: u64,
    user_paste_grants: u32,
}

impl Default for DisplayBridge {
    fn default() -> Self {
        let mut objects = BTreeMap::new();
        objects.insert(1, ObjKind::Display);
        Self {
            objects,
            pools: BTreeMap::new(),
            buffers: BTreeMap::new(),
            surfaces: BTreeMap::new(),
            committed: BTreeMap::new(),
            source_mimes: Vec::new(),
            rx_buf: Vec::new(),
            tx_events: VecDeque::new(),
            next_serial: 1,
            next_server_obj: 0xFF00_0001,
            keyboard_obj: None,
            pointer_obj: None,
            data_device_obj: None,
            x11_handshaked: false,
            x11_rx: Vec::new(),
            x11_tx: VecDeque::new(),
            total_commits: 0,
            total_inputs: 0,
            user_paste_grants: 0,
        }
    }
}

fn push_wl_event(out: &mut VecDeque<u8>, obj: u32, opcode: u16, payload: &[u8]) {
    let size = (8 + payload.len()) as u32;
    let word1 = (size << 16) | (opcode as u32);
    out.extend(&obj.to_le_bytes());
    out.extend(&word1.to_le_bytes());
    out.extend(payload);
}

fn wl_str(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let len = (bytes.len() + 1) as u32;
    let padded = (bytes.len() + 1).next_multiple_of(4);
    let mut out = Vec::with_capacity(4 + padded);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    out.resize(4 + padded, 0);
    out
}

fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes(s.try_into().unwrap()))
}

fn read_wl_str(b: &[u8], off: usize) -> Option<(String, usize)> {
    let len = read_u32(b, off)? as usize;
    if len == 0 || len > 4096 {
        return None;
    }
    let sbytes = b.get(off + 4..off + 4 + len)?;
    let nul = sbytes.iter().position(|&c| c == 0).unwrap_or(sbytes.len());
    let text = String::from_utf8_lossy(&sbytes[..nul]).into_owned();
    let next = off + 4 + len.next_multiple_of(4);
    Some((text, next))
}

impl DisplayBridge {
    pub fn committed_surfaces(&self) -> Vec<&SurfaceFrame> {
        self.committed.values().collect()
    }

    pub fn primary_surface(&self) -> Option<&SurfaceFrame> {
        self.committed.values().find(|s| s.mapped).or_else(|| self.committed.values().next())
    }

    pub fn clear_all(&mut self) {
        self.surfaces.clear();
        self.committed.clear();
        self.pools.clear();
        self.buffers.clear();
    }

    /// Feeds Wayland wire bytes sent by the guest over `wayland-0` and resolves `wl_shm`
    /// commits using `memfd_bytes(fd)` + clipboard sync.
    pub fn feed_wayland<'a, F>(
        &mut self,
        bytes: &[u8],
        memfd_bytes: F,
        clipboard: &mut ClipboardBridge,
        host_clip: &mut (impl HostClipboard + ?Sized),
    ) where
        F: Fn(i32) -> Option<&'a [u8]>,
    {
        self.rx_buf.extend_from_slice(bytes);
        while self.rx_buf.len() >= 8 {
            let obj = u32::from_le_bytes(self.rx_buf[0..4].try_into().unwrap());
            let hdr = u32::from_le_bytes(self.rx_buf[4..8].try_into().unwrap());
            let opcode = (hdr & 0xFFFF) as u16;
            let size = (hdr >> 16) as usize;
            if size < 8 || size > 65536 {
                self.rx_buf.clear();
                break;
            }
            if self.rx_buf.len() < size {
                break;
            }
            let msg: Vec<u8> = self.rx_buf.drain(..size).collect();
            let payload = &msg[8..];
            self.handle_wl_msg(obj, opcode, payload, &memfd_bytes, clipboard, host_clip);
        }
    }

    fn next_serial(&mut self) -> u32 {
        let s = self.next_serial;
        self.next_serial = self.next_serial.wrapping_add(1).max(1);
        s
    }

    fn handle_wl_msg<'a, F>(
        &mut self,
        obj: u32,
        opcode: u16,
        payload: &[u8],
        memfd_bytes: &F,
        clipboard: &mut ClipboardBridge,
        host_clip: &mut (impl HostClipboard + ?Sized),
    ) where
        F: Fn(i32) -> Option<&'a [u8]>,
    {
        let Some(kind) = self.objects.get(&obj).copied() else {
            return;
        };
        match (kind, opcode) {
            // wl_display::sync(callback)
            (ObjKind::Display, 0) => {
                if let Some(cb) = read_u32(payload, 0) {
                    let s = self.next_serial();
                    push_wl_event(&mut self.tx_events, cb, 0, &s.to_le_bytes());
                    push_wl_event(&mut self.tx_events, 1, 1, &cb.to_le_bytes()); // delete_id
                }
            }
            // wl_display::get_registry(registry)
            (ObjKind::Display, 1) => {
                if let Some(reg_id) = read_u32(payload, 0) {
                    self.objects.insert(reg_id, ObjKind::Registry);
                    let globals: [(&str, u32, u32); 6] = [
                        ("wl_compositor", 1, 4),
                        ("wl_shm", 2, 1),
                        ("xdg_wm_base", 3, 2),
                        ("wl_seat", 4, 5),
                        ("wl_data_device_manager", 5, 3),
                        ("wl_output", 6, 3),
                    ];
                    for (iface, name, ver) in globals {
                        let mut ev = Vec::new();
                        ev.extend_from_slice(&name.to_le_bytes());
                        ev.extend_from_slice(&wl_str(iface));
                        ev.extend_from_slice(&ver.to_le_bytes());
                        push_wl_event(&mut self.tx_events, reg_id, 0, &ev);
                    }
                }
            }
            // wl_registry::bind(name, iface, ver, new_id)
            (ObjKind::Registry, 0) => {
                if let (Some(_name), Some((iface, off))) = (read_u32(payload, 0), read_wl_str(payload, 4)) {
                    if let Some(new_id) = read_u32(payload, off + 4) {
                        let bound = match iface.as_str() {
                            "wl_compositor" => Some(ObjKind::Compositor),
                            "wl_shm" => Some(ObjKind::Shm),
                            "xdg_wm_base" => Some(ObjKind::XdgWmBase),
                            "wl_seat" => Some(ObjKind::Seat),
                            "wl_data_device_manager" => Some(ObjKind::DataDeviceManager),
                            _ => None,
                        };
                        if let Some(k) = bound {
                            self.objects.insert(new_id, k);
                            if matches!(k, ObjKind::Shm) {
                                push_wl_event(&mut self.tx_events, new_id, 0, &0u32.to_le_bytes()); // ARGB8888
                                push_wl_event(&mut self.tx_events, new_id, 0, &1u32.to_le_bytes()); // XRGB8888
                            } else if matches!(k, ObjKind::Seat) {
                                // wl_seat::capabilities(pointer | keyboard = 3)
                                push_wl_event(&mut self.tx_events, new_id, 0, &3u32.to_le_bytes());
                            }
                        }
                    }
                }
            }
            // wl_compositor::create_surface(id)
            (ObjKind::Compositor, 0) => {
                if let Some(sid) = read_u32(payload, 0) {
                    self.objects.insert(sid, ObjKind::Surface(sid));
                    self.surfaces.insert(
                        sid,
                        SurfaceState {
                            title: String::from("Crossdress Linux"),
                            ..Default::default()
                        },
                    );
                }
            }
            // wl_shm::create_pool(id, fd, size) -> Crossdress passes fd as u32 in payload[4..8] or via SCM_RIGHTS fallback
            (ObjKind::Shm, 0) => {
                if let (Some(pid), Some(fd), Some(sz)) = (read_u32(payload, 0), read_u32(payload, 4), read_u32(payload, 8)) {
                    let size = (sz as usize).min(MAX_SHM_POOL_BYTES);
                    self.objects.insert(pid, ObjKind::ShmPool(pid));
                    self.pools.insert(pid, ShmPool { fd: fd as i32, size });
                }
            }
            // wl_shm_pool::create_buffer(id, offset, width, height, stride, format)
            (ObjKind::ShmPool(pid), 0) => {
                if let (Some(bid), Some(off), Some(w), Some(h), Some(stride), Some(fmt)) = (
                    read_u32(payload, 0),
                    read_u32(payload, 4),
                    read_u32(payload, 8),
                    read_u32(payload, 12),
                    read_u32(payload, 16),
                    read_u32(payload, 20),
                ) {
                    if w > 0 && h > 0 && w <= MAX_SURFACE_DIM && h <= MAX_SURFACE_DIM && stride >= w * 4 {
                        let format = if fmt == 1 { PixelFormat::Xrgb8888 } else { PixelFormat::Argb8888 };
                        self.objects.insert(bid, ObjKind::Buffer(bid));
                        self.buffers.insert(
                            bid,
                            ShmBuffer {
                                pool_id: pid,
                                offset: off as usize,
                                width: w,
                                height: h,
                                stride: stride as usize,
                                format,
                            },
                        );
                    }
                }
            }
            // wl_surface::destroy
            (ObjKind::Surface(sid), 0) => {
                self.surfaces.remove(&sid);
                self.committed.remove(&sid);
                self.objects.remove(&obj);
            }
            // wl_surface::attach(buffer, x, y)
            (ObjKind::Surface(sid), 1) => {
                if let Some(bid) = read_u32(payload, 0) {
                    if let Some(s) = self.surfaces.get_mut(&sid) {
                        s.attached_buffer = if bid == 0 { None } else { Some(bid) };
                    }
                }
            }
            // wl_surface::frame(callback)
            (ObjKind::Surface(sid), 3) => {
                if let Some(cb) = read_u32(payload, 0) {
                    self.objects.insert(cb, ObjKind::Callback);
                    if let Some(s) = self.surfaces.get_mut(&sid) {
                        s.frame_callback_id = Some(cb);
                    }
                }
            }
            // wl_surface::commit()
            (ObjKind::Surface(sid), 6) => {
                self.commit_wl_surface(sid, memfd_bytes);
            }
            // xdg_wm_base::get_xdg_surface(id, surface)
            (ObjKind::XdgWmBase, 2) => {
                if let (Some(xid), Some(sid)) = (read_u32(payload, 0), read_u32(payload, 4)) {
                    self.objects.insert(xid, ObjKind::XdgSurface(sid));
                }
            }
            // xdg_wm_base::pong(serial)
            (ObjKind::XdgWmBase, 3) => {}
            // xdg_surface::get_toplevel(id)
            (ObjKind::XdgSurface(sid), 1) => {
                if let Some(tid) = read_u32(payload, 0) {
                    self.objects.insert(tid, ObjKind::XdgToplevel(sid));
                    let serial = self.next_serial();
                    if let Some(s) = self.surfaces.get_mut(&sid) {
                        s.mapped = true;
                        s.configure_serial = serial;
                    }
                    // xdg_toplevel::configure(width=0, height=0, states=[])
                    let mut tl_ev = Vec::new();
                    tl_ev.extend_from_slice(&0i32.to_le_bytes());
                    tl_ev.extend_from_slice(&0i32.to_le_bytes());
                    tl_ev.extend_from_slice(&0u32.to_le_bytes());
                    push_wl_event(&mut self.tx_events, tid, 0, &tl_ev);
                    // xdg_surface::configure(serial)
                    push_wl_event(&mut self.tx_events, obj, 0, &serial.to_le_bytes());
                }
            }
            // xdg_surface::ack_configure(serial)
            (ObjKind::XdgSurface(sid), 4) => {
                if let Some(s) = self.surfaces.get_mut(&sid) {
                    s.configured = true;
                }
            }
            // xdg_toplevel::set_title(title)
            (ObjKind::XdgToplevel(sid), 2) => {
                if let Some((title, _)) = read_wl_str(payload, 0) {
                    if let Some(s) = self.surfaces.get_mut(&sid) {
                        s.title = title.clone();
                    }
                    if let Some(f) = self.committed.get_mut(&sid) {
                        f.title = title;
                    }
                }
            }
            // wl_seat::get_pointer(id) / get_keyboard(id)
            (ObjKind::Seat, 0) => {
                if let Some(pid) = read_u32(payload, 0) {
                    self.objects.insert(pid, ObjKind::Pointer);
                    self.pointer_obj = Some(pid);
                }
            }
            (ObjKind::Seat, 1) => {
                if let Some(kid) = read_u32(payload, 0) {
                    self.objects.insert(kid, ObjKind::Keyboard);
                    self.keyboard_obj = Some(kid);
                }
            }
            // wl_data_device_manager::create_data_source(id) / get_data_device(id, seat)
            (ObjKind::DataDeviceManager, 0) => {
                if let Some(id) = read_u32(payload, 0) {
                    self.objects.insert(id, ObjKind::DataSource);
                }
            }
            (ObjKind::DataDeviceManager, 1) => {
                if let Some(id) = read_u32(payload, 0) {
                    self.objects.insert(id, ObjKind::DataDevice);
                    self.data_device_obj = Some(id);
                }
            }
            // wl_data_source::offer(mime_type)
            (ObjKind::DataSource, 0) => {
                if let Some((mime, _)) = read_wl_str(payload, 0) {
                    self.source_mimes.push(mime);
                }
            }
            // wl_data_device::set_selection / custom clipboard sync payload (opcode 2: source, serial)
            // Also support direct data offer/selection push via opcode 100(mime, text) for compact bridge clients.
            (ObjKind::DataDevice, 100) => {
                if let Some((mime, off)) = read_wl_str(payload, 0) {
                    if let Some((text, _)) = read_wl_str(payload, off) {
                        let _ = clipboard.push_from_guest(&mime, text.as_bytes(), host_clip);
                    }
                }
            }
            (ObjKind::DataDevice, 101) => {
                if self.user_paste_grants == 0 {
                    return;
                }
                if let Some((mime, _)) = read_wl_str(payload, 0) {
                    self.user_paste_grants -= 1;
                    clipboard.arm_user_paste();
                    if let Ok((clean_mime, bytes)) = clipboard.pull_to_guest(&mime, host_clip) {
                        let offer_id = self.next_server_obj;
                        self.next_server_obj += 1;
                        let mut ev = Vec::new();
                        ev.extend_from_slice(&wl_str(clean_mime));
                        ev.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                        ev.extend_from_slice(bytes);
                        push_wl_event(&mut self.tx_events, offer_id, 0, &ev);
                    }
                }
            }
            _ => {}
        }
    }

    fn commit_wl_surface<'a, F>(&mut self, sid: u32, memfd_bytes: &F)
    where
        F: Fn(i32) -> Option<&'a [u8]>,
    {
        let Some(s) = self.surfaces.get_mut(&sid) else {
            return;
        };
        let title = s.title.clone();
        let mapped = s.mapped;
        let cb = s.frame_callback_id.take();
        if let Some(bid) = s.attached_buffer {
            if let Some(buf) = self.buffers.get(&bid).copied() {
                if let Some(pool) = self.pools.get(&buf.pool_id) {
                    if let Some(raw) = memfd_bytes(pool.fd) {
                        let pool_slice = raw.get(..raw.len().min(pool.size)).unwrap_or(raw);
                        if let Some(pixels) = convert_shm_buffer(pool_slice, &buf) {
                            s.width = buf.width;
                            s.height = buf.height;
                            let entry = self.committed.entry(sid).or_insert_with(|| SurfaceFrame {
                                surface_id: sid,
                                title: title.clone(),
                                width: buf.width,
                                height: buf.height,
                                mapped: true,
                                commits: 0,
                                pixels: Vec::new(),
                            });
                            entry.title = title;
                            entry.width = buf.width;
                            entry.height = buf.height;
                            entry.mapped = mapped || true;
                            entry.commits += 1;
                            entry.pixels = pixels;
                            self.total_commits += 1;
                        }
                    }
                }
            }
            // wl_buffer::release()
            push_wl_event(&mut self.tx_events, bid, 0, &[]);
        }
        if let Some(cb_id) = cb {
            let ms = self.next_serial() * 16;
            push_wl_event(&mut self.tx_events, cb_id, 0, &ms.to_le_bytes());
        }
    }

    /// Feeds X11-subset protocol bytes over `/tmp/.X11-unix/X0` (little-endian setup +
    /// `CreateWindow`=1, `MapWindow`=8, `PutImage`=72).
    pub fn feed_x11(&mut self, bytes: &[u8]) {
        self.x11_rx.extend_from_slice(bytes);
        if !self.x11_handshaked {
            if self.x11_rx.len() < 12 {
                return;
            }
            let n_auth = u16::from_le_bytes([self.x11_rx[6], self.x11_rx[7]]) as usize;
            let d_auth = u16::from_le_bytes([self.x11_rx[8], self.x11_rx[9]]) as usize;
            let total = 12 + n_auth.next_multiple_of(4) + d_auth.next_multiple_of(4);
            if self.x11_rx.len() < total {
                return;
            }
            self.x11_rx.drain(..total);
            self.x11_handshaked = true;
            // Minimal X11 SetupSuccess reply (32 bytes)
            let mut reply = [0u8; 32];
            reply[0] = 1; // Success
            reply[2..4].copy_from_slice(&11u16.to_le_bytes()); // X11
            self.x11_tx.extend(&reply);
        }

        while self.x11_rx.len() >= 4 {
            let opcode = self.x11_rx[0];
            let len_words = u16::from_le_bytes([self.x11_rx[2], self.x11_rx[3]]) as usize;
            let byte_len = len_words * 4;
            if byte_len < 4 || byte_len > (16 << 20) {
                self.x11_rx.clear();
                break;
            }
            if self.x11_rx.len() < byte_len {
                break;
            }
            let req: Vec<u8> = self.x11_rx.drain(..byte_len).collect();
            match opcode {
                // CreateWindow: wid @ 4, w @ 16..18, h @ 18..20
                1 if req.len() >= 24 => {
                    let wid = u32::from_le_bytes(req[4..8].try_into().unwrap());
                    let w = u16::from_le_bytes([req[16], req[17]]) as u32;
                    let h = u16::from_le_bytes([req[18], req[19]]) as u32;
                    if w > 0 && h > 0 && w <= MAX_SURFACE_DIM && h <= MAX_SURFACE_DIM && (self.committed.len() < 64 || self.committed.contains_key(&wid)) {
                        let Some(px_len) = (w as usize).checked_mul(h as usize) else { continue };
                        let mut pixels = Vec::new();
                        if pixels.try_reserve_exact(px_len).is_ok() {
                            pixels.resize(px_len, 0);
                            self.committed.insert(
                                wid,
                                SurfaceFrame {
                                    surface_id: wid,
                                    title: String::from("X11 Window"),
                                    width: w,
                                    height: h,
                                    mapped: false,
                                    commits: 0,
                                    pixels,
                                },
                            );
                        }
                    }
                }
                // MapWindow: wid @ 4
                8 if req.len() >= 8 => {
                    let wid = u32::from_le_bytes(req[4..8].try_into().unwrap());
                    if let Some(f) = self.committed.get_mut(&wid) {
                        f.mapped = true;
                    }
                }
                // PutImage (ZPixmap 32-bit): wid @ 4, w @ 12..14, h @ 14..16, data @ 24..
                72 if req.len() >= 24 => {
                    let wid = u32::from_le_bytes(req[4..8].try_into().unwrap());
                    let w = u16::from_le_bytes([req[12], req[13]]) as u32;
                    let h = u16::from_le_bytes([req[14], req[15]]) as u32;
                    if w > 0 && h > 0 && w <= MAX_SURFACE_DIM && h <= MAX_SURFACE_DIM {
                        let px_bytes = &req[24..];
                        let need = (w as usize).saturating_mul(h as usize).saturating_mul(4);
                        if px_bytes.len() >= need {
                            let mut pixels = Vec::with_capacity((w * h) as usize);
                            for c in px_bytes[..need].chunks_exact(4) {
                                pixels.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0x00FF_FFFF);
                            }
                            let entry = self.committed.entry(wid).or_insert_with(|| SurfaceFrame {
                                surface_id: wid,
                                title: String::from("X11 Window"),
                                width: w,
                                height: h,
                                mapped: true,
                                commits: 0,
                                pixels: Vec::new(),
                            });
                            entry.width = w;
                            entry.height = h;
                            entry.mapped = true;
                            entry.commits += 1;
                            entry.pixels = pixels;
                            self.total_commits += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Pushes a host input/resize event into the guest's Wayland (`wl_keyboard`/`wl_pointer`/`xdg_toplevel`) queue.
    pub fn push_input(&mut self, ev: InputEvent) {
        self.total_inputs += 1;
        let serial = self.next_serial();
        match ev {
            InputEvent::Focus { focused } => {
                if let (Some(kid), Some(&sid)) = (self.keyboard_obj, self.surfaces.keys().next()) {
                    if focused {
                        let mut p = Vec::new();
                        p.extend_from_slice(&serial.to_le_bytes());
                        p.extend_from_slice(&sid.to_le_bytes());
                        p.extend_from_slice(&0u32.to_le_bytes()); // keys array len 0
                        push_wl_event(&mut self.tx_events, kid, 1, &p); // wl_keyboard::enter
                    } else {
                        let mut p = Vec::new();
                        p.extend_from_slice(&serial.to_le_bytes());
                        p.extend_from_slice(&sid.to_le_bytes());
                        push_wl_event(&mut self.tx_events, kid, 2, &p); // wl_keyboard::leave
                    }
                }
            }
            InputEvent::Key { scancode, pressed } => {
                if let Some(kid) = self.keyboard_obj {
                    let mut p = Vec::new();
                    p.extend_from_slice(&serial.to_le_bytes());
                    p.extend_from_slice(&(serial * 10).to_le_bytes()); // time
                    p.extend_from_slice(&scancode.to_le_bytes());
                    p.extend_from_slice(&(u32::from(pressed)).to_le_bytes());
                    push_wl_event(&mut self.tx_events, kid, 3, &p); // wl_keyboard::key
                }
            }
            InputEvent::PointerMove { x, y } => {
                if let Some(pid) = self.pointer_obj {
                    let mut p = Vec::new();
                    p.extend_from_slice(&(serial * 10).to_le_bytes());
                    p.extend_from_slice(&((x as i32) << 8).to_le_bytes()); // wl_fixed 24.8
                    p.extend_from_slice(&((y as i32) << 8).to_le_bytes());
                    push_wl_event(&mut self.tx_events, pid, 2, &p); // wl_pointer::motion
                    push_wl_event(&mut self.tx_events, pid, 5, &[]); // wl_pointer::frame
                }
            }
            InputEvent::PointerButton { button, pressed } => {
                if let Some(pid) = self.pointer_obj {
                    let mut p = Vec::new();
                    p.extend_from_slice(&serial.to_le_bytes());
                    p.extend_from_slice(&(serial * 10).to_le_bytes());
                    p.extend_from_slice(&button.to_le_bytes());
                    p.extend_from_slice(&(u32::from(pressed)).to_le_bytes());
                    push_wl_event(&mut self.tx_events, pid, 3, &p); // wl_pointer::button
                    push_wl_event(&mut self.tx_events, pid, 5, &[]);
                }
            }
            InputEvent::Scroll { delta_y } => {
                if let Some(pid) = self.pointer_obj {
                    let mut p = Vec::new();
                    p.extend_from_slice(&(serial * 10).to_le_bytes());
                    p.extend_from_slice(&0u32.to_le_bytes()); // vertical scroll
                    p.extend_from_slice(&((delta_y as i32) << 8).to_le_bytes());
                    push_wl_event(&mut self.tx_events, pid, 4, &p); // wl_pointer::axis
                    push_wl_event(&mut self.tx_events, pid, 5, &[]);
                }
            }
            InputEvent::Configure { width, height } => {
                let mut tl = None;
                let mut xs = None;
                for (&oid, &k) in &self.objects {
                    if matches!(k, ObjKind::XdgToplevel(_)) {
                        tl = Some(oid);
                    } else if matches!(k, ObjKind::XdgSurface(_)) {
                        xs = Some(oid);
                    }
                }
                if let Some(tid) = tl {
                    let mut p = Vec::new();
                    p.extend_from_slice(&(width as i32).to_le_bytes());
                    p.extend_from_slice(&(height as i32).to_le_bytes());
                    p.extend_from_slice(&0u32.to_le_bytes());
                    push_wl_event(&mut self.tx_events, tid, 0, &p);
                }
                if let Some(xid) = xs {
                    push_wl_event(&mut self.tx_events, xid, 0, &serial.to_le_bytes());
                }
            }
            InputEvent::UserPaste => {
                self.user_paste_grants = self.user_paste_grants.saturating_add(1);
            }
        }
    }
}

fn convert_shm_buffer(raw: &[u8], buf: &ShmBuffer) -> Option<Vec<u32>> {
    let h = buf.height as usize;
    let w = buf.width as usize;
    let row_bytes = w.checked_mul(4)?;
    if buf.stride < row_bytes {
        return None;
    }
    let last_row_off = buf.offset.checked_add(h.checked_sub(1)?.checked_mul(buf.stride)?)?;
    let end = last_row_off.checked_add(row_bytes)?;
    if end > raw.len() {
        return None;
    }
    let mut pixels = Vec::with_capacity(w.checked_mul(h)?);
    for r in 0..h {
        let off = buf.offset + r * buf.stride;
        let row = &raw[off..off + row_bytes];
        for c in row.chunks_exact(4) {
            let px = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0x00FF_FFFF;
            pixels.push(px);
        }
    }
    Some(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use crate::bridge::{ClipboardBridge, MemoryHostClipboard};

    fn wl_msg(obj: u32, op: u16, payload: &[u8]) -> Vec<u8> {
        let size = (8 + payload.len()) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&obj.to_le_bytes());
        out.extend_from_slice(&((size << 16) | op as u32).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn wayland_shm_surface_commit_and_clipped_tiling_never_overlap() {
        let mut srv = DisplayBridge::default();
        let mut clip = ClipboardBridge::default();
        let mut host_clip = MemoryHostClipboard::default();

        // Bind compositor(1)->id 2, shm(2)->id 3, xdg_wm_base(3)->id 4, seat(4)->id 5
        let mut wire = Vec::new();
        wire.extend_from_slice(&wl_msg(1, 1, &10u32.to_le_bytes())); // get_registry(10)
        for (name, iface, ver, id) in [
            (1u32, "wl_compositor", 4u32, 2u32),
            (2, "wl_shm", 1, 3),
            (3, "xdg_wm_base", 2, 4),
            (4, "wl_seat", 5, 5),
        ] {
            let mut p = Vec::new();
            p.extend_from_slice(&name.to_le_bytes());
            p.extend_from_slice(&wl_str(iface));
            p.extend_from_slice(&ver.to_le_bytes());
            p.extend_from_slice(&id.to_le_bytes());
            wire.extend_from_slice(&wl_msg(10, 0, &p));
        }
        wire.extend_from_slice(&wl_msg(2, 0, &11u32.to_le_bytes())); // create_surface(11)
        wire.extend_from_slice(&wl_msg(4, 2, &[12u32.to_le_bytes(), 11u32.to_le_bytes()].concat())); // get_xdg_surface(12, 11)
        wire.extend_from_slice(&wl_msg(12, 1, &13u32.to_le_bytes())); // get_toplevel(13)
        wire.extend_from_slice(&wl_msg(13, 2, &wl_str("Linux App"))); // set_title
        wire.extend_from_slice(&wl_msg(5, 1, &14u32.to_le_bytes())); // get_keyboard(14)

        // Create shm pool(20, fd=7, 16 bytes) -> buffer(21, 0, 2x2, stride 8, XRGB8888)
        let mut pool_p = Vec::new();
        pool_p.extend_from_slice(&20u32.to_le_bytes());
        pool_p.extend_from_slice(&7u32.to_le_bytes());
        pool_p.extend_from_slice(&16u32.to_le_bytes());
        wire.extend_from_slice(&wl_msg(3, 0, &pool_p));

        let mut buf_p = Vec::new();
        for v in [21u32, 0, 2, 2, 8, 1] {
            buf_p.extend_from_slice(&v.to_le_bytes());
        }
        wire.extend_from_slice(&wl_msg(20, 0, &buf_p));
        wire.extend_from_slice(&wl_msg(11, 1, &[21u32.to_le_bytes(), 0u32.to_le_bytes(), 0u32.to_le_bytes()].concat())); // attach
        wire.extend_from_slice(&wl_msg(11, 6, &[])); // commit

        let shm_data = [
            0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF,
            0x77, 0x88, 0x99, 0xFF, 0xAA, 0xBB, 0xCC, 0xFF,
        ];
        srv.feed_wayland(&wire, |fd| if fd == 7 { Some(&shm_data) } else { None }, &mut clip, &mut host_clip);

        let sf = srv.primary_surface().unwrap();
        assert_eq!(sf.title, "Linux App");
        assert_eq!(sf.width, 2);
        assert_eq!(sf.height, 2);
        assert_eq!(sf.pixels, vec![0x0033_2211, 0x0066_5544, 0x0099_8877, 0x00CC_BBAA]);

        // Clipped blit into a 6x2 framebuffer at tile x=2..4 never touches columns 0..2 or 4..6.
        let mut fb = vec![0xDEAD_BEEFu32; 12];
        sf.blit_clipped(&mut fb, 6, 2, TileRect { x: 2, y: 0, w: 2, h: 2 });
        assert_eq!(fb[0], 0xDEAD_BEEF);
        assert_eq!(fb[2], 0x0033_2211);
        assert_eq!(fb[3], 0x0066_5544);
        assert_eq!(fb[4], 0xDEAD_BEEF);

        srv.push_input(InputEvent::Key { scancode: 30, pressed: true });
        assert!(!srv.tx_events.is_empty());
    }
}
