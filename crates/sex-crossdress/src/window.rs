// SPDX-License-Identifier: GPL-3.0-only
//! Minimal Win32 USER32 / GDI32 HWND, display, monitor, message & D3DKMT bridge
//! needed by DXVK (`dxgi.dll`, `d3d9.dll`, `d3d11.dll`), `vkd3d-proton` (`d3d12.dll`),
//! and `VK_KHR_win32_surface` callers inside Crossdress.

use crate::cell::Cell;
use crate::process::{self, Host, WinProcess};
use crate::win32::Outcome;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;
use sex_pdx::vm::Regs;

pub const USER32_UNIXLIB: u64 = 0x5E05_0003;

const HWND_FIRST: u64 = 0x0001_0000;
const HWND_DESKTOP: u64 = 0x0001_0000;
const HDC_FIRST: u64 = 0x0002_0000;
const HMONITOR_PRIMARY: u64 = 0x0003_0001;
const D3DKMT_ADAPTER_FIRST: u32 = 0x4000_0001;

// GetSystemMetrics indices
const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;
const SM_CXVIRTUALSCREEN: i32 = 78;
const SM_CYVIRTUALSCREEN: i32 = 79;
const SM_CMONITORS: i32 = 80;

// GetDeviceCaps indices
const HORZRES: i32 = 8;
const VERTRES: i32 = 10;
const BITSPIXEL: i32 = 12;
const LOGPIXELSX: i32 = 88;
const LOGPIXELSY: i32 = 90;
const VREFRESH: i32 = 116;

// Window styles & ShowWindow / GetWindowLong constants
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_MINIMIZE: u32 = 0x2000_0000;
const WS_MAXIMIZE: u32 = 0x0100_0000;
const WS_CAPTION: u32 = 0x00C0_0000;
const CW_USEDEFAULT: i32 = i32::MIN;
const SW_HIDE: i32 = 0;
const SW_MINIMIZE: i32 = 6;
const SW_MAXIMIZE: i32 = 3;
const SW_RESTORE: i32 = 9;
const GWL_STYLE: i32 = -16;
const GWL_EXSTYLE: i32 = -20;
const GWLP_WNDPROC: i32 = -4;
const GWLP_HINSTANCE: i32 = -6;
const GWLP_USERDATA: i32 = -21;

const SWP_NOSIZE: u32 = 0x0001;
const SWP_NOMOVE: u32 = 0x0002;
const SWP_SHOWWINDOW: u32 = 0x0040;
const SWP_HIDEWINDOW: u32 = 0x0080;

const WM_DESTROY: u32 = 0x0002;
const WM_SIZE: u32 = 0x0005;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const PM_REMOVE: u32 = 0x0001;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Rect {
    pub fn width(self) -> u32 {
        (self.right - self.left).max(1) as u32
    }
    pub fn height(self) -> u32 {
        (self.bottom - self.top).max(1) as u32
    }
    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&self.left.to_le_bytes());
        b[4..8].copy_from_slice(&self.top.to_le_bytes());
        b[8..12].copy_from_slice(&self.right.to_le_bytes());
        b[12..16].copy_from_slice(&self.bottom.to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8; 16]) -> Self {
        Self {
            left: i32::from_le_bytes(b[0..4].try_into().unwrap()),
            top: i32::from_le_bytes(b[4..8].try_into().unwrap()),
            right: i32::from_le_bytes(b[8..12].try_into().unwrap()),
            bottom: i32::from_le_bytes(b[12..16].try_into().unwrap()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub hwnd: u64,
    pub surface_id: u64,
    pub class_name: String,
    pub title: String,
    pub style: u32,
    pub ex_style: u32,
    pub rect: Rect,
    pub client_rect: Rect,
    pub visible: bool,
    pub minimized: bool,
    pub maximized: bool,
    pub wndproc: u64,
    pub userdata: u64,
    pub hinstance: u64,
    pub dpi: u32,
    pub hdc: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuedMsg {
    pub hwnd: u64,
    pub message: u32,
    pub wparam: u64,
    pub lparam: u64,
    pub time: u32,
    pub pt_x: i32,
    pub pt_y: i32,
}

pub struct WindowManager {
    classes: Vec<(String, u64)>,
    pub windows: BTreeMap<u64, WindowInfo>,
    hdc_to_hwnd: BTreeMap<u64, u64>,
    d3dkmt_adapters: BTreeMap<u32, u64>,
    messages: VecDeque<QueuedMsg>,
    next_hwnd_idx: u64,
    next_hdc_idx: u64,
    next_adapter: u32,
    pub foreground: u64,
    pub focus: u64,
    pub screen_w: u32,
    pub screen_h: u32,
    pub refresh_hz: u32,
    pub cursor_x: i32,
    pub cursor_y: i32,
    pub cursor_count: i32,
    pub quit_code: Option<u32>,
}

impl Default for WindowManager {
    fn default() -> Self {
        Self {
            classes: Vec::new(),
            windows: BTreeMap::new(),
            hdc_to_hwnd: BTreeMap::new(),
            d3dkmt_adapters: BTreeMap::new(),
            messages: VecDeque::new(),
            next_hwnd_idx: 1,
            next_hdc_idx: 1,
            next_adapter: D3DKMT_ADAPTER_FIRST,
            foreground: 0,
            focus: 0,
            screen_w: 1920,
            screen_h: 1080,
            refresh_hz: 60,
            cursor_x: 0,
            cursor_y: 0,
            cursor_count: 0,
            quit_code: None,
        }
    }
}

/// Reads Windows x64 integer/pointer argument `idx` (0..3 in RCX/RDX/R8/R9, >=4 on guest stack).
pub fn win64_arg(cell: &Cell, g: &Regs, idx: usize) -> Option<u64> {
    match idx {
        0 => Some(g.rcx),
        1 => Some(g.rdx),
        2 => Some(g.r8),
        3 => Some(g.r9),
        _ => {
            let mut b = [0u8; 8];
            // RSP points at return address; [rsp+8..rsp+0x28) is 32-byte home space.
            cell.read_user(g.rsp.wrapping_add(0x28 + 8 * (idx as u64 - 4)), &mut b)?;
            Some(u64::from_le_bytes(b))
        }
    }
}

pub fn read_cstr(cell: &Cell, va: u64, max_len: usize) -> Option<String> {
    if va == 0 {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let mut b = [0u8; 1];
        cell.read_user(va + i as u64, &mut b)?;
        if b[0] == 0 {
            break;
        }
        out.push(b[0]);
    }
    Some(String::from_utf8_lossy(&out).into_owned())
}

pub fn read_utf16z(cell: &Cell, va: u64, max_units: usize) -> Option<String> {
    if va == 0 {
        return None;
    }
    // High-order bits clear => integer ATOM passed instead of string pointer.
    if va <= 0xFFFF {
        return Some(alloc::format!("#{va}"));
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let mut b = [0u8; 2];
        cell.read_user(va + (i as u64) * 2, &mut b)?;
        let u = u16::from_le_bytes(b);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

pub fn write_cstr(cell: &mut Cell, va: u64, max_bytes: usize, text: &str) -> Option<usize> {
    if va == 0 || max_bytes == 0 {
        return Some(0);
    }
    let bytes = text.as_bytes();
    let n = bytes.len().min(max_bytes - 1);
    if n > 0 {
        cell.write_user(va, &bytes[..n])?;
    }
    cell.write_user(va + n as u64, &[0])?;
    Some(n)
}

pub fn write_utf16z(cell: &mut Cell, va: u64, max_units: usize, text: &str) -> Option<usize> {
    if va == 0 || max_units == 0 {
        return Some(0);
    }
    let mut units: Vec<u16> = text.encode_utf16().collect();
    if units.len() >= max_units {
        units.truncate(max_units - 1);
    }
    units.push(0);
    let mut bytes = Vec::with_capacity(units.len() * 2);
    for u in &units {
        bytes.extend_from_slice(&u.to_le_bytes());
    }
    cell.write_user(va, &bytes)?;
    Some(units.len() - 1)
}

fn adjust_rect(r: Rect, style: u32) -> Rect {
    if style & WS_CAPTION == WS_CAPTION {
        Rect {
            left: r.left - 8,
            top: r.top - 32,
            right: r.right + 8,
            bottom: r.bottom + 8,
        }
    } else {
        r
    }
}

impl WindowManager {
    pub fn sync_display(&mut self, host: &mut impl Host) {
        let (w, h, hz) = host.display_metrics();
        if w > 0 && h > 0 {
            self.screen_w = w;
            self.screen_h = h;
        }
        if hz > 0 {
            self.refresh_hz = hz;
        }
    }

    pub fn register_class(&mut self, name: &str, wndproc: u64) -> u64 {
        let key = name.to_ascii_lowercase();
        if let Some(idx) = self.classes.iter().position(|(k, _)| k == &key) {
            self.classes[idx].1 = wndproc;
            return (0xC000 + idx as u64).min(0xFFFF);
        }
        let atom = 0xC000 + self.classes.len() as u64;
        self.classes.push((key, wndproc));
        atom
    }

    pub fn create_window(
        &mut self,
        ex_style: u32,
        class_name: &str,
        title: &str,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        hinstance: u64,
        host: &mut impl Host,
    ) -> u64 {
        self.sync_display(host);
        let hwnd = HWND_FIRST + self.next_hwnd_idx * 4;
        self.next_hwnd_idx += 1;
        let hdc = HDC_FIRST + self.next_hdc_idx * 4;
        self.next_hdc_idx += 1;

        let req_w = if w == CW_USEDEFAULT || w <= 0 { 1280 } else { w };
        let req_h = if h == CW_USEDEFAULT || h <= 0 { 720 } else { h };
        let pos_x = if x == CW_USEDEFAULT { 0 } else { x };
        let pos_y = if y == CW_USEDEFAULT { 0 } else { y };
        let rect = Rect {
            left: pos_x,
            top: pos_y,
            right: pos_x + req_w,
            bottom: pos_y + req_h,
        };
        let client_rect = Rect {
            left: 0,
            top: 0,
            right: req_w,
            bottom: req_h,
        };
        let class_key = class_name.to_ascii_lowercase();
        let wndproc = self
            .classes
            .iter()
            .find(|(k, _)| k == &class_key)
            .map(|(_, wp)| *wp)
            .unwrap_or(0);
        let visible = style & WS_VISIBLE != 0;
        let surface_id = host.create_window(title, req_w as u32, req_h as u32, style);
        let info = WindowInfo {
            hwnd,
            surface_id,
            class_name: String::from(class_name),
            title: String::from(title),
            style,
            ex_style,
            rect,
            client_rect,
            visible,
            minimized: style & WS_MINIMIZE != 0,
            maximized: style & WS_MAXIMIZE != 0,
            wndproc,
            userdata: 0,
            hinstance,
            dpi: 96,
            hdc,
        };
        self.hdc_to_hwnd.insert(hdc, hwnd);
        self.windows.insert(hwnd, info);
        self.foreground = hwnd;
        self.focus = hwnd;
        hwnd
    }

    pub fn destroy_window(&mut self, hwnd: u64, host: &mut impl Host) -> bool {
        let Some(info) = self.windows.remove(&hwnd) else {
            return false;
        };
        self.hdc_to_hwnd.remove(&info.hdc);
        if self.foreground == hwnd {
            self.foreground = 0;
        }
        if self.focus == hwnd {
            self.focus = 0;
        }
        host.destroy_window(info.surface_id);
        true
    }

    pub fn surface_for_hwnd(&self, hwnd: u64) -> Option<u64> {
        self.windows.get(&hwnd).map(|w| {
            if w.surface_id != 0 {
                w.surface_id
            } else {
                hwnd
            }
        })
    }

    pub fn window_extent(&self, hwnd: u64) -> (u32, u32) {
        self.windows
            .get(&hwnd)
            .map(|w| (w.client_rect.width(), w.client_rect.height()))
            .unwrap_or((self.screen_w, self.screen_h))
    }

    pub fn post_message(&mut self, hwnd: u64, message: u32, wparam: u64, lparam: u64, time: u32) {
        self.messages.push_back(QueuedMsg {
            hwnd,
            message,
            wparam,
            lparam,
            time,
            pt_x: self.cursor_x,
            pt_y: self.cursor_y,
        });
    }

    fn write_msg(cell: &mut Cell, va: u64, m: QueuedMsg) -> bool {
        let mut b = [0u8; 48];
        b[0..8].copy_from_slice(&m.hwnd.to_le_bytes());
        b[8..12].copy_from_slice(&m.message.to_le_bytes());
        b[16..24].copy_from_slice(&m.wparam.to_le_bytes());
        b[24..32].copy_from_slice(&m.lparam.to_le_bytes());
        b[32..36].copy_from_slice(&m.time.to_le_bytes());
        b[36..40].copy_from_slice(&m.pt_x.to_le_bytes());
        b[40..44].copy_from_slice(&m.pt_y.to_le_bytes());
        cell.write_user(va, &b).is_some()
    }

    fn pop_matching(&mut self, hwnd: u64, min_msg: u32, max_msg: u32, remove: bool) -> Option<QueuedMsg> {
        let range = min_msg != 0 || max_msg != 0;
        let idx = self.messages.iter().position(|m| {
            let hwnd_ok = hwnd == 0 || m.hwnd == hwnd;
            let msg_ok = !range || (m.message >= min_msg && m.message <= max_msg);
            hwnd_ok && msg_ok
        })?;
        if remove {
            self.messages.remove(idx)
        } else {
            self.messages.get(idx).copied()
        }
    }

    fn monitor_info_bytes(&self, wide: bool) -> Vec<u8> {
        let sz = if wide { 104usize } else { 72usize }; // MONITORINFOEXW / MONITORINFOEXA
        let mut b = alloc::vec![0u8; sz];
        b[0..4].copy_from_slice(&(sz as u32).to_le_bytes());
        let mon = Rect {
            left: 0,
            top: 0,
            right: self.screen_w as i32,
            bottom: self.screen_h as i32,
        };
        b[4..20].copy_from_slice(&mon.to_bytes());
        b[20..36].copy_from_slice(&mon.to_bytes());
        b[36..40].copy_from_slice(&1u32.to_le_bytes()); // MONITORINFOF_PRIMARY
        if wide {
            for (i, u) in "\\\\.\\DISPLAY1".encode_utf16().enumerate() {
                b[40 + i * 2..42 + i * 2].copy_from_slice(&u.to_le_bytes());
            }
        } else {
            let name = b"\\\\.\\DISPLAY1";
            b[40..40 + name.len()].copy_from_slice(name);
        }
        b
    }

    fn write_devmode(&self, cell: &mut Cell, va: u64, wide: bool) -> bool {
        let sz = if wide { 220usize } else { 156usize };
        let mut b = alloc::vec![0u8; sz];
        let spec_off = if wide { 64 } else { 32 };
        b[spec_off..spec_off + 2].copy_from_slice(&0x0401u16.to_le_bytes()); // dmSpecVersion
        b[spec_off + 4..spec_off + 6].copy_from_slice(&(sz as u16).to_le_bytes()); // dmSize
        let fields_off = if wide { 72 } else { 40 };
        let dm_fields: u32 = 0x0004_0000 | 0x0008_0000 | 0x0010_0000 | 0x0040_0000; // BPP | PELSW | PELSH | FREQ
        b[fields_off..fields_off + 4].copy_from_slice(&dm_fields.to_le_bytes());
        let bpp_off = if wide { 168 } else { 104 };
        b[bpp_off..bpp_off + 4].copy_from_slice(&32u32.to_le_bytes());
        b[bpp_off + 4..bpp_off + 8].copy_from_slice(&self.screen_w.to_le_bytes());
        b[bpp_off + 8..bpp_off + 12].copy_from_slice(&self.screen_h.to_le_bytes());
        b[bpp_off + 16..bpp_off + 20].copy_from_slice(&self.refresh_hz.to_le_bytes());
        cell.write_user(va, &b).is_some()
    }
}

pub fn is_window_api(dll: &str, name: &str) -> bool {
    if dll.eq_ignore_ascii_case("user32.dll") {
        matches!(
            name,
            "RegisterClassA"
                | "RegisterClassW"
                | "RegisterClassExA"
                | "RegisterClassExW"
                | "UnregisterClassA"
                | "UnregisterClassW"
                | "CreateWindowExA"
                | "CreateWindowExW"
                | "DestroyWindow"
                | "ShowWindow"
                | "UpdateWindow"
                | "IsWindow"
                | "IsWindowVisible"
                | "IsIconic"
                | "IsZoomed"
                | "GetClientRect"
                | "GetWindowRect"
                | "AdjustWindowRect"
                | "AdjustWindowRectEx"
                | "ClientToScreen"
                | "ScreenToClient"
                | "SetWindowPos"
                | "MoveWindow"
                | "GetWindowLongA"
                | "GetWindowLongW"
                | "GetWindowLongPtrA"
                | "GetWindowLongPtrW"
                | "SetWindowLongA"
                | "SetWindowLongW"
                | "SetWindowLongPtrA"
                | "SetWindowLongPtrW"
                | "SetWindowTextA"
                | "SetWindowTextW"
                | "GetWindowTextA"
                | "GetWindowTextW"
                | "GetDC"
                | "GetDCEx"
                | "GetWindowDC"
                | "ReleaseDC"
                | "GetDesktopWindow"
                | "GetForegroundWindow"
                | "GetActiveWindow"
                | "SetForegroundWindow"
                | "SetFocus"
                | "GetFocus"
                | "GetWindowThreadProcessId"
                | "MonitorFromWindow"
                | "MonitorFromPoint"
                | "MonitorFromRect"
                | "GetMonitorInfoA"
                | "GetMonitorInfoW"
                | "EnumDisplayMonitors"
                | "EnumDisplayDevicesA"
                | "EnumDisplayDevicesW"
                | "EnumDisplaySettingsA"
                | "EnumDisplaySettingsW"
                | "EnumDisplaySettingsExW"
                | "GetSystemMetrics"
                | "GetDpiForWindow"
                | "PeekMessageA"
                | "PeekMessageW"
                | "GetMessageA"
                | "GetMessageW"
                | "TranslateMessage"
                | "DispatchMessageA"
                | "DispatchMessageW"
                | "DefWindowProcA"
                | "DefWindowProcW"
                | "PostQuitMessage"
                | "PostMessageA"
                | "PostMessageW"
                | "SendMessageA"
                | "SendMessageW"
                | "GetCursorPos"
                | "SetCursorPos"
                | "ShowCursor"
                | "ClipCursor"
        )
    } else if dll.eq_ignore_ascii_case("gdi32.dll") {
        matches!(
            name,
            "CreateCompatibleDC"
                | "DeleteDC"
                | "GetDeviceCaps"
                | "D3DKMTOpenAdapterFromHdc"
                | "D3DKMTQueryAdapterInfo"
                | "D3DKMTCloseAdapter"
        )
    } else {
        false
    }
}

pub fn call_window_api(
    p: &mut WinProcess,
    dll: &str,
    name: &str,
    regs: &mut Regs,
    host: &mut impl Host,
) -> Option<u64> {
    let a = |i: usize| win64_arg(&p.cell, regs, i).unwrap_or(0);
    if dll.eq_ignore_ascii_case("gdi32.dll") {
        return Some(match name {
            "CreateCompatibleDC" => {
                let hdc = HDC_FIRST + p.windows.next_hdc_idx * 4;
                p.windows.next_hdc_idx += 1;
                hdc
            }
            "DeleteDC" => 1,
            "GetDeviceCaps" => {
                p.windows.sync_display(host);
                match a(1) as i32 {
                    HORZRES => p.windows.screen_w as u64,
                    VERTRES => p.windows.screen_h as u64,
                    BITSPIXEL => 32,
                    LOGPIXELSX | LOGPIXELSY => 96,
                    VREFRESH => p.windows.refresh_hz as u64,
                    _ => 0,
                }
            }
            "D3DKMTOpenAdapterFromHdc" => {
                let ptr = a(0);
                let mut hdr = [0u8; 8];
                if ptr == 0 || p.cell.read_user(ptr, &mut hdr).is_none() {
                    return Some(0xC000_000D);
                }
                let adapter = p.windows.next_adapter;
                p.windows.next_adapter += 1;
                p.windows.d3dkmt_adapters.insert(adapter, HMONITOR_PRIMARY);
                // D3DKMT_OPENADAPTERFROMHDC: hDc(8), hAdapter(4), AdapterLuid(8), VidPnSourceId(4)
                let _ = p.cell.write_user(ptr + 8, &adapter.to_le_bytes());
                let _ = p.cell.write_user(ptr + 12, &1u32.to_le_bytes());
                let _ = p.cell.write_user(ptr + 16, &0u32.to_le_bytes());
                let _ = p.cell.write_user(ptr + 20, &0u32.to_le_bytes());
                0 // STATUS_SUCCESS
            }
            "D3DKMTQueryAdapterInfo" => 0,
            "D3DKMTCloseAdapter" => {
                let ptr = a(0);
                let mut b = [0u8; 4];
                if ptr != 0 && p.cell.read_user(ptr, &mut b).is_some() {
                    p.windows.d3dkmt_adapters.remove(&u32::from_le_bytes(b));
                }
                0
            }
            _ => return None,
        });
    }

    if !dll.eq_ignore_ascii_case("user32.dll") {
        return None;
    }

    Some(match name {
        "RegisterClassA" | "RegisterClassW" => {
            // WNDCLASSA/W on x64: lpfnWndProc at +8, lpszClassName at +64
            let ptr = a(0);
            let mut b = [0u8; 72];
            if ptr == 0 || p.cell.read_user(ptr, &mut b).is_none() {
                return Some(0);
            }
            let wndproc = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let cls_va = u64::from_le_bytes(b[64..72].try_into().unwrap());
            let wide = name.ends_with('W');
            let cls = if wide {
                read_utf16z(&p.cell, cls_va, 128)
            } else {
                read_cstr(&p.cell, cls_va, 128)
            }
            .unwrap_or_else(|| String::from("SexWindow"));
            p.windows.register_class(&cls, wndproc)
        }
        "RegisterClassExA" | "RegisterClassExW" => {
            // WNDCLASSEXA/W on x64: lpfnWndProc at +8, lpszClassName at +64
            let ptr = a(0);
            let mut b = [0u8; 72];
            if ptr == 0 || p.cell.read_user(ptr, &mut b).is_none() {
                return Some(0);
            }
            let wndproc = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let cls_va = u64::from_le_bytes(b[64..72].try_into().unwrap());
            let wide = name.ends_with('W');
            let cls = if wide {
                read_utf16z(&p.cell, cls_va, 128)
            } else {
                read_cstr(&p.cell, cls_va, 128)
            }
            .unwrap_or_else(|| String::from("SexWindow"));
            p.windows.register_class(&cls, wndproc)
        }
        "UnregisterClassA" | "UnregisterClassW" => 1,
        "CreateWindowExA" | "CreateWindowExW" => {
            let wide = name.ends_with('W');
            let ex_style = a(0) as u32;
            let cls = if wide {
                read_utf16z(&p.cell, a(1), 128)
            } else {
                read_cstr(&p.cell, a(1), 128)
            }
            .unwrap_or_else(|| String::from("SexWindow"));
            let title = if wide {
                read_utf16z(&p.cell, a(2), 256)
            } else {
                read_cstr(&p.cell, a(2), 256)
            }
            .unwrap_or_default();
            let style = a(3) as u32;
            let x = a(4) as i32;
            let y = a(5) as i32;
            let w = a(6) as i32;
            let h = a(7) as i32;
            let hinstance = a(10);
            p.windows
                .create_window(ex_style, &cls, &title, style, x, y, w, h, hinstance, host)
        }
        "DestroyWindow" => {
            let hwnd = a(0);
            p.windows.destroy_window(hwnd, host) as u64
        }
        "ShowWindow" => {
            let hwnd = a(0);
            let cmd = a(1) as i32;
            let Some(w) = p.windows.windows.get_mut(&hwnd) else {
                return Some(0);
            };
            let prev = w.visible as u64;
            match cmd {
                SW_HIDE => w.visible = false,
                SW_MINIMIZE => {
                    w.minimized = true;
                    w.visible = true;
                }
                SW_MAXIMIZE => {
                    w.maximized = true;
                    w.minimized = false;
                    w.visible = true;
                }
                SW_RESTORE => {
                    w.minimized = false;
                    w.maximized = false;
                    w.visible = true;
                }
                _ => {
                    w.visible = true;
                    w.minimized = false;
                }
            }
            prev
        }
        "UpdateWindow" => p.windows.windows.contains_key(&a(0)) as u64,
        "IsWindow" => p.windows.windows.contains_key(&a(0)) as u64,
        "IsWindowVisible" => p.windows.windows.get(&a(0)).map_or(0, |w| w.visible as u64),
        "IsIconic" => p.windows.windows.get(&a(0)).map_or(0, |w| w.minimized as u64),
        "IsZoomed" => p.windows.windows.get(&a(0)).map_or(0, |w| w.maximized as u64),
        "GetClientRect" => {
            let (hwnd, rect_va) = (a(0), a(1));
            let Some(r) = p.windows.windows.get(&hwnd).map(|w| w.client_rect) else {
                return Some(0);
            };
            p.cell.write_user(rect_va, &r.to_bytes()).is_some() as u64
        }
        "GetWindowRect" => {
            let (hwnd, rect_va) = (a(0), a(1));
            let Some(r) = p.windows.windows.get(&hwnd).map(|w| w.rect) else {
                return Some(0);
            };
            p.cell.write_user(rect_va, &r.to_bytes()).is_some() as u64
        }
        "AdjustWindowRect" | "AdjustWindowRectEx" => {
            let rect_va = a(0);
            let style = a(1) as u32;
            let mut b = [0u8; 16];
            if rect_va == 0 || p.cell.read_user(rect_va, &mut b).is_none() {
                return Some(0);
            }
            let r = adjust_rect(Rect::from_bytes(&b), style);
            p.cell.write_user(rect_va, &r.to_bytes()).is_some() as u64
        }
        "ClientToScreen" => {
            let (hwnd, pt_va) = (a(0), a(1));
            let mut b = [0u8; 8];
            let Some(w) = p.windows.windows.get(&hwnd) else {
                return Some(0);
            };
            if p.cell.read_user(pt_va, &mut b).is_none() {
                return Some(0);
            }
            let x = i32::from_le_bytes(b[0..4].try_into().unwrap()) + w.rect.left;
            let y = i32::from_le_bytes(b[4..8].try_into().unwrap()) + w.rect.top;
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&x.to_le_bytes());
            out[4..8].copy_from_slice(&y.to_le_bytes());
            p.cell.write_user(pt_va, &out).is_some() as u64
        }
        "ScreenToClient" => {
            let (hwnd, pt_va) = (a(0), a(1));
            let mut b = [0u8; 8];
            let Some(w) = p.windows.windows.get(&hwnd) else {
                return Some(0);
            };
            if p.cell.read_user(pt_va, &mut b).is_none() {
                return Some(0);
            }
            let x = i32::from_le_bytes(b[0..4].try_into().unwrap()) - w.rect.left;
            let y = i32::from_le_bytes(b[4..8].try_into().unwrap()) - w.rect.top;
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&x.to_le_bytes());
            out[4..8].copy_from_slice(&y.to_le_bytes());
            p.cell.write_user(pt_va, &out).is_some() as u64
        }
        "SetWindowPos" => {
            let (hwnd, _after, x, y, cx, cy, flags) = (
                a(0),
                a(1),
                a(2) as i32,
                a(3) as i32,
                a(4) as i32,
                a(5) as i32,
                a(6) as u32,
            );
            let Some(w) = p.windows.windows.get_mut(&hwnd) else {
                return Some(0);
            };
            if flags & SWP_NOMOVE == 0 {
                let rw = w.rect.right - w.rect.left;
                let rh = w.rect.bottom - w.rect.top;
                w.rect.left = x;
                w.rect.top = y;
                w.rect.right = x + rw;
                w.rect.bottom = y + rh;
            }
            if flags & SWP_NOSIZE == 0 && cx > 0 && cy > 0 {
                w.rect.right = w.rect.left + cx;
                w.rect.bottom = w.rect.top + cy;
                w.client_rect.right = cx;
                w.client_rect.bottom = cy;
                host.resize_window(w.surface_id, cx as u32, cy as u32);
            }
            if flags & SWP_SHOWWINDOW != 0 {
                w.visible = true;
            }
            if flags & SWP_HIDEWINDOW != 0 {
                w.visible = false;
            }
            1
        }
        "MoveWindow" => {
            let (hwnd, x, y, cx, cy) = (a(0), a(1) as i32, a(2) as i32, a(3) as i32, a(4) as i32);
            let Some(w) = p.windows.windows.get_mut(&hwnd) else {
                return Some(0);
            };
            if cx > 0 && cy > 0 {
                w.rect = Rect {
                    left: x,
                    top: y,
                    right: x + cx,
                    bottom: y + cy,
                };
                w.client_rect = Rect {
                    left: 0,
                    top: 0,
                    right: cx,
                    bottom: cy,
                };
                host.resize_window(w.surface_id, cx as u32, cy as u32);
            }
            1
        }
        "GetWindowLongA" | "GetWindowLongW" | "GetWindowLongPtrA" | "GetWindowLongPtrW" => {
            let (hwnd, idx) = (a(0), a(1) as i32);
            let Some(w) = p.windows.windows.get(&hwnd) else {
                return Some(0);
            };
            match idx {
                GWL_STYLE => w.style as u64,
                GWL_EXSTYLE => w.ex_style as u64,
                GWLP_WNDPROC => w.wndproc,
                GWLP_HINSTANCE => w.hinstance,
                GWLP_USERDATA => w.userdata,
                _ => 0,
            }
        }
        "SetWindowLongA" | "SetWindowLongW" | "SetWindowLongPtrA" | "SetWindowLongPtrW" => {
            let (hwnd, idx, val) = (a(0), a(1) as i32, a(2));
            let Some(w) = p.windows.windows.get_mut(&hwnd) else {
                return Some(0);
            };
            match idx {
                GWL_STYLE => {
                    let prev = w.style as u64;
                    w.style = val as u32;
                    prev
                }
                GWL_EXSTYLE => {
                    let prev = w.ex_style as u64;
                    w.ex_style = val as u32;
                    prev
                }
                GWLP_WNDPROC => {
                    let prev = w.wndproc;
                    w.wndproc = val;
                    prev
                }
                GWLP_HINSTANCE => {
                    let prev = w.hinstance;
                    w.hinstance = val;
                    prev
                }
                GWLP_USERDATA => {
                    let prev = w.userdata;
                    w.userdata = val;
                    prev
                }
                _ => 0,
            }
        }
        "SetWindowTextA" | "SetWindowTextW" => {
            let (hwnd, txt_va) = (a(0), a(1));
            let text = if name.ends_with('W') {
                read_utf16z(&p.cell, txt_va, 256)
            } else {
                read_cstr(&p.cell, txt_va, 256)
            }
            .unwrap_or_default();
            if let Some(w) = p.windows.windows.get_mut(&hwnd) {
                w.title = text;
                1
            } else {
                0
            }
        }
        "GetWindowTextA" | "GetWindowTextW" => {
            let (hwnd, buf_va, cap) = (a(0), a(1), a(2) as usize);
            let Some(title) = p.windows.windows.get(&hwnd).map(|w| w.title.clone()) else {
                return Some(0);
            };
            if name.ends_with('W') {
                write_utf16z(&mut p.cell, buf_va, cap, &title).unwrap_or(0) as u64
            } else {
                write_cstr(&mut p.cell, buf_va, cap, &title).unwrap_or(0) as u64
            }
        }
        "GetDC" | "GetDCEx" | "GetWindowDC" => {
            let hwnd = a(0);
            if hwnd == 0 {
                HDC_FIRST
            } else {
                p.windows.windows.get(&hwnd).map_or(0, |w| w.hdc)
            }
        }
        "ReleaseDC" => 1,
        "GetDesktopWindow" => HWND_DESKTOP,
        "GetForegroundWindow" => p.windows.foreground,
        "GetActiveWindow" => p.windows.foreground,
        "SetForegroundWindow" => {
            let hwnd = a(0);
            if p.windows.windows.contains_key(&hwnd) {
                p.windows.foreground = hwnd;
                1
            } else {
                0
            }
        }
        "SetFocus" => {
            let prev = p.windows.focus;
            p.windows.focus = a(0);
            prev
        }
        "GetFocus" => p.windows.focus,
        "GetWindowThreadProcessId" => {
            let (_hwnd, pid_va) = (a(0), a(1));
            if pid_va != 0 {
                let _ = p
                    .cell
                    .write_user(pid_va, &(process::PROCESS_ID as u32).to_le_bytes());
            }
            process::THREAD_ID as u64
        }
        "MonitorFromWindow" | "MonitorFromPoint" | "MonitorFromRect" => HMONITOR_PRIMARY,
        "GetMonitorInfoA" | "GetMonitorInfoW" => {
            let (hmon, ptr) = (a(0), a(1));
            if hmon != HMONITOR_PRIMARY || ptr == 0 {
                return Some(0);
            }
            p.windows.sync_display(host);
            let wide = name.ends_with('W');
            let mut sz_b = [0u8; 4];
            if p.cell.read_user(ptr, &mut sz_b).is_none() {
                return Some(0);
            }
            let req = u32::from_le_bytes(sz_b) as usize;
            let info = p.windows.monitor_info_bytes(wide);
            let n = req.min(info.len());
            if n < 40 {
                return Some(0);
            }
            let mut out = info[..n].to_vec();
            out[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            p.cell.write_user(ptr, &out).is_some() as u64
        }
        "EnumDisplayMonitors" => 1,
        "EnumDisplayDevicesA" | "EnumDisplayDevicesW" => {
            let (dev_num, ptr) = (a(1) as u32, a(2));
            if dev_num != 0 || ptr == 0 {
                return Some(0);
            }
            let wide = name.ends_with('W');
            let sz = if wide { 840usize } else { 424usize };
            let mut b = alloc::vec![0u8; sz];
            b[0..4].copy_from_slice(&(sz as u32).to_le_bytes());
            let dev_name = "\\\\.\\DISPLAY1";
            let dev_str = "SexOS NVK/Display GPU";
            if wide {
                for (i, u) in dev_name.encode_utf16().enumerate() {
                    b[4 + i * 2..6 + i * 2].copy_from_slice(&u.to_le_bytes());
                }
                for (i, u) in dev_str.encode_utf16().enumerate() {
                    b[68 + i * 2..70 + i * 2].copy_from_slice(&u.to_le_bytes());
                }
                b[324..328].copy_from_slice(&5u32.to_le_bytes()); // DISPLAY_DEVICE_ACTIVE | PRIMARY
            } else {
                b[4..4 + dev_name.len()].copy_from_slice(dev_name.as_bytes());
                b[36..36 + dev_str.len()].copy_from_slice(dev_str.as_bytes());
                b[164..168].copy_from_slice(&5u32.to_le_bytes());
            }
            p.cell.write_user(ptr, &b).is_some() as u64
        }
        "EnumDisplaySettingsA" | "EnumDisplaySettingsW" | "EnumDisplaySettingsExW" => {
            let (mode_num, dm_va) = (a(1) as u32, a(2));
            if dm_va == 0 {
                return Some(0);
            }
            if mode_num != u32::MAX && mode_num != u32::MAX - 1 && mode_num != 0 {
                return Some(0);
            }
            p.windows.sync_display(host);
            let wide = name.ends_with('W');
            p.windows.write_devmode(&mut p.cell, dm_va, wide) as u64
        }
        "GetSystemMetrics" => {
            p.windows.sync_display(host);
            match a(0) as i32 {
                SM_CXSCREEN | SM_CXVIRTUALSCREEN => p.windows.screen_w as u64,
                SM_CYSCREEN | SM_CYVIRTUALSCREEN => p.windows.screen_h as u64,
                SM_CMONITORS => 1,
                _ => 0,
            }
        }
        "GetDpiForWindow" => p.windows.windows.get(&a(0)).map_or(96, |w| w.dpi as u64),
        "PeekMessageA" | "PeekMessageW" => {
            let (msg_va, hwnd, min_m, max_m, remove) =
                (a(0), a(1), a(2) as u32, a(3) as u32, a(4) as u32);
            if let Some(m) = p.windows.pop_matching(hwnd, min_m, max_m, remove & PM_REMOVE != 0) {
                WindowManager::write_msg(&mut p.cell, msg_va, m) as u64
            } else {
                0
            }
        }
        "GetMessageA" | "GetMessageW" => {
            let (msg_va, hwnd, min_m, max_m) = (a(0), a(1), a(2) as u32, a(3) as u32);
            if let Some(m) = p.windows.pop_matching(hwnd, min_m, max_m, true) {
                let is_quit = m.message == WM_QUIT;
                WindowManager::write_msg(&mut p.cell, msg_va, m);
                (!is_quit) as u64
            } else {
                0
            }
        }
        "TranslateMessage" => 1,
        "DispatchMessageA" | "DispatchMessageW" => 0,
        "DefWindowProcA" | "DefWindowProcW" => {
            let (hwnd, msg) = (a(0), a(1) as u32);
            if msg == WM_CLOSE {
                p.windows.destroy_window(hwnd, host);
                p.windows.post_message(hwnd, WM_DESTROY, 0, 0, host.now_ms() as u32);
            }
            0
        }
        "PostQuitMessage" => {
            let code = a(0) as u32;
            p.windows.quit_code = Some(code);
            let time = host.now_ms() as u32;
            p.windows.post_message(0, WM_QUIT, code as u64, 0, time);
            0
        }
        "PostMessageA" | "PostMessageW" => {
            let (hwnd, msg, wp, lp) = (a(0), a(1) as u32, a(2), a(3));
            let time = host.now_ms() as u32;
            p.windows.post_message(hwnd, msg, wp, lp, time);
            1
        }
        "SendMessageA" | "SendMessageW" => {
            let (hwnd, msg, wp, lp) = (a(0), a(1) as u32, a(2), a(3));
            if msg == WM_SIZE {
                let w = (lp & 0xFFFF) as u32;
                let h = ((lp >> 16) & 0xFFFF) as u32;
                if w > 0 && h > 0 {
                    if let Some(win) = p.windows.windows.get_mut(&hwnd) {
                        win.client_rect.right = w as i32;
                        win.client_rect.bottom = h as i32;
                        host.resize_window(win.surface_id, w, h);
                    }
                }
            }
            let _ = wp;
            0
        }
        "GetCursorPos" => {
            let pt_va = a(0);
            let mut b = [0u8; 8];
            b[0..4].copy_from_slice(&p.windows.cursor_x.to_le_bytes());
            b[4..8].copy_from_slice(&p.windows.cursor_y.to_le_bytes());
            p.cell.write_user(pt_va, &b).is_some() as u64
        }
        "SetCursorPos" => {
            p.windows.cursor_x = a(0) as i32;
            p.windows.cursor_y = a(1) as i32;
            1
        }
        "ShowCursor" => {
            if a(0) != 0 {
                p.windows.cursor_count += 1;
            } else {
                p.windows.cursor_count -= 1;
            }
            p.windows.cursor_count as i64 as u64
        }
        "ClipCursor" => 1,
        _ => return None,
    })
}

/// Wine `win32u` / `user32` Unix-call bridge (`USER32_UNIXLIB`).
pub fn unix_call(p: &mut WinProcess, code: u32, args: u64, host: &mut impl Host) -> Outcome {
    let read64 = |cell: &Cell, off: u64| -> Option<u64> {
        let mut b = [0u8; 8];
        cell.read_user(args + off, &mut b)?;
        Some(u64::from_le_bytes(b))
    };
    let res = match code {
        // 1: create_window { title_ptr, width, height, style -> out hwnd }
        1 => {
            let Some(title_va) = read64(&p.cell, 0) else {
                return Outcome::Return(crate::nt::STATUS_ACCESS_VIOLATION);
            };
            let w = read64(&p.cell, 8).unwrap_or(1280) as i32;
            let h = read64(&p.cell, 16).unwrap_or(720) as i32;
            let style = read64(&p.cell, 24).unwrap_or(0x10CF_0000) as u32;
            let title = read_cstr(&p.cell, title_va, 256).unwrap_or_else(|| String::from("Crossdress"));
            let hwnd = p.windows.create_window(0, "WineWindow", &title, style, 0, 0, w, h, p.base, host);
            let _ = p.cell.write_user(args + 32, &hwnd.to_le_bytes());
            crate::nt::STATUS_SUCCESS
        }
        // 2: destroy_window { hwnd }
        2 => {
            let Some(hwnd) = read64(&p.cell, 0) else {
                return Outcome::Return(crate::nt::STATUS_ACCESS_VIOLATION);
            };
            p.windows.destroy_window(hwnd, host);
            crate::nt::STATUS_SUCCESS
        }
        // 3: get_surface_id { hwnd -> out surface_id }
        3 => {
            let Some(hwnd) = read64(&p.cell, 0) else {
                return Outcome::Return(crate::nt::STATUS_ACCESS_VIOLATION);
            };
            let sid = p.windows.surface_for_hwnd(hwnd).unwrap_or(0);
            let _ = p.cell.write_user(args + 8, &sid.to_le_bytes());
            crate::nt::STATUS_SUCCESS
        }
        _ => crate::nt::STATUS_NOT_IMPLEMENTED,
    };
    Outcome::Return(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::{Host, WinProcess};
    use alloc::vec;
    use drag_vmm::memory::Ram;

    #[derive(Default)]
    struct TestHost {
        created: Vec<(String, u32, u32, u32)>,
        destroyed: Vec<u64>,
        resized: Vec<(u64, u32, u32)>,
        next_surface: u64,
    }
    impl Host for TestHost {
        fn output(&mut self, _: u32, _: &[u8]) {}
        fn now_ms(&mut self) -> u64 {
            100
        }
        fn sleep(&mut self, _: u32) {}
        fn create_window(&mut self, title: &str, w: u32, h: u32, style: u32) -> u64 {
            self.next_surface += 1;
            self.created.push((String::from(title), w, h, style));
            0x5EC5_0000 + self.next_surface
        }
        fn destroy_window(&mut self, surface_id: u64) {
            self.destroyed.push(surface_id);
        }
        fn resize_window(&mut self, surface_id: u64, w: u32, h: u32) {
            self.resized.push((surface_id, w, h));
        }
        fn display_metrics(&mut self) -> (u32, u32, u32) {
            (2560, 1440, 120)
        }
    }

    #[test]
    fn create_window_monitor_d3dkmt_and_resize_bridge() {
        let mut p = WinProcess::load(Ram::new(16 << 20).unwrap(), crate::TEST_EXE).unwrap();
        let mut host = TestHost::default();
        let hwnd = p.windows.create_window(
            0,
            "DXVKWindow",
            "CyberGame",
            WS_VISIBLE | WS_CAPTION,
            100,
            80,
            1920,
            1080,
            p.base,
            &mut host,
        );
        assert_ne!(hwnd, 0);
        assert_eq!(host.created.len(), 1);
        assert_eq!(host.created[0].0, "CyberGame");
        assert_eq!(p.windows.surface_for_hwnd(hwnd), Some(0x5EC5_0001));
        assert_eq!(p.windows.window_extent(hwnd), (1920, 1080));

        // Exercise user32 GetClientRect & GetSystemMetrics & D3DKMTOpenAdapterFromHdc
        let scratch = process::STACK_TOP - 0x400;
        let mut regs = p.initial_state().regs;
        regs.rcx = SM_CXVIRTUALSCREEN as u64;
        assert_eq!(
            call_window_api(&mut p, "user32.dll", "GetSystemMetrics", &mut regs, &mut host),
            Some(2560)
        );
        regs.rcx = hwnd;
        regs.rdx = scratch;
        assert_eq!(
            call_window_api(&mut p, "user32.dll", "GetClientRect", &mut regs, &mut host),
            Some(1)
        );
        let mut rect_bytes = [0u8; 16];
        p.cell.read_user(scratch, &mut rect_bytes).unwrap();
        assert_eq!(Rect::from_bytes(&rect_bytes).width(), 1920);
        assert_eq!(Rect::from_bytes(&rect_bytes).height(), 1080);

        // GetDC -> D3DKMTOpenAdapterFromHdc
        regs.rcx = hwnd;
        let hdc = call_window_api(&mut p, "user32.dll", "GetDC", &mut regs, &mut host).unwrap();
        assert_ne!(hdc, 0);
        p.cell.write_user(scratch, &hdc.to_le_bytes()).unwrap();
        regs.rcx = scratch;
        assert_eq!(
            call_window_api(&mut p, "gdi32.dll", "D3DKMTOpenAdapterFromHdc", &mut regs, &mut host),
            Some(0)
        );
        let mut adapter = [0u8; 4];
        p.cell.read_user(scratch + 8, &mut adapter).unwrap();
        assert_eq!(u32::from_le_bytes(adapter), D3DKMT_ADAPTER_FIRST);

        // SetWindowPos resize propagates to Host::resize_window
        let mut stack_args = [0u8; 24];
        stack_args[0..8].copy_from_slice(&1280u64.to_le_bytes()); // cx
        stack_args[8..16].copy_from_slice(&720u64.to_le_bytes()); // cy
        stack_args[16..24].copy_from_slice(&0u64.to_le_bytes()); // flags
        p.cell.write_user(regs.rsp + 0x28, &stack_args).unwrap();
        {
            let g = &mut regs;
            g.rcx = hwnd;
            g.rdx = 0;
            g.r8 = 0;
            g.r9 = 0;
        }
        assert_eq!(
            call_window_api(&mut p, "user32.dll", "SetWindowPos", &mut regs, &mut host),
            Some(1)
        );
        assert_eq!(host.resized, vec![(0x5EC5_0001, 1280, 720)]);

        // DestroyWindow tears down host surface
        regs.rcx = hwnd;
        assert_eq!(
            call_window_api(&mut p, "user32.dll", "DestroyWindow", &mut regs, &mut host),
            Some(1)
        );
        assert_eq!(host.destroyed, vec![0x5EC5_0001]);
    }
}
