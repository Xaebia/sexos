// SPDX-License-Identifier: GPL-3.0-only
//! Crossdress Vulkan bridge: a Windows program's Vulkan calls, carried from its cell to
//! the host's real driver (Mesa NVK on SexOS, any Vulkan driver in the host tests).
//!
//! The guest side is a small `vulkan-1.dll` (`guest/`): every Vulkan function there
//! stores its arguments in 8-byte slots and makes one host call with the command's
//! number and the slots' address. [`Bridge::call`] is the host side of that call.
//!
//! Windows x64 and System V x86-64 lay out every Vulkan structure the same way
//! (gen/make_vk_thunks.py proves the sizes and offsets against the Vulkan headers for
//! both targets), so nothing is converted field by field. What differs is the address
//! space: a pointer in the cell is a guest address. For each call the bridge copies the
//! structures out of the cell into an arena, follows every pointer in them (the list of
//! pointers per structure is generated from vk.xml, `tables.rs`), and gives the driver
//! host pointers to the copies. After the call, whatever the driver wrote goes back to
//! the cell at the addresses the program gave, with the program's own pointers left in
//! place.
//!
//! Handles are the driver's own values and are never dereferenced by the program.
//! GUESS, named: nothing checks that a handle the program passes is one the driver made,
//! so a Windows program can crash the host program that runs it, as it can on Wine. It
//! cannot reach further: the host program is an ordinary SexOS program.
//!
//! Not carried: allocation callbacks (the driver always gets NULL), debug callbacks, and
//! every command or extension the generator reports as unsupported; such extensions are
//! hidden from the program (`tables::EXTENSIONS` lists what may be shown).
#![no_std]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod cell;
pub mod table;
pub mod tables;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::ffi::CStr;
use table::{Fixup, Kind, Len, Mode, PKind};
use tables::{cmd, BY_STYPE, COMMANDS, EXTENSIONS, STRUCTS};

/// The host call number of a command is its index in `tables::COMMANDS`. This one asks
/// whether command `slots[0]` exists in the host driver (1) or not (0); the guest's
/// vkGetInstanceProcAddr and vkGetDeviceProcAddr use it.
pub const QUERY_COMMAND: u64 = 0x8000_0001;
/// The version of this call interface; the guest DLL refuses to start on another.
pub const QUERY_VERSION: u64 = 0x8000_0002;
/// Host call: nothing but the recorded commands that come with it.
pub const FLUSH: u64 = 0x8000_0003;
/// The most words of recorded commands one call may bring (the guest's list is 64 Ki words).
pub const BATCH_WORDS_MAX: u64 = 1 << 20;
pub const VERSION: u64 = 1;

pub const VK_SUCCESS: i32 = 0;
pub const VK_INCOMPLETE: i32 = 5;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: i32 = -1;
pub const VK_ERROR_MEMORY_MAP_FAILED: i32 = -5;
pub const VK_ERROR_EXTENSION_NOT_PRESENT: i32 = -7;
pub const VK_ERROR_UNKNOWN: i32 = -13;
pub const VK_SUBOPTIMAL_KHR: i32 = 1000001003;
pub const VK_ERROR_OUT_OF_DATE_KHR: i32 = -1000001004;
const VK_WHOLE_SIZE: u64 = !0;
const WIN32_SURFACE: &str = "VK_KHR_win32_surface";
/// VkExtensionProperties: a 256-byte name and a version.
const EXTENSION_PROPERTIES: usize = 260;

/// The cell's memory, as the bridge needs it.
pub trait GuestMem {
    /// Copies guest memory at `va` out; false when any byte is not the program's.
    fn read(&self, va: u64, out: &mut [u8]) -> bool;
    fn write(&mut self, va: u64, data: &[u8]) -> bool;
    /// The guest address at which the program can reach the host memory
    /// `host..host+len` (what vkMapMemory returned), or None when it cannot.
    fn expose(&mut self, host: *mut u8, len: u64) -> Option<u64>;
    /// The program is done with what `expose` returned as `va` (vkUnmapMemory).
    fn conceal(&mut self, va: u64) { let _ = va; }
}

/// The host's Vulkan driver and window system.
pub trait Platform {
    /// vkGetInstanceProcAddr of the host driver; 0 when it has no such command.
    fn proc_addr(&mut self, instance: u64, name: &CStr) -> usize;
    /// The host instance extension that stands in for VK_KHR_win32_surface
    /// (NUL-terminated), or None when the host has no window surfaces.
    fn surface_extension(&self) -> Option<&'static CStr>;
    /// Makes a host surface for the Windows window `hwnd`: Ok(VkSurfaceKHR) or Err(VkResult).
    fn create_surface(&mut self, instance: u64, hinstance: u64, hwnd: u64) -> Result<u64, i32>;
    /// The size of the window behind the surfaces, for a host whose surfaces have none of
    /// their own (a headless one reports "any size", which a Windows surface never does
    /// and VKD3D takes for "no window yet"). None: the host's surfaces say their size.
    fn surface_extent(&mut self) -> Option<(u32, u32)> { None }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub calls: u64,
    /// Of those, commands the guest recorded and sent along with a later call.
    pub batched: u64,
    /// Calls refused before they reached the driver (unreadable arguments, no such command).
    pub refused: u64,
    /// Bytes copied out of the cell.
    pub copied: u64,
    /// pNext structures the bridge does not know and left out of a chain.
    pub dropped_links: u64,
    /// Pointers that could not be read and were passed as NULL.
    pub nulled: u64,
}

const CHUNK_WORDS: usize = 8192;
/// Most bytes one call may copy out of the cell.
const CALL_BUDGET: u64 = 1 << 30;

/// Memory for one call's copies; 8-byte aligned, addresses stable until `reset`.
#[derive(Default)]
struct Arena { chunks: Vec<Vec<u64>>, big: Vec<Vec<u64>>, cur: usize, used: usize, total: u64 }

impl Arena {
    fn reset(&mut self) { self.big.clear(); self.cur = 0; self.used = 0; self.total = 0; }
    fn alloc(&mut self, bytes: u64) -> Option<*mut u8> {
        self.total = self.total.checked_add(bytes)?;
        if self.total > CALL_BUDGET { return None; }
        let words = (bytes as usize).div_ceil(8).max(1);
        if words > CHUNK_WORDS {
            let mut v = Vec::new();
            v.try_reserve_exact(words).ok()?;
            v.resize(words, 0u64);
            self.big.push(v);
            return self.big.last_mut().map(|v| v.as_mut_ptr() as *mut u8);
        }
        if self.chunks.is_empty() || self.used + words > CHUNK_WORDS {
            if !self.chunks.is_empty() { self.cur += 1; }
            self.used = 0;
            if self.cur >= self.chunks.len() { self.chunks.push(alloc::vec![0u64; CHUNK_WORDS]); }
        }
        let at = self.used;
        self.used += words;
        let part = &mut self.chunks[self.cur][at..at + words];
        part.fill(0);
        Some(part.as_mut_ptr() as *mut u8)
    }
}

/// What goes back into the cell after the driver returns.
enum Back {
    Data { guest: u64, host: *mut u8, len: u64 },
    Structs { guest: u64, host: *mut u8, id: u16, count: u64 },
}

/// The arguments of one host driver call.
#[derive(Default, Clone, Copy)]
pub struct Args { pub ints: [u64; 14], pub n: usize, pub floats: [f32; 4], pub nf: usize }

/// Every Vulkan command, called the System V way: integer arguments in order, the float
/// arguments in XMM0-3. Extra arguments are harmless (the caller cleans the stack), and
/// only integers ever reach the stack, so one signature fits all commands.
type Raw = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, f32, f32, f32, f32, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;

unsafe fn invoke(f: usize, a: &Args) -> u64 {
    let f: Raw = core::mem::transmute(f);
    let i = &a.ints;
    f(i[0], i[1], i[2], i[3], i[4], i[5], a.floats[0], a.floats[1], a.floats[2], a.floats[3], i[6], i[7], i[8], i[9], i[10], i[11], i[12], i[13])
}

fn struct_by_stype(stype: u32) -> Option<u16> {
    BY_STYPE.binary_search_by_key(&stype, |e| e.0).ok().map(|i| BY_STYPE[i].1)
}

/// True when the bridge can carry every command and structure of this extension.
pub fn extension_supported(name: &str) -> bool { EXTENSIONS.binary_search(&name).is_ok() }

fn result(r: i32) -> u64 { r as u32 as u64 }

unsafe fn field(base: *const u8, off: u32, size: u8) -> u64 {
    let p = base.add(off as usize);
    match size {
        1 => *p as u64,
        2 => (p as *const u16).read_unaligned() as u64,
        4 => (p as *const u32).read_unaligned() as u64,
        _ => (p as *const u64).read_unaligned(),
    }
}

/// One Windows process's Vulkan state on the host.
#[derive(Default)]
pub struct Bridge {
    arena: Arena,
    backs: Vec<Back>,
    /// Host function per command: 0 not looked up yet, 1 the driver has none.
    procs: Vec<usize>,
    /// The instance the commands are looked up with (the newest live one).
    instance: u64,
    /// Live instances in creation order, so destroying the newest falls back to an older one.
    instances: Vec<u64>,
    /// Live VkSwapchainKHR -> extent `(width, height)` it was created with.
    swapchains: BTreeMap<u64, (u32, u32)>,
    /// VkDeviceMemory -> allocation size, for vkMapMemory with VK_WHOLE_SIZE.
    allocations: BTreeMap<u64, u64>,
    /// VkDeviceMemory -> the guest address its mapping was given.
    mapped: BTreeMap<u64, u64>,
    /// VkDescriptorUpdateTemplate -> bytes of pData one update reads.
    templates: BTreeMap<u64, u64>,
    /// Set by a host whose cell has more than one thread: a command that waits
    /// (`vkWaitForFences`, `vkWaitSemaphores`, `vkAcquireNextImageKHR`) only looks, and
    /// when the wait is not over `retry_ms` asks the host to let the cell's other
    /// threads run and make the same call again. One vCPU serves all the cell's threads,
    /// so a wait inside the host would stop the thread that ends it.
    pub poll_waits: bool,
    /// With `poll_waits`, set before a call: another thread of the cell could run, so a
    /// waiting command only looks and never waits in the host.
    pub others_run: bool,
    /// The host's clock, set before a call (for the waits' timeouts).
    pub now_ms: u64,
    /// After a call: make this call again in so many milliseconds (its result is not one).
    pub retry_ms: Option<u32>,
    /// Waits that go on: the call's slots address -> when it began.
    waits: BTreeMap<u64, u64>,
    pub counters: Counters,
}

impl Bridge {
    pub fn new() -> Bridge { Bridge::default() }

    /// The host side of the guest DLL's call as a cell makes it: first the commands the
    /// guest recorded since its last call (`words` 8-byte words at `batch_va`: entries of
    /// {index | slot count << 32, entry length in words}, slots, copied data), in their
    /// order, then command `index` itself. Returns what goes to RAX.
    pub fn call_batched(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u64, slots_va: u64, batch_va: u64, words: u64) -> u64 {
        let mut at = 0u64;
        while at + 2 <= words && words <= BATCH_WORDS_MAX {
            let mut head = [0u8; 16];
            if !mem.read(batch_va + at * 8, &mut head) { self.counters.refused += 1; break; }
            let (first, len) = (u64::from_le_bytes(head[..8].try_into().unwrap()), u64::from_le_bytes(head[8..].try_into().unwrap()));
            // An entry that does not fit what the guest said it recorded ends the list.
            if len < 2 + (first >> 32) || at + len > words { self.counters.refused += 1; break; }
            self.counters.batched += 1;
            self.call(mem, plat, first & 0xFFFF_FFFF, batch_va + (at + 2) * 8);
            at += len;
        }
        if index == FLUSH { return 0; }
        self.call(mem, plat, index, slots_va)
    }

    /// The host side of the guest DLL's one call: command `index`, arguments in 8-byte
    /// slots at guest address `slots_va`. Returns what goes to RAX.
    pub fn call(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u64, slots_va: u64) -> u64 {
        self.counters.calls += 1;
        if index == QUERY_VERSION { return VERSION; }
        if index == QUERY_COMMAND {
            let mut b = [0u8; 8];
            if !mem.read(slots_va, &mut b) { return 0; }
            let i = u64::from_le_bytes(b);
            if i >= COMMANDS.len() as u64 || !matches!(COMMANDS[i as usize].mode, Mode::Plain | Mode::Special) { return 0; }
            // The two Windows surface commands are the bridge's own.
            if matches!(i as u32, cmd::vkCreateWin32SurfaceKHR | cmd::vkGetPhysicalDeviceWin32PresentationSupportKHR) {
                return (self.instance != 0 && plat.surface_extension().is_some()) as u64;
            }
            // A loader's command that a bare driver lacks: the bridge answers it itself.
            if COMMANDS[i as usize].name == "vkEnumerateInstanceLayerProperties\0" { return 1; }
            return (self.proc(plat, i as u32) != 0) as u64;
        }
        if index >= COMMANDS.len() as u64 { self.counters.refused += 1; return result(VK_ERROR_UNKNOWN); }
        let index = index as u32;
        let c = &COMMANDS[index as usize];
        let mut slots = [0u64; 14];
        let n = c.params.len().min(14);
        let mut raw = [0u8; 14 * 8];
        if n > 0 && !mem.read(slots_va, &mut raw[..n * 8]) { self.counters.refused += 1; return result(VK_ERROR_UNKNOWN); }
        for (i, s) in slots.iter_mut().enumerate().take(n) { *s = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()); }
        // No layers, when the host is a driver without a loader in front (NVK on SexOS).
        if c.name == "vkEnumerateInstanceLayerProperties\0" && self.proc(plat, index) == 0 {
            return if slots[0] != 0 && mem.write(slots[0], &0u32.to_le_bytes()) { 0 } else { result(VK_ERROR_UNKNOWN) };
        }
        self.arena.reset();
        self.backs.clear();
        // The slot of a waiting command's timeout (nanoseconds).
        let wait_slot = match c.name {
            "vkWaitForFences\0" => Some(4),
            "vkWaitSemaphores\0" | "vkWaitSemaphoresKHR\0" | "vkAcquireNextImageKHR\0" => Some(2),
            _ => None,
        };
        // A fence or semaphore wait keeps a short real timeout: a GPU service may publish
        // how far it got only to a caller that waits (the SexOS NVIDIA service does), and
        // a wait that only looks would then never see the end. Work the GPU has not
        // finished does not need the cell's other threads; a wait for something nobody
        // submitted yet ends after this one millisecond and lets them run. While one of
        // them could run now, the wait only looks: it would stop that thread too.
        const LOOK_NS: u64 = 1_000_000;
        let waited = match wait_slot {
            Some(w) if self.poll_waits && slots[w] != 0 => {
                let asked = slots[w];
                slots[w] = if c.name == "vkAcquireNextImageKHR\0" || self.others_run { 0 } else { asked.min(LOOK_NS) };
                Some(asked)
            }
            _ => None,
        };
        self.retry_ms = None;
        // A swapchain created before a host window resize is out of date: return
        // VK_ERROR_OUT_OF_DATE_KHR before calling the driver so no semaphore or fence is
        // signaled for an acquire the program will discard.
        if !self.swapchains.is_empty() && matches!(c.name, "vkAcquireNextImageKHR\0" | "vkAcquireNextImage2KHR\0") {
            let sc = if c.name == "vkAcquireNextImageKHR\0" {
                Some(slots[1])
            } else {
                let mut b = [0u8; 8];
                mem.read(slots[1].wrapping_add(16), &mut b).then(|| u64::from_le_bytes(b))
            };
            if let Some(&(sw, sh)) = sc.and_then(|h| self.swapchains.get(&h)) {
                if let Some((ww, wh)) = plat.surface_extent().filter(|&(w, h)| w > 0 && h > 0) {
                    if (sw, sh) != (ww, wh) {
                        self.waits.remove(&slots_va);
                        return result(VK_ERROR_OUT_OF_DATE_KHR);
                    }
                }
            }
        }
        let mut r = match c.mode {
            Mode::Plain => self.plain(mem, plat, index, &slots),
            Mode::Special => self.special(mem, plat, index, &slots),
            Mode::Unsupported | Mode::Guest => None,
        };
        self.backs.clear();
        match c.name {
            "vkCreateSwapchainKHR\0" if r == Some(0) && slots[1] != 0 && slots[3] != 0 => {
                let mut ext = [0u8; 8];
                let mut sc = [0u8; 8];
                if mem.read(slots[1].wrapping_add(44), &mut ext) && mem.read(slots[3], &mut sc) {
                    let h = u64::from_le_bytes(sc);
                    if h != 0 {
                        self.swapchains.insert(h, (u32::from_le_bytes(ext[..4].try_into().unwrap()), u32::from_le_bytes(ext[4..].try_into().unwrap())));
                    }
                }
            }
            "vkDestroySwapchainKHR\0" => { self.swapchains.remove(&slots[1]); }
            "vkQueuePresentKHR\0" if !self.swapchains.is_empty() && slots[1] != 0 && matches!(r, Some(v) if v == 0 || v == result(VK_SUBOPTIMAL_KHR)) => {
                // Report out-of-date *after* the driver's present ran so wait semaphores
                // were consumed properly.
                if let Some((ww, wh)) = plat.surface_extent().filter(|&(w, h)| w > 0 && h > 0) {
                    let mut info = [0u8; 32];
                    if mem.read(slots[1].wrapping_add(32), &mut info) {
                        let count = u32::from_le_bytes(info[0..4].try_into().unwrap()).min(16) as u64;
                        let list = u64::from_le_bytes(info[8..16].try_into().unwrap());
                        let results = u64::from_le_bytes(info[24..32].try_into().unwrap());
                        let mut ood = false;
                        for i in 0..count {
                            let mut sc_b = [0u8; 8];
                            if list == 0 || !mem.read(list + i * 8, &mut sc_b) { break; }
                            let sc = u64::from_le_bytes(sc_b);
                            if let Some(&(sw, sh)) = self.swapchains.get(&sc) {
                                if (sw, sh) != (ww, wh) {
                                    ood = true;
                                    if results != 0 { let _ = mem.write(results + i * 4, &VK_ERROR_OUT_OF_DATE_KHR.to_le_bytes()); }
                                }
                            }
                        }
                        if ood { r = Some(result(VK_ERROR_OUT_OF_DATE_KHR)); }
                    }
                }
            }
            _ => {}
        }
        // Keep the reported surface size in sync with the host window: fill it in for a
        // headless surface (0xFFFF_FFFF) and update it if the host window was resized
        // after the surface was created.
        let caps = match c.name { "vkGetPhysicalDeviceSurfaceCapabilitiesKHR\0" => Some(slots[2]), "vkGetPhysicalDeviceSurfaceCapabilities2KHR\0" => Some(slots[2].wrapping_add(16)), _ => None };
        if let (Some(caps), Some(0)) = (caps, r) {
            let mut cur = [0u8; 8];
            if caps != 0 && mem.read(caps + 8, &mut cur) {
                let (cur_w, cur_h) = (u32::from_le_bytes(cur[..4].try_into().unwrap()), u32::from_le_bytes(cur[4..].try_into().unwrap()));
                if let Some((w, h)) = plat.surface_extent().filter(|&(w, h)| w > 0 && h > 0) {
                    let mut e = [0u8; 8];
                    e[..4].copy_from_slice(&w.to_le_bytes());
                    e[4..].copy_from_slice(&h.to_le_bytes());
                    if cur_w == u32::MAX {
                        // Headless surface: currentExtent, minImageExtent, maxImageExtent.
                        for at in [8, 16, 24] { let _ = mem.write(caps + at, &e); }
                    } else if (cur_w, cur_h) != (w, h) {
                        let _ = mem.write(caps + 8, &e);
                        let mut mm = [0u8; 16];
                        if mem.read(caps + 16, &mut mm) {
                            let min_w = u32::from_le_bytes(mm[0..4].try_into().unwrap()).min(w);
                            let min_h = u32::from_le_bytes(mm[4..8].try_into().unwrap()).min(h);
                            let max_w = u32::from_le_bytes(mm[8..12].try_into().unwrap()).max(w);
                            let max_h = u32::from_le_bytes(mm[12..16].try_into().unwrap()).max(h);
                            mm[0..4].copy_from_slice(&min_w.to_le_bytes());
                            mm[4..8].copy_from_slice(&min_h.to_le_bytes());
                            mm[8..12].copy_from_slice(&max_w.to_le_bytes());
                            mm[12..16].copy_from_slice(&max_h.to_le_bytes());
                            let _ = mem.write(caps + 16, &mm);
                        }
                    }
                }
            }
        }
        if let Some(timeout_ns) = waited {
            const VK_NOT_READY: u64 = 1;
            const VK_TIMEOUT: u64 = 2;
            let began = *self.waits.entry(slots_va).or_insert(self.now_ms);
            if matches!(r, Some(VK_NOT_READY | VK_TIMEOUT)) {
                if self.now_ms.saturating_sub(began).saturating_mul(1_000_000) < timeout_ns { self.retry_ms = Some(1); return VK_TIMEOUT; }
                self.waits.remove(&slots_va);
                return VK_TIMEOUT;
            }
            self.waits.remove(&slots_va);
        }
        match r {
            Some(v) => v,
            None => { self.counters.refused += 1; result(VK_ERROR_UNKNOWN) }
        }
    }

    /// The host driver's function for command `index`, or 0.
    fn proc(&mut self, plat: &mut impl Platform, index: u32) -> usize {
        if self.procs.len() != COMMANDS.len() { self.procs = alloc::vec![0; COMMANDS.len()]; }
        let known = self.procs[index as usize];
        if known != 0 { return if known == 1 { 0 } else { known }; }
        let name = COMMANDS[index as usize].name;
        let global = matches!(name, "vkCreateInstance\0" | "vkEnumerateInstanceExtensionProperties\0" | "vkEnumerateInstanceLayerProperties\0" | "vkEnumerateInstanceVersion\0");
        if !global && self.instance == 0 { return 0; }
        let Ok(cname) = CStr::from_bytes_with_nul(name.as_bytes()) else { return 0 };
        let f = plat.proc_addr(if global { 0 } else { self.instance }, cname);
        self.procs[index as usize] = if f == 0 { 1 } else { f };
        f
    }

    fn forget_procs(&mut self) { self.procs.clear(); }

    // ---- copying in --------------------------------------------------------------

    fn copy_data(&mut self, mem: &impl GuestMem, guest: u64, bytes: u64, back: bool) -> Option<*mut u8> {
        let host = self.arena.alloc(bytes)?;
        if bytes > 0 && !mem.read(guest, unsafe { core::slice::from_raw_parts_mut(host, bytes as usize) }) { return None; }
        self.counters.copied += bytes;
        if back && bytes > 0 { self.backs.push(Back::Data { guest, host, len: bytes }); }
        Some(host)
    }

    fn copy_str(&mut self, mem: &impl GuestMem, guest: u64) -> Option<*mut u8> {
        // Strings in Vulkan are names: short. Read in steps so the end of a page is no problem.
        let mut bytes = Vec::new();
        let mut one = [0u8; 1];
        loop {
            if bytes.len() >= 4096 || !mem.read(guest + bytes.len() as u64, &mut one) { return None; }
            bytes.push(one[0]);
            if one[0] == 0 { break; }
        }
        let host = self.arena.alloc(bytes.len() as u64)?;
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), host, bytes.len()); }
        self.counters.copied += bytes.len() as u64;
        Some(host)
    }

    fn copy_structs(&mut self, mem: &impl GuestMem, id: u16, guest: u64, count: u64, io: bool, depth: u32) -> Option<*mut u8> {
        if depth > 32 { return None; }
        let s = &STRUCTS[id as usize];
        let size = s.size as u64;
        let host = self.copy_data(mem, guest, size.checked_mul(count)?, false)?;
        for i in 0..count {
            let h = unsafe { host.add((i * size) as usize) };
            for f in s.fixups { self.fix(mem, h, f, io, depth)?; }
        }
        if io && count > 0 { self.backs.push(Back::Structs { guest, host, id, count }); }
        Some(host)
    }

    /// Replaces the guest pointer at `f.off` of the host copy `h` with a host pointer to
    /// a copy of what it points at, or with NULL when that cannot be read. None only when
    /// the call's memory budget is spent.
    fn fix(&mut self, mem: &impl GuestMem, h: *mut u8, f: &Fixup, io: bool, depth: u32) -> Option<()> {
        let slot = unsafe { h.add(f.off as usize) } as *mut u64;
        let g = unsafe { slot.read_unaligned() };
        if g == 0 { return Some(()); }
        let set = |v: u64| unsafe { slot.write_unaligned(v) };
        if let Some(c) = &f.cond {
            let v = unsafe { field(h, c.off, c.size) } as u32;
            if !c.values.contains(&v) { set(0); return Some(()); }
        }
        let n = match f.len {
            Len::One => 1,
            Len::Const(n) => n as u64,
            Len::Field { off, size, add, div } => (unsafe { field(h, off, size) } + add as u64) / div.max(1) as u64,
            _ => 0,
        };
        let copied = match f.kind {
            Kind::PNext => {
                // Find the first structure of the chain the bridge knows; its own pNext
                // member takes the chain on from there.
                let (mut g, mut hops, mut found) = (g, 0, None);
                while g != 0 && hops < 64 {
                    let mut head = [0u8; 16];
                    if !mem.read(g, &mut head) { break; }
                    let stype = u32::from_le_bytes(head[..4].try_into().unwrap());
                    if let Some(id) = struct_by_stype(stype) { found = self.copy_structs(mem, id, g, 1, io, depth + 1); break; }
                    self.counters.dropped_links += 1;
                    g = u64::from_le_bytes(head[8..].try_into().unwrap());
                    hops += 1;
                }
                if g == 0 || hops >= 64 { set(0); return Some(()); }
                found
            }
            Kind::Struct(id) => {
                if n == 0 { set(0); return Some(()); }
                // A structure with an sType that does not carry it is a pointer the
                // program left uninitialised because Vulkan ignores it in this case.
                let want = STRUCTS[id as usize].stype;
                let mut head = [0u8; 4];
                if want != 0 && (!mem.read(g, &mut head) || u32::from_le_bytes(head) != want) { None }
                else { self.copy_structs(mem, id, g, n, f.out, depth + 1) }
            }
            Kind::Data(elem) => {
                if n == 0 { set(0); return Some(()); }
                match n.checked_mul(elem as u64) { Some(bytes) => self.copy_data(mem, g, bytes, f.out), None => None }
            }
            Kind::Str => self.copy_str(mem, g),
            Kind::StrArray => {
                if n == 0 { set(0); return Some(()); }
                match n.checked_mul(8).and_then(|bytes| self.copy_data(mem, g, bytes, false)) {
                    Some(list) => {
                        for i in 0..n as usize {
                            let e = unsafe { (list as *mut u64).add(i) };
                            let s = unsafe { e.read_unaligned() };
                            let p = if s == 0 { None } else { self.copy_str(mem, s) };
                            unsafe { e.write_unaligned(p.map_or(0, |p| p as u64)); }
                        }
                        Some(list)
                    }
                    None => None,
                }
            }
        };
        match copied {
            Some(p) => set(p as u64),
            None => {
                // Out of the call's memory budget: the call fails as a whole.
                if self.arena.total > CALL_BUDGET { return None; }
                self.counters.nulled += 1;
                set(0);
            }
        }
        Some(())
    }

    fn param_len(&self, mem: &impl GuestMem, len: Len, slots: &[u64; 14]) -> Option<u64> {
        Some(match len {
            Len::One => 1,
            Len::Const(n) => n as u64,
            Len::Param { param, add, div } => (slots[param as usize].checked_add(add as u64)?) / div.max(1) as u64,
            Len::ParamDeref { param, size } => {
                let p = slots[param as usize];
                if p == 0 { return Some(0); }
                let mut b = [0u8; 8];
                if !mem.read(p, &mut b[..size as usize]) { return None; }
                u64::from_le_bytes(b)
            }
            Len::ParamMember { param, off, size } => {
                let mut b = [0u8; 8];
                if !mem.read(slots[param as usize].checked_add(off as u64)?, &mut b[..size as usize]) { return None; }
                u64::from_le_bytes(b)
            }
            Len::Nul | Len::Field { .. } => 0,
        })
    }

    /// Copies a command's arguments out of the cell. None when an argument the command
    /// needs cannot be read.
    fn prepare(&mut self, mem: &impl GuestMem, index: u32, slots: &[u64; 14]) -> Option<Args> {
        let c = &COMMANDS[index as usize];
        let mut a = Args::default();
        for (i, p) in c.params.iter().enumerate() {
            let v = slots[i];
            let int = match p.kind {
                PKind::F32 => { a.floats[a.nf] = f32::from_bits(v as u32); a.nf += 1; continue; }
                PKind::Val => v,
                PKind::Null => 0,
                _ if v == 0 => 0,
                PKind::Str => self.copy_str(mem, v)? as u64,
                PKind::InStruct(id) | PKind::IoStruct(id) => {
                    let n = self.param_len(mem, p.len, slots)?;
                    self.copy_structs(mem, id, v, n, matches!(p.kind, PKind::IoStruct(_)), 0)? as u64
                }
                PKind::InData(elem) | PKind::IoData(elem) => {
                    let n = self.param_len(mem, p.len, slots)?;
                    self.copy_data(mem, v, n.checked_mul(elem as u64)?, matches!(p.kind, PKind::IoData(_)))? as u64
                }
            };
            a.ints[a.n] = int;
            a.n += 1;
        }
        Some(a)
    }

    /// Writes what the driver returned through pointers back into the cell.
    fn finish(&mut self, mem: &mut impl GuestMem) {
        for b in self.backs.drain(..) {
            match b {
                Back::Data { guest, host, len } => { mem.write(guest, unsafe { core::slice::from_raw_parts(host, len as usize) }); }
                Back::Structs { guest, host, id, count } => {
                    let s = &STRUCTS[id as usize];
                    let size = s.size as u64;
                    for i in 0..count {
                        let all = unsafe { core::slice::from_raw_parts(host.add((i * size) as usize), size as usize) };
                        // Everything but the pointers: those stay the program's own.
                        let mut at = 0usize;
                        for f in s.fixups {
                            let off = f.off as usize;
                            if off > at { mem.write(guest + i * size + at as u64, &all[at..off]); }
                            at = off + 8;
                        }
                        if at < all.len() { mem.write(guest + i * size + at as u64, &all[at..]); }
                    }
                }
            }
        }
    }

    fn plain(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u32, slots: &[u64; 14]) -> Option<u64> {
        let f = self.proc(plat, index);
        if f == 0 { return None; }
        let a = self.prepare(mem, index, slots)?;
        let r = unsafe { invoke(f, &a) };
        self.finish(mem);
        Some(r)
    }

    // ---- commands with code of their own ------------------------------------------

    fn special(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u32, slots: &[u64; 14]) -> Option<u64> {
        match index {
            cmd::vkCreateInstance => {
                self.instance_free_lookup();
                let f = self.proc(plat, index);
                if f == 0 { return None; }
                let a = self.prepare(mem, index, slots)?;
                // VkInstanceCreateInfo: enabledExtensionCount at 48, ppEnabledExtensionNames at 56.
                let info = a.ints[0] as *mut u8;
                if !info.is_null() {
                    let (count, names) = unsafe { (field(info, 48, 4), field(info, 56, 8) as *mut u64) };
                    for i in 0..count as usize {
                        if names.is_null() { break; }
                        let e = unsafe { names.add(i) };
                        let s = unsafe { e.read_unaligned() } as *const core::ffi::c_char;
                        if s.is_null() { continue; }
                        if unsafe { CStr::from_ptr(s) }.to_bytes() == WIN32_SURFACE.as_bytes() {
                            let Some(host) = plat.surface_extension() else { return Some(result(VK_ERROR_EXTENSION_NOT_PRESENT)) };
                            unsafe { e.write_unaligned(host.as_ptr() as u64); }
                        }
                    }
                }
                let r = unsafe { invoke(f, &a) };
                if r as u32 as i32 == VK_SUCCESS && a.ints[2] != 0 {
                    let inst = unsafe { (a.ints[2] as *const u64).read_unaligned() };
                    if !self.instances.contains(&inst) { self.instances.push(inst); }
                    self.instance = inst;
                    self.forget_procs();
                }
                self.finish(mem);
                Some(r)
            }
            cmd::vkDestroyInstance => {
                let r = self.plain(mem, plat, index, slots);
                self.instances.retain(|&i| i != slots[0]);
                if slots[0] == self.instance {
                    self.instance = self.instances.last().copied().unwrap_or(0);
                    self.forget_procs();
                }
                if self.instances.is_empty() {
                    self.allocations.clear();
                    self.mapped.clear();
                    self.templates.clear();
                    self.swapchains.clear();
                }
                r
            }
            cmd::vkEnumerateInstanceExtensionProperties => self.extensions(mem, plat, index, None, slots[0], slots[1], slots[2]),
            cmd::vkEnumerateDeviceExtensionProperties => self.extensions(mem, plat, index, Some(slots[0]), slots[1], slots[2], slots[3]),
            cmd::vkCreateWin32SurfaceKHR => {
                // VkWin32SurfaceCreateInfoKHR: hinstance at 24, hwnd at 32.
                let mut info = [0u8; 40];
                if !mem.read(slots[1], &mut info) { return None; }
                let hinstance = u64::from_le_bytes(info[24..32].try_into().unwrap());
                let hwnd = u64::from_le_bytes(info[32..40].try_into().unwrap());
                Some(match plat.create_surface(slots[0], hinstance, hwnd) {
                    Ok(surface) => { if !mem.write(slots[3], &surface.to_le_bytes()) { return None; } result(VK_SUCCESS) }
                    Err(e) => result(e),
                })
            }
            // Every queue family of the host driver can present to a Crossdress window.
            cmd::vkGetPhysicalDeviceWin32PresentationSupportKHR => Some(1),
            cmd::vkAllocateMemory => {
                let f = self.proc(plat, index);
                if f == 0 { return None; }
                let a = self.prepare(mem, index, slots)?;
                let r = unsafe { invoke(f, &a) };
                if r as u32 as i32 == VK_SUCCESS && a.ints[1] != 0 && a.ints[3] != 0 {
                    // VkMemoryAllocateInfo: allocationSize at 16.
                    let (size, memory) = unsafe { (field(a.ints[1] as *const u8, 16, 8), (a.ints[3] as *const u64).read_unaligned()) };
                    self.allocations.insert(memory, size);
                }
                self.finish(mem);
                Some(r)
            }
            cmd::vkFreeMemory => {
                self.allocations.remove(&slots[1]);
                if let Some(va) = self.mapped.remove(&slots[1]) { mem.conceal(va); }
                self.plain(mem, plat, index, slots)
            }
            cmd::vkUnmapMemory => {
                if let Some(va) = self.mapped.remove(&slots[1]) { mem.conceal(va); }
                self.plain(mem, plat, index, slots)
            }
            cmd::vkUnmapMemory2 | cmd::vkUnmapMemory2KHR => {
                // VkMemoryUnmapInfo: memory at 24.
                let mut info = [0u8; 32];
                if !mem.read(slots[1], &mut info) { return None; }
                if let Some(va) = self.mapped.remove(&u64::from_le_bytes(info[24..32].try_into().unwrap())) { mem.conceal(va); }
                self.plain(mem, plat, index, slots)
            }
            cmd::vkMapMemory => self.map(mem, plat, index, slots[0], slots[1], slots[2], slots[3], slots[5], |f, out| {
                let a = Args { ints: [slots[0], slots[1], slots[2], slots[3], slots[4], out, 0, 0, 0, 0, 0, 0, 0, 0], n: 6, ..Args::default() };
                unsafe { invoke(f, &a) }
            }),
            cmd::vkMapMemory2 | cmd::vkMapMemory2KHR => {
                // VkMemoryMapInfo: memory at 24, offset at 32, size at 40.
                let a = self.prepare(mem, index, slots)?;
                let info = a.ints[1] as *const u8;
                if info.is_null() { return None; }
                let (memory, offset, size) = unsafe { (field(info, 24, 8), field(info, 32, 8), field(info, 40, 8)) };
                self.map(mem, plat, index, slots[0], memory, offset, size, slots[2], |f, out| {
                    let a = Args { ints: [slots[0], info as u64, out, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], n: 3, ..Args::default() };
                    unsafe { invoke(f, &a) }
                })
            }
            cmd::vkCreateDescriptorUpdateTemplate | cmd::vkCreateDescriptorUpdateTemplateKHR => {
                let f = self.proc(plat, index);
                if f == 0 { return None; }
                let a = self.prepare(mem, index, slots)?;
                let r = unsafe { invoke(f, &a) };
                if r as u32 as i32 == VK_SUCCESS && a.ints[1] != 0 && a.ints[3] != 0 {
                    let bytes = unsafe { template_bytes(a.ints[1] as *const u8) };
                    self.templates.insert(unsafe { (a.ints[3] as *const u64).read_unaligned() }, bytes);
                }
                self.finish(mem);
                Some(r)
            }
            cmd::vkDestroyDescriptorUpdateTemplate | cmd::vkDestroyDescriptorUpdateTemplateKHR => { self.templates.remove(&slots[1]); self.plain(mem, plat, index, slots) }
            // (device, descriptorSet, template, pData)
            cmd::vkUpdateDescriptorSetWithTemplate | cmd::vkUpdateDescriptorSetWithTemplateKHR => self.with_template(mem, plat, index, slots, 2, 3),
            // (commandBuffer, template, layout, set, pData)
            cmd::vkCmdPushDescriptorSetWithTemplate | cmd::vkCmdPushDescriptorSetWithTemplateKHR => self.with_template(mem, plat, index, slots, 1, 4),
            _ => None,
        }
    }

    /// Before the first instance exists nothing was looked up with one; a second
    /// instance takes over the lookups (the driver's functions do not depend on it).
    fn instance_free_lookup(&mut self) { if self.instance == 0 { self.forget_procs(); } }

    #[allow(clippy::too_many_arguments)]
    fn map(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u32, device: u64, memory: u64, offset: u64, size: u64, out_va: u64,
           call: impl FnOnce(usize, u64) -> u64) -> Option<u64> {
        let f = self.proc(plat, index);
        if f == 0 { return None; }
        let mut host: u64 = 0;
        let r = call(f, &mut host as *mut u64 as u64);
        if r as u32 as i32 != VK_SUCCESS { return Some(r); }
        let len = if size == VK_WHOLE_SIZE { self.allocations.get(&memory).copied().unwrap_or(0).saturating_sub(offset) } else { size };
        let guest = if len == 0 { None } else { mem.expose(host as *mut u8, len) };
        match guest {
            Some(g) if mem.write(out_va, &g.to_le_bytes()) => { self.mapped.insert(memory, g); Some(r) }
            _ => {
                // The program cannot reach this memory: undo the mapping and say so.
                if let Ok(i) = COMMANDS.binary_search_by(|c| c.name.cmp("vkUnmapMemory\0")) {
                    let unmap = self.proc(plat, i as u32);
                    if unmap != 0 { unsafe { invoke(unmap, &Args { ints: [device, memory, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], n: 2, ..Args::default() }); } }
                }
                Some(result(VK_ERROR_MEMORY_MAP_FAILED))
            }
        }
    }

    fn with_template(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u32, slots: &[u64; 14], template: usize, data: usize) -> Option<u64> {
        let f = self.proc(plat, index);
        if f == 0 { return None; }
        let bytes = *self.templates.get(&slots[template])?;
        let mut a = Args::default();
        a.ints[..=data].copy_from_slice(&slots[..=data]);
        a.n = data + 1;
        a.ints[data] = if slots[data] == 0 { 0 } else { self.copy_data(mem, slots[data], bytes, false)? as u64 };
        Some(unsafe { invoke(f, &a) })
    }

    /// vkEnumerate{Instance,Device}ExtensionProperties: the host's list, without what
    /// the bridge cannot carry, and with the host's surface extension shown under its
    /// Windows name.
    #[allow(clippy::too_many_arguments)]
    fn extensions(&mut self, mem: &mut impl GuestMem, plat: &mut impl Platform, index: u32, device: Option<u64>, layer_va: u64, count_va: u64, out_va: u64) -> Option<u64> {
        let f = self.proc(plat, index);
        if f == 0 { return None; }
        // No layers run on the host side for the program.
        if layer_va != 0 { if count_va != 0 { mem.write(count_va, &0u32.to_le_bytes()); } return Some(result(VK_SUCCESS)); }
        let host_surface = plat.surface_extension();
        let mut list: Vec<[u8; EXTENSION_PROPERTIES]> = Vec::new();
        loop {
            let mut count: u32 = 0;
            let call = |count: &mut u32, out: u64| {
                let mut a = Args::default();
                let mut put = |v: u64| { a.ints[a.n] = v; a.n += 1; };
                if let Some(d) = device { put(d); }
                put(0);
                put(count as *mut u32 as u64);
                put(out);
                unsafe { invoke(f, &a) as u32 as i32 }
            };
            let r = call(&mut count, 0);
            if r != VK_SUCCESS { return Some(result(r)); }
            list.clear();
            list.resize(count as usize, [0u8; EXTENSION_PROPERTIES]);
            let r = call(&mut count, list.as_mut_ptr() as u64);
            if r == VK_INCOMPLETE { continue; }
            if r != VK_SUCCESS { return Some(result(r)); }
            list.truncate(count as usize);
            break;
        }
        let mut shown: Vec<[u8; EXTENSION_PROPERTIES]> = Vec::new();
        for e in &list {
            let end = e[..256].iter().position(|&b| b == 0).unwrap_or(256);
            let Ok(name) = core::str::from_utf8(&e[..end]) else { continue };
            if host_surface.is_some_and(|h| h.to_bytes() == name.as_bytes()) {
                let mut w = [0u8; EXTENSION_PROPERTIES];
                w[..WIN32_SURFACE.len()].copy_from_slice(WIN32_SURFACE.as_bytes());
                w[256..].copy_from_slice(&6u32.to_le_bytes());
                shown.push(w);
            } else if name != WIN32_SURFACE && extension_supported(name) {
                shown.push(*e);
            }
        }
        let mut b = [0u8; 4];
        if count_va == 0 || !mem.read(count_va, &mut b) { return None; }
        if out_va == 0 {
            if !mem.write(count_va, &(shown.len() as u32).to_le_bytes()) { return None; }
            return Some(result(VK_SUCCESS));
        }
        let room = u32::from_le_bytes(b) as usize;
        let n = room.min(shown.len());
        for (i, e) in shown.iter().take(n).enumerate() {
            if !mem.write(out_va + (i * EXTENSION_PROPERTIES) as u64, e) { return None; }
        }
        if !mem.write(count_va, &(n as u32).to_le_bytes()) { return None; }
        Some(result(if n < shown.len() { VK_INCOMPLETE } else { VK_SUCCESS }))
    }
}

/// How many bytes of `pData` an update with this template reads, from the host copy of
/// its VkDescriptorUpdateTemplateCreateInfo (descriptorUpdateEntryCount at 20,
/// pDescriptorUpdateEntries at 24; an entry is 32 bytes: descriptorCount at 8,
/// descriptorType at 12, offset at 16, stride at 24).
unsafe fn template_bytes(info: *const u8) -> u64 {
    let (count, entries) = (field(info, 20, 4), field(info, 24, 8) as *const u8);
    let mut bytes = 0u64;
    if entries.is_null() { return 0; }
    for i in 0..count {
        let e = entries.add((i * 32) as usize);
        let (n, ty, offset, stride) = (field(e, 8, 4), field(e, 12, 4) as u32, field(e, 16, 8), field(e, 24, 8));
        if n == 0 { continue; }
        let end = match ty {
            // Inline uniform block: descriptorCount is a byte count.
            1000138000 => offset.saturating_add(n),
            // Texel buffer views and acceleration structures: one handle each.
            4 | 5 | 1000150000 | 1000165000 => offset.saturating_add((n - 1).saturating_mul(stride)).saturating_add(8),
            // VkDescriptorImageInfo and VkDescriptorBufferInfo are both 24 bytes.
            _ => offset.saturating_add((n - 1).saturating_mul(stride)).saturating_add(24),
        };
        bytes = bytes.max(end);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_sorted_and_whole() {
        assert!(EXTENSIONS.windows(2).all(|w| w[0] < w[1]));
        assert!(BY_STYPE.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(COMMANDS.windows(2).all(|w| w[0].name < w[1].name));
        assert!(COMMANDS.iter().all(|c| c.name.ends_with('\0') && (c.mode == Mode::Unsupported || c.params.len() <= 14)));
        for s in STRUCTS.iter() {
            let mut at = 0;
            for f in s.fixups {
                assert!(f.off >= at && f.off + 8 <= s.size, "{}", s.name);
                at = f.off + 8;
                if let Kind::Struct(id) = f.kind { assert!((id as usize) < STRUCTS.len()); }
            }
        }
        assert_eq!(COMMANDS[cmd::vkCreateInstance as usize].name, "vkCreateInstance\0");
        assert!(extension_supported("VK_KHR_swapchain") && extension_supported(WIN32_SURFACE));
        assert!(!extension_supported("VK_EXT_debug_utils"));
    }

    #[test]
    fn template_size_covers_the_last_element() {
        // One entry: 3 image infos from offset 16, stride 32 -> 16 + 2*32 + 24.
        let mut entry = [0u8; 32];
        entry[8..12].copy_from_slice(&3u32.to_le_bytes());
        entry[12..16].copy_from_slice(&1u32.to_le_bytes());
        entry[16..24].copy_from_slice(&16u64.to_le_bytes());
        entry[24..32].copy_from_slice(&32u64.to_le_bytes());
        let mut info = [0u8; 72];
        info[20..24].copy_from_slice(&1u32.to_le_bytes());
        info[24..32].copy_from_slice(&(entry.as_ptr() as u64).to_le_bytes());
        assert_eq!(unsafe { template_bytes(info.as_ptr()) }, 104);
    }

    struct Mem { base: u64, bytes: Vec<u8> }
    impl Mem {
        fn new(size: usize) -> Self { Self { base: 0x10_0000, bytes: alloc::vec![0u8; size] } }
        fn put_bytes(&mut self, off: usize, data: &[u8]) { self.bytes[off..off + data.len()].copy_from_slice(data); }
        fn put_u32(&mut self, off: usize, v: u32) { self.put_bytes(off, &v.to_le_bytes()); }
        fn put_i32(&mut self, off: usize, v: i32) { self.put_bytes(off, &v.to_le_bytes()); }
        fn put_u64(&mut self, off: usize, v: u64) { self.put_bytes(off, &v.to_le_bytes()); }
        fn get_u32(&self, off: usize) -> u32 { u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) }
        fn get_i32(&self, off: usize) -> i32 { i32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) }
        fn get_u64(&self, off: usize) -> u64 { u64::from_le_bytes(self.bytes[off..off + 8].try_into().unwrap()) }
        fn va(&self, off: usize) -> u64 { self.base + off as u64 }
    }
    impl GuestMem for Mem {
        fn read(&self, va: u64, out: &mut [u8]) -> bool {
            let Some(off) = va.checked_sub(self.base).and_then(|o| usize::try_from(o).ok()) else { return false };
            let Some(end) = off.checked_add(out.len()) else { return false };
            if end > self.bytes.len() { return false; }
            out.copy_from_slice(&self.bytes[off..end]);
            true
        }
        fn write(&mut self, va: u64, data: &[u8]) -> bool {
            let Some(off) = va.checked_sub(self.base).and_then(|o| usize::try_from(o).ok()) else { return false };
            let Some(end) = off.checked_add(data.len()) else { return false };
            if end > self.bytes.len() { return false; }
            self.bytes[off..end].copy_from_slice(data);
            true
        }
        fn expose(&mut self, _: *mut u8, _: u64) -> Option<u64> { None }
    }

    use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static MOCK_NEXT_INST: AtomicU64 = AtomicU64::new(0x1111);
    static MOCK_NEXT_SC: AtomicU64 = AtomicU64::new(0xA001);
    static MOCK_DESTROYED_INST: AtomicU64 = AtomicU64::new(0);
    static MOCK_ACQUIRE_CALLS: AtomicU32 = AtomicU32::new(0);
    static MOCK_PRESENT_CALLS: AtomicU32 = AtomicU32::new(0);
    static MOCK_CAPS_W: AtomicU32 = AtomicU32::new(640);
    static MOCK_CAPS_H: AtomicU32 = AtomicU32::new(480);

    unsafe extern "C" fn mock_create_instance(_info: u64, _alloc: u64, out: *mut u64) -> i32 {
        *out = MOCK_NEXT_INST.fetch_add(0x1111, Relaxed);
        0
    }
    unsafe extern "C" fn mock_destroy_instance(inst: u64, _alloc: u64) {
        MOCK_DESTROYED_INST.store(inst, Relaxed);
    }
    unsafe extern "C" fn mock_create_swapchain(_dev: u64, _info: u64, _alloc: u64, out: *mut u64) -> i32 {
        *out = MOCK_NEXT_SC.fetch_add(1, Relaxed);
        0
    }
    unsafe extern "C" fn mock_destroy_swapchain(_dev: u64, _sc: u64, _alloc: u64) {}
    unsafe extern "C" fn mock_acquire(_dev: u64, _sc: u64, _to: u64, _sem: u64, _fence: u64, out: *mut u32) -> i32 {
        MOCK_ACQUIRE_CALLS.fetch_add(1, Relaxed);
        *out = 0;
        0
    }
    unsafe extern "C" fn mock_acquire2(_dev: u64, _info: u64, out: *mut u32) -> i32 {
        MOCK_ACQUIRE_CALLS.fetch_add(1, Relaxed);
        *out = 0;
        0
    }
    unsafe extern "C" fn mock_present(_q: u64, _info: u64) -> i32 {
        MOCK_PRESENT_CALLS.fetch_add(1, Relaxed);
        0
    }
    unsafe extern "C" fn mock_caps(_pd: u64, _surf: u64, caps: *mut u8) -> i32 {
        let (w, h) = (MOCK_CAPS_W.load(Relaxed), MOCK_CAPS_H.load(Relaxed));
        core::ptr::write_unaligned(caps.add(8) as *mut u32, w);
        core::ptr::write_unaligned(caps.add(12) as *mut u32, h);
        core::ptr::write_unaligned(caps.add(16) as *mut u32, 320);
        core::ptr::write_unaligned(caps.add(20) as *mut u32, 240);
        core::ptr::write_unaligned(caps.add(24) as *mut u32, 800);
        core::ptr::write_unaligned(caps.add(28) as *mut u32, 600);
        0
    }
    unsafe extern "C" fn mock_caps2(_pd: u64, _info: u64, caps2: *mut u8) -> i32 {
        mock_caps(0, 0, caps2.add(16))
    }

    struct MockPlat { extent: (u32, u32) }
    impl Platform for MockPlat {
        fn proc_addr(&mut self, _inst: u64, name: &CStr) -> usize {
            match name.to_bytes() {
                b"vkCreateInstance" => mock_create_instance as *const () as usize,
                b"vkDestroyInstance" => mock_destroy_instance as *const () as usize,
                b"vkCreateSwapchainKHR" => mock_create_swapchain as *const () as usize,
                b"vkDestroySwapchainKHR" => mock_destroy_swapchain as *const () as usize,
                b"vkAcquireNextImageKHR" => mock_acquire as *const () as usize,
                b"vkAcquireNextImage2KHR" => mock_acquire2 as *const () as usize,
                b"vkQueuePresentKHR" => mock_present as *const () as usize,
                b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => mock_caps as *const () as usize,
                b"vkGetPhysicalDeviceSurfaceCapabilities2KHR" => mock_caps2 as *const () as usize,
                _ => 0,
            }
        }
        fn surface_extension(&self) -> Option<&'static CStr> { Some(c"VK_SEXOS_surface") }
        fn create_surface(&mut self, _: u64, _: u64, _: u64) -> Result<u64, i32> { Ok(0x5001) }
        fn surface_extent(&mut self) -> Option<(u32, u32)> { Some(self.extent) }
    }

    fn cmd_index(name: &str) -> u64 {
        COMMANDS.iter().position(|c| c.name == name).unwrap() as u64
    }

    #[test]
    fn resize_after_surface_create_updates_caps_and_returns_out_of_date() {
        MOCK_NEXT_INST.store(0x1111, Relaxed);
        MOCK_NEXT_SC.store(0xA001, Relaxed);
        MOCK_ACQUIRE_CALLS.store(0, Relaxed);
        MOCK_PRESENT_CALLS.store(0, Relaxed);
        MOCK_CAPS_W.store(640, Relaxed);
        MOCK_CAPS_H.store(480, Relaxed);

        let mut b = Bridge::new();
        let mut m = Mem::new(4096);
        let mut plat = MockPlat { extent: (640, 480) };

        let slots = m.va(0);
        // Create instance.
        m.put_u32(0x100, 1); // VkInstanceCreateInfo sType (dummy)
        m.put_u64(0x00, m.va(0x100));
        m.put_u64(0x08, 0);
        m.put_u64(0x10, m.va(0x200));
        assert_eq!(b.call(&mut m, &mut plat, cmd::vkCreateInstance as u64, slots), 0);

        // Create swapchain at initial 640x480.
        m.put_u32(0x300, 1000001000);
        m.put_u32(0x300 + 44, 640);
        m.put_u32(0x300 + 48, 480);
        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, m.va(0x300));
        m.put_u64(0x10, 0);
        m.put_u64(0x18, m.va(0x208));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkCreateSwapchainKHR\0"), slots), 0);
        let sc1 = m.get_u64(0x208);

        // Matching size: acquire and present succeed.
        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, sc1);
        m.put_u64(0x10, 0);
        m.put_u64(0x18, 0);
        m.put_u64(0x20, 0);
        m.put_u64(0x28, m.va(0x210));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkAcquireNextImageKHR\0"), slots), 0);
        assert_eq!(MOCK_ACQUIRE_CALLS.load(Relaxed), 1);

        // Resize host window to 1024x768 after surface & swapchain creation.
        plat.extent = (1024, 768);

        // vkQueuePresentKHR still invokes driver (consumes wait semaphores) and returns OUT_OF_DATE.
        m.put_u64(0x400, sc1);
        m.put_u32(0x410, 0);
        m.put_i32(0x420, 0);
        m.put_u32(0x500, 1000001001);
        m.put_u32(0x500 + 32, 1);
        m.put_u64(0x500 + 40, m.va(0x400));
        m.put_u64(0x500 + 48, m.va(0x410));
        m.put_u64(0x500 + 56, m.va(0x420));
        m.put_u64(0x00, 0x9001);
        m.put_u64(0x08, m.va(0x500));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkQueuePresentKHR\0"), slots), result(VK_ERROR_OUT_OF_DATE_KHR));
        assert_eq!(MOCK_PRESENT_CALLS.load(Relaxed), 1);
        assert_eq!(m.get_i32(0x420), VK_ERROR_OUT_OF_DATE_KHR);

        // vkAcquireNextImageKHR returns OUT_OF_DATE without calling driver.
        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, sc1);
        m.put_u64(0x28, m.va(0x210));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkAcquireNextImageKHR\0"), slots), result(VK_ERROR_OUT_OF_DATE_KHR));
        assert_eq!(MOCK_ACQUIRE_CALLS.load(Relaxed), 1);

        // vkAcquireNextImage2KHR also returns OUT_OF_DATE without calling driver.
        m.put_u32(0x600, 1000060010);
        m.put_u64(0x600 + 16, sc1);
        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, m.va(0x600));
        m.put_u64(0x10, m.va(0x210));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkAcquireNextImage2KHR\0"), slots), result(VK_ERROR_OUT_OF_DATE_KHR));
        assert_eq!(MOCK_ACQUIRE_CALLS.load(Relaxed), 1);

        // Capabilities report new size 1024x768 and widen maxImageExtent accordingly.
        m.put_u64(0x00, 0xB001);
        m.put_u64(0x08, 0x5001);
        m.put_u64(0x10, m.va(0x700));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkGetPhysicalDeviceSurfaceCapabilitiesKHR\0"), slots), 0);
        assert_eq!((m.get_u32(0x708), m.get_u32(0x70C)), (1024, 768));
        assert_eq!((m.get_u32(0x710), m.get_u32(0x714)), (320, 240));
        assert_eq!((m.get_u32(0x718), m.get_u32(0x71C)), (1024, 768));

        // Capabilities2KHR also updates surfaceCapabilities at +16.
        m.put_u32(0x800, 1000119001);
        m.put_u32(0x880, 1000119000);
        m.put_u64(0x00, 0xB001);
        m.put_u64(0x08, m.va(0x880));
        m.put_u64(0x10, m.va(0x800));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkGetPhysicalDeviceSurfaceCapabilities2KHR\0"), slots), 0);
        assert_eq!((m.get_u32(0x818), m.get_u32(0x81C)), (1024, 768));

        // Recreate swapchain at 1024x768: acquire & present succeed again.
        m.put_u32(0x300 + 44, 1024);
        m.put_u32(0x300 + 48, 768);
        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, m.va(0x300));
        m.put_u64(0x18, m.va(0x208));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkCreateSwapchainKHR\0"), slots), 0);
        let sc2 = m.get_u64(0x208);
        assert_ne!(sc1, sc2);

        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, sc2);
        m.put_u64(0x28, m.va(0x210));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkAcquireNextImageKHR\0"), slots), 0);
        assert_eq!(MOCK_ACQUIRE_CALLS.load(Relaxed), 2);

        m.put_u64(0x400, sc2);
        m.put_i32(0x420, 0);
        m.put_u64(0x00, 0x9001);
        m.put_u64(0x08, m.va(0x500));
        assert_eq!(b.call(&mut m, &mut plat, cmd_index("vkQueuePresentKHR\0"), slots), 0);
        assert_eq!(m.get_i32(0x420), 0);

        // Destroy swapchain clears tracking entry.
        m.put_u64(0x00, 0xD001);
        m.put_u64(0x08, sc2);
        m.put_u64(0x10, 0);
        b.call(&mut m, &mut plat, cmd_index("vkDestroySwapchainKHR\0"), slots);
        assert!(!b.swapchains.contains_key(&sc2));
    }

    #[test]
    fn multi_instance_destroy_preserves_older_instance() {
        MOCK_NEXT_INST.store(0x2000, Relaxed);
        MOCK_DESTROYED_INST.store(0, Relaxed);

        let mut b = Bridge::new();
        let mut m = Mem::new(1024);
        let mut plat = MockPlat { extent: (640, 480) };

        let slots = m.va(0);
        // Create instance A, then instance B (matches DXGI + VKD3D-Proton in Woof).
        m.put_u32(0x100, 1);
        m.put_u64(0x00, m.va(0x100));
        m.put_u64(0x08, 0);
        m.put_u64(0x10, m.va(0x200));
        assert_eq!(b.call(&mut m, &mut plat, cmd::vkCreateInstance as u64, slots), 0);
        let inst_a = m.get_u64(0x200);
        assert_eq!(b.call(&mut m, &mut plat, cmd::vkCreateInstance as u64, slots), 0);
        let inst_b = m.get_u64(0x200);
        assert_ne!(inst_a, inst_b);
        assert_eq!(b.instance, inst_b);

        // Destroying newest instance (B) first falls back to A rather than 0.
        m.put_u64(0x00, inst_b);
        m.put_u64(0x08, 0);
        // (vkDestroyInstance returns nothing: its result is not looked at.)
        b.call(&mut m, &mut plat, cmd::vkDestroyInstance as u64, slots);
        assert_eq!(MOCK_DESTROYED_INST.load(Relaxed), inst_b);
        assert_eq!(b.instance, inst_a);

        // Destroying older instance (A) still reaches the driver and then clears state.
        m.put_u64(0x00, inst_a);
        m.put_u64(0x08, 0);
        // (vkDestroyInstance returns nothing: its result is not looked at.)
        b.call(&mut m, &mut plat, cmd::vkDestroyInstance as u64, slots);
        assert_eq!(MOCK_DESTROYED_INST.load(Relaxed), inst_a);
        assert_eq!(b.instance, 0);
        assert!(b.instances.is_empty());
    }
}
