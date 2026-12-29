// SPDX-License-Identifier: GPL-3.0-only
//! What Prism keeps between runs, in Files under `Prism/`: cookies that outlast the
//! session (`cookies.tsv`, the jar's own text) and each origin's local storage
//! (`storage/<origin in hex>.bin`, the engine's own packing, kept as given).
//! A run that may not use Files keeps both in memory and says so once.
use core::ffi::{c_char, c_void, CStr};
use sex_app::{files, Window};
use std::collections::HashMap;

const DIR: &[u8] = b"Prism";
const STORAGE_DIR: &[u8] = b"Prism/storage";
const COOKIES: &[u8] = b"Prism/cookies.tsv";
/// The biggest file read back or written: a cookie file or one origin's storage.
const MAX_FILE: usize = 24 << 20;

#[repr(C)]
pub struct sexos_web_storage_host {
    context: *mut c_void,
    read: Option<extern "C" fn(*mut c_void, *const c_char, *mut u8, usize) -> usize>,
    write: Option<extern "C" fn(*mut c_void, *const c_char, *const u8, usize)>,
}
unsafe extern "C" { fn sexos_web_set_storage(host: *const sexos_web_storage_host); }

pub struct Keep {
    window: *mut Window,
    /// Origins read or written this run: what Files had, then what pages made of it.
    storage: HashMap<String, Vec<u8>>,
    /// False once Files refused: memory only from then on.
    files: bool,
    made_dirs: bool,
    pub writes: u64,
}

fn origin_file(origin: &str) -> Vec<u8> {
    let mut path = STORAGE_DIR.to_vec();
    path.push(b'/');
    for b in origin.bytes() { path.extend_from_slice(format!("{b:02x}").as_bytes()); }
    path.extend_from_slice(b".bin");
    path
}

fn read_file(window: &mut Window, path: &[u8]) -> Option<Vec<u8>> {
    let size = files::size(window, path).ok()? as usize;
    if size == 0 || size > MAX_FILE { return None; }
    let mut bytes = vec![0u8; size];
    (files::read(window, path, &mut bytes).ok()? == size).then_some(bytes)
}

impl Keep {
    fn window(&self) -> &mut Window { unsafe { &mut *self.window } }

    fn write_file(&mut self, path: &[u8], bytes: &[u8]) {
        if !self.files || bytes.len() > MAX_FILE { return; }
        if !self.made_dirs {
            self.made_dirs = true;
            let _ = files::mkdir(self.window(), DIR);
            let _ = files::mkdir(self.window(), STORAGE_DIR);
        }
        match files::write(self.window(), path, bytes) {
            Ok(()) => self.writes += 1,
            Err(e) => {
                self.files = false;
                sex_std::record(&format!("[prism.keep] files=0 reason={}", String::from_utf8_lossy(files::message(e))));
            }
        }
    }

    /// Gives the engine its storage host. The box lives as long as the program.
    pub fn install(window: *mut Window) -> Box<Keep> {
        let mut keep = Box::new(Keep { window, storage: HashMap::new(), files: true, made_dirs: false, writes: 0 });
        let host = Box::leak(Box::new(sexos_web_storage_host { context: &mut *keep as *mut Keep as *mut c_void, read: Some(read), write: Some(write) }));
        unsafe { sexos_web_set_storage(host) };
        keep
    }

    /// The cookie file as last saved, for `Jar::load`.
    pub fn cookies(&mut self) -> Option<String> {
        read_file(self.window(), COOKIES).and_then(|b| String::from_utf8(b).ok())
    }
    pub fn save_cookies(&mut self, text: &str) { self.write_file(COOKIES, text.as_bytes()); }
}

extern "C" fn read(context: *mut c_void, origin: *const c_char, out: *mut u8, capacity: usize) -> usize {
    let keep = unsafe { &mut *(context as *mut Keep) };
    let origin = unsafe { CStr::from_ptr(origin) }.to_string_lossy().into_owned();
    if !keep.storage.contains_key(&origin) {
        let had = if keep.files { read_file(keep.window(), &origin_file(&origin)) } else { None };
        keep.storage.insert(origin.clone(), had.unwrap_or_default());
    }
    let bytes = &keep.storage[&origin];
    if !out.is_null() && capacity >= bytes.len() { unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) }; }
    bytes.len()
}

extern "C" fn write(context: *mut c_void, origin: *const c_char, bytes: *const u8, length: usize) {
    let keep = unsafe { &mut *(context as *mut Keep) };
    let origin = unsafe { CStr::from_ptr(origin) }.to_string_lossy().into_owned();
    let bytes = if bytes.is_null() { Vec::new() } else { unsafe { core::slice::from_raw_parts(bytes, length) }.to_vec() };
    keep.write_file(&origin_file(&origin), &bytes);
    keep.storage.insert(origin, bytes);
}
