// SPDX-License-Identifier: GPL-3.0-only
//! File access for a Wine process in a cell: what a game does with its own folder.
//! Reading (`NtReadFile`), size and position (`NtQueryInformationFile`,
//! `NtSetInformationFile`), listing a folder (`NtQueryDirectoryFile`), creating and
//! writing files (saves, settings), and mapping a data file into memory.
//!
//! The files are the process's virtual files (`NtState::files`, by normalized path):
//! whoever runs the cell puts a game's folder there before the start and takes the
//! files named in `NtState::changed` out afterwards. Nothing here touches a disk.
//!
//! Named limits: paths are kept in lower case (Windows compares names without case, a
//! listing shows them in lower case); times are all the epoch `nt::EPOCH_FILETIME`;
//! there is no sharing or locking between handles; a mapped data file is a copy (what
//! the program writes into the view does not reach the file); folders exist only as
//! the prefixes of files, plus the ones a program created.
use alloc::string::String;
use alloc::vec::Vec;

use crate::cell::PAGE;
use crate::nt::{self, Object, STATUS_ACCESS_VIOLATION, STATUS_INVALID_HANDLE, STATUS_SUCCESS};
use crate::process::{Host, WinProcess};

pub const STATUS_END_OF_FILE: u64 = 0xC000_0011;
pub const STATUS_NO_MORE_FILES: u64 = 0x8000_0006;
pub const STATUS_NO_SUCH_FILE: u64 = 0xC000_000F;
pub const STATUS_BUFFER_OVERFLOW: u64 = 0x8000_0005;
pub const STATUS_OBJECT_NAME_COLLISION: u64 = 0xC000_0035;
pub const STATUS_FILE_IS_A_DIRECTORY: u64 = 0xC000_00BA;
pub const STATUS_NOT_A_DIRECTORY: u64 = 0xC000_0103;
const STATUS_INVALID_INFO_CLASS: u64 = 0xC000_0003;
const STATUS_INFO_LENGTH_MISMATCH: u64 = 0xC000_0004;
const STATUS_INVALID_PARAMETER: u64 = 0xC000_000D;
const STATUS_NO_MEMORY: u64 = 0xC000_0017;

const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
/// The largest file a program may grow by writing.
const MAX_WRITTEN_FILE: u64 = 256 << 20;

/// One entry of a folder listing: name (no path), is a folder, size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry { pub name: String, pub dir: bool, pub size: u64 }

/// A folder listing under way on one handle.
#[derive(Clone, Debug, Default)]
pub struct Scan { pub entries: Vec<Entry>, pub next: usize }

/// Windows file-name pattern match (`*` and `?`), without case. `<`, `>` and `"`, the
/// DOS wildcards the Win32 layer may send, mean `*`, `?` and `.`.
pub fn matches(pattern: &str, name: &str) -> bool {
    // `*.*` matches names without a dot too, as it always has on Windows.
    if pattern == "*.*" { return true; }
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    let (mut pi, mut ni) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ni = 0usize;
    while ni < n.len() {
        if pi < p.len() && (p[pi] == '*' || p[pi] == '<') {
            star_pi = Some(pi);
            star_ni = ni;
            pi += 1;
        } else if pi < p.len() && (p[pi] == '?' || p[pi] == '>' || {
            let c = if p[pi] == '"' { '.' } else { p[pi] };
            n[ni].to_ascii_lowercase() == c.to_ascii_lowercase()
        }) {
            pi += 1;
            ni += 1;
        } else if let Some(sp) = star_pi {
            star_ni += 1;
            ni = star_ni;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && (p[pi] == '*' || p[pi] == '<') { pi += 1; }
    pi == p.len()
}

impl nt::NtState {
    /// Deletes file `file`: its slot stays (handles name files by index) without a name.
    pub(crate) fn delete_file(&mut self, file: usize) {
        let name = core::mem::take(&mut self.files[file].0);
        if name.is_empty() { return; }
        self.files[file].1 = Vec::new();
        self.changed.retain(|&f| f != file);
        self.deleted.push(name);
    }
    /// A handle closes: a file opened to be deleted on close goes now.
    pub(crate) fn closed(&mut self, handle: u64) {
        self.scans.remove(&handle);
        if let Some(i) = self.delete_on_close.iter().position(|&h| h == handle) {
            self.delete_on_close.swap_remove(i);
            if let Some(Object::File { file, .. }) = self.handles.get(&handle).cloned() { self.delete_file(file); }
        }
    }
    /// What is directly in folder `dir` (normalized, no trailing backslash), by name.
    pub fn list(&self, dir: &str) -> Vec<Entry> {
        let prefix = alloc::format!("{}\\", dir.trim_end_matches('\\'));
        let mut out: Vec<Entry> = Vec::new();
        let mut add = |name: &str, is_dir: bool, size: u64| {
            if name.is_empty() { return; }
            match out.iter_mut().find(|e| e.name == name) {
                Some(e) => { e.dir |= is_dir; }
                None => out.push(Entry { name: String::from(name), dir: is_dir, size }),
            }
        };
        for (path, data) in &self.files {
            let Some(rest) = path.strip_prefix(&prefix) else { continue };
            match rest.split_once('\\') {
                Some((first, _)) => add(first, true, 0),
                None => add(rest, false, data.len() as u64),
            }
        }
        for d in &self.dirs {
            if let Some(rest) = d.strip_prefix(&prefix) { add(rest.split('\\').next().unwrap_or(""), true, 0); }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }
}

fn get(p: &WinProcess, va: u64) -> Option<u64> { let mut b = [0u8; 8]; p.cell.read_user(va, &mut b)?; Some(u64::from_le_bytes(b)) }
fn io_status(p: &mut WinProcess, iosb: u64, status: u64, info: u64) {
    if iosb != 0 { let _ = p.cell.write_user(iosb, &status.to_le_bytes()); let _ = p.cell.write_user(iosb + 8, &info.to_le_bytes()); }
}

/// Where a read or write starts: the byte offset the call gives, or the handle's position.
fn offset(p: &WinProcess, offset_ptr: u64, pos: u64) -> Option<u64> {
    if offset_ptr == 0 { return Some(pos); }
    let o = get(p, offset_ptr)? as i64;
    // FILE_USE_FILE_POINTER_POSITION (-2); -1 on a write means the end of the file.
    Some(if o == -2 { pos } else if o < 0 { u64::MAX } else { o as u64 })
}

fn times(b: &mut [u8]) { for i in 0..4 { b[8 * i..8 * i + 8].copy_from_slice(&nt::EPOCH_FILETIME.to_le_bytes()); } }

impl WinProcess {
    /// NtCreateFile for the dispositions that make or empty a file, and for folders.
    /// `None`: an open of what exists (nt.rs's `open_file` does that).
    fn create_file(&mut self, a: &[u64; 12], host: &mut impl Host) -> Option<u64> {
        // NtCreateFile(*handle, access, oa, iosb, alloc_size, attributes, share, disposition, options, ...)
        const SUPERSEDE: u64 = 0;
        const OPEN: u64 = 1;
        const CREATE: u64 = 2;
        const OPEN_IF: u64 = 3;
        const OVERWRITE: u64 = 4;
        const OVERWRITE_IF: u64 = 5;
        const FILE_DIRECTORY_FILE: u64 = 1;
        const FILE_NON_DIRECTORY_FILE: u64 = 0x40;
        // ULONG arguments: only their low halves are meant.
        let (disposition, options) = (a[7] as u32 as u64, a[8] as u32 as u64);
        let Some(path) = nt::object_path(self, a[2]) else { return Some(STATUS_ACCESS_VIOLATION) };
        let exists_file = self.nt.file(&path);
        let exists_dir = exists_file.is_none() && self.nt.is_dir(&path);
        if options & FILE_NON_DIRECTORY_FILE != 0 && exists_dir { return Some(STATUS_FILE_IS_A_DIRECTORY); }
        if options & FILE_DIRECTORY_FILE != 0 && exists_file.is_some() { return Some(STATUS_NOT_A_DIRECTORY); }
        if disposition == OPEN || (disposition == OPEN_IF && (exists_file.is_some() || exists_dir)) {
            // FILE_DELETE_ON_CLOSE on a file that is there (DeleteFile opens it this way).
            const FILE_DELETE_ON_CLOSE: u64 = 0x1000;
            let (true, Some(f)) = (options & FILE_DELETE_ON_CLOSE != 0, exists_file) else { return None };
            let h = self.nt.handle(Object::File { file: f, pos: 0 });
            if self.cell.write_user(a[0], &h.to_le_bytes()).is_none() { self.nt.handles.remove(&h); return Some(STATUS_ACCESS_VIOLATION); }
            self.nt.delete_on_close.push(h);
            io_status(self, a[3], 0, 1);
            return Some(STATUS_SUCCESS);
        }
        if self.nt.trace { host.output(2, alloc::format!("[nt]   create {path} disposition={disposition}\n").as_bytes()); }
        let parent = path.rsplit_once('\\').map(|x| x.0).unwrap_or("");
        if !self.nt.is_dir(parent) { return Some(nt::STATUS_OBJECT_PATH_NOT_FOUND); }
        // FILE_CREATED 2, FILE_OVERWRITTEN 3, FILE_SUPERSEDED 0.
        let (object, info) = if options & FILE_DIRECTORY_FILE != 0 {
            match disposition {
                CREATE | OPEN_IF => { if exists_dir { return Some(STATUS_OBJECT_NAME_COLLISION); } self.nt.dirs.push(path.clone()); (Object::Directory(path), 2) }
                _ => return Some(STATUS_INVALID_PARAMETER),
            }
        } else {
            match (disposition, exists_file) {
                (CREATE, Some(_)) => return Some(STATUS_OBJECT_NAME_COLLISION),
                (OVERWRITE, None) => return Some(nt::STATUS_OBJECT_NAME_NOT_FOUND),
                (SUPERSEDE | OVERWRITE | OVERWRITE_IF, Some(f)) => { self.nt.files[f].1.clear(); self.nt.note_changed(f); (Object::File { file: f, pos: 0 }, if disposition == SUPERSEDE { 0 } else { 3 }) }
                (SUPERSEDE | CREATE | OPEN_IF | OVERWRITE_IF, None) => {
                    self.nt.files.push((path, Vec::new()));
                    let f = self.nt.files.len() - 1;
                    self.nt.note_changed(f);
                    (Object::File { file: f, pos: 0 }, 2)
                }
                _ => return Some(STATUS_INVALID_PARAMETER),
            }
        };
        let h = self.nt.handle(object);
        if self.cell.write_user(a[0], &h.to_le_bytes()).is_none() { self.nt.handles.remove(&h); return Some(STATUS_ACCESS_VIOLATION); }
        io_status(self, a[3], 0, info);
        Some(STATUS_SUCCESS)
    }

    /// NtReadFile(handle, event, apc, apc_context, iosb, buffer, length, *offset, key).
    fn read_file(&mut self, a: &[u64; 12]) -> u64 {
        let Some(Object::File { file, pos }) = self.nt.handles.get(&a[0]).cloned() else { return STATUS_INVALID_HANDLE };
        let Some(at) = offset(self, a[7], pos) else { return STATUS_ACCESS_VIOLATION };
        let size = self.nt.files[file].1.len() as u64;
        if at >= size && a[6] as u32 != 0 { io_status(self, a[4], STATUS_END_OF_FILE, 0); return STATUS_END_OF_FILE; }
        let n = (a[6] as u32 as u64).min(size.saturating_sub(at));
        // The file's bytes go straight into the cell (no copy in between).
        let data = core::mem::take(&mut self.nt.files[file].1);
        let ok = self.cell.write_user(a[5], &data[at as usize..(at + n) as usize]).is_some();
        self.nt.files[file].1 = data;
        if !ok { return STATUS_ACCESS_VIOLATION; }
        if let Some(Object::File { pos, .. }) = self.nt.handles.get_mut(&a[0]) { *pos = at + n; }
        io_status(self, a[4], 0, n);
        STATUS_SUCCESS
    }

    /// NtWriteFile to a file (the standard streams stay nt.rs's). `None`: not a file handle.
    fn write_to_file(&mut self, a: &[u64; 12]) -> Option<u64> {
        let Some(Object::File { file, pos }) = self.nt.handles.get(&a[0]).cloned() else { return None };
        let Some(at) = offset(self, a[7], pos) else { return Some(STATUS_ACCESS_VIOLATION) };
        let size = self.nt.files[file].1.len() as u64;
        let at = if at == u64::MAX { size } else { at };
        let n = a[6] as u32 as u64;
        if at + n > MAX_WRITTEN_FILE { return Some(0xC000_007F); } // STATUS_DISK_FULL
        let mut b = Vec::new();
        if b.try_reserve_exact(n as usize).is_err() { return Some(STATUS_NO_MEMORY); }
        b.resize(n as usize, 0);
        if self.cell.read_user(a[5], &mut b).is_none() { return Some(STATUS_ACCESS_VIOLATION); }
        let data = &mut self.nt.files[file].1;
        if (at + n) as usize > data.len() { data.resize((at + n) as usize, 0); }
        data[at as usize..(at + n) as usize].copy_from_slice(&b);
        self.nt.note_changed(file);
        if let Some(Object::File { pos, .. }) = self.nt.handles.get_mut(&a[0]) { *pos = at + n; }
        io_status(self, a[4], 0, n);
        Some(STATUS_SUCCESS)
    }

    /// NtQueryInformationFile(handle, iosb, buffer, length, class).
    fn query_information(&mut self, a: &[u64; 12]) -> u64 {
        let (attr, size, pos) = match self.nt.handles.get(&a[0]) {
            Some(Object::File { file, pos }) => (FILE_ATTRIBUTE_NORMAL, self.nt.files[*file].1.len() as u64, *pos),
            Some(Object::Directory(_)) => (FILE_ATTRIBUTE_DIRECTORY, 0, 0),
            _ => return STATUS_INVALID_HANDLE,
        };
        let dir = attr == FILE_ATTRIBUTE_DIRECTORY;
        let standard = |b: &mut [u8]| {
            b[0..8].copy_from_slice(&size.next_multiple_of(4096).to_le_bytes());
            b[8..16].copy_from_slice(&size.to_le_bytes());
            b[16..20].copy_from_slice(&1u32.to_le_bytes());
            b[21] = dir as u8;
        };
        let mut b = [0u8; 104];
        let n = match a[4] as u32 {
            // FileBasicInformation
            4 => { times(&mut b); b[32..36].copy_from_slice(&attr.to_le_bytes()); 40 }
            // FileStandardInformation
            5 => { standard(&mut b); 24 }
            // FileInternalInformation: an index number, here the handle's object.
            6 => { b[0..8].copy_from_slice(&a[0].to_le_bytes()); 8 }
            // FileEaInformation
            7 => 4,
            // FileAccessInformation
            8 => { b[0..4].copy_from_slice(&0x0012_019Fu32.to_le_bytes()); 4 }
            // FilePositionInformation
            14 => { b[0..8].copy_from_slice(&pos.to_le_bytes()); 8 }
            // FileModeInformation, FileAlignmentInformation
            16 | 17 => 4,
            // FileAllInformation without the name: basic, standard, internal, ea, access, position, mode, alignment.
            18 => {
                times(&mut b); b[32..36].copy_from_slice(&attr.to_le_bytes());
                standard(&mut b[40..64]);
                b[64..72].copy_from_slice(&a[0].to_le_bytes());
                b[76..80].copy_from_slice(&0x0012_019Fu32.to_le_bytes());
                b[80..88].copy_from_slice(&pos.to_le_bytes());
                104
            }
            // FileNetworkOpenInformation
            34 => {
                times(&mut b);
                b[32..40].copy_from_slice(&size.next_multiple_of(4096).to_le_bytes());
                b[40..48].copy_from_slice(&size.to_le_bytes());
                b[48..52].copy_from_slice(&attr.to_le_bytes());
                56
            }
            // FileAttributeTagInformation
            35 => { b[0..4].copy_from_slice(&attr.to_le_bytes()); 8 }
            _ => return STATUS_INVALID_INFO_CLASS,
        };
        if (a[3] as u32 as usize) < n { return STATUS_INFO_LENGTH_MISMATCH; }
        if self.cell.write_user(a[2], &b[..n]).is_none() { return STATUS_ACCESS_VIOLATION; }
        io_status(self, a[1], 0, n as u64);
        STATUS_SUCCESS
    }

    /// NtSetInformationFile(handle, iosb, buffer, length, class).
    fn set_information(&mut self, a: &[u64; 12]) -> u64 {
        let Some(object) = self.nt.handles.get(&a[0]).cloned() else { return STATUS_INVALID_HANDLE };
        let Some(v) = get(self, a[2]) else { return STATUS_ACCESS_VIOLATION };
        match (a[4] as u32, object) {
            // FilePositionInformation
            (14, Object::File { .. }) => { if let Some(Object::File { pos, .. }) = self.nt.handles.get_mut(&a[0]) { *pos = v; } }
            // FileEndOfFileInformation, FileAllocationInformation (only the first changes the size)
            (20, Object::File { file, .. }) => {
                if v > MAX_WRITTEN_FILE { return 0xC000_007F; }
                self.nt.files[file].1.resize(v as usize, 0);
                self.nt.note_changed(file);
            }
            (19, Object::File { .. }) => {}
            // FileBasicInformation (times, attributes): kept nowhere.
            (4, _) => {}
            // FileDispositionInformation (delete on close) and its Ex form: the file goes at once.
            (13 | 64, Object::File { file, .. }) => {
                if v & 1 != 0 { self.nt.delete_file(file); }
            }
            _ => return STATUS_INVALID_INFO_CLASS,
        }
        io_status(self, a[1], 0, 0);
        STATUS_SUCCESS
    }

    /// NtQueryDirectoryFile(handle, event, apc, apc_context, iosb, buffer, length, class,
    /// single_entry, *mask, restart).
    fn query_directory(&mut self, a: &[u64; 12]) -> u64 {
        let Some(Object::Directory(dir)) = self.nt.handles.get(&a[0]).cloned() else { return STATUS_INVALID_HANDLE };
        let (class, single, restart) = (a[7] as u32, a[8] as u8 != 0, a[10] as u8 != 0);
        // Where the name starts in an entry of each class (the fixed part's size).
        let fixed = match class { 1 => 64, 2 => 68, 3 => 94, 12 => 12, 37 => 104, 38 => 80, _ => return STATUS_INVALID_INFO_CLASS };
        let first = restart || !self.nt.scans.contains_key(&a[0]);
        if first {
            let mask = if a[9] != 0 { nt::unicode_string(self, a[9]) } else { None };
            let mut entries = alloc::vec![Entry { name: String::from("."), dir: true, size: 0 }, Entry { name: String::from(".."), dir: true, size: 0 }];
            entries.extend(self.nt.list(&dir));
            if let Some(m) = mask.filter(|m| !m.is_empty()) { entries.retain(|e| matches(&m, &e.name)); }
            self.nt.scans.insert(a[0], Scan { entries, next: 0 });
        }
        let scan = self.nt.scans.get(&a[0]).cloned().unwrap_or_default();
        if scan.next >= scan.entries.len() {
            let status = if first { STATUS_NO_SUCH_FILE } else { STATUS_NO_MORE_FILES };
            io_status(self, a[4], status, 0);
            return status;
        }
        let (mut out, mut last, mut next) = (Vec::new(), 0usize, scan.next);
        while next < scan.entries.len() {
            let e = &scan.entries[next];
            let name: Vec<u8> = e.name.encode_utf16().flat_map(|c| c.to_le_bytes()).collect();
            let start = out.len().next_multiple_of(8);
            if start + fixed + name.len() > a[6] as u32 as usize {
                if next == scan.next { io_status(self, a[4], STATUS_BUFFER_OVERFLOW, 0); return STATUS_BUFFER_OVERFLOW; }
                break;
            }
            if next != scan.next { let link = (start - last) as u32; out[last..last + 4].copy_from_slice(&link.to_le_bytes()); }
            out.resize(start + fixed + name.len(), 0);
            let b = &mut out[start..];
            let attr = if e.dir { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL };
            if class == 12 {
                // FILE_NAMES_INFORMATION: next, index, name length, name.
                b[8..12].copy_from_slice(&(name.len() as u32).to_le_bytes());
            } else {
                // Next u32, FileIndex u32, four times, EndOfFile, AllocationSize, FileAttributes, FileNameLength.
                times(&mut b[8..40]);
                b[40..48].copy_from_slice(&e.size.to_le_bytes());
                b[48..56].copy_from_slice(&e.size.next_multiple_of(4096).to_le_bytes());
                b[56..60].copy_from_slice(&attr.to_le_bytes());
                b[60..64].copy_from_slice(&(name.len() as u32).to_le_bytes());
            }
            b[fixed..fixed + name.len()].copy_from_slice(&name);
            last = start;
            next += 1;
            if single { break; }
        }
        if self.cell.write_user(a[5], &out).is_none() { return STATUS_ACCESS_VIOLATION; }
        if let Some(s) = self.nt.scans.get_mut(&a[0]) { s.next = next; }
        io_status(self, a[4], 0, out.len() as u64);
        STATUS_SUCCESS
    }

    /// NtMapViewOfSection for a data file's section: a copy of the file in fresh pages.
    pub(crate) fn map_data_view(&mut self, file: usize, base_ptr: u64, offset_ptr: u64, size_ptr: u64) -> u64 {
        let at = if offset_ptr != 0 { match get(self, offset_ptr) { Some(v) => v, None => return STATUS_ACCESS_VIOLATION } } else { 0 };
        let want = if size_ptr != 0 { get(self, size_ptr).unwrap_or(0) } else { 0 };
        let size = self.nt.files[file].1.len() as u64;
        if at > size || at % crate::process::ALLOCATION_GRANULARITY != 0 { return STATUS_INVALID_PARAMETER; }
        let bytes = if want == 0 { size - at } else { want.min(size - at) };
        if bytes == 0 { return 0xC000_011E; } // STATUS_MAPPED_FILE_SIZE_ZERO
        // MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE.
        let base = crate::win32::virtual_alloc(self, 0, bytes.next_multiple_of(PAGE), 0x3000, 4);
        if base == 0 { return STATUS_NO_MEMORY; }
        let data = core::mem::take(&mut self.nt.files[file].1);
        let ok = self.cell.write_user(base, &data[at as usize..(at + bytes) as usize]).is_some();
        self.nt.files[file].1 = data;
        if !ok { return STATUS_NO_MEMORY; }
        if self.cell.write_user(base_ptr, &base.to_le_bytes()).is_none() { return STATUS_ACCESS_VIOLATION; }
        if size_ptr != 0 { let _ = self.cell.write_user(size_ptr, &bytes.next_multiple_of(PAGE).to_le_bytes()); }
        STATUS_SUCCESS
    }

    /// The file calls. `None`: not one of them (or one nt.rs answers itself).
    pub(crate) fn file_syscall(&mut self, name: &str, a: &[u64; 12], host: &mut impl Host) -> Option<u64> {
        Some(match name {
            "NtCreateFile" => return self.create_file(a, host),
            "NtReadFile" => self.read_file(a),
            "NtWriteFile" => return self.write_to_file(a),
            "NtQueryInformationFile" => self.query_information(a),
            "NtSetInformationFile" => self.set_information(a),
            "NtQueryDirectoryFile" => self.query_directory(a),
            "NtFlushBuffersFile" => if self.nt.handles.contains_key(&a[0]) { STATUS_SUCCESS } else { STATUS_INVALID_HANDLE },
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_match_as_windows_matches_them() {
        assert!(matches("*", "save.dat"));
        assert!(matches("*.*", "readme"));
        assert!(matches("*.DAT", "save.dat"));
        assert!(matches("sav?.dat", "save.dat"));
        assert!(!matches("*.txt", "save.dat"));
        assert!(!matches("sav?.dat", "sav.dat"));
        assert!(matches("level<.pak", "level01.pak"));
        assert!(matches("a*b*c", "axxbyyc"));
        assert!(!matches("a*b*c", "axxbyy"));
    }

    #[test]
    fn a_folder_lists_its_files_and_folders_once() {
        let mut nt = nt::NtState::default();
        nt.add_file("C:\\game\\data\\a.pak", alloc::vec![1, 2, 3]);
        nt.add_file("C:\\game\\data\\maps\\one.map", alloc::vec![0; 10]);
        nt.add_file("C:\\game\\data\\maps\\two.map", alloc::vec![0; 20]);
        nt.add_file("C:\\game\\game.exe", alloc::vec![0; 5]);
        nt.dirs.push(String::from("c:\\game\\data\\saves"));
        let l = nt.list("c:\\game\\data");
        assert_eq!(l, alloc::vec![
            Entry { name: String::from("a.pak"), dir: false, size: 3 },
            Entry { name: String::from("maps"), dir: true, size: 0 },
            Entry { name: String::from("saves"), dir: true, size: 0 },
        ]);
        assert_eq!(nt.list("c:\\game").len(), 2);
        assert!(nt.list("c:\\nothing").is_empty());
    }
}
