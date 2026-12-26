// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Memory objects behind descriptors: `shm_open` and `memfd_create`, inside one program.
//!
//! A memory object is a run of bytes with a size (`ftruncate`), reached through
//! descriptors (read, write, lseek, fstat, dup, close) and mapped with `mmap`. Every
//! `MAP_SHARED` mapping of an object is the object's own memory, so two mappings and the
//! descriptors all see the same bytes. Objects live while a descriptor or a mapping
//! holds them (and, for `shm_open`, while the name is linked).
//!
//! Descriptors are numbered from `FD_BASE`, above anything the program's file table hands
//! out, so every call can tell them apart from file descriptors. Memory comes from the
//! caller's `Backing` (first-touch space on SexOS): an object reserves `capacity` bytes
//! once (address space only) so it can grow without moving while it is mapped.
//!
//! Pure bookkeeping; host tests drive it with heap memory.

use alloc::vec::Vec;

pub const FD_BASE: i32 = 1 << 24;
const PAGE: usize = 4096;
/// Address space an object reserves at first growth (more if asked for more).
pub const MIN_CAPACITY: usize = 64 << 20;

pub const EBADF: i32 = 9;
pub const EINVAL: i32 = 22;
pub const ENOMEM: i32 = 12;
pub const EEXIST: i32 = 17;
pub const ENOENT: i32 = 2;
pub const EFBIG: i32 = 27;
pub const EMFILE: i32 = 24;

/// Where object memory comes from. `alloc` returns zeroed, page-aligned bytes.
pub trait Backing {
    fn alloc(&mut self, bytes: usize) -> Option<usize>;
    fn free(&mut self, at: usize, bytes: usize);
    /// Makes `[at, at + bytes)` read zero (page-aligned); may give frames back.
    fn zero(&mut self, at: usize, bytes: usize) { unsafe { core::ptr::write_bytes(at as *mut u8, 0, bytes) } }
}

struct Object {
    base: usize,
    capacity: usize,
    size: usize,
    fds: usize,
    maps: usize,
    name: Option<Vec<u8>>,
}

#[derive(Clone, Copy)]
struct Fd { object: usize, pos: usize, writable: bool }

#[derive(Default)]
pub struct Objects {
    objects: Vec<Option<Object>>,
    fds: Vec<Option<Fd>>,
    /// Shared mappings: (address, bytes, object).
    maps: Vec<(usize, usize, usize)>,
}

pub struct Stat { pub size: usize, pub id: usize }

impl Objects {
    pub const fn new() -> Objects { Objects { objects: Vec::new(), fds: Vec::new(), maps: Vec::new() } }

    pub fn is_fd(fd: i32) -> bool { fd >= FD_BASE }

    fn fd(&self, fd: i32) -> Result<Fd, i32> {
        if fd < FD_BASE { return Err(EBADF); }
        self.fds.get((fd - FD_BASE) as usize).copied().flatten().ok_or(EBADF)
    }
    fn obj(&mut self, i: usize) -> &mut Object { self.objects[i].as_mut().expect("live object") }

    fn new_fd(&mut self, object: usize, writable: bool) -> Result<i32, i32> {
        let slot = match self.fds.iter().position(|f| f.is_none()) {
            Some(i) => i,
            None => { if self.fds.len() >= 1 << 20 { return Err(EMFILE); } self.fds.push(None); self.fds.len() - 1 }
        };
        self.fds[slot] = Some(Fd { object, pos: 0, writable });
        self.obj(object).fds += 1;
        Ok(FD_BASE + slot as i32)
    }

    fn new_object(&mut self, name: Option<Vec<u8>>) -> usize {
        let o = Object { base: 0, capacity: 0, size: 0, fds: 0, maps: 0, name };
        match self.objects.iter().position(|o| o.is_none()) {
            Some(i) => { self.objects[i] = Some(o); i }
            None => { self.objects.push(Some(o)); self.objects.len() - 1 }
        }
    }

    /// Frees an object nothing holds any more.
    fn release(&mut self, i: usize, b: &mut dyn Backing) {
        let o = self.objects[i].as_ref().expect("live object");
        if o.fds == 0 && o.maps == 0 && o.name.is_none() {
            if o.capacity != 0 { b.free(o.base, o.capacity); }
            self.objects[i] = None;
        }
    }

    /// `memfd_create`: a new, empty, nameless object.
    pub fn create(&mut self) -> Result<i32, i32> {
        let o = self.new_object(None);
        self.new_fd(o, true)
    }

    /// `shm_open`: `create`/`exclusive`/`truncate` are O_CREAT, O_EXCL, O_TRUNC.
    pub fn open(&mut self, name: &[u8], writable: bool, create: bool, exclusive: bool, truncate: bool, b: &mut dyn Backing) -> Result<i32, i32> {
        if name.is_empty() || name.len() > 255 || name[1..].contains(&b'/') { return Err(EINVAL); }
        let found = self.objects.iter().position(|o| o.as_ref().is_some_and(|o| o.name.as_deref() == Some(name)));
        let i = match found {
            Some(_) if create && exclusive => return Err(EEXIST),
            Some(i) => i,
            None if create => self.new_object(Some(name.to_vec())),
            None => return Err(ENOENT),
        };
        let fd = self.new_fd(i, writable)?;
        if truncate && writable { self.truncate(fd, 0, b)?; }
        Ok(fd)
    }

    /// `shm_unlink`: the name goes; the object stays while held.
    pub fn unlink(&mut self, name: &[u8], b: &mut dyn Backing) -> Result<(), i32> {
        let i = self.objects.iter().position(|o| o.as_ref().is_some_and(|o| o.name.as_deref() == Some(name))).ok_or(ENOENT)?;
        self.obj(i).name = None;
        self.release(i, b);
        Ok(())
    }

    pub fn close(&mut self, fd: i32, b: &mut dyn Backing) -> Result<(), i32> {
        let f = self.fd(fd)?;
        self.fds[(fd - FD_BASE) as usize] = None;
        self.obj(f.object).fds -= 1;
        self.release(f.object, b);
        Ok(())
    }

    pub fn dup(&mut self, fd: i32) -> Result<i32, i32> {
        let f = self.fd(fd)?;
        self.new_fd(f.object, f.writable)
    }

    pub fn stat(&self, fd: i32) -> Result<Stat, i32> {
        let f = self.fd(fd)?;
        Ok(Stat { size: self.objects[f.object].as_ref().map_or(0, |o| o.size), id: f.object + 1 })
    }

    /// Makes room for `want` bytes; the memory moves only while nothing maps it.
    fn reserve(&mut self, i: usize, want: usize, b: &mut dyn Backing) -> Result<(), i32> {
        let o = self.obj(i);
        if want <= o.capacity { return Ok(()); }
        if o.maps != 0 { return Err(EFBIG); }
        let cap = want.max(MIN_CAPACITY).max(o.capacity * 2).div_ceil(PAGE) * PAGE;
        let base = b.alloc(cap).ok_or(ENOMEM)?;
        let o = self.obj(i);
        if o.capacity != 0 {
            unsafe { core::ptr::copy_nonoverlapping(o.base as *const u8, base as *mut u8, o.size) };
            b.free(o.base, o.capacity);
        }
        let o = self.obj(i);
        o.base = base;
        o.capacity = cap;
        Ok(())
    }

    pub fn truncate(&mut self, fd: i32, size: usize, b: &mut dyn Backing) -> Result<(), i32> {
        let f = self.fd(fd)?;
        if !f.writable { return Err(EINVAL); }
        self.reserve(f.object, size, b)?;
        let o = self.obj(f.object);
        if size < o.size {
            // Bytes past the end read zero if the object grows again.
            let (base, old) = (o.base, o.size);
            let page_end = size.next_multiple_of(PAGE).min(old);
            unsafe { core::ptr::write_bytes((base + size) as *mut u8, 0, page_end - size) };
            if old > page_end { b.zero(base + page_end, old.next_multiple_of(PAGE) - page_end); }
        }
        self.obj(f.object).size = size;
        Ok(())
    }

    /// `pread`/`read` (`at` None: at the descriptor's position, which moves).
    pub fn read(&mut self, fd: i32, out: &mut [u8], at: Option<usize>) -> Result<usize, i32> {
        let f = self.fd(fd)?;
        let o = self.objects[f.object].as_ref().expect("live object");
        let pos = at.unwrap_or(f.pos);
        let n = o.size.saturating_sub(pos).min(out.len());
        if n > 0 { unsafe { core::ptr::copy_nonoverlapping((o.base + pos) as *const u8, out.as_mut_ptr(), n) }; }
        if at.is_none() { self.fds[(fd - FD_BASE) as usize].as_mut().expect("fd").pos = pos + n; }
        Ok(n)
    }

    /// `pwrite`/`write`: grows the object as a file grows.
    pub fn write(&mut self, fd: i32, data: &[u8], at: Option<usize>, b: &mut dyn Backing) -> Result<usize, i32> {
        let f = self.fd(fd)?;
        if !f.writable { return Err(EBADF); }
        let pos = at.unwrap_or(f.pos);
        let end = pos.checked_add(data.len()).ok_or(EFBIG)?;
        self.reserve(f.object, end, b)?;
        let o = self.obj(f.object);
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), (o.base + pos) as *mut u8, data.len()) };
        o.size = o.size.max(end);
        if at.is_none() { self.fds[(fd - FD_BASE) as usize].as_mut().expect("fd").pos = end; }
        Ok(data.len())
    }

    /// `lseek`: whence 0 SET, 1 CUR, 2 END.
    pub fn seek(&mut self, fd: i32, offset: i64, whence: i32) -> Result<usize, i32> {
        let f = self.fd(fd)?;
        let size = self.objects[f.object].as_ref().map_or(0, |o| o.size);
        let from = match whence { 0 => 0, 1 => f.pos as i64, 2 => size as i64, _ => return Err(EINVAL) };
        let pos = from.checked_add(offset).filter(|p| *p >= 0).ok_or(EINVAL)? as usize;
        self.fds[(fd - FD_BASE) as usize].as_mut().expect("fd").pos = pos;
        Ok(pos)
    }

    /// `mmap(MAP_SHARED)`: the object's own memory at `offset`. The range may pass the
    /// object's size (as a file mapping may), up to what it can hold.
    pub fn map_shared(&mut self, fd: i32, offset: usize, len: usize, b: &mut dyn Backing) -> Result<usize, i32> {
        let f = self.fd(fd)?;
        if offset % PAGE != 0 || len == 0 { return Err(EINVAL); }
        let end = offset.checked_add(len).ok_or(ENOMEM)?;
        self.reserve(f.object, end, b)?;
        let o = self.obj(f.object);
        o.maps += 1;
        let at = o.base + offset;
        self.maps.push((at, len, f.object));
        Ok(at)
    }

    /// Bytes a private mapping starts with: (address of the object's bytes, how many).
    pub fn contents(&self, fd: i32, offset: usize) -> Result<(usize, usize), i32> {
        let f = self.fd(fd)?;
        let o = self.objects[f.object].as_ref().expect("live object");
        Ok((o.base + offset.min(o.size), o.size.saturating_sub(offset)))
    }

    /// Is `at` inside a shared mapping of some object (`madvise` leaves those alone)?
    pub fn mapped(&self, at: usize) -> bool { self.maps.iter().any(|&(a, l, _)| at >= a && at < a + l) }

    /// `munmap` of a shared mapping (any part of it ends the whole mapping's hold).
    /// False when `at` is not in one.
    pub fn unmap(&mut self, at: usize, b: &mut dyn Backing) -> bool {
        let Some(k) = self.maps.iter().position(|&(a, l, _)| at >= a && at < a + l) else { return false };
        let (_, _, i) = self.maps.swap_remove(k);
        self.obj(i).maps -= 1;
        self.release(i, b);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};

    struct Heap(usize);
    impl Backing for Heap {
        fn alloc(&mut self, bytes: usize) -> Option<usize> { self.0 += 1; Some(unsafe { alloc_zeroed(Layout::from_size_align(bytes, PAGE).unwrap()) } as usize) }
        fn free(&mut self, at: usize, bytes: usize) { self.0 -= 1; unsafe { dealloc(at as *mut u8, Layout::from_size_align(bytes, PAGE).unwrap()) } }
    }

    #[test]
    fn two_mappings_and_the_descriptor_share_bytes() {
        let mut b = Heap(0);
        let mut o = Objects::new();
        let fd = o.open(b"/webkit-1", true, true, true, false, &mut b).unwrap();
        assert!(fd >= FD_BASE);
        assert_eq!(o.open(b"/webkit-1", true, true, true, false, &mut b), Err(EEXIST));
        o.truncate(fd, 10_000, &mut b).unwrap();
        assert_eq!(o.stat(fd).unwrap().size, 10_000);
        let a = o.map_shared(fd, 0, 12_288, &mut b).unwrap();
        let other = o.open(b"/webkit-1", false, false, false, false, &mut b).unwrap();
        let c = o.map_shared(other, 4096, 4096, &mut b).unwrap();
        unsafe { *((a + 5000) as *mut u8) = 42 };
        assert_eq!(unsafe { *((c + 904) as *const u8) }, 42, "second mapping sees the first one's write");
        let mut buf = [0u8; 1];
        assert_eq!(o.read(other, &mut buf, Some(5000)), Ok(1));
        assert_eq!(buf[0], 42);
        o.write(fd, &[7], Some(9), &mut b).unwrap();
        assert_eq!(unsafe { *((a + 9) as *const u8) }, 7);
        assert_eq!(o.truncate(fd, MIN_CAPACITY * 2, &mut b), Err(EFBIG), "cannot move while mapped");
        // Name, descriptors and mappings all go: the memory is freed.
        o.unlink(b"/webkit-1", &mut b).unwrap();
        o.close(fd, &mut b).unwrap();
        o.close(other, &mut b).unwrap();
        assert_eq!(b.0, 1);
        assert!(o.unmap(a + 100, &mut b));
        assert!(o.unmap(c, &mut b));
        assert_eq!(b.0, 0);
        assert!(!o.unmap(a, &mut b));
    }

    #[test]
    fn memfd_reads_writes_and_shrinks() {
        let mut b = Heap(0);
        let mut o = Objects::new();
        let fd = o.create().unwrap();
        assert_eq!(o.write(fd, b"hello world", None, &mut b), Ok(11));
        assert_eq!(o.seek(fd, 6, 0), Ok(6));
        let mut buf = [0u8; 16];
        assert_eq!(o.read(fd, &mut buf, None), Ok(5));
        assert_eq!(&buf[..5], b"world");
        let d = o.dup(fd).unwrap();
        o.truncate(d, 5, &mut b).unwrap();
        o.truncate(d, 11, &mut b).unwrap();
        assert_eq!(o.read(fd, &mut buf, Some(0)), Ok(11));
        assert_eq!(&buf[..11], b"hello\0\0\0\0\0\0", "shrunk bytes read zero");
        assert_eq!(o.seek(fd, 0, 2), Ok(11));
        o.close(fd, &mut b).unwrap();
        o.close(d, &mut b).unwrap();
        assert_eq!(b.0, 0);
        assert_eq!(o.close(d, &mut b), Err(EBADF));
        assert_eq!(o.open(b"/missing", true, false, false, false, &mut b), Err(ENOENT));
    }
}
