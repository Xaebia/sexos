// SPDX-License-Identifier: GPL-3.0-only
//! Intra-process `pipe`/`pipe2` ring buffer and `eventfd` counter state machine.
//!
//! On `target_os = "hermit"` (`x86_64-sex-std.json`), `posix.rs` forwards `pipe`,
//! `pipe2`, `eventfd`, `eventfd_read`, and `eventfd_write` to `sex-std`'s unified
//! descriptor table (`sys_sexos_pipe` / `sys_eventfd`) so `poll()` and `select()`
//! share the same descriptors. On host unit tests (and `no_std` targets without
//! `sex-std`), this module provides the self-contained ring and counter logic.
use crate::{c_int, c_uint, set_errno, EAGAIN, EBADF, EINVAL, EPIPE};
#[cfg(any(test, target_os = "none"))]
use crate::EFAULT;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

pub const O_NONBLOCK: c_int = 0o4000;
pub const O_CLOEXEC: c_int = 0o2000000;

pub const EFD_SEMAPHORE: c_int = 1;
pub const EFD_NONBLOCK: c_int = O_NONBLOCK;
pub const EFD_CLOEXEC: c_int = O_CLOEXEC;

pub const PIPE_RING_CAP: usize = 64 * 1024;
pub const EVENTFD_MAX: u64 = u64::MAX - 1;

/// Fixed-capacity intra-process byte ring for `pipe` / `pipe2`.
pub struct PipeRing {
    buf: crate::pthread::spin_lock::Lock,
    ring: core::cell::UnsafeCell<VecDeque<u8>>,
    readers: AtomicUsize,
    writers: AtomicUsize,
    cap: usize,
}

unsafe impl Sync for PipeRing {}

impl PipeRing {
    pub fn new(cap: usize) -> Arc<Self> {
        Arc::new(Self {
            buf: crate::pthread::spin_lock::Lock::new(),
            ring: core::cell::UnsafeCell::new(VecDeque::with_capacity(cap.min(4096))),
            readers: AtomicUsize::new(1),
            writers: AtomicUsize::new(1),
            cap: cap.max(1),
        })
    }

    pub fn try_read(&self, out: &mut [u8]) -> Result<usize, c_int> {
        let _held = self.buf.lock();
        let q = unsafe { &mut *self.ring.get() };
        if q.is_empty() {
            if out.is_empty() || self.writers.load(Ordering::Acquire) == 0 {
                return Ok(0);
            }
            return Err(EAGAIN);
        }
        let n = out.len().min(q.len());
        for (dst, b) in out.iter_mut().zip(q.drain(..n)) {
            *dst = b;
        }
        Ok(n)
    }

    pub fn try_write(&self, data: &[u8]) -> Result<usize, c_int> {
        if self.readers.load(Ordering::Acquire) == 0 {
            return Err(EPIPE);
        }
        if data.is_empty() {
            return Ok(0);
        }
        let _held = self.buf.lock();
        let q = unsafe { &mut *self.ring.get() };
        let avail = self.cap.saturating_sub(q.len());
        if avail == 0 {
            return Err(EAGAIN);
        }
        let n = data.len().min(avail);
        q.extend(&data[..n]);
        Ok(n)
    }

    pub fn len(&self) -> usize {
        let _held = self.buf.lock();
        unsafe { (*self.ring.get()).len() }
    }
}

pub struct PipeEnd {
    pub ring: Arc<PipeRing>,
    pub write: bool,
    pub nonblocking: AtomicBool,
}

impl PipeEnd {
    pub fn new(ring: Arc<PipeRing>, write: bool, nonblocking: bool) -> Self {
        Self {
            ring,
            write,
            nonblocking: AtomicBool::new(nonblocking),
        }
    }

    pub fn read(&self, out: &mut [u8]) -> isize {
        if self.write {
            set_errno(EBADF);
            return -1;
        }
        loop {
            match self.ring.try_read(out) {
                Ok(n) => return n as isize,
                Err(EAGAIN) if self.nonblocking.load(Ordering::Acquire) => {
                    set_errno(EAGAIN);
                    return -1;
                }
                Err(EAGAIN) => sex_pdx::sys_yield(),
                Err(e) => {
                    set_errno(e);
                    return -1;
                }
            }
        }
    }

    pub fn write(&self, data: &[u8]) -> isize {
        if !self.write {
            set_errno(EBADF);
            return -1;
        }
        let mut done = 0usize;
        while done < data.len() {
            match self.ring.try_write(&data[done..]) {
                Ok(n) => {
                    done += n;
                    if self.nonblocking.load(Ordering::Acquire) {
                        break;
                    }
                }
                Err(EAGAIN) => {
                    if done > 0 || self.nonblocking.load(Ordering::Acquire) {
                        if done == 0 {
                            set_errno(EAGAIN);
                            return -1;
                        }
                        break;
                    }
                    sex_pdx::sys_yield();
                }
                Err(e) => {
                    if done > 0 {
                        return done as isize;
                    }
                    set_errno(e);
                    return -1;
                }
            }
        }
        done as isize
    }
}

impl Drop for PipeEnd {
    fn drop(&mut self) {
        if self.write {
            self.ring.writers.fetch_sub(1, Ordering::AcqRel);
        } else {
            self.ring.readers.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Intra-process 64-bit eventfd counter (`EFD_SEMAPHORE`, `EFD_NONBLOCK`, `EFD_CLOEXEC`).
pub struct EventFd {
    count: AtomicU64,
    semaphore: bool,
    nonblocking: AtomicBool,
}

impl EventFd {
    pub fn new(initval: c_uint, flags: c_int) -> Result<Self, c_int> {
        if flags & !(EFD_SEMAPHORE | EFD_NONBLOCK | EFD_CLOEXEC) != 0 {
            return Err(EINVAL);
        }
        Ok(Self {
            count: AtomicU64::new(initval as u64),
            semaphore: flags & EFD_SEMAPHORE != 0,
            nonblocking: AtomicBool::new(flags & EFD_NONBLOCK != 0),
        })
    }

    pub fn try_read(&self) -> Result<u64, c_int> {
        let mut cur = self.count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return Err(EAGAIN);
            }
            let (next, got) = if self.semaphore { (cur - 1, 1) } else { (0, cur) };
            match self.count.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(got),
                Err(seen) => cur = seen,
            }
        }
    }

    pub fn try_write(&self, val: u64) -> Result<(), c_int> {
        if val == u64::MAX {
            return Err(EINVAL);
        }
        let mut cur = self.count.load(Ordering::Acquire);
        loop {
            if val > EVENTFD_MAX - cur {
                return Err(EAGAIN);
            }
            match self.count.compare_exchange_weak(cur, cur + val, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(()),
                Err(seen) => cur = seen,
            }
        }
    }

    pub fn read_u64(&self) -> Result<u64, c_int> {
        loop {
            match self.try_read() {
                Ok(v) => return Ok(v),
                Err(EAGAIN) if self.nonblocking.load(Ordering::Acquire) => return Err(EAGAIN),
                Err(EAGAIN) => sex_pdx::sys_yield(),
                Err(e) => return Err(e),
            }
        }
    }

    pub fn write_u64(&self, val: u64) -> Result<(), c_int> {
        loop {
            match self.try_write(val) {
                Ok(()) => return Ok(()),
                Err(EAGAIN) if self.nonblocking.load(Ordering::Acquire) => return Err(EAGAIN),
                Err(EAGAIN) => sex_pdx::sys_yield(),
                Err(e) => return Err(e),
            }
        }
    }
}

pub fn validate_pipe2_flags(flags: c_int) -> Result<bool, c_int> {
    if flags & !(O_CLOEXEC | O_NONBLOCK) != 0 {
        return Err(EINVAL);
    }
    Ok(flags & O_NONBLOCK != 0)
}

/// Self-contained local descriptor table for host unit tests (and `no_std` targets
/// that lack `sex-std`'s table).
#[cfg(any(test, target_os = "none"))]
pub mod local {
    use super::*;
    use alloc::vec::Vec;

    enum Entry {
        Pipe(Arc<PipeEnd>),
        Event(Arc<EventFd>),
    }

    static LOCK: crate::pthread::spin_lock::Lock = crate::pthread::spin_lock::Lock::new();
    static mut FDS: Vec<Option<Entry>> = Vec::new();
    const BASE_FD: c_int = 1000;

    fn insert(e: Entry) -> c_int {
        let _held = LOCK.lock();
        let table = unsafe { &mut *core::ptr::addr_of_mut!(FDS) };
        if let Some(i) = table.iter().position(Option::is_none) {
            table[i] = Some(e);
            return BASE_FD + i as c_int;
        }
        table.push(Some(e));
        BASE_FD + (table.len() - 1) as c_int
    }

    pub unsafe fn pipe2(fds: *mut c_int, flags: c_int) -> c_int {
        if fds.is_null() {
            set_errno(EFAULT);
            return -1;
        }
        let nonblock = match validate_pipe2_flags(flags) {
            Ok(nb) => nb,
            Err(e) => {
                set_errno(e);
                return -1;
            }
        };
        let ring = PipeRing::new(PIPE_RING_CAP);
        let r = insert(Entry::Pipe(Arc::new(PipeEnd::new(ring.clone(), false, nonblock))));
        let w = insert(Entry::Pipe(Arc::new(PipeEnd::new(ring, true, nonblock))));
        unsafe {
            *fds = r;
            *fds.add(1) = w;
        }
        0
    }

    pub fn eventfd(initval: c_uint, flags: c_int) -> c_int {
        match EventFd::new(initval, flags) {
            Ok(ev) => insert(Entry::Event(Arc::new(ev))),
            Err(e) => {
                set_errno(e);
                -1
            }
        }
    }

    pub fn read(fd: c_int, buf: &mut [u8]) -> isize {
        let entry = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            let idx = (fd - BASE_FD) as usize;
            if fd < BASE_FD {
                None
            } else {
                match table.get(idx) {
                    Some(Some(Entry::Pipe(p))) => Some(Ok(p.clone())),
                    Some(Some(Entry::Event(e))) => Some(Err(e.clone())),
                    _ => None,
                }
            }
        };
        match entry {
            Some(Ok(p)) => p.read(buf),
            Some(Err(e)) => {
                if buf.len() < 8 {
                    set_errno(EINVAL);
                    return -1;
                }
                match e.read_u64() {
                    Ok(v) => {
                        buf[..8].copy_from_slice(&v.to_ne_bytes());
                        8
                    }
                    Err(err) => {
                        set_errno(err);
                        -1
                    }
                }
            }
            None => {
                set_errno(EBADF);
                -1
            }
        }
    }

    pub fn write(fd: c_int, buf: &[u8]) -> isize {
        let entry = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            let idx = (fd - BASE_FD) as usize;
            if fd < BASE_FD {
                None
            } else {
                match table.get(idx) {
                    Some(Some(Entry::Pipe(p))) => Some(Ok(p.clone())),
                    Some(Some(Entry::Event(e))) => Some(Err(e.clone())),
                    _ => None,
                }
            }
        };
        match entry {
            Some(Ok(p)) => p.write(buf),
            Some(Err(e)) => {
                if buf.len() < 8 {
                    set_errno(EINVAL);
                    return -1;
                }
                let val = u64::from_ne_bytes(buf[..8].try_into().unwrap());
                match e.write_u64(val) {
                    Ok(()) => 8,
                    Err(err) => {
                        set_errno(err);
                        -1
                    }
                }
            }
            None => {
                set_errno(EBADF);
                -1
            }
        }
    }

    pub fn close(fd: c_int) -> c_int {
        let taken = {
            let _held = LOCK.lock();
            let table = unsafe { &mut *core::ptr::addr_of_mut!(FDS) };
            if fd < BASE_FD {
                None
            } else {
                table.get_mut((fd - BASE_FD) as usize).and_then(Option::take)
            }
        };
        if taken.is_some() {
            0
        } else {
            set_errno(EBADF);
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe2_nonblock_eof_epipe_and_invalid_flags() {
        let mut fds = [-1; 2];
        assert_eq!(unsafe { local::pipe2(fds.as_mut_ptr(), 0x123456) }, -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EINVAL);
        assert_eq!(unsafe { local::pipe2(core::ptr::null_mut(), 0) }, -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EFAULT);

        assert_eq!(unsafe { local::pipe2(fds.as_mut_ptr(), O_NONBLOCK | O_CLOEXEC) }, 0);
        let (r, w) = (fds[0], fds[1]);

        let mut buf = [0u8; 16];
        assert_eq!(local::read(r, &mut buf), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EAGAIN);

        assert_eq!(local::write(w, b"webkit"), 6);
        assert_eq!(local::read(r, &mut buf), 6);
        assert_eq!(&buf[..6], b"webkit");

        // Closing writer yields EOF (0) on reader.
        assert_eq!(local::close(w), 0);
        assert_eq!(local::read(r, &mut buf), 0);
        assert_eq!(local::close(r), 0);

        // Closing reader yields EPIPE on writer.
        assert_eq!(unsafe { local::pipe2(fds.as_mut_ptr(), O_NONBLOCK) }, 0);
        assert_eq!(local::close(fds[0]), 0);
        assert_eq!(local::write(fds[1], b"x"), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EPIPE);
        assert_eq!(local::close(fds[1]), 0);
    }

    #[test]
    fn eventfd_accumulate_semaphore_and_errors() {
        assert_eq!(local::eventfd(0, 0x400), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EINVAL);

        let fd = local::eventfd(3, EFD_NONBLOCK | EFD_CLOEXEC);
        assert!(fd >= 0);
        assert_eq!(local::write(fd, &5u64.to_ne_bytes()), 8);
        let mut out = [0u8; 8];
        assert_eq!(local::read(fd, &mut out[..4]), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EINVAL);
        assert_eq!(local::read(fd, &mut out), 8);
        assert_eq!(u64::from_ne_bytes(out), 8);
        assert_eq!(local::read(fd, &mut out), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EAGAIN);
        assert_eq!(local::write(fd, &u64::MAX.to_ne_bytes()), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EINVAL);
        assert_eq!(local::close(fd), 0);

        let sem = local::eventfd(2, EFD_SEMAPHORE | EFD_NONBLOCK);
        assert_eq!(local::read(sem, &mut out), 8);
        assert_eq!(u64::from_ne_bytes(out), 1);
        assert_eq!(local::read(sem, &mut out), 8);
        assert_eq!(u64::from_ne_bytes(out), 1);
        assert_eq!(local::read(sem, &mut out), -1);
        assert_eq!(unsafe { *crate::__errno_location() }, EAGAIN);
        assert_eq!(local::close(sem), 0);
    }
}
