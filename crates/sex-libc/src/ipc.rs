// SPDX-License-Identifier: GPL-3.0-only
//! Intra-process `pipe`/`pipe2` ring buffer and `eventfd` counter state machine.
//!
//! On `target_os = "hermit"` (`x86_64-sex-std.json`):
//! - `posix.rs` calls `validate_pipe2_flags`, `O_*`, `EFD_*` and forwards `pipe`/`pipe2`/`eventfd`
//!   to `sex-std`'s unified descriptor table (`sys_sexos_pipe`, `sys_eventfd`).
//! - `posix_net.rs` and `locale.rs` (`syscall`) call `AF_UNIX`, `SOCK_*`, `SHUT_*`, `EPOLL_*`,
//!   and `epoll_event` and forward `socketpair`/`epoll_*` to `sex-std` (`sys_sexos_socketpair`,
//!   `sys_sexos_epoll_create1`, `sys_sexos_epoll_ctl`, `sys_sexos_epoll_wait`).
//! - The in-crate `#[cfg(test)]` `SocketPairEnd` / `EpollInstance` / `local` models run ONLY
//!   in host unit tests and are not compiled on SexOS.
use crate::{c_int, c_uint, set_errno, EAGAIN, EBADF, EINVAL, EPIPE};
#[cfg(test)]
use crate::EFAULT;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
#[cfg(test)]
use alloc::vec::Vec;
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

    #[cfg(test)]
    pub fn readers(&self) -> usize {
        self.readers.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub fn writers(&self) -> usize {
        self.writers.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub fn has_space(&self) -> bool {
        let _held = self.buf.lock();
        unsafe { (*self.ring.get()).len() < self.cap }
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

pub const AF_UNIX: c_int = 1;
pub const SOCK_STREAM: c_int = 1;
pub const SOCK_DGRAM: c_int = 2;
pub const SOCK_NONBLOCK: c_int = O_NONBLOCK;
pub const SOCK_CLOEXEC: c_int = O_CLOEXEC;
pub const SHUT_RD: c_int = 0;
pub const SHUT_WR: c_int = 1;
pub const SHUT_RDWR: c_int = 2;

pub const EPOLL_CLOEXEC: c_int = O_CLOEXEC;
pub const EPOLL_CTL_ADD: c_int = 1;
pub const EPOLL_CTL_DEL: c_int = 2;
pub const EPOLL_CTL_MOD: c_int = 3;

pub const EPOLLIN: u32 = 0x001;
pub const EPOLLPRI: u32 = 0x002;
pub const EPOLLOUT: u32 = 0x004;
pub const EPOLLERR: u32 = 0x008;
pub const EPOLLHUP: u32 = 0x010;
pub const EPOLLRDHUP: u32 = 0x2000;
pub const EPOLLONESHOT: u32 = 1 << 30;
pub const EPOLLET: u32 = 1 << 31;

pub const EEXIST: c_int = 17;
pub const ENOENT: c_int = 2;
pub const EAFNOSUPPORT: c_int = 97;
pub const EPROTONOSUPPORT: c_int = 93;

/// Linux x86_64 packed `struct epoll_event` (12 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct epoll_event {
    pub events: u32,
    pub data: u64,
}

/// Bidirectional intra-process `socketpair` endpoint (`AF_UNIX`, `SOCK_STREAM` or `SOCK_DGRAM`; host test model).
#[cfg(test)]
pub struct SocketPairEnd {
    pub rx: Arc<PipeRing>,
    pub tx: Arc<PipeRing>,
    pub dgram: bool,
    pub nonblocking: AtomicBool,
    rd_shut: AtomicBool,
    wr_shut: AtomicBool,
}

#[cfg(test)]
impl SocketPairEnd {
    pub fn pair(dgram: bool, nonblocking: bool) -> (Arc<Self>, Arc<Self>) {
        let a_to_b = PipeRing::new(PIPE_RING_CAP);
        let b_to_a = PipeRing::new(PIPE_RING_CAP);
        let a = Arc::new(Self {
            rx: b_to_a.clone(),
            tx: a_to_b.clone(),
            dgram,
            nonblocking: AtomicBool::new(nonblocking),
            rd_shut: AtomicBool::new(false),
            wr_shut: AtomicBool::new(false),
        });
        let b = Arc::new(Self {
            rx: a_to_b,
            tx: b_to_a,
            dgram,
            nonblocking: AtomicBool::new(nonblocking),
            rd_shut: AtomicBool::new(false),
            wr_shut: AtomicBool::new(false),
        });
        (a, b)
    }

    pub fn nonblocking(&self) -> bool {
        self.nonblocking.load(Ordering::Acquire)
    }

    pub fn set_nonblocking(&self, nb: bool) {
        self.nonblocking.store(nb, Ordering::Release);
    }

    pub fn shutdown(&self, how: c_int) -> Result<(), c_int> {
        match how {
            SHUT_RD => {
                if !self.rd_shut.swap(true, Ordering::AcqRel) {
                    self.rx.readers.fetch_sub(1, Ordering::AcqRel);
                }
                Ok(())
            }
            SHUT_WR => {
                if !self.wr_shut.swap(true, Ordering::AcqRel) {
                    self.tx.writers.fetch_sub(1, Ordering::AcqRel);
                }
                Ok(())
            }
            SHUT_RDWR => {
                if !self.rd_shut.swap(true, Ordering::AcqRel) {
                    self.rx.readers.fetch_sub(1, Ordering::AcqRel);
                }
                if !self.wr_shut.swap(true, Ordering::AcqRel) {
                    self.tx.writers.fetch_sub(1, Ordering::AcqRel);
                }
                Ok(())
            }
            _ => Err(EINVAL),
        }
    }

    pub fn try_read(&self, out: &mut [u8]) -> Result<usize, c_int> {
        if self.rd_shut.load(Ordering::Acquire) {
            return Ok(0);
        }
        if self.dgram {
            let _held = self.rx.buf.lock();
            let q = unsafe { &mut *self.rx.ring.get() };
            if q.len() < 4 {
                if self.rx.writers.load(Ordering::Acquire) == 0 {
                    return Ok(0);
                }
                return Err(EAGAIN);
            }
            let mut hdr = [0u8; 4];
            for (d, b) in hdr.iter_mut().zip(q.drain(..4)) {
                *d = b;
            }
            let pkt_len = u32::from_le_bytes(hdr) as usize;
            let avail = q.len().min(pkt_len);
            let take = avail.min(out.len());
            for (d, b) in out[..take].iter_mut().zip(q.drain(..take)) {
                *d = b;
            }
            if avail > take {
                let _ = q.drain(..(avail - take));
            }
            return Ok(take);
        }
        self.rx.try_read(out)
    }

    pub fn try_write(&self, data: &[u8]) -> Result<usize, c_int> {
        if self.wr_shut.load(Ordering::Acquire) || self.tx.readers.load(Ordering::Acquire) == 0 {
            return Err(EPIPE);
        }
        if self.dgram {
            let need = data.len().checked_add(4).ok_or(EINVAL)?;
            if need > self.tx.cap {
                return Err(EINVAL);
            }
            let _held = self.tx.buf.lock();
            let q = unsafe { &mut *self.tx.ring.get() };
            if self.tx.cap.saturating_sub(q.len()) < need {
                return Err(EAGAIN);
            }
            q.extend(&(data.len() as u32).to_le_bytes());
            q.extend(data);
            return Ok(data.len());
        }
        self.tx.try_write(data)
    }

    pub fn read(&self, out: &mut [u8]) -> isize {
        loop {
            match self.try_read(out) {
                Ok(n) => return n as isize,
                Err(EAGAIN) if self.nonblocking() => {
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
        if self.dgram {
            loop {
                match self.try_write(data) {
                    Ok(n) => return n as isize,
                    Err(EAGAIN) if self.nonblocking() => {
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
        let mut done = 0usize;
        while done < data.len() {
            match self.try_write(&data[done..]) {
                Ok(n) => {
                    done += n;
                    if self.nonblocking() {
                        break;
                    }
                }
                Err(EAGAIN) => {
                    if done > 0 || self.nonblocking() {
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

    pub fn ready_events(&self) -> u32 {
        let mut ev = 0u32;
        if self.rx.len() > 0 || self.rx.writers() == 0 {
            ev |= EPOLLIN;
        }
        if self.rx.writers() == 0 {
            ev |= EPOLLHUP | EPOLLRDHUP;
        }
        if !self.wr_shut.load(Ordering::Acquire) && self.tx.readers() > 0 && self.tx.has_space() {
            ev |= EPOLLOUT;
        }
        if self.tx.readers() == 0 {
            ev |= EPOLLERR;
        }
        ev
    }
}

#[cfg(test)]
impl Drop for SocketPairEnd {
    fn drop(&mut self) {
        if !self.rd_shut.swap(true, Ordering::AcqRel) {
            self.rx.readers.fetch_sub(1, Ordering::AcqRel);
        }
        if !self.wr_shut.swap(true, Ordering::AcqRel) {
            self.tx.writers.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// One registered descriptor inside an [`EpollInstance`] (host test model).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpollEntry {
    pub fd: c_int,
    pub events: u32,
    pub data: u64,
    pub last_ready: u32,
    pub armed: bool,
}

/// Linux-compatible `epoll` interest set + edge/one-shot readiness state machine (host test model).
#[cfg(test)]
pub struct EpollInstance {
    lock: crate::pthread::spin_lock::Lock,
    entries: core::cell::UnsafeCell<Vec<EpollEntry>>,
    pub cloexec: bool,
}

#[cfg(test)]
unsafe impl Sync for EpollInstance {}

#[cfg(test)]
impl EpollInstance {
    pub fn new(cloexec: bool) -> Self {
        Self {
            lock: crate::pthread::spin_lock::Lock::new(),
            entries: core::cell::UnsafeCell::new(Vec::new()),
            cloexec,
        }
    }

    pub fn ctl(&self, op: c_int, fd: c_int, ev: Option<epoll_event>) -> Result<(), c_int> {
        if fd < 0 {
            return Err(EBADF);
        }
        let _held = self.lock.lock();
        let list = unsafe { &mut *self.entries.get() };
        match op {
            EPOLL_CTL_ADD => {
                let ev = ev.ok_or(EINVAL)?;
                if list.iter().any(|e| e.fd == fd) {
                    return Err(EEXIST);
                }
                list.push(EpollEntry {
                    fd,
                    events: ev.events,
                    data: ev.data,
                    last_ready: 0,
                    armed: true,
                });
                Ok(())
            }
            EPOLL_CTL_MOD => {
                let ev = ev.ok_or(EINVAL)?;
                let entry = list.iter_mut().find(|e| e.fd == fd).ok_or(ENOENT)?;
                entry.events = ev.events;
                entry.data = ev.data;
                entry.last_ready = 0;
                entry.armed = true;
                Ok(())
            }
            EPOLL_CTL_DEL => {
                let pos = list.iter().position(|e| e.fd == fd).ok_or(ENOENT)?;
                list.swap_remove(pos);
                Ok(())
            }
            _ => Err(EINVAL),
        }
    }

    pub fn snapshot(&self) -> Vec<EpollEntry> {
        let _held = self.lock.lock();
        let list = unsafe { &*self.entries.get() };
        list.clone()
    }

    /// Evaluates current readiness for each armed entry using `probe(fd)`.
    pub fn collect(&self, mut probe: impl FnMut(c_int, u32) -> u32, max_events: usize) -> Vec<epoll_event> {
        let _held = self.lock.lock();
        let list = unsafe { &mut *self.entries.get() };
        let mut out = Vec::new();
        for entry in list.iter_mut() {
            if out.len() >= max_events {
                break;
            }
            if !entry.armed {
                continue;
            }
            let mask = (entry.events & !(EPOLLET | EPOLLONESHOT)) | EPOLLERR | EPOLLHUP;
            let ready = probe(entry.fd, mask) & mask;
            let fire = if entry.events & EPOLLET != 0 {
                ready & !entry.last_ready
            } else {
                ready
            };
            entry.last_ready = ready;
            if fire != 0 {
                out.push(epoll_event { events: ready, data: entry.data });
                if entry.events & EPOLLONESHOT != 0 {
                    entry.armed = false;
                }
            }
        }
        out
    }
}

/// Self-contained local descriptor table for host unit tests only (SexOS uses `sex-std`).
#[cfg(test)]
pub mod local {
    use super::*;
    use alloc::vec::Vec;

    enum Entry {
        Pipe(Arc<PipeEnd>),
        Event(Arc<EventFd>),
        SocketPair(Arc<SocketPairEnd>),
        Epoll(Arc<EpollInstance>),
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

    pub unsafe fn socketpair(domain: c_int, kind: c_int, protocol: c_int, sv: *mut c_int) -> c_int {
        if sv.is_null() {
            set_errno(EFAULT);
            return -1;
        }
        if domain != AF_UNIX {
            set_errno(EAFNOSUPPORT);
            return -1;
        }
        if protocol != 0 {
            set_errno(EPROTONOSUPPORT);
            return -1;
        }
        let base_type = kind & !(SOCK_NONBLOCK | SOCK_CLOEXEC);
        if base_type != SOCK_STREAM && base_type != SOCK_DGRAM {
            set_errno(EINVAL);
            return -1;
        }
        let nonblock = kind & SOCK_NONBLOCK != 0;
        let (a, b) = SocketPairEnd::pair(base_type == SOCK_DGRAM, nonblock);
        let fd0 = insert(Entry::SocketPair(a));
        let fd1 = insert(Entry::SocketPair(b));
        unsafe {
            *sv = fd0;
            *sv.add(1) = fd1;
        }
        0
    }

    pub fn epoll_create1(flags: c_int) -> c_int {
        if flags & !EPOLL_CLOEXEC != 0 {
            set_errno(EINVAL);
            return -1;
        }
        insert(Entry::Epoll(Arc::new(EpollInstance::new(flags & EPOLL_CLOEXEC != 0))))
    }

    pub unsafe fn epoll_ctl(epfd: c_int, op: c_int, fd: c_int, ev: *mut epoll_event) -> c_int {
        let ep = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            let target_ok = fd >= BASE_FD && matches!(table.get((fd - BASE_FD) as usize), Some(Some(_)));
            if !target_ok || fd == epfd {
                None
            } else {
                match table.get((epfd - BASE_FD) as usize) {
                    Some(Some(Entry::Epoll(e))) if epfd >= BASE_FD => Some(e.clone()),
                    _ => None,
                }
            }
        };
        let Some(ep) = ep else {
            set_errno(if fd == epfd { EINVAL } else { EBADF });
            return -1;
        };
        let parsed = if op == EPOLL_CTL_DEL {
            None
        } else if ev.is_null() {
            set_errno(EFAULT);
            return -1;
        } else {
            Some(unsafe { ev.read_unaligned() })
        };
        match ep.ctl(op, fd, parsed) {
            Ok(()) => 0,
            Err(e) => {
                set_errno(e);
                -1
            }
        }
    }

    fn probe_fd(fd: c_int) -> u32 {
        let entry = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            if fd < BASE_FD {
                return 0;
            }
            match table.get((fd - BASE_FD) as usize) {
                Some(Some(Entry::Pipe(p))) => Some(if p.write { (true, p.ring.clone()) } else { (false, p.ring.clone()) }),
                Some(Some(Entry::Event(e))) => {
                    let c = e.count.load(Ordering::Acquire);
                    return (if c > 0 { EPOLLIN } else { 0 }) | (if c < EVENTFD_MAX { EPOLLOUT } else { 0 });
                }
                Some(Some(Entry::SocketPair(s))) => {
                    return s.ready_events();
                }
                _ => return 0,
            }
        };
        if let Some((is_write, ring)) = entry {
            let mut ev = 0u32;
            if is_write {
                if ring.readers() > 0 && ring.has_space() {
                    ev |= EPOLLOUT;
                }
                if ring.readers() == 0 {
                    ev |= EPOLLERR;
                }
            } else {
                if ring.len() > 0 || ring.writers() == 0 {
                    ev |= EPOLLIN;
                }
                if ring.writers() == 0 {
                    ev |= EPOLLHUP;
                }
            }
            return ev;
        }
        0
    }

    pub unsafe fn epoll_wait(epfd: c_int, events: *mut epoll_event, maxevents: c_int) -> c_int {
        if maxevents <= 0 {
            set_errno(EINVAL);
            return -1;
        }
        if events.is_null() {
            set_errno(EFAULT);
            return -1;
        }
        let ep = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            match table.get((epfd - BASE_FD) as usize) {
                Some(Some(Entry::Epoll(e))) if epfd >= BASE_FD => e.clone(),
                _ => {
                    set_errno(EBADF);
                    return -1;
                }
            }
        };
        let ready = ep.collect(|fd, _| probe_fd(fd), maxevents as usize);
        for (i, ev) in ready.iter().enumerate() {
            unsafe { events.add(i).write_unaligned(*ev) };
        }
        ready.len() as c_int
    }

    pub fn read(fd: c_int, buf: &mut [u8]) -> isize {
        enum Kind {
            Pipe(Arc<PipeEnd>),
            Event(Arc<EventFd>),
            Sock(Arc<SocketPairEnd>),
        }
        let entry = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            let idx = (fd - BASE_FD) as usize;
            if fd < BASE_FD {
                None
            } else {
                match table.get(idx) {
                    Some(Some(Entry::Pipe(p))) => Some(Kind::Pipe(p.clone())),
                    Some(Some(Entry::Event(e))) => Some(Kind::Event(e.clone())),
                    Some(Some(Entry::SocketPair(s))) => Some(Kind::Sock(s.clone())),
                    _ => None,
                }
            }
        };
        match entry {
            Some(Kind::Pipe(p)) => p.read(buf),
            Some(Kind::Sock(s)) => s.read(buf),
            Some(Kind::Event(e)) => {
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
        enum Kind {
            Pipe(Arc<PipeEnd>),
            Event(Arc<EventFd>),
            Sock(Arc<SocketPairEnd>),
        }
        let entry = {
            let _held = LOCK.lock();
            let table = unsafe { &*core::ptr::addr_of!(FDS) };
            let idx = (fd - BASE_FD) as usize;
            if fd < BASE_FD {
                None
            } else {
                match table.get(idx) {
                    Some(Some(Entry::Pipe(p))) => Some(Kind::Pipe(p.clone())),
                    Some(Some(Entry::Event(e))) => Some(Kind::Event(e.clone())),
                    Some(Some(Entry::SocketPair(s))) => Some(Kind::Sock(s.clone())),
                    _ => None,
                }
            }
        };
        match entry {
            Some(Kind::Pipe(p)) => p.write(buf),
            Some(Kind::Sock(s)) => s.write(buf),
            Some(Kind::Event(e)) => {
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

    #[test]
    fn socketpair_stream_dgram_and_epoll_edge_oneshot() {
        let mut sv = [-1; 2];
        assert_eq!(unsafe { local::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sv.as_mut_ptr()) }, 0);
        assert_eq!(local::write(sv[0], b"ping"), 4);
        assert_eq!(local::write(sv[1], b"pong"), 4);
        let mut buf = [0u8; 16];
        assert_eq!(local::read(sv[1], &mut buf), 4);
        assert_eq!(&buf[..4], b"ping");
        assert_eq!(local::read(sv[0], &mut buf), 4);
        assert_eq!(&buf[..4], b"pong");

        let ep = local::epoll_create1(EPOLL_CLOEXEC);
        assert!(ep >= 0);
        let mut ev = epoll_event { events: EPOLLIN | EPOLLET, data: 0x1234 };
        assert_eq!(unsafe { local::epoll_ctl(ep, EPOLL_CTL_ADD, sv[1], &mut ev) }, 0);
        let mut out = [epoll_event::default(); 4];
        assert_eq!(unsafe { local::epoll_wait(ep, out.as_mut_ptr(), 4) }, 0);
        assert_eq!(local::write(sv[0], b"wayland"), 7);
        assert_eq!(unsafe { local::epoll_wait(ep, out.as_mut_ptr(), 4) }, 1);
        assert_eq!(out[0].events & EPOLLIN, EPOLLIN);
        assert_eq!({ out[0].data }, 0x1234);
        // Edge-triggered: second wait without new edge returns 0.
        assert_eq!(unsafe { local::epoll_wait(ep, out.as_mut_ptr(), 4) }, 0);
        assert_eq!(local::read(sv[1], &mut buf), 7);

        // One-shot test via MOD.
        let mut mod_ev = epoll_event { events: EPOLLIN | EPOLLONESHOT, data: 0x5678 };
        assert_eq!(unsafe { local::epoll_ctl(ep, EPOLL_CTL_MOD, sv[1], &mut mod_ev) }, 0);
        assert_eq!(local::write(sv[0], b"once"), 4);
        assert_eq!(unsafe { local::epoll_wait(ep, out.as_mut_ptr(), 4) }, 1);
        assert_eq!(unsafe { local::epoll_wait(ep, out.as_mut_ptr(), 4) }, 0);
        assert_eq!(unsafe { local::epoll_ctl(ep, EPOLL_CTL_DEL, sv[1], core::ptr::null_mut()) }, 0);

        assert_eq!(local::close(ep), 0);
        assert_eq!(local::close(sv[0]), 0);
        assert_eq!(local::close(sv[1]), 0);

        // DGRAM preserves message boundaries.
        assert_eq!(unsafe { local::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0, sv.as_mut_ptr()) }, 0);
        assert_eq!(local::write(sv[0], b"aa"), 2);
        assert_eq!(local::write(sv[0], b"bbb"), 3);
        assert_eq!(local::read(sv[1], &mut buf), 2);
        assert_eq!(&buf[..2], b"aa");
        assert_eq!(local::read(sv[1], &mut buf), 3);
        assert_eq!(&buf[..3], b"bbb");
        assert_eq!(local::close(sv[0]), 0);
        assert_eq!(local::close(sv[1]), 0);
    }
}
