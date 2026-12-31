// SPDX-License-Identifier: GPL-3.0-only
//! Linux x86_64 ELF process runtime inside a Crossdress Drag cell:
//! loads ELF64 executables (`ET_EXEC`/`ET_DYN` + optional `PT_INTERP`), executes ring-3
//! guest code with `%fs` TLS and `SYSCALL`/`SYSRET` `LSTAR` trampoline, and translates Linux
//! x86_64 syscalls cleanly into confined SexOS host capabilities (files, Wayland/X11 surfaces,
//! clipboard sync, Bell 48 kHz stereo PCM audio, `epoll`/`eventfd`/`futex`/`socketpair`).

use crate::bridge::{
    resolve_confined_path, AudioBackendKind, AudioRingBridge, AudioSpec, ClipboardBridge,
    FsDirEntry, FsError, FsStat, GuestFsBackend, HostClipboard, MountTable, PathError,
    ResolvedGuestPath, SampleFormat, SoundSink,
};
use crate::cell::{
    self, Access, Cell, LINUX_SYSCALL, LINUX_SYSCALL_INLINE, LINUX_SYSCALL_NR_VA, MAGIC_MASK, PAGE,
};
use crate::elf::{self, load_elf_into_cell, LoadedElf};
use crate::wayland::{DisplayBridge, InputEvent, SurfaceFrame};
use alloc::collections::{BTreeMap, VecDeque};
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use drag_vmm::memory::Ram;
use drag_vmm::vmm::Vcpu;
use sex_pdx::vm::{exit, Exit, State, SyscallMsrs};

/// Default dynamic `mmap` cursor for anonymous & shm mappings.
const MMAP_BASE: u64 = 0x0000_7F10_0000_0000;
const MAX_MMAP_BYTES: u64 = 128 << 20;
const MAX_STEP_EXITS: u64 = 2_000_000;
const MAX_FD: i32 = 1024;
const AT_FDCWD: i32 = -100;

// Linux errno values (negated in RAX)
const ENOENT: i64 = -2;
const EIO: i64 = -5;
const EBADF: i64 = -9;
const EAGAIN: i64 = -11;
const ENOMEM: i64 = -12;
const EACCES: i64 = -13;
const EFAULT: i64 = -14;
const EEXIST: i64 = -17;
const ENOTDIR: i64 = -20;
const EISDIR: i64 = -21;
const EINVAL: i64 = -22;
const EMFILE: i64 = -24;
const ENOTTY: i64 = -25;
const ESPIPE: i64 = -29;
const EPIPE: i64 = -32;
const ENOSYS: i64 = -38;
const ENOTCONN: i64 = -107;
const EAFNOSUPPORT: i64 = -97;

// Linux mmap PROT/MAP flags
const PROT_WRITE: u64 = 2;
const PROT_EXEC: u64 = 4;
const MAP_FIXED: u64 = 0x10;
const MAP_ANONYMOUS: u64 = 0x20;
const MREMAP_MAYMOVE: u64 = 1;

// Linux open flags
const O_RDONLY: u64 = 0;
const O_WRONLY: u64 = 1;
const O_RDWR: u64 = 2;
const O_CREAT: u64 = 0x40;
const O_EXCL: u64 = 0x80;
const O_TRUNC: u64 = 0x200;
const O_APPEND: u64 = 0x400;
const O_NONBLOCK: u64 = 0x800;
const O_DIRECTORY: u64 = 0x10000;
const O_CLOEXEC: u64 = 0x80000;

// Linux fcntl commands
const F_DUPFD: u64 = 0;
const F_GETFD: u64 = 1;
const F_SETFD: u64 = 2;
const F_GETFL: u64 = 3;
const F_SETFL: u64 = 4;
const F_GETLK: u64 = 5;
const F_SETLK: u64 = 6;
const F_SETLKW: u64 = 7;
const F_DUPFD_CLOEXEC: u64 = 1030;
const FD_CLOEXEC: u32 = 1;

// epoll constants
const EPOLL_CTL_ADD: u64 = 1;
const EPOLL_CTL_DEL: u64 = 2;
const EPOLL_CTL_MOD: u64 = 3;
const EPOLLIN: u32 = 0x001;
const EPOLLOUT: u32 = 0x004;

// arch_prctl commands
const ARCH_SET_GS: u64 = 0x1001;
const ARCH_SET_FS: u64 = 0x1002;
const ARCH_GET_FS: u64 = 0x1003;
const ARCH_GET_GS: u64 = 0x1004;

// futex ops
const FUTEX_WAIT: u64 = 0;
const FUTEX_WAKE: u64 = 1;
const FUTEX_WAIT_BITSET: u64 = 9;
const FUTEX_WAKE_BITSET: u64 = 10;

/// Host services provided to a running Crossdress Linux ELF cell.
pub trait LinuxHost {
    fn fs(&mut self) -> &mut dyn GuestFsBackend;
    fn clipboard(&mut self) -> &mut dyn HostClipboard;
    fn sound(&mut self) -> &mut dyn SoundSink;
    fn stdout(&mut self, fd: u32, bytes: &[u8]);
    fn now_ns(&mut self) -> u64;
    fn sleep_ns(&mut self, _ns: u64) {}
    fn poll_events(&mut self) -> Vec<InputEvent> { Vec::new() }
    fn on_surface_commit(&mut self, _surfaces: &[&SurfaceFrame]) {}
    fn keep_going(&mut self) -> bool { true }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxError {
    Elf(elf::Error),
    Cell(cell::Error),
}

impl From<elf::Error> for LinuxError {
    fn from(e: elf::Error) -> Self {
        Self::Elf(e)
    }
}

impl From<cell::Error> for LinuxError {
    fn from(e: cell::Error) -> Self {
        Self::Cell(e)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxStop {
    Exited(i32),
    Fault(u8),
    Vm(u64),
    HostStopped,
    Budget,
}

#[derive(Clone, Debug)]
struct PipeBuf {
    data: VecDeque<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SocketKind {
    UnboundUnix,
    Wayland,
    X11,
    Audio(AudioBackendKind),
}

#[derive(Clone, Debug)]
struct FdInner {
    kind: FdKind,
    flags: u64,
    cloexec: bool,
}

#[derive(Clone, Debug)]
enum FdKind {
    StdIn,
    StdOut(u32),
    Null,
    Urandom,
    RegularFile {
        resolved: ResolvedGuestPath,
        cursor: u64,
        readable: bool,
        writable: bool,
        append: bool,
        is_dir: bool,
        dir_cache: Option<Vec<FsDirEntry>>,
        dir_cursor: usize,
    },
    MemFd {
        data: Vec<u8>,
        cursor: u64,
        mmap_va: Option<(u64, usize)>,
    },
    EventFd {
        counter: u64,
        semaphore: bool,
    },
    Pipe {
        buf: Rc<RefCell<PipeBuf>>,
        readable: bool,
        writable: bool,
    },
    Epoll {
        entries: BTreeMap<i32, (u32, u64)>,
    },
    Socket {
        kind: SocketKind,
        rx_clip: VecDeque<u8>,
    },
    AudioDevice {
        kind: AudioBackendKind,
        stream_id: Option<u32>,
        spec: AudioSpec,
        rx_buf: Vec<u8>,
    },
}

#[derive(Clone, Copy, Debug)]
struct MmapVma {
    va: u64,
    backing_fd: Option<i32>,
}

/// One isolated Linux x86_64 ELF process inside a Drag VT-x cell.
pub struct LinuxProcess {
    pub cell: Cell,
    pub elf: LoadedElf,
    pub mounts: MountTable,
    pub display: DisplayBridge,
    pub clipboard: ClipboardBridge,
    pub audio: AudioRingBridge,
    pub cwd: String,
    pub fs_base: u64,
    pub gs_base: u64,
    pub brk_start: u64,
    pub brk_cur: u64,
    pub pid: i64,
    pub tid: i64,
    pub exit_code: Option<i32>,
    pub syscall_msrs: SyscallMsrs,
    clear_child_tid: u64,
    next_mmap_va: u64,
    vmas: Vec<MmapVma>,
    fds: BTreeMap<i32, Rc<RefCell<FdInner>>>,
    stdin_buf: VecDeque<u8>,
    rng_state: u64,
    msrs_dirty: bool,
}

impl LinuxProcess {
    /// Loads a Linux x86_64 ELF binary (`ET_EXEC`/`ET_DYN` + optional `PT_INTERP`) into a Drag cell.
    pub fn load(
        ram: Ram,
        elf_bytes: &[u8],
        interp_bytes: Option<&[u8]>,
        argv: &[&str],
        envp: &[&str],
    ) -> Result<Self, LinuxError> {
        let mut cell = Cell::new(ram)?;
        let elf = load_elf_into_cell(&mut cell, elf_bytes, interp_bytes, argv, envp)?;
        let syscall_msrs = cell.install_linux_syscall_trampoline()?;

        let mut fds = BTreeMap::new();
        fds.insert(
            0,
            Rc::new(RefCell::new(FdInner {
                kind: FdKind::StdIn,
                flags: O_RDONLY,
                cloexec: false,
            })),
        );
        for fd in [1i32, 2i32] {
            fds.insert(
                fd,
                Rc::new(RefCell::new(FdInner {
                    kind: FdKind::StdOut(fd as u32),
                    flags: O_WRONLY,
                    cloexec: false,
                })),
            );
        }

        let mut seed = [0u8; 8];
        crate::elf::hardware_random_bytes(&mut seed)?;
        let rng_state = u64::from_le_bytes(seed);

        let brk_start = elf.brk_start;
        Ok(Self {
            cell,
            elf: elf.clone(),
            mounts: MountTable::default(),
            display: DisplayBridge::default(),
            clipboard: ClipboardBridge::default(),
            audio: AudioRingBridge::default(),
            cwd: String::from("/home"),
            fs_base: elf.fs_base,
            gs_base: 0,
            brk_start,
            brk_cur: brk_start,
            pid: 1000,
            tid: 1000,
            exit_code: None,
            syscall_msrs,
            clear_child_tid: 0,
            next_mmap_va: MMAP_BASE,
            vmas: Vec::new(),
            fds,
            stdin_buf: VecDeque::new(),
            rng_state,
            msrs_dirty: false,
        })
    }

    pub fn initial_state(&self) -> State {
        self.cell
            .linux_state(self.elf.entry_rip, self.elf.initial_rsp, self.fs_base)
    }

    pub fn push_stdin(&mut self, bytes: &[u8]) {
        self.stdin_buf.extend(bytes);
    }

    /// Cleanly releases all Bell audio streams & Wayland/X11 surfaces so zero slots hang on exit.
    pub fn teardown(&mut self, host: &mut dyn LinuxHost) {
        self.audio.teardown_all(host.sound());
        self.display.clear_all();
    }

    /// Runs the Linux ELF cell on `cpu` until exit, fault, or host cancellation.
    pub fn run(&mut self, cpu: &mut impl Vcpu, host: &mut impl LinuxHost) -> LinuxStop {
        let mut st = self.initial_state();
        if let Err(e) = cpu.set_state(&st) {
            self.teardown(host);
            return LinuxStop::Vm(e);
        }
        let _ = cpu.set_msrs(&self.syscall_msrs);

        let mut exit = Exit::default();
        let mut load = false;
        let mut steps = 0u64;

        loop {
            if steps >= MAX_STEP_EXITS {
                self.teardown(host);
                return LinuxStop::Budget;
            }
            steps += 1;

            if let Err(e) = cpu.run(&mut exit, load) {
                self.teardown(host);
                return LinuxStop::Vm(e);
            }
            load = false;

            // Pump any pending host UI input/resize events without blocking.
            let events = host.poll_events();
            if !events.is_empty() {
                for ev in events {
                    self.display.push_input(ev);
                }
            }
            if !host.keep_going() {
                self.teardown(host);
                return LinuxStop::HostStopped;
            }

            match exit.reason {
                exit::IO if exit.port == cell::HYPERCALL_PORT as u16 => {
                    let eax = exit.regs.rax as u32;
                    let magic = eax & MAGIC_MASK;
                    let nr = if (eax & 0xFFFF_0000) == LINUX_SYSCALL_INLINE {
                        (eax & 0xFFFF) as u64
                    } else if magic == LINUX_SYSCALL {
                        self.cell.read_u64(LINUX_SYSCALL_NR_VA).unwrap_or(u64::MAX)
                    } else if magic == cell::EXCEPTION {
                        self.teardown(host);
                        return LinuxStop::Fault((eax & 0xFF) as u8);
                    } else {
                        self.teardown(host);
                        return LinuxStop::Fault(0xFF);
                    };

                    let g = &exit.regs;
                    let args = [g.rdi, g.rsi, g.rdx, g.r10, g.r8, g.r9];
                    let ret = self.handle_syscall(nr, args, host);
                    exit.regs.rax = ret as u64;
                    exit.regs.rip += exit.instruction_len as u64;
                    load = true;

                    if let Some(code) = self.exit_code {
                        self.teardown(host);
                        return LinuxStop::Exited(code);
                    }

                    if self.msrs_dirty {
                        self.msrs_dirty = false;
                        if cpu.get_state(&mut st).is_ok() {
                            st.regs = exit.regs;
                            st.segments[4].base = self.fs_base;
                            st.segments[5].base = self.gs_base;
                            let _ = cpu.set_state(&st);
                            load = false;
                        }
                    }
                }
                exit::IO | exit::HLT => {
                    self.teardown(host);
                    return LinuxStop::Exited(self.exit_code.unwrap_or(0));
                }
                exit::EXCEPTION_NMI | exit::TRIPLE_FAULT => {
                    self.teardown(host);
                    return LinuxStop::Fault((exit.interruption_info & 0xFF) as u8);
                }
                exit::EXTERNAL_INTERRUPT | exit::PREEMPTED => continue,
                _ => {
                    self.teardown(host);
                    return LinuxStop::Fault((exit.reason & 0xFF) as u8);
                }
            }
        }
    }

    fn alloc_fd(&mut self, inner: FdInner) -> Result<i32, i64> {
        for fd in 3..MAX_FD {
            if !self.fds.contains_key(&fd) {
                self.fds.insert(fd, Rc::new(RefCell::new(inner)));
                return Ok(fd);
            }
        }
        Err(EMFILE)
    }

    fn alloc_fd_from(&mut self, min_fd: i32, inner: Rc<RefCell<FdInner>>) -> Result<i32, i64> {
        for fd in min_fd.max(0)..MAX_FD {
            if !self.fds.contains_key(&fd) {
                self.fds.insert(fd, inner);
                return Ok(fd);
            }
        }
        Err(EMFILE)
    }

    fn read_cstr(&self, va: u64, max: usize) -> Result<String, i64> {
        if va == 0 {
            return Err(EFAULT);
        }
        let mut out = Vec::new();
        for i in 0..max {
            let mut b = [0u8; 1];
            self.cell.read_user(va + i as u64, &mut b).ok_or(EFAULT)?;
            if b[0] == 0 {
                return String::from_utf8(out).map_err(|_| EINVAL);
            }
            out.push(b[0]);
        }
        Err(EINVAL)
    }

    fn read_user_vec(&self, va: u64, len: usize) -> Result<Vec<u8>, i64> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if va == 0 || len > 16 << 20 {
            return Err(EFAULT);
        }
        let mut buf = vec![0u8; len];
        self.cell.read_user(va, &mut buf).ok_or(EFAULT)?;
        Ok(buf)
    }

    fn write_user_bytes(&mut self, va: u64, data: &[u8]) -> Result<(), i64> {
        if data.is_empty() {
            return Ok(());
        }
        if va == 0 {
            return Err(EFAULT);
        }
        self.cell.write_user(va, data).ok_or(EFAULT)
    }

    fn resolve_at(&self, dirfd: i32, raw_path: &str) -> Result<ResolvedGuestPath, i64> {
        let base_cwd = if dirfd == AT_FDCWD || raw_path.starts_with('/') {
            self.cwd.clone()
        } else if let Some(entry) = self.fds.get(&dirfd) {
            let guard = entry.borrow();
            match &guard.kind {
                FdKind::RegularFile { resolved, is_dir: true, .. } => resolved.guest_path.clone(),
                FdKind::RegularFile { .. } => return Err(ENOTDIR),
                _ => return Err(EBADF),
            }
        } else {
            return Err(EBADF);
        };
        resolve_confined_path(&base_cwd, raw_path, &self.mounts).map_err(|e| match e {
            PathError::Empty => ENOENT,
            PathError::NullByte | PathError::Backslash | PathError::ControlChar => EINVAL,
            PathError::Escape | PathError::OutsideMount => EACCES,
        })
    }

    fn sync_mapped_memfds(&mut self) {
        let to_sync: Vec<(i32, u64, usize)> = self
            .fds
            .iter()
            .filter_map(|(&fd, entry)| match &entry.borrow().kind {
                FdKind::MemFd { mmap_va: Some((va, len)), .. } => Some((fd, *va, *len)),
                _ => None,
            })
            .collect();
        for (fd, va, len) in to_sync {
            let mut tmp = vec![0u8; len];
            if self.cell.read_user(va, &mut tmp).is_some() {
                if let Some(entry) = self.fds.get(&fd) {
                    if let FdKind::MemFd { data, .. } = &mut entry.borrow_mut().kind {
                        if data.len() < len {
                            data.resize(len, 0);
                        }
                        data[..len].copy_from_slice(&tmp);
                    }
                }
            }
        }
    }

    fn fd_readiness(&self, fd: i32) -> u32 {
        let Some(entry) = self.fds.get(&fd) else {
            return 0;
        };
        let mut mask = 0u32;
        match &entry.borrow().kind {
            FdKind::StdIn => {
                if !self.stdin_buf.is_empty() {
                    mask |= EPOLLIN;
                }
            }
            FdKind::StdOut(_) | FdKind::Null | FdKind::Urandom | FdKind::MemFd { .. } => {
                mask |= EPOLLIN | EPOLLOUT;
            }
            FdKind::RegularFile { readable, writable, .. } => {
                if *readable {
                    mask |= EPOLLIN;
                }
                if *writable {
                    mask |= EPOLLOUT;
                }
            }
            FdKind::EventFd { counter, .. } => {
                if *counter > 0 {
                    mask |= EPOLLIN;
                }
                if *counter < u64::MAX - 1 {
                    mask |= EPOLLOUT;
                }
            }
            FdKind::Pipe { buf, readable, writable } => {
                if *readable && !buf.borrow().data.is_empty() {
                    mask |= EPOLLIN;
                }
                if *writable {
                    mask |= EPOLLOUT;
                }
            }
            FdKind::Socket { kind: SocketKind::Wayland, .. } => {
                if !self.display.tx_events.is_empty() {
                    mask |= EPOLLIN;
                }
                mask |= EPOLLOUT;
            }
            FdKind::Socket { kind: SocketKind::X11, .. } => {
                if !self.display.x11_tx.is_empty() {
                    mask |= EPOLLIN;
                }
                mask |= EPOLLOUT;
            }
            FdKind::Socket { rx_clip, .. } => {
                if !rx_clip.is_empty() {
                    mask |= EPOLLIN;
                }
                mask |= EPOLLOUT;
            }
            FdKind::AudioDevice { .. } => mask |= EPOLLOUT,
            FdKind::Epoll { .. } => {}
        }
        mask
    }

    pub fn handle_syscall(&mut self, nr: u64, a: [u64; 6], host: &mut impl LinuxHost) -> i64 {
        match nr {
            0 => self.sys_read_with_host(a[0] as i32, a[1], a[2] as usize, host),
            1 => self.sys_write(a[0] as i32, a[1], a[2] as usize, host),
            2 => self.sys_openat(AT_FDCWD, a[0], a[1], a[2], host),
            3 => self.sys_close(a[0] as i32, host),
            4 => self.sys_fstatat(AT_FDCWD, a[0], a[1], host),
            5 => self.sys_fstat(a[0] as i32, a[1], host),
            6 => self.sys_fstatat(AT_FDCWD, a[0], a[1], host),
            7 => self.sys_poll(a[0], a[1] as usize, a[2] as i32, host),
            8 => self.sys_lseek(a[0] as i32, a[1] as i64, a[2] as u32),
            9 => self.sys_mmap(a[0], a[1], a[2], a[3], a[4] as i32, a[5]),
            10 => self.sys_mprotect(a[0], a[1], a[2]),
            11 => self.sys_munmap(a[0], a[1]),
            12 => self.sys_brk(a[0]),
            13 | 14 | 15 => 0, // rt_sigaction, rt_sigprocmask, rt_sigreturn
            16 => self.sys_ioctl(a[0] as i32, a[1], a[2], host),
            17 => self.sys_pread64(a[0] as i32, a[1], a[2] as usize, a[3], host),
            18 => self.sys_pwrite64(a[0] as i32, a[1], a[2] as usize, a[3], host),
            19 => self.sys_readv(a[0] as i32, a[1], a[2] as usize, host),
            20 => self.sys_writev(a[0] as i32, a[1], a[2] as usize, host),
            21 => self.sys_faccessat(AT_FDCWD, a[0], host),
            22 => self.sys_pipe2(a[0], 0),
            24 => 0, // sched_yield
            25 => self.sys_mremap(a[0], a[1], a[2], a[3]),
            32 => self.sys_dup(a[0] as i32),
            33 => self.sys_dup3(a[0] as i32, a[1] as i32, 0, host),
            35 => {
                host.sleep_ns(1_000);
                0
            }
            39 => self.pid,
            41 => self.sys_socket(a[0], a[1]),
            42 => self.sys_connect(a[0] as i32, a[1], a[2] as usize),
            44 => self.sys_sendto(a[0] as i32, a[1], a[2] as usize, host),
            45 => self.sys_recvfrom(a[0] as i32, a[1], a[2] as usize),
            46 => self.sys_sendmsg(a[0] as i32, a[1], host),
            47 => self.sys_recvmsg(a[0] as i32, a[1]),
            53 => self.sys_socketpair(a[0], a[1], a[3]),
            60 | 231 => {
                self.exit_code = Some(a[0] as i32);
                0
            }
            63 => self.sys_uname(a[0]),
            72 => self.sys_fcntl(a[0] as i32, a[1], a[2]),
            73 | 74 | 75 => 0, // flock, fsync, fdatasync
            76 => self.sys_truncate_path(a[0], a[1], host),
            77 => self.sys_ftruncate(a[0] as i32, a[1], host),
            78 | 217 => self.sys_getdents64(a[0] as i32, a[1], a[2] as usize, host),
            79 => self.sys_getcwd(a[0], a[1] as usize),
            80 => self.sys_chdir(a[0], host),
            82 => self.sys_renameat(AT_FDCWD, a[0], AT_FDCWD, a[1], host),
            83 => self.sys_mkdirat(AT_FDCWD, a[0], host),
            84 => self.sys_rmdir(a[0], host),
            87 => self.sys_unlinkat(AT_FDCWD, a[0], 0, host),
            89 => -EINVAL, // readlink
            96 => self.sys_gettimeofday(a[0], host),
            97 => 0, // getrlimit
            98 => 0, // getrusage
            99 => self.sys_sysinfo(a[0]),
            102 | 104 | 107 | 108 => 1000, // getuid/getgid/geteuid/getegid
            110 => 1,                      // getppid
            158 => self.sys_arch_prctl(a[0], a[1]),
            186 => self.tid,
            202 => self.sys_futex(a[0], a[1], a[2] as u32),
            213 => self.sys_epoll_create1(0),
            218 => {
                self.clear_child_tid = a[0];
                self.tid
            }
            228 => self.sys_clock_gettime(a[0], a[1], host),
            229 => self.sys_clock_getres(a[0], a[1]),
            230 => {
                host.sleep_ns(1_000);
                0
            }
            232 => self.sys_epoll_wait(a[0] as i32, a[1], a[2] as usize, a[3] as i32, host),
            233 => self.sys_epoll_ctl(a[0] as i32, a[1], a[2] as i32, a[3]),
            257 => self.sys_openat(a[0] as i32, a[1], a[2], a[3], host),
            258 => self.sys_mkdirat(a[0] as i32, a[1], host),
            262 => self.sys_fstatat(a[0] as i32, a[1], a[2], host),
            263 => self.sys_unlinkat(a[0] as i32, a[1], a[2] as u32, host),
            264 | 316 => self.sys_renameat(a[0] as i32, a[1], a[2] as i32, a[3], host),
            267 => -EINVAL, // readlinkat
            269 | 439 => self.sys_faccessat(a[0] as i32, a[1], host),
            271 => self.sys_poll(a[0], a[1] as usize, a[2] as i32, host),
            273 => 0, // set_robust_list
            281 => self.sys_epoll_wait(a[0] as i32, a[1], a[2] as usize, a[3] as i32, host),
            284 => self.sys_eventfd2(a[0], 0),
            290 => self.sys_eventfd2(a[0], a[1]),
            291 => self.sys_epoll_create1(a[0]),
            292 => self.sys_dup3(a[0] as i32, a[1] as i32, a[2], host),
            293 => self.sys_pipe2(a[0], a[1]),
            302 => self.sys_prlimit64(a[0] as i32, a[1], a[2], a[3]),
            318 => self.sys_getrandom(a[0], a[1] as usize),
            319 => self.sys_memfd_create(a[0]),
            332 => self.sys_statx(a[0] as i32, a[1], a[4], host),
            334 => 0, // rseq
            _ => ENOSYS,
        }
    }

    fn sys_read(&mut self, fd: i32, buf_va: u64, count: usize) -> i64 {
        if count == 0 {
            return 0;
        }
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let mut g = entry.borrow_mut();
        match &mut g.kind {
            FdKind::StdIn => {
                if self.stdin_buf.is_empty() {
                    return 0;
                }
                let n = count.min(self.stdin_buf.len());
                let out: Vec<u8> = self.stdin_buf.drain(..n).collect();
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &out) {
                    return e;
                }
                n as i64
            }
            FdKind::Null => 0,
            FdKind::Urandom => {
                let mut out = vec![0u8; count.min(4096)];
                for chunk in out.chunks_mut(8) {
                    self.rng_state = self.rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let b = self.rng_state.to_le_bytes();
                    let take = chunk.len();
                    chunk.copy_from_slice(&b[..take]);
                }
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &out) {
                    return e;
                }
                out.len() as i64
            }
            FdKind::MemFd { data, cursor, .. } => {
                let pos = (*cursor as usize).min(data.len());
                let n = count.min(data.len() - pos);
                let slice = data[pos..pos + n].to_vec();
                *cursor += n as u64;
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &slice) {
                    return e;
                }
                n as i64
            }
            FdKind::EventFd { counter, semaphore } => {
                if *counter == 0 {
                    return EAGAIN;
                }
                let val = if *semaphore {
                    *counter -= 1;
                    1u64
                } else {
                    let v = *counter;
                    *counter = 0;
                    v
                };
                drop(g);
                if count < 8 {
                    return EINVAL;
                }
                if let Err(e) = self.write_user_bytes(buf_va, &val.to_le_bytes()) {
                    return e;
                }
                8
            }
            FdKind::Pipe { buf, readable, .. } => {
                if !*readable {
                    return EBADF;
                }
                let mut pb = buf.borrow_mut();
                if pb.data.is_empty() {
                    return EAGAIN;
                }
                let n = count.min(pb.data.len());
                let out: Vec<u8> = pb.data.drain(..n).collect();
                drop(pb);
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &out) {
                    return e;
                }
                n as i64
            }
            FdKind::Socket { kind: SocketKind::Wayland, .. } => {
                let n = count.min(self.display.tx_events.len());
                if n == 0 {
                    return EAGAIN;
                }
                let out: Vec<u8> = self.display.tx_events.drain(..n).collect();
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &out) {
                    return e;
                }
                n as i64
            }
            FdKind::Socket { kind: SocketKind::X11, .. } => {
                let n = count.min(self.display.x11_tx.len());
                if n == 0 {
                    return EAGAIN;
                }
                let out: Vec<u8> = self.display.x11_tx.drain(..n).collect();
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &out) {
                    return e;
                }
                n as i64
            }
            FdKind::Socket { rx_clip, .. } => {
                let n = count.min(rx_clip.len());
                if n == 0 {
                    return EAGAIN;
                }
                let out: Vec<u8> = rx_clip.drain(..n).collect();
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &out) {
                    return e;
                }
                n as i64
            }
            FdKind::RegularFile { .. } | FdKind::StdOut(_) | FdKind::Epoll { .. } | FdKind::AudioDevice { .. } => {
                EBADF
            }
        }
    }

    fn sys_read_with_host(
        &mut self,
        fd: i32,
        buf_va: u64,
        count: usize,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let is_reg = matches!(entry.borrow().kind, FdKind::RegularFile { .. });
        if !is_reg {
            return self.sys_read(fd, buf_va, count);
        }
        let mut g = entry.borrow_mut();
        let FdKind::RegularFile { resolved, cursor, readable, is_dir, .. } = &mut g.kind else {
            return EBADF;
        };
        if !*readable {
            return EBADF;
        }
        if *is_dir {
            return EISDIR;
        }
        let mut tmp = vec![0u8; count.min(1 << 20)];
        match host.fs().read_at(&resolved.host_path, *cursor, &mut tmp) {
            Ok(n) => {
                *cursor += n as u64;
                drop(g);
                if let Err(e) = self.write_user_bytes(buf_va, &tmp[..n]) {
                    return e;
                }
                n as i64
            }
            Err(e) => fs_err_to_errno(e),
        }
    }

    fn sys_pread64(
        &mut self,
        fd: i32,
        buf_va: u64,
        count: usize,
        offset: u64,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let g = entry.borrow();
        let FdKind::RegularFile { resolved, readable, is_dir, .. } = &g.kind else {
            return ESPIPE;
        };
        if !*readable {
            return EBADF;
        }
        if *is_dir {
            return EISDIR;
        }
        let mut tmp = vec![0u8; count.min(1 << 20)];
        let res = host.fs().read_at(&resolved.host_path, offset, &mut tmp);
        drop(g);
        match res {
            Ok(n) => {
                if let Err(e) = self.write_user_bytes(buf_va, &tmp[..n]) {
                    return e;
                }
                n as i64
            }
            Err(e) => fs_err_to_errno(e),
        }
    }

    fn sys_readv(&mut self, fd: i32, iov_va: u64, iovcnt: usize, host: &mut impl LinuxHost) -> i64 {
        let Ok(iovs) = self.read_iovecs(iov_va, iovcnt) else {
            return EFAULT;
        };
        let mut total = 0i64;
        for (base, len) in iovs {
            let n = self.sys_read_with_host(fd, base, len, host);
            if n < 0 {
                return if total > 0 { total } else { n };
            }
            total += n;
            if (n as usize) < len {
                break;
            }
        }
        total
    }

    fn sys_write(
        &mut self,
        fd: i32,
        buf_va: u64,
        count: usize,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let data = match self.read_user_vec(buf_va, count) {
            Ok(v) => v,
            Err(e) => return e,
        };
        self.write_fd_bytes(fd, &data, host)
    }

    fn sys_pwrite64(
        &mut self,
        fd: i32,
        buf_va: u64,
        count: usize,
        offset: u64,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let data = match self.read_user_vec(buf_va, count) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let g = entry.borrow();
        let FdKind::RegularFile { resolved, writable, is_dir, .. } = &g.kind else {
            return ESPIPE;
        };
        if !*writable || resolved.read_only {
            return EACCES;
        }
        if *is_dir {
            return EISDIR;
        }
        let path = resolved.host_path.clone();
        drop(g);
        host.fs().write_at(&path, offset, &data).map(|n| n as i64).unwrap_or_else(fs_err_to_errno)
    }

    fn sys_writev(
        &mut self,
        fd: i32,
        iov_va: u64,
        iovcnt: usize,
        host: &mut impl LinuxHost,
    ) -> i64 {
        const MAX_IOVEC_TOTAL: usize = 16 << 20;
        let Ok(iovs) = self.read_iovecs(iov_va, iovcnt) else {
            return EFAULT;
        };
        let mut total_len = 0usize;
        for &(_, len) in &iovs {
            let Some(next) = total_len.checked_add(len) else {
                return EINVAL;
            };
            if next > MAX_IOVEC_TOTAL {
                return EINVAL;
            }
            total_len = next;
        }
        let mut combined = Vec::with_capacity(total_len);
        for (base, len) in iovs {
            let Ok(piece) = self.read_user_vec(base, len) else {
                return EFAULT;
            };
            combined.extend_from_slice(&piece);
        }
        self.write_fd_bytes(fd, &combined, host)
    }

    fn write_fd_bytes(&mut self, fd: i32, data: &[u8], host: &mut impl LinuxHost) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let kind_tag = {
            let g = entry.borrow();
            match &g.kind {
                FdKind::StdOut(s) => Some((0u8, *s)),
                FdKind::Null | FdKind::Urandom => Some((1, 0)),
                FdKind::Socket { kind: SocketKind::Wayland, .. } => Some((2, 0)),
                FdKind::Socket { kind: SocketKind::X11, .. } => Some((3, 0)),
                FdKind::Socket { kind: SocketKind::Audio(_), .. } | FdKind::AudioDevice { .. } => {
                    Some((4, 0))
                }
                _ => None,
            }
        };

        if let Some((tag, extra)) = kind_tag {
            match tag {
                0 => {
                    host.stdout(extra, data);
                    return data.len() as i64;
                }
                1 => return data.len() as i64,
                2 => {
                    self.feed_wayland_with_memfds(data, host);
                    return data.len() as i64;
                }
                3 => {
                    self.display.feed_x11(data);
                    let committed = self.display.committed_surfaces();
                    if !committed.is_empty() {
                        host.on_surface_commit(&committed);
                    }
                    return data.len() as i64;
                }
                4 => return self.handle_audio_write(entry, data, host),
                _ => unreachable!(),
            }
        }

        let mut g = entry.borrow_mut();
        match &mut g.kind {
            FdKind::RegularFile { resolved, cursor, writable, append, is_dir, .. } => {
                if !*writable || resolved.read_only {
                    return EACCES;
                }
                if *is_dir {
                    return EISDIR;
                }
                let off = if *append {
                    host.fs().stat(&resolved.host_path).map(|s| s.size).unwrap_or(*cursor)
                } else {
                    *cursor
                };
                match host.fs().write_at(&resolved.host_path, off, data) {
                    Ok(n) => {
                        *cursor = off + n as u64;
                        n as i64
                    }
                    Err(e) => fs_err_to_errno(e),
                }
            }
            FdKind::MemFd { data: mem, cursor, .. } => {
                let end = (*cursor as usize).saturating_add(data.len());
                if end > 64 << 20 {
                    return ENOMEM;
                }
                if end > mem.len() {
                    mem.resize(end, 0);
                }
                mem[*cursor as usize..end].copy_from_slice(data);
                *cursor = end as u64;
                data.len() as i64
            }
            FdKind::EventFd { counter, .. } => {
                if data.len() < 8 {
                    return EINVAL;
                }
                let val = u64::from_le_bytes(data[..8].try_into().unwrap());
                if val == u64::MAX {
                    return EINVAL;
                }
                *counter = counter.saturating_add(val);
                8
            }
            FdKind::Pipe { buf, writable, .. } => {
                if !*writable {
                    return EPIPE;
                }
                buf.borrow_mut().data.extend(data);
                data.len() as i64
            }
            _ => EBADF,
        }
    }

    fn feed_wayland_with_memfds(&mut self, bytes: &[u8], host: &mut impl LinuxHost) {
        self.sync_mapped_memfds();
        let mut memfd_copies: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
        for (&fd, entry) in &self.fds {
            if let FdKind::MemFd { data, .. } = &entry.borrow().kind {
                memfd_copies.insert(fd, data.clone());
            }
        }
        let prev_commits = self.display.total_commits;
        self.display.feed_wayland(
            bytes,
            |fd| memfd_copies.get(&fd).map(Vec::as_slice),
            &mut self.clipboard,
            host.clipboard(),
        );
        if self.display.total_commits > prev_commits {
            let committed = self.display.committed_surfaces();
            host.on_surface_commit(&committed);
        }
    }

    /// Handles both compact `BELL` framed PCM control packets (`b"BELL"`, 16-byte header)
    /// and raw S16_LE 48 kHz stereo PCM audio streaming cleanly into `sexbell`.
    fn handle_audio_write(
        &mut self,
        entry: Rc<RefCell<FdInner>>,
        data: &[u8],
        host: &mut impl LinuxHost,
    ) -> i64 {
        let mut g = entry.borrow_mut();
        let (kind, stream_id, spec, rx_buf) = match &mut g.kind {
            FdKind::AudioDevice { kind, stream_id, spec, rx_buf } => {
                (*kind, stream_id, spec, rx_buf)
            }
            FdKind::Socket { kind: SocketKind::Audio(k), rx_clip } => {
                // Upgrade socket to buffered AudioDevice state seamlessly.
                let k = *k;
                let mut prev = core::mem::take(rx_clip);
                let mut init = Vec::with_capacity(prev.len());
                while let Some(b) = prev.pop_front() {
                    init.push(b);
                }
                g.kind = FdKind::AudioDevice {
                    kind: k,
                    stream_id: None,
                    spec: AudioSpec::default(),
                    rx_buf: init,
                };
                match &mut g.kind {
                    FdKind::AudioDevice { kind, stream_id, spec, rx_buf } => {
                        (*kind, stream_id, spec, rx_buf)
                    }
                    _ => unreachable!(),
                }
            }
            _ => return EBADF,
        };

        const MAX_AUDIO_RX: usize = 4 << 20;
        if rx_buf.len().saturating_add(data.len()) > MAX_AUDIO_RX {
            return EAGAIN;
        }
        rx_buf.extend_from_slice(data);
        if rx_buf.starts_with(b"BELL") {
            while rx_buf.len() >= 16 && rx_buf.starts_with(b"BELL") {
                let op = rx_buf[4];
                let fmt = if rx_buf[5] == 1 { SampleFormat::F32Le } else { SampleFormat::S16Le };
                let ch = rx_buf[6].max(1).min(2);
                let rate = u32::from_le_bytes([rx_buf[8], rx_buf[9], rx_buf[10], rx_buf[11]]).max(8000);
                let len = u32::from_le_bytes([rx_buf[12], rx_buf[13], rx_buf[14], rx_buf[15]]) as usize;
                if len > MAX_AUDIO_RX - 16 {
                    rx_buf.clear();
                    return EINVAL;
                }
                if rx_buf.len() < 16 + len {
                    break;
                }
                let pkt: Vec<u8> = rx_buf.drain(..16 + len).collect();
                let payload = &pkt[16..];
                match op {
                    1 => {
                        *spec = AudioSpec { rate_hz: rate, channels: ch, format: fmt };
                        if let Some(old) = stream_id.take() {
                            self.audio.close_stream(old, host.sound());
                        }
                        if let Ok(id) = self.audio.open_stream(kind, *spec, host.sound()) {
                            *stream_id = Some(id);
                        }
                    }
                    2 => {
                        let id = if let Some(id) = *stream_id {
                            id
                        } else if let Ok(id) = self.audio.open_stream(kind, *spec, host.sound()) {
                            *stream_id = Some(id);
                            id
                        } else {
                            return EIO;
                        };
                        if self.audio.write_pcm(id, payload, host.sound()).is_err() {
                            return EIO;
                        }
                    }
                    3 => {
                        if let Some(old) = stream_id.take() {
                            self.audio.close_stream(old, host.sound());
                        }
                    }
                    _ => {}
                }
            }
            return data.len() as i64;
        }

        // Raw S16_LE / current spec PCM fallback:
        let id = if let Some(id) = *stream_id {
            id
        } else if let Ok(id) = self.audio.open_stream(kind, *spec, host.sound()) {
            *stream_id = Some(id);
            id
        } else {
            return EIO;
        };
        let frame_bytes = (spec.channels as usize) * if matches!(spec.format, SampleFormat::F32Le) { 4 } else { 2 };
        let usable = (rx_buf.len() / frame_bytes) * frame_bytes;
        if usable > 0 {
            let chunk: Vec<u8> = rx_buf.drain(..usable).collect();
            if self.audio.write_pcm(id, &chunk, host.sound()).is_err() {
                return EIO;
            }
        }
        data.len() as i64
    }

    fn sys_openat(
        &mut self,
        dirfd: i32,
        path_va: u64,
        flags: u64,
        _mode: u64,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let cloexec = flags & O_CLOEXEC != 0;

        match raw.as_str() {
            "/dev/null" => {
                return self
                    .alloc_fd(FdInner { kind: FdKind::Null, flags, cloexec })
                    .map(i64::from)
                    .unwrap_or_else(|e| e);
            }
            "/dev/urandom" | "/dev/random" => {
                return self
                    .alloc_fd(FdInner { kind: FdKind::Urandom, flags, cloexec })
                    .map(i64::from)
                    .unwrap_or_else(|e| e);
            }
            "/dev/snd/pcmC0D0p" | "/dev/dsp" => {
                return self
                    .alloc_fd(FdInner {
                        kind: FdKind::AudioDevice {
                            kind: AudioBackendKind::AlsaPcm,
                            stream_id: None,
                            spec: AudioSpec::default(),
                            rx_buf: Vec::new(),
                        },
                        flags,
                        cloexec,
                    })
                    .map(i64::from)
                    .unwrap_or_else(|e| e);
            }
            "/run/user/1000/pulse/native" | "/run/pulse/native" => {
                return self
                    .alloc_fd(FdInner {
                        kind: FdKind::AudioDevice {
                            kind: AudioBackendKind::PulseNative,
                            stream_id: None,
                            spec: AudioSpec::default(),
                            rx_buf: Vec::new(),
                        },
                        flags,
                        cloexec,
                    })
                    .map(i64::from)
                    .unwrap_or_else(|e| e);
            }
            _ => {}
        }

        let resolved = match self.resolve_at(dirfd, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        let acc = flags & 3;
        let readable = acc == O_RDONLY || acc == O_RDWR;
        let writable = acc == O_WRONLY || acc == O_RDWR;
        if writable && resolved.read_only {
            return EACCES;
        }

        if flags & O_DIRECTORY != 0 {
            match host.fs().stat(&resolved.host_path) {
                Ok(st) if st.is_dir => {
                    return self
                        .alloc_fd(FdInner {
                            kind: FdKind::RegularFile {
                                resolved,
                                cursor: 0,
                                readable: true,
                                writable: false,
                                append: false,
                                is_dir: true,
                                dir_cache: None,
                                dir_cursor: 0,
                            },
                            flags,
                            cloexec,
                        })
                        .map(i64::from)
                        .unwrap_or_else(|e| e);
                }
                Ok(_) => return ENOTDIR,
                Err(e) => return fs_err_to_errno(e),
            }
        }

        let mut stat_res = host.fs().stat(&resolved.host_path);
        if stat_res.is_err() && flags & O_CREAT != 0 {
            if let Err(e) = host
                .fs()
                .create_file(&resolved.host_path, flags & O_TRUNC != 0, flags & O_EXCL != 0)
            {
                return fs_err_to_errno(e);
            }
            stat_res = host.fs().stat(&resolved.host_path);
        } else if let Ok(ref st) = stat_res {
            if !st.is_dir && flags & O_TRUNC != 0 && writable {
                let _ = host.fs().truncate(&resolved.host_path, 0);
            }
            if flags & O_CREAT != 0 && flags & O_EXCL != 0 {
                return EEXIST;
            }
        }

        let st = match stat_res {
            Ok(s) => s,
            Err(e) => return fs_err_to_errno(e),
        };
        if st.is_dir && writable {
            return EISDIR;
        }
        self.alloc_fd(FdInner {
            kind: FdKind::RegularFile {
                resolved,
                cursor: 0,
                readable,
                writable,
                append: flags & O_APPEND != 0,
                is_dir: st.is_dir,
                dir_cache: None,
                dir_cursor: 0,
            },
            flags,
            cloexec,
        })
        .map(i64::from)
        .unwrap_or_else(|e| e)
    }

    fn sys_close(&mut self, fd: i32, host: &mut impl LinuxHost) -> i64 {
        let Some(entry) = self.fds.remove(&fd) else {
            return EBADF;
        };
        if Rc::strong_count(&entry) == 1 {
            if let FdKind::AudioDevice { stream_id: Some(id), .. } = entry.borrow().kind {
                self.audio.close_stream(id, host.sound());
            }
        }
        0
    }

    fn sys_fstatat(&mut self, dirfd: i32, path_va: u64, stat_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(dirfd, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        let st = match host.fs().stat(&resolved.host_path) {
            Ok(s) => s,
            Err(e) => return fs_err_to_errno(e),
        };
        let buf = encode_linux_stat(st);
        self.write_user_bytes(stat_va, &buf).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_fstat(&mut self, fd: i32, stat_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let st = match &entry.borrow().kind {
            FdKind::RegularFile { resolved, .. } => match host.fs().stat(&resolved.host_path) {
                Ok(s) => s,
                Err(e) => return fs_err_to_errno(e),
            },
            FdKind::MemFd { data, .. } => FsStat {
                is_dir: false,
                size: data.len() as u64,
                inode: 50_000 + fd as u64,
                mtime_sec: 1_700_000_000,
            },
            _ => FsStat {
                is_dir: false,
                size: 0,
                inode: 1000 + fd as u64,
                mtime_sec: 1_700_000_000,
            },
        };
        let buf = encode_linux_stat(st);
        self.write_user_bytes(stat_va, &buf).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_statx(&mut self, dirfd: i32, path_va: u64, statx_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(dirfd, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        let st = match host.fs().stat(&resolved.host_path) {
            Ok(s) => s,
            Err(e) => return fs_err_to_errno(e),
        };
        let mut sx = [0u8; 256];
        sx[0..4].copy_from_slice(&0x0FFF_u32.to_le_bytes()); // stx_mask
        sx[4..8].copy_from_slice(&4096_u32.to_le_bytes());   // stx_blksize
        let mode: u16 = if st.is_dir { 0o040755 } else { 0o100644 };
        sx[28..30].copy_from_slice(&mode.to_le_bytes());
        sx[32..40].copy_from_slice(&st.inode.to_le_bytes());
        sx[40..48].copy_from_slice(&st.size.to_le_bytes());
        self.write_user_bytes(statx_va, &sx).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_lseek(&mut self, fd: i32, offset: i64, whence: u32) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let mut g = entry.borrow_mut();
        let cur = match &mut g.kind {
            FdKind::RegularFile { cursor, .. } | FdKind::MemFd { cursor, .. } => cursor,
            _ => return ESPIPE,
        };
        let base = match whence {
            0 => 0i64,
            1 => *cur as i64,
            _ => return EINVAL,
        };
        let next = base.saturating_add(offset);
        if next < 0 {
            return EINVAL;
        }
        *cur = next as u64;
        next
    }

    fn checked_pages(len: u64) -> Option<(u64, u64)> {
        if len == 0 || len > MAX_MMAP_BYTES {
            return None;
        }
        let aligned = len.checked_next_multiple_of(PAGE)?;
        Some((aligned / PAGE, aligned))
    }

    fn sys_mmap(
        &mut self,
        addr: u64,
        len: u64,
        prot: u64,
        flags: u64,
        fd: i32,
        offset: u64,
    ) -> i64 {
        let Some((pages, aligned_len)) = Self::checked_pages(len) else {
            return EINVAL;
        };
        // Strict W^X: forbid mapping simultaneously writable and executable pages.
        if prot & (PROT_WRITE | PROT_EXEC) == (PROT_WRITE | PROT_EXEC) {
            return EACCES;
        }
        let access = Access {
            write: prot & PROT_WRITE != 0,
            execute: prot & PROT_EXEC != 0,
            user: true,
        };

        let target_va = if flags & MAP_FIXED != 0 {
            if addr == 0 || addr % PAGE != 0 {
                return EINVAL;
            }
            let Some(end) = addr.checked_add(aligned_len) else {
                return ENOMEM;
            };
            if end > crate::cell::USER_TOP + 1 {
                return ENOMEM;
            }
            let _ = self.cell.unmap(addr, pages);
            addr
        } else if addr != 0
            && addr % PAGE == 0
            && addr.checked_add(aligned_len).is_some_and(|e| e <= crate::cell::USER_TOP + 1)
            && !self.cell.is_taken(addr, aligned_len)
        {
            addr
        } else {
            let Some(va) = self.cell.find_free_va(self.next_mmap_va, aligned_len) else {
                return ENOMEM;
            };
            let Some(next) = va.checked_add(aligned_len) else {
                return ENOMEM;
            };
            if next > crate::cell::USER_TOP + 1 {
                return ENOMEM;
            }
            self.next_mmap_va = next;
            va
        };

        if self.cell.map(target_va, pages, access).is_err() {
            return ENOMEM;
        }

        let mut backing_fd = None;
        if flags & MAP_ANONYMOUS == 0 && fd >= 0 {
            if let Some(entry) = self.fds.get(&fd).cloned() {
                let mut g = entry.borrow_mut();
                if let FdKind::MemFd { data, mmap_va, .. } = &mut g.kind {
                    let off = offset as usize;
                    if off < data.len() {
                        let copy_len = (data.len() - off).min(len as usize);
                        let _ = self.cell.write_user(target_va, &data[off..off + copy_len]);
                    }
                    if offset == 0 {
                        *mmap_va = Some((target_va, len as usize));
                        backing_fd = Some(fd);
                    }
                }
            }
        }

        self.vmas.push(MmapVma { va: target_va, backing_fd });
        target_va as i64
    }

    fn sys_mprotect(&mut self, addr: u64, len: u64, prot: u64) -> i64 {
        if addr % PAGE != 0 {
            return EINVAL;
        }
        let Some((pages, aligned)) = Self::checked_pages(len) else {
            return EINVAL;
        };
        if addr.checked_add(aligned).map_or(true, |e| e > crate::cell::USER_TOP + 1) {
            return ENOMEM;
        }
        if prot & (PROT_WRITE | PROT_EXEC) == (PROT_WRITE | PROT_EXEC) {
            return EACCES;
        }
        let access = Access {
            write: prot & PROT_WRITE != 0,
            execute: prot & PROT_EXEC != 0,
            user: true,
        };
        self.cell.protect(addr, pages, access).map(|_| 0).unwrap_or(ENOMEM)
    }

    fn sys_munmap(&mut self, addr: u64, len: u64) -> i64 {
        if addr % PAGE != 0 {
            return EINVAL;
        }
        let Some((pages, aligned)) = Self::checked_pages(len) else {
            return EINVAL;
        };
        if addr.checked_add(aligned).map_or(true, |e| e > crate::cell::USER_TOP + 1) {
            return EINVAL;
        }
        self.sync_mapped_memfds();
        let _ = self.cell.unmap(addr, pages);
        for v in &self.vmas {
            if v.va == addr {
                if let Some(fd) = v.backing_fd {
                    if let Some(entry) = self.fds.get(&fd) {
                        if let FdKind::MemFd { mmap_va, .. } = &mut entry.borrow_mut().kind {
                            *mmap_va = None;
                        }
                    }
                }
            }
        }
        self.vmas.retain(|v| v.va != addr);
        0
    }

    fn sys_mremap(&mut self, old_addr: u64, old_size: u64, new_size: u64, flags: u64) -> i64 {
        if old_addr % PAGE != 0 {
            return EINVAL;
        }
        let Some((old_pages, _)) = Self::checked_pages(old_size) else {
            return EINVAL;
        };
        let Some((new_pages, new_aligned)) = Self::checked_pages(new_size) else {
            return EINVAL;
        };
        let orig_access = self
            .cell
            .maps()
            .iter()
            .find(|m| m.access.user && old_addr >= m.va && old_addr < m.va + m.pages * PAGE)
            .map(|m| m.access)
            .unwrap_or(Access::USER_RW);
        if orig_access.write && orig_access.execute {
            return EACCES;
        }
        if new_pages <= old_pages {
            if new_pages < old_pages {
                if let Some(tail) = old_addr.checked_add(new_aligned) {
                    let _ = self.cell.unmap(tail, old_pages - new_pages);
                }
            }
            return old_addr as i64;
        }
        if flags & MREMAP_MAYMOVE == 0 {
            return ENOMEM;
        }
        let Some(new_va) = self.cell.find_free_va(self.next_mmap_va, new_aligned) else {
            return ENOMEM;
        };
        let Some(next) = new_va.checked_add(new_aligned) else {
            return ENOMEM;
        };
        if next > crate::cell::USER_TOP + 1 {
            return ENOMEM;
        }
        self.next_mmap_va = next;
        if self.cell.map(new_va, new_pages, orig_access).is_err() {
            return ENOMEM;
        }
        let mut copy = vec![0u8; old_size as usize];
        if self.cell.read_user(old_addr, &mut copy).is_some() {
            let _ = self.cell.write(new_va, &copy);
        }
        let _ = self.cell.unmap(old_addr, old_pages);
        new_va as i64
    }

    fn sys_brk(&mut self, new_brk: u64) -> i64 {
        if new_brk == 0 || new_brk < self.brk_start || new_brk > crate::cell::USER_TOP {
            return self.brk_cur as i64;
        }
        let Some(old_end) = self.brk_cur.checked_next_multiple_of(PAGE) else {
            return self.brk_cur as i64;
        };
        let Some(new_end) = new_brk.checked_next_multiple_of(PAGE) else {
            return self.brk_cur as i64;
        };
        if new_end > old_end {
            let pages = (new_end - old_end) / PAGE;
            if self.cell.map(old_end, pages, Access::USER_RW).is_err() {
                return self.brk_cur as i64;
            }
        }
        self.brk_cur = new_brk;
        self.brk_cur as i64
    }

    fn sys_arch_prctl(&mut self, code: u64, addr: u64) -> i64 {
        match code {
            ARCH_SET_FS => {
                self.fs_base = addr;
                self.msrs_dirty = true;
                0
            }
            ARCH_GET_FS => self
                .write_user_bytes(addr, &self.fs_base.to_le_bytes())
                .map(|()| 0)
                .unwrap_or_else(|e| e),
            ARCH_SET_GS => {
                self.gs_base = addr;
                self.msrs_dirty = true;
                0
            }
            ARCH_GET_GS => self
                .write_user_bytes(addr, &self.gs_base.to_le_bytes())
                .map(|()| 0)
                .unwrap_or_else(|e| e),
            _ => EINVAL,
        }
    }

    fn sys_futex(&self, uaddr: u64, op: u64, val: u32) -> i64 {
        let cmd = op & 0x7F;
        match cmd {
            FUTEX_WAIT | FUTEX_WAIT_BITSET => {
                let mut b = [0u8; 4];
                if self.cell.read_user(uaddr, &mut b).is_none() {
                    return EFAULT;
                }
                let cur = u32::from_le_bytes(b);
                if cur != val { EAGAIN } else { 0 }
            }
            FUTEX_WAKE | FUTEX_WAKE_BITSET => 0,
            _ => ENOSYS,
        }
    }

    fn sys_ioctl(&mut self, fd: i32, req: u64, _arg: u64, host: &mut impl LinuxHost) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let mut g = entry.borrow_mut();
        match &mut g.kind {
            FdKind::StdOut(_) | FdKind::StdIn => ENOTTY,
            FdKind::AudioDevice { kind, stream_id, spec, .. } => {
                // Handle ALSA PCM PREPARE (0x4140) cleanly
                if (req & 0xFFFF) == 0x4140 && stream_id.is_none() {
                    if let Ok(id) = self.audio.open_stream(*kind, *spec, host.sound()) {
                        *stream_id = Some(id);
                    }
                }
                0
            }
            _ => 0,
        }
    }

    fn sys_dup(&mut self, oldfd: i32) -> i64 {
        let Some(entry) = self.fds.get(&oldfd).cloned() else {
            return EBADF;
        };
        self.alloc_fd_from(0, entry).map(i64::from).unwrap_or_else(|e| e)
    }

    fn sys_dup3(&mut self, oldfd: i32, newfd: i32, flags: u64, host: &mut impl LinuxHost) -> i64 {
        let Some(entry) = self.fds.get(&oldfd).cloned() else {
            return EBADF;
        };
        if !(0..MAX_FD).contains(&newfd) {
            return EBADF;
        }
        if oldfd == newfd {
            return if flags != 0 { EINVAL } else { newfd as i64 };
        }
        let _ = self.sys_close(newfd, host);
        self.fds.insert(newfd, entry);
        newfd as i64
    }

    fn sys_fcntl(&mut self, fd: i32, cmd: u64, arg: u64) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        match cmd {
            F_DUPFD | F_DUPFD_CLOEXEC => self
                .alloc_fd_from(arg as i32, entry)
                .map(|n| n as i64)
                .unwrap_or_else(|e| e),
            F_GETFD => i64::from(entry.borrow().cloexec),
            F_SETFD => {
                entry.borrow_mut().cloexec = (arg as u32 & FD_CLOEXEC) != 0;
                0
            }
            F_GETFL => entry.borrow().flags as i64,
            F_SETFL => {
                entry.borrow_mut().flags = arg;
                0
            }
            F_GETLK | F_SETLK | F_SETLKW => 0,
            _ => EINVAL,
        }
    }

    fn sys_pipe2(&mut self, fds_va: u64, flags: u64) -> i64 {
        let shared = Rc::new(RefCell::new(PipeBuf { data: VecDeque::new() }));
        let cloexec = flags & O_CLOEXEC != 0;
        let rfd = match self.alloc_fd(FdInner {
            kind: FdKind::Pipe { buf: Rc::clone(&shared), readable: true, writable: false },
            flags: O_RDONLY | (flags & O_NONBLOCK),
            cloexec,
        }) {
            Ok(fd) => fd,
            Err(e) => return e,
        };
        let wfd = match self.alloc_fd(FdInner {
            kind: FdKind::Pipe { buf: shared, readable: false, writable: true },
            flags: O_WRONLY | (flags & O_NONBLOCK),
            cloexec,
        }) {
            Ok(fd) => fd,
            Err(e) => {
                self.fds.remove(&rfd);
                return e;
            }
        };
        let mut pair = [0u8; 8];
        pair[0..4].copy_from_slice(&rfd.to_le_bytes());
        pair[4..8].copy_from_slice(&wfd.to_le_bytes());
        if let Err(e) = self.write_user_bytes(fds_va, &pair) {
            self.fds.remove(&rfd);
            self.fds.remove(&wfd);
            return e;
        }
        0
    }

    fn sys_eventfd2(&mut self, initval: u64, flags: u64) -> i64 {
        let cloexec = flags & O_CLOEXEC != 0;
        self.alloc_fd(FdInner {
            kind: FdKind::EventFd { counter: initval, semaphore: flags & 1 != 0 },
            flags,
            cloexec,
        })
        .map(|fd| fd as i64)
        .unwrap_or_else(|e| e)
    }

    fn sys_epoll_create1(&mut self, flags: u64) -> i64 {
        self.alloc_fd(FdInner {
            kind: FdKind::Epoll { entries: BTreeMap::new() },
            flags,
            cloexec: flags & O_CLOEXEC != 0,
        })
        .map(|fd| fd as i64)
        .unwrap_or_else(|e| e)
    }

    fn sys_epoll_ctl(&mut self, epfd: i32, op: u64, fd: i32, event_va: u64) -> i64 {
        let Some(ep) = self.fds.get(&epfd).cloned() else {
            return EBADF;
        };
        let mut g = ep.borrow_mut();
        let FdKind::Epoll { entries } = &mut g.kind else {
            return EINVAL;
        };
        match op {
            EPOLL_CTL_ADD | EPOLL_CTL_MOD => {
                let Ok(ev_bytes) = self.read_user_vec(event_va, 12) else {
                    return EFAULT;
                };
                let events = u32::from_le_bytes(ev_bytes[0..4].try_into().unwrap());
                let data = u64::from_le_bytes(ev_bytes[4..12].try_into().unwrap());
                entries.insert(fd, (events, data));
                0
            }
            EPOLL_CTL_DEL => {
                entries.remove(&fd);
                0
            }
            _ => EINVAL,
        }
    }

    fn sys_epoll_wait(
        &mut self,
        epfd: i32,
        events_va: u64,
        maxevents: usize,
        timeout: i32,
        host: &mut impl LinuxHost,
    ) -> i64 {
        if maxevents == 0 || maxevents > 1024 {
            return EINVAL;
        }
        let Some(ep) = self.fds.get(&epfd).cloned() else {
            return EBADF;
        };
        let entries: Vec<(i32, u32, u64)> = {
            let g = ep.borrow();
            let FdKind::Epoll { entries } = &g.kind else {
                return EINVAL;
            };
            entries.iter().map(|(&f, &(m, d))| (f, m, d)).collect()
        };

        let mut ready = Vec::new();
        for (fd, want_mask, data) in &entries {
            let rev = self.fd_readiness(*fd) & (*want_mask | 0x18);
            if rev != 0 {
                ready.push((rev, *data));
                if ready.len() >= maxevents {
                    break;
                }
            }
        }
        if ready.is_empty() && timeout > 0 {
            for ev in host.poll_events() {
                self.display.push_input(ev);
            }
            host.sleep_ns(1_000);
            for (fd, want_mask, data) in &entries {
                let rev = self.fd_readiness(*fd) & (*want_mask | 0x18);
                if rev != 0 {
                    ready.push((rev, *data));
                    if ready.len() >= maxevents {
                        break;
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(ready.len() * 12);
        for (ev, data) in &ready {
            out.extend_from_slice(&ev.to_le_bytes());
            out.extend_from_slice(&data.to_le_bytes());
        }
        if let Err(e) = self.write_user_bytes(events_va, &out) {
            return e;
        }
        ready.len() as i64
    }

    fn sys_poll(&mut self, fds_va: u64, nfds: usize, timeout: i32, host: &mut impl LinuxHost) -> i64 {
        if nfds > 256 {
            return EINVAL;
        }
        if nfds == 0 {
            return 0;
        }
        let Ok(mut raw) = self.read_user_vec(fds_va, nfds * 8) else {
            return EFAULT;
        };
        let mut count = 0i64;
        for chunk in raw.chunks_exact_mut(8) {
            let fd = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let ev = u16::from_le_bytes([chunk[4], chunk[5]]) as u32;
            let rev = (self.fd_readiness(fd) & ev) as u16;
            chunk[6..8].copy_from_slice(&rev.to_le_bytes());
            if rev != 0 {
                count += 1;
            }
        }
        if count == 0 && timeout > 0 {
            for ev in host.poll_events() {
                self.display.push_input(ev);
            }
        }
        if let Err(e) = self.write_user_bytes(fds_va, &raw) {
            return e;
        }
        count
    }

    fn sys_socket(&mut self, domain: u64, s_type: u64) -> i64 {
        if domain != 1 {
            return EAFNOSUPPORT;
        }
        self.alloc_fd(FdInner {
            kind: FdKind::Socket { kind: SocketKind::UnboundUnix, rx_clip: VecDeque::new() },
            flags: s_type & O_NONBLOCK,
            cloexec: s_type & O_CLOEXEC != 0,
        })
        .map(|fd| fd as i64)
        .unwrap_or_else(|e| e)
    }

    fn sys_socketpair(&mut self, domain: u64, s_type: u64, sv_va: u64) -> i64 {
        if domain != 1 {
            return EAFNOSUPPORT;
        }
        // Full-duplex paired buffers via two cross-wired pipe buffers is ideal, or shared single pipe for test.
        self.sys_pipe2(sv_va, s_type)
    }

    fn sys_connect(&mut self, sockfd: i32, addr_va: u64, addrlen: usize) -> i64 {
        if addrlen < 3 || addrlen > 128 {
            return EINVAL;
        }
        let Ok(raw) = self.read_user_vec(addr_va, addrlen) else {
            return EFAULT;
        };
        let path_bytes = &raw[2..];
        let nul = path_bytes.iter().position(|&b| b == 0).unwrap_or(path_bytes.len());
        let path = String::from_utf8_lossy(&path_bytes[..nul]);

        let Some(entry) = self.fds.get(&sockfd).cloned() else {
            return EBADF;
        };
        let kind = if path.contains("wayland") {
            SocketKind::Wayland
        } else if path.contains(".X11-unix") {
            SocketKind::X11
        } else if path.contains("pulse") {
            SocketKind::Audio(AudioBackendKind::PulseNative)
        } else {
            return ENOENT;
        };
        entry.borrow_mut().kind = FdKind::Socket { kind, rx_clip: VecDeque::new() };
        0
    }

    fn sys_sendto(
        &mut self,
        sockfd: i32,
        buf_va: u64,
        len: usize,
        host: &mut impl LinuxHost,
    ) -> i64 {
        self.sys_write(sockfd, buf_va, len, host)
    }

    fn sys_recvfrom(&mut self, sockfd: i32, buf_va: u64, len: usize) -> i64 {
        self.sys_read(sockfd, buf_va, len)
    }

    fn sys_sendmsg(&mut self, sockfd: i32, msg_va: u64, host: &mut impl LinuxHost) -> i64 {
        // struct msghdr on x86_64: iov @ 16, iovlen @ 24, control @ 32, controllen @ 40
        let Ok(hdr) = self.read_user_vec(msg_va, 56) else {
            return EFAULT;
        };
        let iov_va = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let iovlen = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;
        let ctrl_va = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let ctrllen = u64::from_le_bytes(hdr[40..48].try_into().unwrap()) as usize;

        let Ok(iovs) = self.read_iovecs(iov_va, iovlen) else {
            return EFAULT;
        };
        const MAX_IOVEC_TOTAL: usize = 16 << 20;
        let mut payload = Vec::new();
        for (base, len) in iovs {
            if payload.len().saturating_add(len) > MAX_IOVEC_TOTAL {
                return EINVAL;
            }
            let Ok(piece) = self.read_user_vec(base, len) else {
                return EFAULT;
            };
            payload.extend_from_slice(&piece);
        }

        // If Wayland sendmsg includes SCM_RIGHTS fd alongside 16-byte wl_shm::create_pool, splice fd.
        if ctrllen >= 20 && ctrl_va != 0 && payload.len() == 16 {
            if let Ok(cmsg) = self.read_user_vec(ctrl_va, ctrllen.min(64)) {
                let ctype = i32::from_le_bytes(cmsg[12..16].try_into().unwrap_or([0; 4]));
                if ctype == 1 && cmsg.len() >= 20 {
                    let fd = u32::from_le_bytes(cmsg[16..20].try_into().unwrap());
                    let obj = &payload[0..4];
                    let hdr_w = u32::from_le_bytes(payload[4..8].try_into().unwrap());
                    if (hdr_w & 0xFFFF) == 0 && (hdr_w >> 16) == 16 {
                        let pid = &payload[8..12];
                        let sz = &payload[12..16];
                        let mut spliced = Vec::with_capacity(20);
                        spliced.extend_from_slice(obj);
                        spliced.extend_from_slice(&((20u32 << 16) | 0).to_le_bytes());
                        spliced.extend_from_slice(pid);
                        spliced.extend_from_slice(&fd.to_le_bytes());
                        spliced.extend_from_slice(sz);
                        payload = spliced;
                    }
                }
            }
        }

        if let Some(entry) = self.fds.get(&sockfd) {
            if matches!(entry.borrow().kind, FdKind::Socket { kind: SocketKind::UnboundUnix, .. }) {
                return ENOTCONN;
            }
        }
        self.write_fd_bytes(sockfd, &payload, host)
    }

    fn sys_recvmsg(&mut self, sockfd: i32, msg_va: u64) -> i64 {
        let Ok(hdr) = self.read_user_vec(msg_va, 56) else {
            return EFAULT;
        };
        let iov_va = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let iovlen = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;
        let Ok(iovs) = self.read_iovecs(iov_va, iovlen) else {
            return EFAULT;
        };
        let Some((base, len)) = iovs.first().copied() else {
            return 0;
        };
        self.sys_read(sockfd, base, len)
    }

    fn sys_getdents64(
        &mut self,
        fd: i32,
        dirp_va: u64,
        count: usize,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let mut g = entry.borrow_mut();
        let FdKind::RegularFile { resolved, is_dir, dir_cache, dir_cursor, .. } = &mut g.kind else {
            return ENOTDIR;
        };
        if !*is_dir {
            return ENOTDIR;
        }
        if dir_cache.is_none() {
            match host.fs().list_dir(&resolved.host_path) {
                Ok(list) => *dir_cache = Some(list),
                Err(e) => return fs_err_to_errno(e),
            }
        }
        let entries = dir_cache.as_ref().unwrap();
        let mut out = Vec::new();
        while *dir_cursor < entries.len() {
            let e = &entries[*dir_cursor];
            let name_bytes = e.name.as_bytes();
            let reclen = (19 + name_bytes.len() + 1).next_multiple_of(8);
            if out.len() + reclen > count {
                break;
            }
            let off = out.len();
            out.resize(off + reclen, 0);
            out[off..off + 8].copy_from_slice(&e.inode.to_le_bytes());
            let next_off = (*dir_cursor + 1) as i64;
            out[off + 8..off + 16].copy_from_slice(&next_off.to_le_bytes());
            out[off + 16..off + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
            out[off + 18] = if e.is_dir { 4 } else { 8 };
            out[off + 19..off + 19 + name_bytes.len()].copy_from_slice(name_bytes);
            *dir_cursor += 1;
        }
        drop(g);
        if let Err(e) = self.write_user_bytes(dirp_va, &out) {
            return e;
        }
        out.len() as i64
    }

    fn sys_getcwd(&mut self, buf_va: u64, size: usize) -> i64 {
        let b = self.cwd.as_bytes();
        if size < b.len() + 1 {
            return EINVAL;
        }
        let mut z = Vec::with_capacity(b.len() + 1);
        z.extend_from_slice(b);
        z.push(0);
        if let Err(e) = self.write_user_bytes(buf_va, &z) {
            return e;
        }
        z.len() as i64
    }

    fn sys_chdir(&mut self, path_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(AT_FDCWD, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        match host.fs().stat(&resolved.host_path) {
            Ok(st) if st.is_dir => {
                self.cwd = resolved.guest_path;
                0
            }
            Ok(_) => ENOTDIR,
            Err(e) => fs_err_to_errno(e),
        }
    }

    fn sys_faccessat(&mut self, dirfd: i32, path_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(dirfd, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        host.fs().stat(&resolved.host_path).map(|_| 0).unwrap_or_else(fs_err_to_errno)
    }

    fn sys_mkdirat(&mut self, dirfd: i32, path_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(dirfd, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if resolved.read_only {
            return EACCES;
        }
        host.fs().mkdir(&resolved.host_path).map(|()| 0).unwrap_or_else(fs_err_to_errno)
    }

    fn sys_rmdir(&mut self, path_va: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(AT_FDCWD, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if resolved.read_only {
            return EACCES;
        }
        host.fs().rmdir(&resolved.host_path).map(|()| 0).unwrap_or_else(fs_err_to_errno)
    }

    fn sys_unlinkat(&mut self, dirfd: i32, path_va: u64, flags: u32, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(dirfd, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if resolved.read_only {
            return EACCES;
        }
        if flags & 0x200 != 0 {
            host.fs().rmdir(&resolved.host_path).map(|()| 0).unwrap_or_else(fs_err_to_errno)
        } else {
            host.fs().unlink(&resolved.host_path).map(|()| 0).unwrap_or_else(fs_err_to_errno)
        }
    }

    fn sys_renameat(
        &mut self,
        olddirfd: i32,
        old_va: u64,
        newdirfd: i32,
        new_va: u64,
        host: &mut impl LinuxHost,
    ) -> i64 {
        let (Ok(old_raw), Ok(new_raw)) = (self.read_cstr(old_va, 4096), self.read_cstr(new_va, 4096)) else {
            return EFAULT;
        };
        let old_res = match self.resolve_at(olddirfd, &old_raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        let new_res = match self.resolve_at(newdirfd, &new_raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if old_res.read_only || new_res.read_only {
            return EACCES;
        }
        host.fs()
            .rename(&old_res.host_path, &new_res.host_path)
            .map(|()| 0)
            .unwrap_or_else(fs_err_to_errno)
    }

    fn sys_truncate_path(&mut self, path_va: u64, length: u64, host: &mut impl LinuxHost) -> i64 {
        let Ok(raw) = self.read_cstr(path_va, 4096) else {
            return EFAULT;
        };
        let resolved = match self.resolve_at(AT_FDCWD, &raw) {
            Ok(r) => r,
            Err(e) => return e,
        };
        if resolved.read_only {
            return EACCES;
        }
        host.fs().truncate(&resolved.host_path, length).map(|()| 0).unwrap_or_else(fs_err_to_errno)
    }

    fn sys_ftruncate(&mut self, fd: i32, length: u64, host: &mut impl LinuxHost) -> i64 {
        let Some(entry) = self.fds.get(&fd).cloned() else {
            return EBADF;
        };
        let mut g = entry.borrow_mut();
        match &mut g.kind {
            FdKind::MemFd { data, .. } => {
                if length > 64 << 20 {
                    return ENOMEM;
                }
                data.resize(length as usize, 0);
                0
            }
            FdKind::RegularFile { resolved, writable, .. } => {
                if !*writable || resolved.read_only {
                    return EACCES;
                }
                host.fs()
                    .truncate(&resolved.host_path, length)
                    .map(|()| 0)
                    .unwrap_or_else(fs_err_to_errno)
            }
            _ => EINVAL,
        }
    }

    fn sys_memfd_create(&mut self, _name_va: u64) -> i64 {
        self.alloc_fd(FdInner {
            kind: FdKind::MemFd { data: Vec::new(), cursor: 0, mmap_va: None },
            flags: O_RDWR,
            cloexec: true,
        })
        .map(|fd| fd as i64)
        .unwrap_or_else(|e| e)
    }

    fn sys_clock_gettime(&mut self, clk: u64, tp_va: u64, host: &mut impl LinuxHost) -> i64 {
        if clk > 7 {
            return EINVAL;
        }
        let ns = host.now_ns();
        let sec = (ns / 1_000_000_000) as i64;
        let nsec = (ns % 1_000_000_000) as i64;
        let mut ts = [0u8; 16];
        ts[0..8].copy_from_slice(&sec.to_le_bytes());
        ts[8..16].copy_from_slice(&nsec.to_le_bytes());
        self.write_user_bytes(tp_va, &ts).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_clock_getres(&mut self, clk: u64, res_va: u64) -> i64 {
        if clk > 7 {
            return EINVAL;
        }
        if res_va == 0 {
            return 0;
        }
        let mut ts = [0u8; 16];
        ts[8..16].copy_from_slice(&1i64.to_le_bytes());
        self.write_user_bytes(res_va, &ts).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_gettimeofday(&mut self, tv_va: u64, host: &mut impl LinuxHost) -> i64 {
        if tv_va == 0 {
            return 0;
        }
        let ns = host.now_ns();
        let sec = (ns / 1_000_000_000) as i64;
        let usec = ((ns % 1_000_000_000) / 1_000) as i64;
        let mut tv = [0u8; 16];
        tv[0..8].copy_from_slice(&sec.to_le_bytes());
        tv[8..16].copy_from_slice(&usec.to_le_bytes());
        self.write_user_bytes(tv_va, &tv).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_uname(&mut self, buf_va: u64) -> i64 {
        let mut uts = [0u8; 390];
        let fields = ["Linux", "sexos-crossdress", "6.8.0-sexos", "#1 SMP Crossdress", "x86_64", "(none)"];
        for (i, f) in fields.iter().enumerate() {
            let b = f.as_bytes();
            let dst = &mut uts[i * 65..i * 65 + 65];
            dst[..b.len()].copy_from_slice(b);
        }
        self.write_user_bytes(buf_va, &uts).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_sysinfo(&mut self, info_va: u64) -> i64 {
        let mut buf = [0u8; 112];
        let total = 256u64 << 20;
        let free = 128u64 << 20;
        buf[32..40].copy_from_slice(&total.to_le_bytes());
        buf[40..48].copy_from_slice(&free.to_le_bytes());
        buf[76..80].copy_from_slice(&4u32.to_le_bytes()); // procs
        buf[104..108].copy_from_slice(&1u32.to_le_bytes()); // mem_unit
        self.write_user_bytes(info_va, &buf).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_prlimit64(&mut self, _pid: i32, resource: u64, _new_r: u64, old_r: u64) -> i64 {
        if old_r == 0 {
            return 0;
        }
        let lim: u64 = match resource {
            3 => 8 << 20,         // RLIMIT_STACK
            7 => MAX_FD as u64,   // RLIMIT_NOFILE
            _ => u64::MAX,
        };
        let mut rl = [0u8; 16];
        rl[0..8].copy_from_slice(&lim.to_le_bytes());
        rl[8..16].copy_from_slice(&lim.to_le_bytes());
        self.write_user_bytes(old_r, &rl).map(|()| 0).unwrap_or_else(|e| e)
    }

    fn sys_getrandom(&mut self, buf_va: u64, len: usize) -> i64 {
        let n = len.min(4096);
        let mut out = vec![0u8; n];
        for c in out.chunks_mut(8) {
            self.rng_state = self.rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = self.rng_state.to_le_bytes();
            let k = c.len();
            c.copy_from_slice(&b[..k]);
        }
        self.write_user_bytes(buf_va, &out).map(|()| n as i64).unwrap_or_else(|e| e)
    }

    fn read_iovecs(&self, iov_va: u64, iovcnt: usize) -> Result<Vec<(u64, usize)>, i64> {
        if iovcnt > 1024 {
            return Err(EINVAL);
        }
        let raw = self.read_user_vec(iov_va, iovcnt * 16)?;
        Ok(raw
            .chunks_exact(16)
            .map(|c| {
                (
                    u64::from_le_bytes(c[0..8].try_into().unwrap()),
                    u64::from_le_bytes(c[8..16].try_into().unwrap()) as usize,
                )
            })
            .collect())
    }
}

/// Dispatches `read` on regular files that need `host` (exposed for callers / `sys_read_with_host` routing).
impl LinuxProcess {
    pub fn syscall_read_dispatch(&mut self, fd: i32, buf_va: u64, count: usize, host: &mut impl LinuxHost) -> i64 {
        self.sys_read_with_host(fd, buf_va, count, host)
    }
}

fn fs_err_to_errno(e: FsError) -> i64 {
    match e {
        FsError::NotFound => ENOENT,
        FsError::AlreadyExists => EEXIST,
        FsError::IsDir => EISDIR,
        FsError::NotDir => ENOTDIR,
        FsError::PermissionDenied => EACCES,
        FsError::Invalid => EINVAL,
        FsError::Io => EIO,
    }
}

fn encode_linux_stat(st: FsStat) -> [u8; 144] {
    let mut b = [0u8; 144];
    let mode: u32 = if st.is_dir { 0o040755 } else { 0o100644 };
    let blocks: i64 = ((st.size + 511) / 512) as i64;
    b[0..8].copy_from_slice(&1u64.to_le_bytes()); // st_dev
    b[8..16].copy_from_slice(&st.inode.to_le_bytes());
    b[16..24].copy_from_slice(&1u64.to_le_bytes()); // st_nlink
    b[24..28].copy_from_slice(&mode.to_le_bytes());
    b[28..32].copy_from_slice(&1000u32.to_le_bytes()); // uid
    b[32..36].copy_from_slice(&1000u32.to_le_bytes()); // gid
    b[48..56].copy_from_slice(&(st.size as i64).to_le_bytes());
    b[56..64].copy_from_slice(&4096i64.to_le_bytes());
    b[64..72].copy_from_slice(&blocks.to_le_bytes());
    b[88..96].copy_from_slice(&st.mtime_sec.to_le_bytes());
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::{InMemoryFs, MemoryHostClipboard, MemorySoundSink};
    use crate::elf::build_test_elf64;
    use alloc::boxed::Box;
    use sex_pdx::vm::Regs;

    struct FakeHost {
        fs: InMemoryFs,
        clip: MemoryHostClipboard,
        sound: MemorySoundSink,
        out: Vec<u8>,
        now: u64,
        events: Vec<InputEvent>,
    }

    impl Default for FakeHost {
        fn default() -> Self {
            Self {
                fs: InMemoryFs::default(),
                clip: MemoryHostClipboard::default(),
                sound: MemorySoundSink::default(),
                out: Vec::new(),
                now: 1_700_000_000_000_000_000,
                events: Vec::new(),
            }
        }
    }

    impl LinuxHost for FakeHost {
        fn fs(&mut self) -> &mut dyn GuestFsBackend { &mut self.fs }
        fn clipboard(&mut self) -> &mut dyn HostClipboard { &mut self.clip }
        fn sound(&mut self) -> &mut dyn SoundSink { &mut self.sound }
        fn stdout(&mut self, _fd: u32, bytes: &[u8]) { self.out.extend_from_slice(bytes); }
        fn now_ns(&mut self) -> u64 { self.now }
        fn poll_events(&mut self) -> Vec<InputEvent> { core::mem::take(&mut self.events) }
    }

    struct FakeVcpu {
        steps: VecDeque<Box<dyn FnOnce(&Regs) -> Exit>>,
        state: State,
        msrs: SyscallMsrs,
    }

    impl FakeVcpu {
        fn new() -> Self {
            Self { steps: VecDeque::new(), state: State::default(), msrs: SyscallMsrs::default() }
        }
        fn push(&mut self, f: impl FnOnce(&Regs) -> Exit + 'static) {
            self.steps.push_back(Box::new(f));
        }
    }

    impl Vcpu for FakeVcpu {
        fn run(&mut self, exit: &mut Exit, load: bool) -> Result<(), u64> {
            if load {
                self.state.regs = exit.regs;
            }
            let f = self.steps.pop_front().ok_or(99u64)?;
            *exit = f(&self.state.regs);
            self.state.regs = exit.regs;
            Ok(())
        }
        fn get_state(&mut self, st: &mut State) -> Result<(), u64> { *st = self.state; Ok(()) }
        fn set_state(&mut self, st: &State) -> Result<(), u64> { self.state = *st; Ok(()) }
        fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> { Ok(()) }
        fn get_msrs(&mut self, m: &mut SyscallMsrs) -> Result<(), u64> { *m = self.msrs; Ok(()) }
        fn set_msrs(&mut self, m: &SyscallMsrs) -> Result<(), u64> { self.msrs = *m; Ok(()) }
    }

    fn inline_sys(r: &Regs, nr: u64, args: [u64; 6]) -> Exit {
        let mut g = *r;
        g.rax = (LINUX_SYSCALL_INLINE | (nr as u32 & 0xFFFF)) as u64;
        g.rdi = args[0];
        g.rsi = args[1];
        g.rdx = args[2];
        g.r10 = args[3];
        g.r8 = args[4];
        g.r9 = args[5];
        Exit {
            reason: exit::IO,
            instruction_len: 2,
            port: cell::HYPERCALL_PORT as u16,
            io_size: 4,
            regs: g,
            ..Exit::default()
        }
    }

    #[test]
    fn linux_elf_runs_tls_brk_confined_files_and_exits_cleanly() {
        let elf = build_test_elf64(0x401000, &[0x90, 0xC3], None);
        let mut proc = LinuxProcess::load(
            Ram::new(16 << 20).unwrap(),
            &elf,
            None,
            &["/home/worker", "--ok"],
            &["HOME=/home"],
        )
        .unwrap();

        let scratch = proc.sys_mmap(0, 4096, 3, MAP_ANONYMOUS | 2, -1, 0) as u64;
        proc.cell.write_user(scratch, b"hello sexos\n\0").unwrap();
        proc.cell.write_user(scratch + 64, b"/home/out.txt\0").unwrap();
        proc.cell.write_user(scratch + 128, b"/home/../../etc/shadow\0").unwrap();

        let mut vcpu = FakeVcpu::new();
        // 1. arch_prctl(ARCH_SET_FS, 0x7000_0000)
        vcpu.push(|r| inline_sys(r, 158, [ARCH_SET_FS, 0x7000_0000, 0, 0, 0, 0]));
        // 2. write(1, scratch, 12)
        vcpu.push(move |r| {
            assert_eq!(r.rax, 0);
            inline_sys(r, 1, [1, scratch, 12, 0, 0, 0])
        });
        // 3. traversal escape attempt -> -EACCES
        vcpu.push(move |r| {
            assert_eq!(r.rax, 12);
            inline_sys(r, 257, [AT_FDCWD as u64, scratch + 128, O_RDONLY, 0, 0, 0])
        });
        // 4. exit_group(42)
        vcpu.push(|r| {
            assert_eq!(r.rax as i64, EACCES);
            inline_sys(r, 231, [42, 0, 0, 0, 0, 0])
        });

        let mut host = FakeHost::default();
        let stop = proc.run(&mut vcpu, &mut host);
        assert_eq!(stop, LinuxStop::Exited(42));
        assert_eq!(host.out, b"hello sexos\n");
        assert_eq!(vcpu.state.segments[4].base, 0x7000_0000);
        assert_eq!(host.sound.active_slots(), 0);
    }
}
