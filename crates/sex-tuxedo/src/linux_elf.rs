// SPDX-License-Identifier: GPL-3.0-only
//! Static Linux x86-64 ELF64 Drag-cell runtime.
//!
//! Runs tiny zero-libc static Linux x86-64 binaries (such as `alesha-pro/llm.asm` /
//! `asm-llm`) unmodified inside a SexOS VT-x Drag [`Cell`] with no guest OS.
//!
//! Because [`Cell::user_state`] leaves `EFER.SCE = 0`, every Linux `syscall` instruction
//! (`0F 05`) executed in ring 3 traps through IDT vector 6 (`#UD`) into the cell's ring-0
//! stub, which exits to the host via `out 0xE0, eax` (`EXCEPTION | 6`). The host checks
//! whether the two bytes at `frame.rip` are `[0x0F, 0x05]`, dispatches the Linux x86-64
//! syscall (number in `frame.rax`, arguments in `rdi, rsi, rdx, r10, r8, r9`), writes the
//! result to `rax`, sets `rcx = rip + 2` and `r11 = rflags`, and resumes at `rip + 2`.
//!
//! Supported Linux x86-64 syscalls (the 15-syscall set used by `llm.asm`):
//! `read` (0), `write` (1), `close` (3), `fstat` (5), `mmap` (9), `munmap` (11),
//! `sched_yield` (24), `madvise` (28), `clone` (56), `exit` (60), `futex` (202),
//! `sched_getaffinity` (204), `clock_gettime` (228), `exit_group` (231), `openat` (257).

use crate::cell::{self, Access, Cell, PAGE, USER_TOP};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use drag_vmm::memory::Ram;
use drag_vmm::vmm::Vcpu;
use sex_pdx::vm::{exit, Exit, Regs, State};

// ---------------------------------------------------------------------------
// Linux x86-64 syscall numbers
// ---------------------------------------------------------------------------

pub const SYS_READ: u64 = 0;
pub const SYS_WRITE: u64 = 1;
pub const SYS_CLOSE: u64 = 3;
pub const SYS_FSTAT: u64 = 5;
pub const SYS_MMAP: u64 = 9;
pub const SYS_MUNMAP: u64 = 11;
pub const SYS_SCHED_YIELD: u64 = 24;
pub const SYS_MADVISE: u64 = 28;
pub const SYS_CLONE: u64 = 56;
pub const SYS_EXIT: u64 = 60;
pub const SYS_FUTEX: u64 = 202;
pub const SYS_SCHED_GETAFFINITY: u64 = 204;
pub const SYS_CLOCK_GETTIME: u64 = 228;
pub const SYS_EXIT_GROUP: u64 = 231;
pub const SYS_OPENAT: u64 = 257;

// ---------------------------------------------------------------------------
// Linux x86-64 ABI constants
// ---------------------------------------------------------------------------

pub const AT_FDCWD: i32 = -100;

pub const O_ACCMODE: u32 = 0x3;
pub const O_RDONLY: u32 = 0;
pub const O_WRONLY: u32 = 1;
pub const O_RDWR: u32 = 2;
pub const O_CREAT: u32 = 0x40;
pub const O_TRUNC: u32 = 0x200;
pub const O_APPEND: u32 = 0x400;

pub const PROT_NONE: u32 = 0;
pub const PROT_READ: u32 = 1;
pub const PROT_WRITE: u32 = 2;
pub const PROT_EXEC: u32 = 4;

pub const MAP_SHARED: u32 = 0x01;
pub const MAP_PRIVATE: u32 = 0x02;
pub const MAP_FIXED: u32 = 0x10;
pub const MAP_ANONYMOUS: u32 = 0x20;

pub const MADV_DONTNEED: u32 = 4;

pub const CLOCK_REALTIME: u32 = 0;
pub const CLOCK_MONOTONIC: u32 = 1;
pub const CLOCK_MONOTONIC_RAW: u32 = 4;
pub const CLOCK_MONOTONIC_COARSE: u32 = 6;

pub const CLONE_VM: u64 = 0x0000_0100;
pub const CLONE_FS: u64 = 0x0000_0200;
pub const CLONE_FILES: u64 = 0x0000_0400;
pub const CLONE_SIGHAND: u64 = 0x0000_0800;
pub const CLONE_THREAD: u64 = 0x0001_0000;
pub const CLONE_SETTLS: u64 = 0x0008_0000;
pub const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
pub const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
pub const CLONE_CHILD_SETTID: u64 = 0x0100_0000;
pub const CLONE_THREAD_FLAGS: u64 = CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD;

pub const FUTEX_WAIT: u32 = 0;
pub const FUTEX_WAKE: u32 = 1;
pub const FUTEX_PRIVATE_FLAG: u32 = 128;
pub const FUTEX_WAIT_PRIVATE: u32 = FUTEX_WAIT | FUTEX_PRIVATE_FLAG;
pub const FUTEX_WAKE_PRIVATE: u32 = FUTEX_WAKE | FUTEX_PRIVATE_FLAG;

/// `struct stat` total size on x86-64 Linux.
pub const STAT_SIZE: usize = 144;
/// Offset of `st_size` in x86-64 Linux `struct stat`.
pub const STAT_ST_SIZE: usize = 48;

// Auxiliary vector tags (System V AMD64 ABI)
pub const AT_NULL: u64 = 0;
pub const AT_PHDR: u64 = 3;
pub const AT_PHENT: u64 = 4;
pub const AT_PHNUM: u64 = 5;
pub const AT_PAGESZ: u64 = 6;
pub const AT_ENTRY: u64 = 9;
pub const AT_RANDOM: u64 = 25;

// Linux errno values (positive; syscalls return `-errno as u64`)
pub const EPERM: i32 = 1;
pub const ENOENT: i32 = 2;
pub const ESRCH: i32 = 3;
pub const EINTR: i32 = 4;
pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const EAGAIN: i32 = 11;
pub const ENOMEM: i32 = 12;
pub const EACCES: i32 = 13;
pub const EFAULT: i32 = 14;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const EMFILE: i32 = 24;
pub const ENOSPC: i32 = 28;
pub const ENOSYS: i32 = 38;

#[inline]
pub fn errno(e: i32) -> u64 {
    (-(e as i64)) as u64
}

// ---------------------------------------------------------------------------
// Virtual address layout defaults
// ---------------------------------------------------------------------------

/// Default load bias for `ET_DYN` (static-PIE) executables.
pub const PIE_BASE: u64 = 0x0000_5555_5555_4000;
/// Base virtual address for anonymous and file-backed `mmap` allocations.
pub const MMAP_BASE: u64 = 0x0000_2000_0000_0000;
/// Top of the initial user stack (exclusive, page-aligned).
pub const LINUX_STACK_TOP: u64 = 0x0000_7FFF_F000_0000;
/// Default initial user stack size (512 KiB; fits comfortably in small test cells).
pub const DEFAULT_STACK_SIZE: u64 = 512 << 10;

pub const DEFAULT_PID: u32 = 1000;

// ---------------------------------------------------------------------------
// ELF64 parser
// ---------------------------------------------------------------------------

pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;
pub const EM_X86_64: u16 = 62;

pub const PT_LOAD: u32 = 1;
pub const PT_INTERP: u32 = 3;
pub const PT_PHDR: u32 = 6;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfError {
    Truncated,
    BadMagic,
    UnsupportedClassOrEndian,
    UnsupportedMachine,
    UnsupportedType,
    DynamicNotSupported,
    BadProgramHeaders,
    NoLoadSegments,
    SegmentOutOfBounds,
    AddressOverflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramHeader {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_paddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

impl ProgramHeader {
    pub fn access(&self) -> Access {
        Access {
            write: self.p_flags & PF_W != 0,
            execute: self.p_flags & PF_X != 0,
            user: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Elf64Image {
    pub e_type: u16,
    pub e_entry: u64,
    pub e_phoff: u64,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub phdrs: Vec<ProgramHeader>,
}

fn read_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

impl Elf64Image {
    /// Parses a static ELF64 x86-64 executable (`ET_EXEC` or static-PIE `ET_DYN`).
    pub fn parse(data: &[u8]) -> Result<Self, ElfError> {
        if data.len() < ELF64_EHDR_SIZE {
            return Err(ElfError::Truncated);
        }
        if data[0..4] != ELF_MAGIC {
            return Err(ElfError::BadMagic);
        }
        if data[4] != ELFCLASS64 || data[5] != ELFDATA2LSB {
            return Err(ElfError::UnsupportedClassOrEndian);
        }
        let e_type = read_u16(data, 16).ok_or(ElfError::Truncated)?;
        if e_type != ET_EXEC && e_type != ET_DYN {
            return Err(ElfError::UnsupportedType);
        }
        let e_machine = read_u16(data, 18).ok_or(ElfError::Truncated)?;
        if e_machine != EM_X86_64 {
            return Err(ElfError::UnsupportedMachine);
        }
        let e_entry = read_u64(data, 24).ok_or(ElfError::Truncated)?;
        let e_phoff = read_u64(data, 32).ok_or(ElfError::Truncated)?;
        let e_phentsize = read_u16(data, 54).ok_or(ElfError::Truncated)?;
        let e_phnum = read_u16(data, 56).ok_or(ElfError::Truncated)?;

        if (e_phentsize as usize) < ELF64_PHDR_SIZE || e_phnum == 0 {
            return Err(ElfError::BadProgramHeaders);
        }
        let table_bytes = (e_phentsize as u64)
            .checked_mul(e_phnum as u64)
            .ok_or(ElfError::BadProgramHeaders)?;
        let table_end = e_phoff
            .checked_add(table_bytes)
            .ok_or(ElfError::BadProgramHeaders)?;
        if table_end > data.len() as u64 {
            return Err(ElfError::BadProgramHeaders);
        }

        let mut phdrs = Vec::with_capacity(e_phnum as usize);
        let mut load_count = 0usize;
        for i in 0..e_phnum as usize {
            let off = e_phoff as usize + i * e_phentsize as usize;
            let ph = ProgramHeader {
                p_type: read_u32(data, off).ok_or(ElfError::BadProgramHeaders)?,
                p_flags: read_u32(data, off + 4).ok_or(ElfError::BadProgramHeaders)?,
                p_offset: read_u64(data, off + 8).ok_or(ElfError::BadProgramHeaders)?,
                p_vaddr: read_u64(data, off + 16).ok_or(ElfError::BadProgramHeaders)?,
                p_paddr: read_u64(data, off + 24).ok_or(ElfError::BadProgramHeaders)?,
                p_filesz: read_u64(data, off + 32).ok_or(ElfError::BadProgramHeaders)?,
                p_memsz: read_u64(data, off + 40).ok_or(ElfError::BadProgramHeaders)?,
                p_align: read_u64(data, off + 48).ok_or(ElfError::BadProgramHeaders)?,
            };
            if ph.p_type == PT_INTERP {
                return Err(ElfError::DynamicNotSupported);
            }
            if ph.p_type == PT_LOAD && ph.p_memsz > 0 {
                if ph.p_filesz > ph.p_memsz {
                    return Err(ElfError::SegmentOutOfBounds);
                }
                let file_end = ph
                    .p_offset
                    .checked_add(ph.p_filesz)
                    .ok_or(ElfError::SegmentOutOfBounds)?;
                if file_end > data.len() as u64 {
                    return Err(ElfError::SegmentOutOfBounds);
                }
                load_count += 1;
            }
            phdrs.push(ph);
        }
        if load_count == 0 {
            return Err(ElfError::NoLoadSegments);
        }

        Ok(Self {
            e_type,
            e_entry,
            e_phoff,
            e_phentsize,
            e_phnum,
            phdrs,
        })
    }

    /// True if this image is a PIE (`ET_DYN`) that requires a load bias.
    pub fn is_pie(&self) -> bool {
        self.e_type == ET_DYN
    }
}

// ---------------------------------------------------------------------------
// Host abstraction + in-memory test implementation
// ---------------------------------------------------------------------------

/// Host services needed by a Linux ELF process running in a Drag cell.
///
/// Implemented by SexOS (`sexfiles` / IPC / system clock) in production and by
/// [`MemoryLinuxHost`] in unit tests.
pub trait LinuxHost {
    /// Bytes written by the guest to stdout (`fd == 1`) or stderr (`fd == 2`).
    fn write_stream(&mut self, fd: u32, bytes: &[u8]);
    /// Reads from stdin (`fd == 0`). Returns number of bytes read (`0` = EOF).
    fn read_stdin(&mut self, buf: &mut [u8]) -> usize {
        let _ = buf;
        0
    }
    /// Opens a file by path with Linux `O_*` flags and mode.
    /// Returns a host-defined file handle or a positive Linux `errno`.
    fn open_file(&mut self, path: &str, flags: u32, mode: u32) -> Result<u64, i32> {
        let _ = (path, flags, mode);
        Err(ENOENT)
    }
    /// Reads from an open host file handle at byte `offset`.
    fn read_file(&mut self, handle: u64, offset: u64, buf: &mut [u8]) -> Result<usize, i32> {
        let _ = (handle, offset, buf);
        Err(EBADF)
    }
    /// Writes to an open host file handle at byte `offset`.
    fn write_file(&mut self, handle: u64, offset: u64, data: &[u8]) -> Result<usize, i32> {
        let _ = (handle, offset, data);
        Err(EBADF)
    }
    /// Returns the current size in bytes of an open host file handle.
    fn file_size(&mut self, handle: u64) -> Result<u64, i32> {
        let _ = handle;
        Err(EBADF)
    }
    /// Closes an open host file handle.
    fn close_file(&mut self, handle: u64) {
        let _ = handle;
    }
    /// Monotonic clock in nanoseconds (`CLOCK_MONOTONIC`).
    fn monotonic_ns(&mut self) -> u64;
    /// Realtime clock in nanoseconds (`CLOCK_REALTIME`). Defaults to `monotonic_ns()`.
    fn realtime_ns(&mut self) -> u64 {
        self.monotonic_ns()
    }
    /// Number of CPUs reported by `sched_getaffinity`. Defaults to 1.
    fn cpu_count(&mut self) -> usize {
        1
    }
    /// Called on `sched_yield`.
    fn yield_now(&mut self) {}
    /// Called on `futex(FUTEX_WAIT*)` when `*uaddr == val`.
    fn futex_wait(&mut self, uaddr: u64, val: u32) {
        let _ = (uaddr, val);
    }
    /// Called on `futex(FUTEX_WAKE*)`. Returns the number of woken waiters.
    fn futex_wake(&mut self, uaddr: u64, max_wake: u32) -> u32 {
        let _ = (uaddr, max_wake);
        0
    }
    /// Called on host interrupts/preemptions; returning `false` stops the cell.
    fn keep_going(&mut self) -> bool {
        true
    }
}

/// In-memory [`LinuxHost`] implementation for unit tests and embedded sandboxes.
pub struct MemoryLinuxHost {
    pub stdin: Vec<u8>,
    pub stdin_pos: usize,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub files: BTreeMap<String, Vec<u8>>,
    open_handles: BTreeMap<u64, String>,
    next_handle: u64,
    pub clock_ns: u64,
    pub cpus: usize,
    pub yields: u64,
    pub futex_waits: u64,
    pub futex_wakes: u64,
}

impl Default for MemoryLinuxHost {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryLinuxHost {
    pub fn new() -> Self {
        Self {
            stdin: Vec::new(),
            stdin_pos: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            files: BTreeMap::new(),
            open_handles: BTreeMap::new(),
            next_handle: 1,
            clock_ns: 1_000_000_000,
            cpus: 1,
            yields: 0,
            futex_waits: 0,
            futex_wakes: 0,
        }
    }

    pub fn add_file(&mut self, path: &str, data: Vec<u8>) {
        self.files.insert(String::from(path), data);
    }

    pub fn file_bytes(&self, path: &str) -> Option<&[u8]> {
        self.files.get(path).map(|v| v.as_slice())
    }

    pub fn set_stdin(&mut self, data: Vec<u8>) {
        self.stdin = data;
        self.stdin_pos = 0;
    }
}

impl LinuxHost for MemoryLinuxHost {
    fn write_stream(&mut self, fd: u32, bytes: &[u8]) {
        if fd == 2 {
            self.stderr.extend_from_slice(bytes);
        } else {
            self.stdout.extend_from_slice(bytes);
        }
    }

    fn read_stdin(&mut self, buf: &mut [u8]) -> usize {
        if self.stdin_pos >= self.stdin.len() {
            return 0;
        }
        let avail = &self.stdin[self.stdin_pos..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.stdin_pos += n;
        n
    }

    fn open_file(&mut self, path: &str, flags: u32, _mode: u32) -> Result<u64, i32> {
        let exists = self.files.contains_key(path);
        if !exists {
            if flags & O_CREAT != 0 {
                self.files.insert(String::from(path), Vec::new());
            } else {
                return Err(ENOENT);
            }
        } else if flags & O_TRUNC != 0 {
            if let Some(f) = self.files.get_mut(path) {
                f.clear();
            }
        }
        let h = self.next_handle;
        self.next_handle += 1;
        self.open_handles.insert(h, String::from(path));
        Ok(h)
    }

    fn read_file(&mut self, handle: u64, offset: u64, buf: &mut [u8]) -> Result<usize, i32> {
        let path = self.open_handles.get(&handle).ok_or(EBADF)?;
        let data = self.files.get(path).ok_or(EIO)?;
        let off = offset as usize;
        if off >= data.len() {
            return Ok(0);
        }
        let avail = &data[off..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }

    fn write_file(&mut self, handle: u64, offset: u64, data: &[u8]) -> Result<usize, i32> {
        let path = self.open_handles.get(&handle).ok_or(EBADF)?.clone();
        let file = self.files.get_mut(&path).ok_or(EIO)?;
        let off = offset as usize;
        let end = off.checked_add(data.len()).ok_or(ENOSPC)?;
        if end > file.len() {
            file.resize(end, 0);
        }
        file[off..end].copy_from_slice(data);
        Ok(data.len())
    }

    fn file_size(&mut self, handle: u64) -> Result<u64, i32> {
        let path = self.open_handles.get(&handle).ok_or(EBADF)?;
        let data = self.files.get(path).ok_or(EIO)?;
        Ok(data.len() as u64)
    }

    fn close_file(&mut self, handle: u64) {
        self.open_handles.remove(&handle);
    }

    fn monotonic_ns(&mut self) -> u64 {
        self.clock_ns
    }

    fn cpu_count(&mut self) -> usize {
        self.cpus.max(1)
    }

    fn yield_now(&mut self) {
        self.yields += 1;
    }

    fn futex_wait(&mut self, _uaddr: u64, _val: u32) {
        self.futex_waits += 1;
    }

    fn futex_wake(&mut self, _uaddr: u64, max_wake: u32) -> u32 {
        self.futex_wakes += 1;
        max_wake.min(1)
    }
}

// ---------------------------------------------------------------------------
// Process state, VMAs, FDs, threads, stop reasons
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    Elf(ElfError),
    Cell(cell::Error),
    StackOverflow,
}

impl From<ElfError> for LoadError {
    fn from(e: ElfError) -> Self {
        Self::Elf(e)
    }
}

impl From<cell::Error> for LoadError {
    fn from(e: cell::Error) -> Self {
        Self::Cell(e)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxStop {
    /// `exit` or `exit_group`.
    Exited(u32),
    /// Unhandled hardware exception in user mode.
    Fault { vector: u8, rip: u64, cr2: u64, error: u64 },
    /// Fault in the cell's own ring-0 code (bug in cell setup).
    CellFault { vector: u8, rip: u64 },
    TripleFault { rip: u64 },
    Unexpected { reason: u32, rip: u64 },
    Hypervisor(u64),
    Host,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyscallOutcome {
    Return(u64),
    Exit(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub exits: u64,
    pub syscalls: u64,
    pub unknown_syscalls: u64,
    pub spurious_faults: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenFile {
    pub handle: u64,
    pub readable: bool,
    pub writable: bool,
    pub append: bool,
    pub pos: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vma {
    pub va: u64,
    pub len: u64,
    pub prot: u32,
    pub flags: u32,
    pub anon: bool,
}

/// Spawned thread state tracked on `SYS_clone` (for multi-vCPU execution or diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadState {
    pub tid: u32,
    pub rip: u64,
    pub rsp: u64,
    pub fs_base: u64,
    pub clear_child_tid: u64,
    pub exited: bool,
}

pub struct LinuxProcess {
    pub cell: Cell,
    pub image: Elf64Image,
    pub load_bias: u64,
    pub entry: u64,
    pub phdr_va: u64,
    pub brk: u64,
    pub stack_base: u64,
    pub stack_top: u64,
    pub initial_rsp: u64,
    pub pid: u32,
    pub next_tid: u32,
    pub allow_clone: bool,
    pub fds: BTreeMap<u32, OpenFile>,
    pub vmas: Vec<Vma>,
    /// Page-aligned ranges unmapped via `munmap` that remain backed in `cell` and can be reused.
    reusable: Vec<(u64, u64)>,
    next_mmap: u64,
    pub threads: Vec<ThreadState>,
    pub counters: Counters,
    initial: State,
}

impl LinuxProcess {
    /// Loads a static Linux x86-64 ELF64 binary into a fresh Drag [`Cell`] over `ram`,
    /// sets up the initial user stack with `argv`, `envp`, and the auxiliary vector, and
    /// prepares the initial ring-3 vCPU [`State`].
    pub fn load(
        ram: Ram,
        elf: &[u8],
        argv: &[&str],
        envp: &[&str],
    ) -> Result<Self, LoadError> {
        Self::load_with_stack(ram, elf, argv, envp, DEFAULT_STACK_SIZE)
    }

    /// Like [`LinuxProcess::load`] with an explicit initial stack size in bytes (page-aligned).
    pub fn load_with_stack(
        ram: Ram,
        elf: &[u8],
        argv: &[&str],
        envp: &[&str],
        stack_size: u64,
    ) -> Result<Self, LoadError> {
        let image = Elf64Image::parse(elf)?;
        let mut cell = Cell::new(ram)?;

        let load_bias = if image.is_pie() { PIE_BASE } else { 0 };
        let entry = load_bias
            .checked_add(image.e_entry)
            .ok_or(ElfError::AddressOverflow)?;

        // Map all PT_LOAD segments, handling segments that share a page boundary.
        let mut max_end: u64 = 0;
        let mut phdr_va: u64 = 0;

        for ph in &image.phdrs {
            if ph.p_type == PT_PHDR {
                phdr_va = load_bias
                    .checked_add(ph.p_vaddr)
                    .ok_or(ElfError::AddressOverflow)?;
            }
            if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
                continue;
            }
            let seg_va = load_bias
                .checked_add(ph.p_vaddr)
                .ok_or(ElfError::AddressOverflow)?;
            let seg_end = seg_va
                .checked_add(ph.p_memsz)
                .ok_or(ElfError::AddressOverflow)?;
            if seg_end > USER_TOP + 1 {
                return Err(LoadError::Elf(ElfError::AddressOverflow));
            }
            if phdr_va == 0
                && image.e_phoff >= ph.p_offset
                && image.e_phoff < ph.p_offset + ph.p_filesz
            {
                phdr_va = seg_va + (image.e_phoff - ph.p_offset);
            }

            let page_start = seg_va & !(PAGE - 1);
            let page_end = seg_end.next_multiple_of(PAGE);
            let want = ph.access();

            let mut pg = page_start;
            while pg < page_end {
                if let Some(existing) = cell.access_at(pg) {
                    let merged = Access {
                        write: existing.write || want.write,
                        execute: existing.execute || want.execute,
                        user: true,
                    };
                    if merged != existing {
                        cell.protect(pg, 1, merged)?;
                    }
                } else {
                    cell.map(pg, 1, want)?;
                }
                pg += PAGE;
            }

            if ph.p_filesz > 0 {
                let src = &elf[ph.p_offset as usize..(ph.p_offset + ph.p_filesz) as usize];
                cell.write(seg_va, src)
                    .ok_or(LoadError::Cell(cell::Error::OutOfMemory))?;
            }
            // Zero-fill .bss tail (already zero on fresh pages, explicit for shared boundary pages).
            if ph.p_memsz > ph.p_filesz {
                let mut bss_va = seg_va + ph.p_filesz;
                let mut rem = (ph.p_memsz - ph.p_filesz) as usize;
                let zeros = [0u8; 4096];
                while rem > 0 {
                    let chunk = rem.min(zeros.len());
                    cell.write(bss_va, &zeros[..chunk])
                        .ok_or(LoadError::Cell(cell::Error::OutOfMemory))?;
                    bss_va += chunk as u64;
                    rem -= chunk;
                }
            }
            max_end = max_end.max(page_end);
        }

        // Map initial user stack.
        let stack_bytes = stack_size.max(4 * PAGE).next_multiple_of(PAGE);
        let stack_top = LINUX_STACK_TOP;
        let stack_base = stack_top - stack_bytes;
        cell.map(stack_base, stack_bytes / PAGE, Access::USER_RW)?;

        // Build System V AMD64 initial stack: argc, argv, NULL, envp, NULL, auxv, strings, AT_RANDOM.
        let initial_rsp = build_initial_stack(
            &mut cell,
            stack_base,
            stack_top,
            argv,
            envp,
            phdr_va,
            image.e_phentsize as u64,
            image.e_phnum as u64,
            entry,
        )?;

        let initial = cell.user_state(entry, initial_rsp, 0);

        Ok(Self {
            cell,
            image,
            load_bias,
            entry,
            phdr_va,
            brk: max_end,
            stack_base,
            stack_top,
            initial_rsp,
            pid: DEFAULT_PID,
            next_tid: DEFAULT_PID + 1,
            allow_clone: true,
            fds: BTreeMap::new(),
            vmas: Vec::new(),
            reusable: Vec::new(),
            next_mmap: MMAP_BASE,
            threads: Vec::new(),
            counters: Counters::default(),
            initial,
        })
    }

    /// Initial ring-3 vCPU state to load before calling [`LinuxProcess::run`].
    pub fn initial_state(&self) -> State {
        self.initial
    }

    /// Runs the Linux process in the Drag cell until it exits or faults.
    pub fn run(&mut self, cpu: &mut impl Vcpu, host: &mut impl LinuxHost) -> LinuxStop {
        let mut e = Exit::default();
        let mut load = false;
        loop {
            if let Err(s) = cpu.run(&mut e, load) {
                return LinuxStop::Hypervisor(s);
            }
            self.counters.exits += 1;
            load = false;
            match e.reason {
                exit::EXTERNAL_INTERRUPT | exit::PREEMPTED | exit::EXCEPTION_NMI => {
                    if !host.keep_going() {
                        return LinuxStop::Host;
                    }
                }
                exit::IO
                    if e.port == cell::HYPERCALL_PORT as u16
                        && e.io_flags == 0
                        && e.io_size == 4 =>
                {
                    let code = e.regs.rax as u32;
                    let next = e.regs.rip + e.instruction_len as u64;
                    match code & cell::MAGIC_MASK {
                        // Direct hypercall syscall fast-path (number in R11, args in Linux ABI regs).
                        cell::SYSCALL => {
                            self.counters.syscalls += 1;
                            let nr = e.regs.r11;
                            match self.dispatch_syscall_regs(nr, &e.regs, next, host) {
                                SyscallOutcome::Return(ret) => {
                                    e.regs.rax = ret;
                                    e.regs.rip = next;
                                    load = true;
                                }
                                SyscallOutcome::Exit(status) => return LinuxStop::Exited(status),
                            }
                        }
                        cell::EXCEPTION => {
                            let vector = (code & 0xFF) as u8;
                            match self.handle_exception(vector, &mut e.regs, cpu, host) {
                                Ok(None) => load = true,
                                Ok(Some(stop)) => return stop,
                                Err(stop) => return stop,
                            }
                        }
                        _ => {
                            return LinuxStop::Unexpected {
                                reason: e.reason,
                                rip: e.regs.rip,
                            };
                        }
                    }
                }
                exit::TRIPLE_FAULT => return LinuxStop::TripleFault { rip: e.regs.rip },
                r => {
                    return LinuxStop::Unexpected {
                        reason: r,
                        rip: e.regs.rip,
                    };
                }
            }
        }
    }

    /// Handles a ring-0 exception stub exit.
    ///
    /// - Vector 6 (`#UD`) on `0F 05` (`syscall`) is dispatched as a Linux x86-64 syscall.
    /// - Vector 14 (`#PF`) where the current page tables allow the access is retried as a
    ///   spurious TLB fault.
    /// - Any other ring-3 exception returns [`LinuxStop::Fault`].
    fn handle_exception(
        &mut self,
        vector: u8,
        regs: &mut Regs,
        cpu: &mut impl Vcpu,
        host: &mut impl LinuxHost,
    ) -> Result<Option<LinuxStop>, LinuxStop> {
        let frame = self
            .cell
            .frame(regs.rsp)
            .ok_or(LinuxStop::CellFault { vector, rip: regs.rip })?;
        if frame.cs & 3 != 3 {
            return Err(LinuxStop::CellFault {
                vector,
                rip: frame.rip,
            });
        }

        // #UD on `syscall` (0F 05) when EFER.SCE == 0.
        if vector == 6 {
            let mut insn = [0u8; 2];
            if self.cell.read_user(frame.rip, &mut insn).is_some() && insn == [0x0F, 0x05] {
                self.counters.syscalls += 1;
                let mut user_regs = *regs;
                user_regs.rax = frame.rax;
                user_regs.rip = frame.rip;
                user_regs.rsp = frame.rsp;
                user_regs.rflags = frame.rflags;
                let return_rip = frame.rip + 2;
                match self.dispatch_syscall_regs(frame.rax, &user_regs, return_rip, host) {
                    SyscallOutcome::Return(ret) => {
                        let mut st = self.cell.user_state(return_rip, frame.rsp, 0);
                        st.regs = user_regs;
                        st.regs.rax = ret;
                        st.regs.rcx = return_rip;
                        st.regs.r11 = frame.rflags;
                        st.regs.rip = return_rip;
                        st.regs.rsp = frame.rsp;
                        st.regs.rflags = frame.rflags;
                        cpu.set_state(&st).map_err(LinuxStop::Hypervisor)?;
                        *regs = st.regs;
                        return Ok(None);
                    }
                    SyscallOutcome::Exit(status) => return Ok(Some(LinuxStop::Exited(status))),
                }
            }
        }

        // Spurious TLB page fault after permission upgrade.
        if vector == 14 {
            let write = frame.error & 2 != 0;
            let fetch = frame.error & 0x10 != 0;
            if let Some(a) = self.cell.access_at(frame.cr2) {
                if a.user && (!write || a.write) && (!fetch || a.execute) {
                    self.counters.spurious_faults += 1;
                    let mut st = self.cell.user_state(frame.rip, frame.rsp, 0);
                    st.regs = *regs;
                    st.regs.rax = frame.rax;
                    st.regs.rip = frame.rip;
                    st.regs.rsp = frame.rsp;
                    st.regs.rflags = frame.rflags;
                    cpu.set_state(&st).map_err(LinuxStop::Hypervisor)?;
                    *regs = st.regs;
                    return Ok(None);
                }
            }
        }

        Err(LinuxStop::Fault {
            vector,
            rip: frame.rip,
            cr2: frame.cr2,
            error: frame.error,
        })
    }

    /// Dispatches a Linux x86-64 syscall given explicit `[rdi, rsi, rdx, r10, r8, r9]` args.
    pub fn dispatch_syscall(
        &mut self,
        nr: u64,
        args: [u64; 6],
        host: &mut impl LinuxHost,
    ) -> SyscallOutcome {
        let mut regs = Regs::default();
        regs.rdi = args[0];
        regs.rsi = args[1];
        regs.rdx = args[2];
        regs.r10 = args[3];
        regs.r8 = args[4];
        regs.r9 = args[5];
        self.dispatch_syscall_regs(nr, &regs, 0, host)
    }

    /// Dispatches a Linux x86-64 syscall using the guest register file.
    pub fn dispatch_syscall_regs(
        &mut self,
        nr: u64,
        regs: &Regs,
        return_rip: u64,
        host: &mut impl LinuxHost,
    ) -> SyscallOutcome {
        let (a0, a1, a2, a3, a4, a5) = (regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8, regs.r9);
        match nr {
            SYS_READ => SyscallOutcome::Return(self.sys_read(a0, a1, a2, host)),
            SYS_WRITE => SyscallOutcome::Return(self.sys_write(a0, a1, a2, host)),
            SYS_CLOSE => SyscallOutcome::Return(self.sys_close(a0, host)),
            SYS_FSTAT => SyscallOutcome::Return(self.sys_fstat(a0, a1, host)),
            SYS_MMAP => SyscallOutcome::Return(self.sys_mmap(a0, a1, a2, a3, a4, a5, host)),
            SYS_MUNMAP => SyscallOutcome::Return(self.sys_munmap(a0, a1)),
            SYS_SCHED_YIELD => {
                host.yield_now();
                SyscallOutcome::Return(0)
            }
            SYS_MADVISE => SyscallOutcome::Return(self.sys_madvise(a0, a1, a2)),
            SYS_CLONE => SyscallOutcome::Return(self.sys_clone(a0, a1, a2, a3, a4, return_rip)),
            SYS_EXIT => SyscallOutcome::Exit(a0 as u32),
            SYS_FUTEX => SyscallOutcome::Return(self.sys_futex(a0, a1, a2, host)),
            SYS_SCHED_GETAFFINITY => {
                SyscallOutcome::Return(self.sys_sched_getaffinity(a0, a1, a2, host))
            }
            SYS_CLOCK_GETTIME => SyscallOutcome::Return(self.sys_clock_gettime(a0, a1, host)),
            SYS_EXIT_GROUP => SyscallOutcome::Exit(a0 as u32),
            SYS_OPENAT => SyscallOutcome::Return(self.sys_openat(a0, a1, a2, a3, host)),
            _ => {
                self.counters.unknown_syscalls += 1;
                SyscallOutcome::Return(errno(ENOSYS))
            }
        }
    }

    // -----------------------------------------------------------------------
    // Syscall implementations
    // -----------------------------------------------------------------------

    fn sys_read(&mut self, fd: u64, buf: u64, count: u64, host: &mut impl LinuxHost) -> u64 {
        let fd = fd as u32;
        let len = (count as usize).min(16 << 20);
        if fd == 0 {
            if len == 0 {
                return 0;
            }
            let mut tmp = vec![0u8; len];
            let n = host.read_stdin(&mut tmp);
            if n > 0 && self.cell.write_user(buf, &tmp[..n]).is_none() {
                return errno(EFAULT);
            }
            return n as u64;
        }
        let Some(of) = self.fds.get(&fd).copied() else {
            return errno(EBADF);
        };
        if !of.readable {
            return errno(EBADF);
        }
        if len == 0 {
            return 0;
        }
        let mut tmp = vec![0u8; len];
        match host.read_file(of.handle, of.pos, &mut tmp) {
            Ok(n) => {
                if n > 0 && self.cell.write_user(buf, &tmp[..n]).is_none() {
                    return errno(EFAULT);
                }
                if let Some(entry) = self.fds.get_mut(&fd) {
                    entry.pos += n as u64;
                }
                n as u64
            }
            Err(e) => errno(e),
        }
    }

    fn sys_write(&mut self, fd: u64, buf: u64, count: u64, host: &mut impl LinuxHost) -> u64 {
        let fd = fd as u32;
        let len = (count as usize).min(16 << 20);
        if fd == 1 || fd == 2 {
            if len == 0 {
                return 0;
            }
            let mut tmp = vec![0u8; len];
            if self.cell.read_user(buf, &mut tmp).is_none() {
                return errno(EFAULT);
            }
            host.write_stream(fd, &tmp);
            return len as u64;
        }
        let Some(of) = self.fds.get(&fd).copied() else {
            return errno(EBADF);
        };
        if !of.writable {
            return errno(EBADF);
        }
        if len == 0 {
            return 0;
        }
        let mut tmp = vec![0u8; len];
        if self.cell.read_user(buf, &mut tmp).is_none() {
            return errno(EFAULT);
        }
        let write_pos = if of.append {
            host.file_size(of.handle).unwrap_or(of.pos)
        } else {
            of.pos
        };
        match host.write_file(of.handle, write_pos, &tmp) {
            Ok(n) => {
                if let Some(entry) = self.fds.get_mut(&fd) {
                    entry.pos = write_pos + n as u64;
                }
                n as u64
            }
            Err(e) => errno(e),
        }
    }

    fn sys_close(&mut self, fd: u64, host: &mut impl LinuxHost) -> u64 {
        let fd = fd as u32;
        if fd <= 2 {
            return 0;
        }
        match self.fds.remove(&fd) {
            Some(of) => {
                host.close_file(of.handle);
                0
            }
            None => errno(EBADF),
        }
    }

    fn sys_fstat(&mut self, fd: u64, statbuf: u64, host: &mut impl LinuxHost) -> u64 {
        let fd = fd as u32;
        let (ino, mode, size) = if fd <= 2 {
            (fd as u64 + 1, 0o020_666u32, 0u64)
        } else {
            let Some(of) = self.fds.get(&fd).copied() else {
                return errno(EBADF);
            };
            let sz = match host.file_size(of.handle) {
                Ok(s) => s,
                Err(e) => return errno(e),
            };
            (of.handle + 16, 0o100_644u32, sz)
        };

        let mut st = [0u8; STAT_SIZE];
        st[0..8].copy_from_slice(&1u64.to_le_bytes()); // st_dev
        st[8..16].copy_from_slice(&ino.to_le_bytes()); // st_ino
        st[16..24].copy_from_slice(&1u64.to_le_bytes()); // st_nlink
        st[24..28].copy_from_slice(&mode.to_le_bytes()); // st_mode
        st[STAT_ST_SIZE..STAT_ST_SIZE + 8].copy_from_slice(&(size as i64).to_le_bytes()); // st_size
        st[56..64].copy_from_slice(&(PAGE as i64).to_le_bytes()); // st_blksize
        st[64..72].copy_from_slice(&(size.div_ceil(512) as i64).to_le_bytes()); // st_blocks

        if self.cell.write_user(statbuf, &st).is_none() {
            return errno(EFAULT);
        }
        0
    }

    fn sys_openat(
        &mut self,
        dirfd: u64,
        pathname: u64,
        flags: u64,
        mode: u64,
        host: &mut impl LinuxHost,
    ) -> u64 {
        let Some(path) = self.read_cstring(pathname, 4096) else {
            return errno(EFAULT);
        };
        if path.is_empty() {
            return errno(ENOENT);
        }
        let dirfd_i32 = dirfd as i32;
        if dirfd_i32 != AT_FDCWD && !path.starts_with('/') {
            return errno(EBADF);
        }
        let flags_u32 = flags as u32;
        let acc = flags_u32 & O_ACCMODE;
        let readable = acc == O_RDONLY || acc == O_RDWR;
        let writable = acc == O_WRONLY || acc == O_RDWR;
        let append = flags_u32 & O_APPEND != 0;

        let handle = match host.open_file(&path, flags_u32, mode as u32) {
            Ok(h) => h,
            Err(e) => return errno(e),
        };

        let mut fd = 3u32;
        while self.fds.contains_key(&fd) {
            fd = match fd.checked_add(1) {
                Some(next) if next < 1024 => next,
                _ => {
                    host.close_file(handle);
                    return errno(EMFILE);
                }
            };
        }
        self.fds.insert(
            fd,
            OpenFile {
                handle,
                readable,
                writable,
                append,
                pos: 0,
            },
        );
        fd as u64
    }

    fn sys_mmap(
        &mut self,
        addr: u64,
        length: u64,
        prot: u64,
        flags: u64,
        fd: u64,
        offset: u64,
        host: &mut impl LinuxHost,
    ) -> u64 {
        let prot_u32 = prot as u32;
        let flags_u32 = flags as u32;
        if length == 0 || offset % PAGE != 0 {
            return errno(EINVAL);
        }
        if (flags_u32 & (MAP_PRIVATE | MAP_SHARED)) == 0 {
            return errno(EINVAL);
        }
        let Some(aligned_len) = length.checked_next_multiple_of(PAGE) else {
            return errno(ENOMEM);
        };
        let pages = aligned_len / PAGE;
        let is_anon = (flags_u32 & MAP_ANONYMOUS) != 0;
        let is_fixed = (flags_u32 & MAP_FIXED) != 0;

        // If file-backed, validate fd and read the requested slice up front.
        let file_bytes: Option<Vec<u8>> = if !is_anon {
            let fd_i32 = fd as i32;
            if fd_i32 < 3 {
                return errno(EBADF);
            }
            let Some(of) = self.fds.get(&(fd_i32 as u32)).copied() else {
                return errno(EBADF);
            };
            if !of.readable {
                return errno(EACCES);
            }
            let fsize = match host.file_size(of.handle) {
                Ok(s) => s,
                Err(e) => return errno(e),
            };
            let to_read = if offset < fsize {
                (fsize - offset).min(length) as usize
            } else {
                0
            };
            let mut data = vec![0u8; to_read];
            let mut done = 0usize;
            while done < to_read {
                match host.read_file(of.handle, offset + done as u64, &mut data[done..]) {
                    Ok(0) => break,
                    Ok(n) => done += n,
                    Err(e) => return errno(e),
                }
            }
            data.truncate(done);
            Some(data)
        } else {
            None
        };

        let access = Access {
            write: (prot_u32 & PROT_WRITE) != 0,
            execute: (prot_u32 & PROT_EXEC) != 0,
            user: true,
        };

        let va = if is_fixed {
            if addr == 0 || addr % PAGE != 0 {
                return errno(EINVAL);
            }
            let Some(end) = addr.checked_add(aligned_len) else {
                return errno(ENOMEM);
            };
            if end > USER_TOP + 1 {
                return errno(ENOMEM);
            }
            // Map any unmapped pages and update permissions on already-mapped pages.
            let mut pg = addr;
            while pg < end {
                if self.cell.access_at(pg).is_some() {
                    if self.cell.protect(pg, 1, access).is_err() {
                        return errno(ENOMEM);
                    }
                    let zeros = [0u8; PAGE as usize];
                    let _ = self.cell.write(pg, &zeros);
                } else if self.cell.map(pg, 1, access).is_err() {
                    return errno(ENOMEM);
                }
                pg += PAGE;
            }
            self.remove_vma_range(addr, aligned_len);
            addr
        } else if addr != 0
            && addr % PAGE == 0
            && addr.checked_add(aligned_len).map_or(false, |e| e <= USER_TOP + 1)
            && !self.cell.is_taken(addr, aligned_len)
        {
            if self.cell.map(addr, pages, access).is_err() {
                return errno(ENOMEM);
            }
            addr
        } else if let Some(reused) = self.take_reusable(aligned_len) {
            if self.cell.protect(reused, pages, access).is_err() {
                return errno(ENOMEM);
            }
            self.zero_range(reused, aligned_len);
            reused
        } else {
            let mut at = self.next_mmap;
            while self.cell.is_taken(at, aligned_len) {
                at = match at.checked_add(aligned_len) {
                    Some(n) if n <= USER_TOP => n,
                    _ => return errno(ENOMEM),
                };
            }
            if self.cell.map(at, pages, access).is_err() {
                return errno(ENOMEM);
            }
            self.next_mmap = at + aligned_len;
            at
        };

        // Populate file-backed mappings (Cell::write bypasses user read-only protection).
        if let Some(ref bytes) = file_bytes {
            if !bytes.is_empty() && self.cell.write(va, bytes).is_none() {
                return errno(ENOMEM);
            }
        }

        self.vmas.push(Vma {
            va,
            len: aligned_len,
            prot: prot_u32,
            flags: flags_u32,
            anon: is_anon,
        });
        va
    }

    fn sys_munmap(&mut self, addr: u64, length: u64) -> u64 {
        if addr % PAGE != 0 || length == 0 {
            return errno(EINVAL);
        }
        let Some(aligned_len) = length.checked_next_multiple_of(PAGE) else {
            return errno(EINVAL);
        };
        let removed = self.remove_vma_range(addr, aligned_len);
        for (r_va, r_len) in removed {
            self.add_reusable(r_va, r_len);
        }
        0
    }

    fn sys_madvise(&mut self, addr: u64, length: u64, advice: u64) -> u64 {
        if addr % PAGE != 0 {
            return errno(EINVAL);
        }
        if length == 0 {
            return 0;
        }
        if advice as u32 == MADV_DONTNEED {
            let Some(aligned_len) = length.checked_next_multiple_of(PAGE) else {
                return errno(EINVAL);
            };
            let end = match addr.checked_add(aligned_len) {
                Some(e) => e,
                None => return errno(EINVAL),
            };
            // On Linux, MADV_DONTNEED on anonymous private mappings zeroes the pages.
            let ranges: Vec<(u64, u64)> = self
                .vmas
                .iter()
                .filter(|v| v.anon && (v.prot & PROT_WRITE) != 0)
                .filter_map(|v| {
                    let lo = v.va.max(addr);
                    let hi = (v.va + v.len).min(end);
                    if lo < hi { Some((lo, hi - lo)) } else { None }
                })
                .collect();
            for (z_va, z_len) in ranges {
                self.zero_range(z_va, z_len);
            }
        }
        0
    }

    fn sys_clone(
        &mut self,
        flags: u64,
        child_stack: u64,
        parent_tidptr: u64,
        child_tidptr: u64,
        tls: u64,
        return_rip: u64,
    ) -> u64 {
        if !self.allow_clone {
            return errno(EAGAIN);
        }
        if (flags & CLONE_THREAD) != 0 && child_stack == 0 {
            return errno(EINVAL);
        }
        let tid = self.next_tid;
        self.next_tid = self.next_tid.wrapping_add(1).max(1);

        if (flags & CLONE_PARENT_SETTID) != 0 && parent_tidptr != 0 {
            if self.cell.write_user(parent_tidptr, &tid.to_le_bytes()).is_none() {
                return errno(EFAULT);
            }
        }
        if (flags & CLONE_CHILD_SETTID) != 0 && child_tidptr != 0 {
            if self.cell.write_user(child_tidptr, &tid.to_le_bytes()).is_none() {
                return errno(EFAULT);
            }
        }

        self.threads.push(ThreadState {
            tid,
            rip: return_rip,
            rsp: child_stack,
            fs_base: if (flags & CLONE_SETTLS) != 0 { tls } else { 0 },
            clear_child_tid: if (flags & CLONE_CHILD_CLEARTID) != 0 {
                child_tidptr
            } else {
                0
            },
            exited: false,
        });
        tid as u64
    }

    fn sys_futex(&mut self, uaddr: u64, futex_op: u64, val: u64, host: &mut impl LinuxHost) -> u64 {
        if uaddr % 4 != 0 {
            return errno(EINVAL);
        }
        let op = (futex_op as u32) & !FUTEX_PRIVATE_FLAG;
        match op {
            FUTEX_WAIT => {
                let mut cur_bytes = [0u8; 4];
                if self.cell.read_user(uaddr, &mut cur_bytes).is_none() {
                    return errno(EFAULT);
                }
                let cur = u32::from_le_bytes(cur_bytes);
                if cur != val as u32 {
                    return errno(EAGAIN);
                }
                host.futex_wait(uaddr, val as u32);
                0
            }
            FUTEX_WAKE => host.futex_wake(uaddr, val as u32) as u64,
            _ => errno(ENOSYS),
        }
    }

    fn sys_sched_getaffinity(
        &mut self,
        pid: u64,
        cpusetsize: u64,
        mask: u64,
        host: &mut impl LinuxHost,
    ) -> u64 {
        let pid_u32 = pid as u32;
        if pid_u32 != 0 && pid_u32 != self.pid {
            return errno(ESRCH);
        }
        if cpusetsize < 8 {
            return errno(EINVAL);
        }
        let bytes_len = (cpusetsize as usize).min(128);
        let cpus = host.cpu_count().clamp(1, bytes_len * 8);
        let mut buf = vec![0u8; bytes_len];
        for i in 0..cpus {
            buf[i / 8] |= 1u8 << (i % 8);
        }
        if self.cell.write_user(mask, &buf).is_none() {
            return errno(EFAULT);
        }
        bytes_len as u64
    }

    fn sys_clock_gettime(&mut self, clockid: u64, tp: u64, host: &mut impl LinuxHost) -> u64 {
        let ns = match clockid as u32 {
            CLOCK_REALTIME => host.realtime_ns(),
            CLOCK_MONOTONIC | CLOCK_MONOTONIC_RAW | CLOCK_MONOTONIC_COARSE => host.monotonic_ns(),
            _ => return errno(EINVAL),
        };
        let sec = (ns / 1_000_000_000) as i64;
        let nsec = (ns % 1_000_000_000) as i64;
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&sec.to_le_bytes());
        out[8..16].copy_from_slice(&nsec.to_le_bytes());
        if self.cell.write_user(tp, &out).is_none() {
            return errno(EFAULT);
        }
        0
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    fn read_cstring(&self, va: u64, max_len: usize) -> Option<String> {
        let mut out = Vec::new();
        for i in 0..max_len {
            let mut b = [0u8; 1];
            self.cell.read_user(va.checked_add(i as u64)?, &mut b)?;
            if b[0] == 0 {
                return Some(String::from_utf8_lossy(&out).into_owned());
            }
            out.push(b[0]);
        }
        None
    }

    fn zero_range(&mut self, va: u64, len: u64) {
        let zeros = [0u8; PAGE as usize];
        let mut at = va;
        let end = va + len;
        while at < end {
            let chunk = ((end - at) as usize).min(zeros.len());
            let _ = self.cell.write(at, &zeros[..chunk]);
            at += chunk as u64;
        }
    }

    fn remove_vma_range(&mut self, va: u64, len: u64) -> Vec<(u64, u64)> {
        let end = va + len;
        let mut kept = Vec::with_capacity(self.vmas.len());
        let mut removed = Vec::new();
        for v in core::mem::take(&mut self.vmas) {
            let v_end = v.va + v.len;
            let lo = v.va.max(va);
            let hi = v_end.min(end);
            if lo >= hi {
                kept.push(v);
                continue;
            }
            removed.push((lo, hi - lo));
            if v.va < lo {
                kept.push(Vma {
                    va: v.va,
                    len: lo - v.va,
                    ..v
                });
            }
            if hi < v_end {
                kept.push(Vma {
                    va: hi,
                    len: v_end - hi,
                    ..v
                });
            }
        }
        self.vmas = kept;
        removed
    }

    fn add_reusable(&mut self, va: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.reusable.push((va, len));
        self.reusable.sort_by_key(|r| r.0);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.reusable.len());
        for (s, l) in core::mem::take(&mut self.reusable) {
            if let Some(last) = merged.last_mut() {
                if last.0 + last.1 >= s {
                    let end = (last.0 + last.1).max(s + l);
                    last.1 = end - last.0;
                    continue;
                }
            }
            merged.push((s, l));
        }
        self.reusable = merged;
    }

    fn take_reusable(&mut self, len: u64) -> Option<u64> {
        let idx = self.reusable.iter().position(|r| r.1 >= len)?;
        let (va, avail) = self.reusable[idx];
        if avail == len {
            self.reusable.remove(idx);
        } else {
            self.reusable[idx] = (va + len, avail - len);
        }
        Some(va)
    }
}

/// Builds the Linux x86-64 System V initial user stack (`argc`, `argv`, `envp`, `auxv`).
/// Returns the 16-byte-aligned initial `RSP` pointing at `argc`.
#[allow(clippy::too_many_arguments)]
fn build_initial_stack(
    cell: &mut Cell,
    stack_base: u64,
    stack_top: u64,
    argv: &[&str],
    envp: &[&str],
    phdr_va: u64,
    phentsize: u64,
    phnum: u64,
    entry: u64,
) -> Result<u64, LoadError> {
    let mut sp = stack_top;

    let push_bytes = |cell: &mut Cell, sp: &mut u64, bytes: &[u8]| -> Result<u64, LoadError> {
        let next = sp
            .checked_sub(bytes.len() as u64)
            .ok_or(LoadError::StackOverflow)?;
        if next < stack_base {
            return Err(LoadError::StackOverflow);
        }
        cell.write(next, bytes).ok_or(LoadError::StackOverflow)?;
        *sp = next;
        Ok(next)
    };

    // 16 bytes for AT_RANDOM.
    let random_seed: [u8; 16] = [
        0x5E, 0xC5, 0x05, 0xA1, 0x1F, 0x73, 0x9B, 0x42,
        0xC8, 0x3D, 0x6E, 0x91, 0x24, 0xF0, 0x8A, 0x57,
    ];
    let random_va = push_bytes(cell, &mut sp, &random_seed)?;

    // Push envp strings (NUL-terminated).
    let mut env_ptrs = Vec::with_capacity(envp.len());
    for s in envp.iter().rev() {
        let mut buf = Vec::with_capacity(s.len() + 1);
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        env_ptrs.push(push_bytes(cell, &mut sp, &buf)?);
    }
    env_ptrs.reverse();

    // Push argv strings (NUL-terminated).
    let mut arg_ptrs = Vec::with_capacity(argv.len());
    for s in argv.iter().rev() {
        let mut buf = Vec::with_capacity(s.len() + 1);
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        arg_ptrs.push(push_bytes(cell, &mut sp, &buf)?);
    }
    arg_ptrs.reverse();

    let auxv: [(u64, u64); 7] = [
        (AT_PHDR, phdr_va),
        (AT_PHENT, phentsize),
        (AT_PHNUM, phnum),
        (AT_PAGESZ, PAGE),
        (AT_ENTRY, entry),
        (AT_RANDOM, random_va),
        (AT_NULL, 0),
    ];

    // Total u64 words: argc + argv + NULL + envp + NULL + auxv (2 words each).
    let total_words = 1 + arg_ptrs.len() + 1 + env_ptrs.len() + 1 + auxv.len() * 2;
    let table_bytes = (total_words as u64) * 8;

    // Align RSP down to 16 bytes so `_start` enters with `RSP % 16 == 0`.
    let rsp = sp
        .checked_sub(table_bytes)
        .ok_or(LoadError::StackOverflow)?
        & !0xF;
    if rsp < stack_base {
        return Err(LoadError::StackOverflow);
    }

    let mut cur = rsp;
    let mut write_word = |cell: &mut Cell, v: u64| -> Result<(), LoadError> {
        cell.write_u64(cur, v).ok_or(LoadError::StackOverflow)?;
        cur += 8;
        Ok(())
    };

    write_word(cell, argv.len() as u64)?;
    for p in arg_ptrs {
        write_word(cell, p)?;
    }
    write_word(cell, 0)?;
    for p in env_ptrs {
        write_word(cell, p)?;
    }
    write_word(cell, 0)?;
    for (k, v) in auxv {
        write_word(cell, k)?;
        write_word(cell, v)?;
    }

    Ok(rsp)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::{EXCEPTION, SYS_STACK_TOP, USER_CS, USER_DS};
    use alloc::collections::VecDeque;

    /// Builds a minimal valid static ELF64 x86-64 binary with one RX code segment
    /// and one RW data+bss segment.
    fn make_test_elf(e_type: u16, code: &[u8], data: &[u8], bss_extra: u64) -> Vec<u8> {
        let base_vaddr: u64 = if e_type == ET_DYN { 0 } else { 0x40_0000 };
        let ehdr_size = 64u64;
        let phdr_size = 56u64;
        let phnum = 2u16;
        let code_off = 0x1000u64;
        let data_off = 0x2000u64;
        let code_vaddr = base_vaddr + 0x1000;
        let data_vaddr = base_vaddr + 0x2000;

        let total_len = (data_off as usize) + data.len().max(1);
        let mut buf = vec![0u8; total_len];

        // ELF64 header
        buf[0..4].copy_from_slice(&ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&e_type.to_le_bytes());
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
        buf[24..32].copy_from_slice(&code_vaddr.to_le_bytes()); // e_entry
        buf[32..40].copy_from_slice(&ehdr_size.to_le_bytes()); // e_phoff
        buf[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes()); // e_ehsize
        buf[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&phnum.to_le_bytes()); // e_phnum

        // Program header 0: RX text
        let p0 = ehdr_size as usize;
        buf[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[p0 + 4..p0 + 8].copy_from_slice(&(PF_R | PF_X).to_le_bytes());
        buf[p0 + 8..p0 + 16].copy_from_slice(&code_off.to_le_bytes());
        buf[p0 + 16..p0 + 24].copy_from_slice(&code_vaddr.to_le_bytes());
        buf[p0 + 24..p0 + 32].copy_from_slice(&code_vaddr.to_le_bytes());
        buf[p0 + 32..p0 + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
        buf[p0 + 40..p0 + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
        buf[p0 + 48..p0 + 56].copy_from_slice(&PAGE.to_le_bytes());

        // Program header 1: RW data + bss
        let p1 = p0 + phdr_size as usize;
        buf[p1..p1 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[p1 + 4..p1 + 8].copy_from_slice(&(PF_R | PF_W).to_le_bytes());
        buf[p1 + 8..p1 + 16].copy_from_slice(&data_off.to_le_bytes());
        buf[p1 + 16..p1 + 24].copy_from_slice(&data_vaddr.to_le_bytes());
        buf[p1 + 24..p1 + 32].copy_from_slice(&data_vaddr.to_le_bytes());
        buf[p1 + 32..p1 + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        buf[p1 + 40..p1 + 48].copy_from_slice(&(data.len() as u64 + bss_extra).to_le_bytes());
        buf[p1 + 48..p1 + 56].copy_from_slice(&PAGE.to_le_bytes());

        buf[code_off as usize..code_off as usize + code.len()].copy_from_slice(code);
        buf[data_off as usize..data_off as usize + data.len()].copy_from_slice(data);
        buf
    }

    fn load_test_proc(e_type: u16) -> LinuxProcess {
        // Two `syscall` instructions followed by `ud2`.
        let code = [0x0F, 0x05, 0x0F, 0x05, 0x0F, 0x0B];
        let data = b"hello-data";
        let elf = make_test_elf(e_type, &code, data, 0x2000);
        LinuxProcess::load(
            Ram::new(16 << 20).unwrap(),
            &elf,
            &["asm-llm", "--model", "qwen3.asmbin"],
            &["TERM=xterm", "SEXOS=1"],
        )
        .unwrap()
    }

    #[test]
    fn elf64_exec_and_pie_load_segments_and_bss() {
        // ET_EXEC
        let p = load_test_proc(ET_EXEC);
        assert_eq!(p.load_bias, 0);
        assert_eq!(p.entry, 0x40_1000);
        assert_eq!(p.cell.access_at(0x40_1000), Some(Access::USER_RX));
        assert_eq!(p.cell.access_at(0x40_2000), Some(Access::USER_RW));
        let mut insn = [0u8; 2];
        p.cell.read_user(0x40_1000, &mut insn).unwrap();
        assert_eq!(insn, [0x0F, 0x05]);
        let mut dat = [0u8; 10];
        p.cell.read_user(0x40_2000, &mut dat).unwrap();
        assert_eq!(&dat, b"hello-data");
        // .bss tail is zero-filled and writable.
        let mut bss = [0xFFu8; 16];
        p.cell.read_user(0x40_3000, &mut bss).unwrap();
        assert_eq!(bss, [0u8; 16]);

        // ET_DYN (static-PIE)
        let pie = load_test_proc(ET_DYN);
        assert_eq!(pie.load_bias, PIE_BASE);
        assert_eq!(pie.entry, PIE_BASE + 0x1000);
        assert_eq!(pie.cell.access_at(PIE_BASE + 0x1000), Some(Access::USER_RX));
        assert_eq!(pie.cell.access_at(PIE_BASE + 0x2000), Some(Access::USER_RW));
    }

    #[test]
    fn elf64_rejects_bad_and_dynamic_binaries() {
        assert_eq!(Elf64Image::parse(b"short"), Err(ElfError::Truncated));
        let mut bad = make_test_elf(ET_EXEC, &[0x90], b"x", 0);
        bad[0] = 0;
        assert_eq!(Elf64Image::parse(&bad), Err(ElfError::BadMagic));

        // Add PT_INTERP -> rejected as DynamicNotSupported.
        let mut dyn_elf = make_test_elf(ET_EXEC, &[0x90], b"x", 0);
        dyn_elf[64..68].copy_from_slice(&PT_INTERP.to_le_bytes());
        assert_eq!(Elf64Image::parse(&dyn_elf), Err(ElfError::DynamicNotSupported));
    }

    #[test]
    fn initial_stack_layout_and_auxv_are_abi_compliant() {
        let p = load_test_proc(ET_EXEC);
        let rsp = p.initial_rsp;
        assert_eq!(rsp % 16, 0, "RSP must be 16-byte aligned at _start");

        // argc == 3
        assert_eq!(p.cell.read_u64(rsp), Some(3));
        let mut cur = rsp + 8;

        // argv[0..3]
        let expected_args = ["asm-llm", "--model", "qwen3.asmbin"];
        for exp in expected_args {
            let ptr = p.cell.read_u64(cur).unwrap();
            assert_eq!(p.read_cstring(ptr, 64).as_deref(), Some(exp));
            cur += 8;
        }
        assert_eq!(p.cell.read_u64(cur), Some(0)); // argv NULL terminator
        cur += 8;

        // envp[0..2]
        let expected_env = ["TERM=xterm", "SEXOS=1"];
        for exp in expected_env {
            let ptr = p.cell.read_u64(cur).unwrap();
            assert_eq!(p.read_cstring(ptr, 64).as_deref(), Some(exp));
            cur += 8;
        }
        assert_eq!(p.cell.read_u64(cur), Some(0)); // envp NULL terminator
        cur += 8;

        // auxv entries
        let mut aux = BTreeMap::new();
        loop {
            let k = p.cell.read_u64(cur).unwrap();
            let v = p.cell.read_u64(cur + 8).unwrap();
            cur += 16;
            if k == AT_NULL {
                assert_eq!(v, 0);
                break;
            }
            aux.insert(k, v);
        }
        assert_eq!(aux.get(&AT_PAGESZ), Some(&PAGE));
        assert_eq!(aux.get(&AT_PHENT), Some(&56));
        assert_eq!(aux.get(&AT_PHNUM), Some(&2));
        assert_eq!(aux.get(&AT_ENTRY), Some(&p.entry));
        let rand_ptr = *aux.get(&AT_RANDOM).unwrap();
        let mut rand_bytes = [0u8; 16];
        p.cell.read_user(rand_ptr, &mut rand_bytes).unwrap();
        assert_ne!(rand_bytes, [0u8; 16]);
    }

    #[test]
    fn openat_fstat_file_mmap_and_munmap() {
        let mut p = load_test_proc(ET_EXEC);
        let mut host = MemoryLinuxHost::new();
        let payload: Vec<u8> = (0..5000u32).map(|i| (i & 0xFF) as u8).collect();
        host.add_file("/models/qwen3.asmbin", payload.clone());

        let path_va = 0x40_2100;
        p.cell.write_user(path_va, b"/models/qwen3.asmbin\0").unwrap();

        // openat(AT_FDCWD, "/models/qwen3.asmbin", O_RDONLY, 0)
        let SyscallOutcome::Return(fd) = p.dispatch_syscall(
            SYS_OPENAT,
            [AT_FDCWD as i64 as u64, path_va, O_RDONLY as u64, 0, 0, 0],
            &mut host,
        ) else {
            panic!("expected return");
        };
        assert_eq!(fd, 3);

        // fstat(fd, statbuf) -> check st_size at offset 48
        let stat_va = 0x40_2200;
        let SyscallOutcome::Return(r) =
            p.dispatch_syscall(SYS_FSTAT, [fd, stat_va, 0, 0, 0, 0], &mut host)
        else {
            panic!("expected return");
        };
        assert_eq!(r, 0);
        let mut st = [0u8; STAT_SIZE];
        p.cell.read_user(stat_va, &mut st).unwrap();
        let st_size = i64::from_le_bytes(st[STAT_ST_SIZE..STAT_ST_SIZE + 8].try_into().unwrap());
        assert_eq!(st_size as usize, payload.len());

        // File-backed mmap(NULL, 5000, PROT_READ, MAP_PRIVATE, fd, 0)
        let SyscallOutcome::Return(map_va) = p.dispatch_syscall(
            SYS_MMAP,
            [0, payload.len() as u64, PROT_READ as u64, MAP_PRIVATE as u64, fd, 0],
            &mut host,
        ) else {
            panic!("expected return");
        };
        assert!(map_va >= MMAP_BASE && map_va % PAGE == 0);
        let mut mapped = vec![0u8; payload.len()];
        p.cell.read_user(map_va, &mut mapped).unwrap();
        assert_eq!(mapped, payload);
        // PROT_READ must refuse user writes.
        assert!(p.cell.write_user(map_va, b"X").is_none());

        // munmap(map_va, 5000) -> succeeds and makes pages reusable
        let SyscallOutcome::Return(u) =
            p.dispatch_syscall(SYS_MUNMAP, [map_va, payload.len() as u64, 0, 0, 0, 0], &mut host)
        else {
            panic!("expected return");
        };
        assert_eq!(u, 0);
        assert!(p.vmas.is_empty());

        // Anonymous mmap reuses the unmapped VA, zeroed and writable.
        let SyscallOutcome::Return(anon_va) = p.dispatch_syscall(
            SYS_MMAP,
            [
                0,
                PAGE,
                (PROT_READ | PROT_WRITE) as u64,
                (MAP_PRIVATE | MAP_ANONYMOUS) as u64,
                (-1i64) as u64,
                0,
            ],
            &mut host,
        ) else {
            panic!("expected return");
        };
        assert_eq!(anon_va, map_va);
        let mut z = [0xAAu8; 64];
        p.cell.read_user(anon_va, &mut z).unwrap();
        assert_eq!(z, [0u8; 64]);
        assert!(p.cell.write_user(anon_va, b"ok").is_some());

        // close(fd)
        assert_eq!(
            p.dispatch_syscall(SYS_CLOSE, [fd, 0, 0, 0, 0, 0], &mut host),
            SyscallOutcome::Return(0)
        );
        assert_eq!(
            p.dispatch_syscall(SYS_CLOSE, [fd, 0, 0, 0, 0, 0], &mut host),
            SyscallOutcome::Return(errno(EBADF))
        );
    }

    #[test]
    fn read_write_stdio_and_files() {
        let mut p = load_test_proc(ET_EXEC);
        let mut host = MemoryLinuxHost::new();
        host.set_stdin(b"prompt\n".to_vec());

        // read(0, buf, 16)
        let buf_va = 0x40_2300;
        assert_eq!(
            p.dispatch_syscall(SYS_READ, [0, buf_va, 16, 0, 0, 0], &mut host),
            SyscallOutcome::Return(7)
        );
        let mut got = [0u8; 7];
        p.cell.read_user(buf_va, &mut got).unwrap();
        assert_eq!(&got, b"prompt\n");

        // write(1, buf, 7) and write(2, buf, 3)
        assert_eq!(
            p.dispatch_syscall(SYS_WRITE, [1, buf_va, 7, 0, 0, 0], &mut host),
            SyscallOutcome::Return(7)
        );
        assert_eq!(
            p.dispatch_syscall(SYS_WRITE, [2, buf_va, 3, 0, 0, 0], &mut host),
            SyscallOutcome::Return(3)
        );
        assert_eq!(host.stdout, b"prompt\n");
        assert_eq!(host.stderr, b"pro");

        // openat with O_WRONLY|O_CREAT|O_TRUNC (0x241) + write + read back
        let path_va = 0x40_2400;
        p.cell.write_user(path_va, b"/tmp/out.txt\0").unwrap();
        let SyscallOutcome::Return(fd) = p.dispatch_syscall(
            SYS_OPENAT,
            [AT_FDCWD as i64 as u64, path_va, (O_WRONLY | O_CREAT | O_TRUNC) as u64, 0o644, 0, 0],
            &mut host,
        ) else {
            panic!();
        };
        assert_eq!(
            p.dispatch_syscall(SYS_WRITE, [fd, buf_va, 7, 0, 0, 0], &mut host),
            SyscallOutcome::Return(7)
        );
        assert_eq!(host.file_bytes("/tmp/out.txt"), Some(b"prompt\n".as_slice()));
    }

    #[test]
    fn clock_affinity_futex_madvise_clone_exit_and_enosys() {
        let mut p = load_test_proc(ET_EXEC);
        let mut host = MemoryLinuxHost::new();
        host.clock_ns = 12_345_678_901;
        host.cpus = 6;

        // clock_gettime(CLOCK_MONOTONIC, tp)
        let tp_va = 0x40_2500;
        assert_eq!(
            p.dispatch_syscall(SYS_CLOCK_GETTIME, [CLOCK_MONOTONIC as u64, tp_va, 0, 0, 0, 0], &mut host),
            SyscallOutcome::Return(0)
        );
        let mut tp = [0u8; 16];
        p.cell.read_user(tp_va, &mut tp).unwrap();
        assert_eq!(i64::from_le_bytes(tp[0..8].try_into().unwrap()), 12);
        assert_eq!(i64::from_le_bytes(tp[8..16].try_into().unwrap()), 345_678_901);

        // sched_getaffinity(0, 128, mask)
        let mask_va = 0x40_2600;
        assert_eq!(
            p.dispatch_syscall(SYS_SCHED_GETAFFINITY, [0, 128, mask_va, 0, 0, 0], &mut host),
            SyscallOutcome::Return(128)
        );
        let mut m = [0u8; 128];
        p.cell.read_user(mask_va, &mut m).unwrap();
        let bit_count: u32 = m.iter().map(|b| b.count_ones()).sum();
        assert_eq!(bit_count, 6);

        // futex(FUTEX_WAIT_PRIVATE) mismatch -> -EAGAIN, match -> 0; FUTEX_WAKE_PRIVATE -> 1
        let futex_va = 0x40_2700;
        p.cell.write_user(futex_va, &42u32.to_le_bytes()).unwrap();
        assert_eq!(
            p.dispatch_syscall(SYS_FUTEX, [futex_va, FUTEX_WAIT_PRIVATE as u64, 99, 0, 0, 0], &mut host),
            SyscallOutcome::Return(errno(EAGAIN))
        );
        assert_eq!(
            p.dispatch_syscall(SYS_FUTEX, [futex_va, FUTEX_WAIT_PRIVATE as u64, 42, 0, 0, 0], &mut host),
            SyscallOutcome::Return(0)
        );
        assert_eq!(host.futex_waits, 1);
        assert_eq!(
            p.dispatch_syscall(SYS_FUTEX, [futex_va, FUTEX_WAKE_PRIVATE as u64, 1, 0, 0, 0], &mut host),
            SyscallOutcome::Return(1)
        );
        assert_eq!(host.futex_wakes, 1);

        // madvise(MADV_DONTNEED) zeroes anonymous writable mapping
        let SyscallOutcome::Return(anon_va) = p.dispatch_syscall(
            SYS_MMAP,
            [
                0,
                PAGE,
                (PROT_READ | PROT_WRITE) as u64,
                (MAP_PRIVATE | MAP_ANONYMOUS) as u64,
                (-1i64) as u64,
                0,
            ],
            &mut host,
        ) else {
            panic!();
        };
        p.cell.write_user(anon_va, b"dirty").unwrap();
        assert_eq!(
            p.dispatch_syscall(SYS_MADVISE, [anon_va, PAGE, MADV_DONTNEED as u64, 0, 0, 0], &mut host),
            SyscallOutcome::Return(0)
        );
        let mut after = [0xFFu8; 5];
        p.cell.read_user(anon_va, &mut after).unwrap();
        assert_eq!(after, [0u8; 5]);

        // clone(CLONE_THREAD_FLAGS, child_stack, ...)
        let SyscallOutcome::Return(tid) = p.dispatch_syscall(
            SYS_CLONE,
            [CLONE_THREAD_FLAGS, anon_va + PAGE, 0, 0, 0, 0],
            &mut host,
        ) else {
            panic!();
        };
        assert_eq!(tid, (DEFAULT_PID + 1) as u64);
        assert_eq!(p.threads.len(), 1);

        // sched_yield
        assert_eq!(
            p.dispatch_syscall(SYS_SCHED_YIELD, [0; 6], &mut host),
            SyscallOutcome::Return(0)
        );
        assert_eq!(host.yields, 1);

        // Unknown syscall -> -ENOSYS
        assert_eq!(
            p.dispatch_syscall(999, [0; 6], &mut host),
            SyscallOutcome::Return(errno(ENOSYS))
        );
        assert_eq!(p.counters.unknown_syscalls, 1);

        // exit_group(42)
        assert_eq!(
            p.dispatch_syscall(SYS_EXIT_GROUP, [42, 0, 0, 0, 0, 0], &mut host),
            SyscallOutcome::Exit(42)
        );
    }

    #[test]
    fn ud_trap_on_syscall_instruction_drives_exit_loop() {
        struct FakeCpu {
            steps: VecDeque<fn(&Regs) -> Exit>,
            regs: Regs,
            state: State,
        }
        impl Vcpu for FakeCpu {
            fn run(&mut self, exit: &mut Exit, load: bool) -> Result<(), u64> {
                if load {
                    self.regs = exit.regs;
                }
                let step = self.steps.pop_front().ok_or(99u64)?;
                *exit = step(&self.regs);
                self.regs = exit.regs;
                Ok(())
            }
            fn get_state(&mut self, st: &mut State) -> Result<(), u64> {
                *st = self.state;
                st.regs = self.regs;
                Ok(())
            }
            fn set_state(&mut self, st: &State) -> Result<(), u64> {
                self.state = *st;
                self.regs = st.regs;
                Ok(())
            }
            fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> {
                Ok(())
            }
        }

        let mut p = load_test_proc(ET_EXEC);
        let mut host = MemoryLinuxHost::new();

        // Guest executes two `syscall` instructions at 0x40_1000 (write stdout) and 0x40_1002 (exit_group 7).
        let msg_va = 0x40_2000; // "hello-data"
        let user_rsp = p.initial_rsp;
        let frame_rsp = SYS_STACK_TOP - 64;

        // Helper to write a ring-0 #UD exception frame for a `syscall` at `rip` with `nr` in RAX.
        let write_ud_frame = |cell: &mut Cell, rip: u64, nr: u64| {
            let frame = [0u64, nr, 0, rip, USER_CS as u64, 0x202, user_rsp, USER_DS as u64];
            for (i, v) in frame.iter().enumerate() {
                cell.write_u64(frame_rsp + 8 * i as u64, *v).unwrap();
            }
        };

        // Pre-populate frame 1 (SYS_WRITE).
        write_ud_frame(&mut p.cell, 0x40_1000, SYS_WRITE);

        // Wrap FakeCpu so we can write frame 2 right after frame 1 returns.
        struct TwoStepCpu {
            inner: FakeCpu,
            cell: *mut Cell,
            user_rsp: u64,
        }
        impl Vcpu for TwoStepCpu {
            fn run(&mut self, exit: &mut Exit, load: bool) -> Result<(), u64> {
                if load && exit.regs.rip == 0x40_1002 {
                    // Verify syscall 1 returned 5 bytes written and advanced RIP/RCX.
                    assert_eq!(exit.regs.rax, 5);
                    assert_eq!(exit.regs.rcx, 0x40_1002);
                    let cell = unsafe { &mut *self.cell };
                    let frame = [
                        0u64,
                        SYS_EXIT_GROUP,
                        0,
                        0x40_1002,
                        USER_CS as u64,
                        0x202,
                        self.user_rsp,
                        USER_DS as u64,
                    ];
                    for (i, v) in frame.iter().enumerate() {
                        cell.write_u64(SYS_STACK_TOP - 64 + 8 * i as u64, *v).unwrap();
                    }
                }
                self.inner.run(exit, load)
            }
            fn get_state(&mut self, st: &mut State) -> Result<(), u64> {
                self.inner.get_state(st)
            }
            fn set_state(&mut self, st: &State) -> Result<(), u64> {
                self.inner.set_state(st)
            }
            fn inject(&mut self, a: u8, b: u32, c: Option<u32>) -> Result<(), u64> {
                self.inner.inject(a, b, c)
            }
        }

        let mut fake = FakeCpu {
            steps: VecDeque::new(),
            regs: p.initial_state().regs,
            state: p.initial_state(),
        };
        fake.steps.push_back(|r| {
            let mut e = Exit {
                reason: exit::IO,
                instruction_len: 2,
                port: cell::HYPERCALL_PORT as u16,
                io_size: 4,
                io_flags: 0,
                regs: *r,
                ..Exit::default()
            };
            e.regs.rax = (EXCEPTION | 6) as u64;
            e.regs.rsp = SYS_STACK_TOP - 64;
            e.regs.rdi = 1; // stdout
            e.regs.rsi = 0x40_2000;
            e.regs.rdx = 5; // "hello"
            e
        });
        fake.steps.push_back(|r| {
            let mut e = Exit {
                reason: exit::IO,
                instruction_len: 2,
                port: cell::HYPERCALL_PORT as u16,
                io_size: 4,
                io_flags: 0,
                regs: *r,
                ..Exit::default()
            };
            e.regs.rax = (EXCEPTION | 6) as u64;
            e.regs.rsp = SYS_STACK_TOP - 64;
            e.regs.rdi = 7; // exit status 7
            e
        });

        let cell_ptr: *mut Cell = &mut p.cell;
        let mut cpu = TwoStepCpu {
            inner: fake,
            cell: cell_ptr,
            user_rsp,
        };
        let _ = msg_va;
        let stop = p.run(&mut cpu, &mut host);
        assert_eq!(stop, LinuxStop::Exited(7));
        assert_eq!(host.stdout, b"hello");
        assert_eq!(p.counters.syscalls, 2);
    }
}
