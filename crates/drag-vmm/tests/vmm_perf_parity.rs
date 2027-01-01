// SPDX-License-Identifier: GPL-3.0-only
//! Parity, malicious-guest security, and release performance benchmarks for `drag-vmm`.

use core::hint::black_box;
use drag_vmm::boot;
use drag_vmm::memory::Ram;
use drag_vmm::pic::Pic;
use drag_vmm::pit::{Pit, HZ};
use drag_vmm::policy::{self, msr, MsrStore};
use drag_vmm::uart::Uart;
use drag_vmm::virtio::{
    Blk, MemDisk, QUEUE_MAX, S_IOERR, S_OK, S_UNSUPP, STATUS_NEEDS_RESET, T_FLUSH, T_GET_ID, T_IN,
    T_OUT,
};
use drag_vmm::vmm::{Host, Machine, Note, Stop, Vcpu};
use drag_vmm::x86::{self, Mmio, Op};
use sex_pdx::vm::{self, exit, Exit, Regs, State};
use std::time::Instant;

const Q_DESC: u64 = 0x10000;
const Q_AVAIL: u64 = Q_DESC + 0x2000;
const Q_USED: u64 = Q_DESC + 0x4000;
const DESC_NEXT: u16 = 1;
const DESC_WRITE: u16 = 2;
const DESC_INDIRECT: u16 = 4;

fn synthetic_bzimage() -> Vec<u8> {
    let setup = 3 * 512;
    let mut d = vec![0u8; setup + 64];
    d[0x1F1] = 2;
    d[0x1FE..0x200].copy_from_slice(&0xAA55u16.to_le_bytes());
    d[0x200] = 0xEB;
    d[0x201] = 0x6A;
    d[0x202..0x206].copy_from_slice(b"HdrS");
    d[0x206..0x208].copy_from_slice(&0x020Fu16.to_le_bytes());
    d[0x211] = 1;
    d[0x214..0x218].copy_from_slice(&0x10_0000u32.to_le_bytes());
    d[0x22C..0x230].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    d[0x234] = 1;
    d[0x236..0x238].copy_from_slice(&1u16.to_le_bytes());
    d[0x238..0x23C].copy_from_slice(&2047u32.to_le_bytes());
    d[0x260..0x264].copy_from_slice(&0x20_0000u32.to_le_bytes());
    d
}

fn setup_blk(ram_bytes: usize, sectors: usize, qsize: u16) -> (Blk<MemDisk>, Ram) {
    let mut ram = Ram::new(ram_bytes).unwrap();
    let mut data = vec![0u8; sectors * 512];
    for (i, s) in data.chunks_mut(512).enumerate() {
        for (j, b) in s.iter_mut().enumerate() {
            *b = ((i * 31 + j * 7) & 0xFF) as u8;
        }
    }
    let mut b = Blk::new(MemDisk { data, read_only: false }, 0xD000_0000, 5);
    for (off, v) in [
        (0x70u64, 0u32),
        (0x70, 1),
        (0x70, 3),
        (0x24, 1),
        (0x20, 1),
        (0x70, 11),
        (0x30, 0),
        (0x38, qsize as u32),
        (0x80, Q_DESC as u32),
        (0x90, Q_AVAIL as u32),
        (0xA0, Q_USED as u32),
        (0x44, 1),
        (0x70, 15),
    ] {
        b.write(&mut ram, off, 4, v as u64);
    }
    (b, ram)
}

fn write_desc(ram: &mut Ram, i: u16, addr: u64, len: u32, flags: u16, next: u16) {
    let d = Q_DESC + 16 * i as u64;
    ram.write_u64(d, addr).unwrap();
    ram.write_u32(d + 8, len).unwrap();
    ram.write_u16(d + 12, flags).unwrap();
    ram.write_u16(d + 14, next).unwrap();
}

fn offer_head(ram: &mut Ram, qsize: u16, head: u16) {
    let idx = ram.read_u16(Q_AVAIL + 2).unwrap();
    let slot = (idx as u64) & ((qsize - 1) as u64);
    ram.write_u16(Q_AVAIL + 4 + 2 * slot, head).unwrap();
    ram.write_u16(Q_AVAIL + 2, idx.wrapping_add(1)).unwrap();
}

fn write_hdr(ram: &mut Ram, at: u64, kind: u32, sector: u64) {
    ram.write_u32(at, kind).unwrap();
    ram.write_u32(at + 4, 0).unwrap();
    ram.write_u64(at + 8, sector).unwrap();
}

#[derive(Default)]
struct TestHost {
    now: u64,
    lines: Vec<Vec<u8>>,
    notes: Vec<Note>,
}
impl Host for TestHost {
    fn now_ns(&mut self) -> u64 {
        self.now
    }
    fn tsc(&mut self) -> u64 {
        0x1234_5678
    }
    fn cpuid(&mut self, _: u32, _: u32) -> [u32; 4] {
        [u32::MAX; 4]
    }
    fn console(&mut self, line: &[u8]) {
        self.lines.push(line.to_vec());
    }
    fn note(&mut self, note: Note) {
        self.notes.push(note);
    }
    fn idle(&mut self, _: Option<u64>) -> bool {
        false
    }
}

struct OneShotVcpu {
    state: State,
    exits: Vec<Exit>,
    pos: usize,
    last_regs: Regs,
}
impl OneShotVcpu {
    fn new(state: State, exits: Vec<Exit>) -> Self {
        Self { state, exits, pos: 0, last_regs: state.regs }
    }
}
impl Vcpu for OneShotVcpu {
    fn run(&mut self, exit: &mut Exit, load: bool) -> Result<(), u64> {
        if load {
            self.state.regs = exit.regs;
            self.last_regs = exit.regs;
        }
        if self.pos >= self.exits.len() {
            return Err(99);
        }
        let mut e = self.exits[self.pos];
        self.pos += 1;
        if e.regs == Regs::default() {
            e.regs = self.state.regs;
        }
        self.state.regs = e.regs;
        *exit = e;
        Ok(())
    }
    fn get_state(&mut self, st: &mut State) -> Result<(), u64> {
        *st = self.state;
        Ok(())
    }
    fn set_state(&mut self, st: &State) -> Result<(), u64> {
        self.state = *st;
        Ok(())
    }
    fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> {
        Ok(())
    }
}

#[test]
fn virtio_blk_parity_fast_and_scattered_chains() {
    let (mut blk, mut ram) = setup_blk(4 << 20, 64, 64);

    // 1. Standard 3-descriptor T_IN fast path (4 KiB = 8 sectors).
    write_hdr(&mut ram, 0x20000, T_IN, 5);
    write_desc(&mut ram, 0, 0x20000, 16, DESC_NEXT, 1);
    write_desc(&mut ram, 1, 0x21000, 4096, DESC_NEXT | DESC_WRITE, 2);
    write_desc(&mut ram, 2, 0x22000, 1, DESC_WRITE, 0);
    offer_head(&mut ram, 64, 0);
    assert!(blk.notify(&mut ram));
    assert_eq!(ram.read_u8(0x22000), Ok(S_OK));
    assert_eq!(ram.slice(0x21000, 4096).unwrap(), &blk.disk.data[5 * 512..13 * 512]);
    assert_eq!(ram.read_u32(Q_USED + 8), Ok(4097));

    // 2. Standard 3-descriptor T_OUT fast path (1024 B = 2 sectors).
    write_hdr(&mut ram, 0x20000, T_OUT, 20);
    let pattern: Vec<u8> = (0..1024usize).map(|i| (i.wrapping_mul(13) ^ 0xA5) as u8).collect();
    ram.write(0x23000, &pattern).unwrap();
    write_desc(&mut ram, 3, 0x20000, 16, DESC_NEXT, 4);
    write_desc(&mut ram, 4, 0x23000, 1024, DESC_NEXT, 5);
    write_desc(&mut ram, 5, 0x24000, 1, DESC_WRITE, 0);
    offer_head(&mut ram, 64, 3);
    blk.notify(&mut ram);
    assert_eq!(ram.read_u8(0x24000), Ok(S_OK));
    assert_eq!(&blk.disk.data[20 * 512..22 * 512], &pattern[..]);

    // 3. Deep 18-descriptor scattered chain (spills past 8-slot inline buffer!),
    // with 16-byte header split across 4 descriptors (4B each) and 1024B read across 12
    // descriptors + a zero-length OOB writable segment + 1B status.
    let mut hdr_bytes = [0u8; 16];
    hdr_bytes[0..4].copy_from_slice(&T_IN.to_le_bytes());
    hdr_bytes[8..16].copy_from_slice(&20u64.to_le_bytes());
    for k in 0..4u16 {
        let addr = 0x25000 + k as u64 * 16;
        ram.write(addr, &hdr_bytes[k as usize * 4..(k as usize + 1) * 4]).unwrap();
        write_desc(&mut ram, 10 + k, addr, 4, DESC_NEXT, 11 + k);
    }
    // Zero-length writable descriptor with an OOB address (must be safely skipped!).
    write_desc(&mut ram, 14, 0xFFFF_FFFF_0000, 0, DESC_NEXT | DESC_WRITE, 15);
    // 8 writable segments of 128 bytes each = 1024 bytes.
    for k in 0..8u16 {
        write_desc(&mut ram, 15 + k, 0x26000 + k as u64 * 128, 128, DESC_NEXT | DESC_WRITE, 16 + k);
    }
    write_desc(&mut ram, 23, 0x27000, 1, DESC_WRITE, 0);
    offer_head(&mut ram, 64, 10);
    blk.notify(&mut ram);
    assert_eq!(ram.read_u8(0x27000), Ok(S_OK));
    assert_eq!(ram.slice(0x26000, 1024).unwrap(), &pattern[..]);

    // 4. T_GET_ID with zero-length OOB writable segment before real buffer.
    write_hdr(&mut ram, 0x28000, T_GET_ID, 0);
    write_desc(&mut ram, 30, 0x28000, 16, DESC_NEXT, 31);
    write_desc(&mut ram, 31, 0xFFFF_0000_0000, 0, DESC_NEXT | DESC_WRITE, 32);
    write_desc(&mut ram, 32, 0x28100, 21, DESC_WRITE, 0);
    offer_head(&mut ram, 64, 30);
    blk.notify(&mut ram);
    assert_eq!(ram.slice(0x28100, 15).unwrap(), b"drag-virtio-blk");
    assert_eq!(ram.read_u8(0x28114), Ok(S_OK));

    // 5. T_FLUSH & unsupported opcode.
    write_hdr(&mut ram, 0x28200, T_FLUSH, 0);
    write_desc(&mut ram, 33, 0x28200, 16, DESC_NEXT, 34);
    write_desc(&mut ram, 34, 0x28300, 1, DESC_WRITE, 0);
    offer_head(&mut ram, 64, 33);
    write_hdr(&mut ram, 0x28400, 0xDEAD, 0);
    write_desc(&mut ram, 35, 0x28400, 16, DESC_NEXT, 36);
    write_desc(&mut ram, 36, 0x28500, 1, DESC_WRITE, 0);
    offer_head(&mut ram, 64, 35);
    blk.notify(&mut ram);
    assert_eq!(ram.read_u8(0x28300), Ok(S_OK));
    assert_eq!(ram.read_u8(0x28500), Ok(S_UNSUPP));
}

#[test]
fn malicious_guest_virtio_cycles_overflows_and_oob() {
    // 1. Descriptor cycles: self-loop, 2-cycle, 3-cycle, 16-cycle, indirect, RW order violation.
    let (mut blk, mut ram) = setup_blk(4 << 20, 16, QUEUE_MAX);

    // Self-loop: 0 -> 0
    write_desc(&mut ram, 0, 0x20000, 16, DESC_NEXT, 0);
    offer_head(&mut ram, QUEUE_MAX, 0);

    // 2-cycle: 1 -> 2 -> 1
    write_desc(&mut ram, 1, 0x20000, 16, DESC_NEXT, 2);
    write_desc(&mut ram, 2, 0x21000, 512, DESC_NEXT | DESC_WRITE, 1);
    offer_head(&mut ram, QUEUE_MAX, 1);

    // 16-cycle: 10..25 -> 10
    for k in 10..26u16 {
        let next = if k == 25 { 10 } else { k + 1 };
        write_desc(&mut ram, k, 0x20000, 16, DESC_NEXT, next);
    }
    offer_head(&mut ram, QUEUE_MAX, 10);

    // Readable after writable (virtio 2.7.4.2 violation)
    write_desc(&mut ram, 30, 0x20000, 16, DESC_NEXT, 31);
    write_desc(&mut ram, 31, 0x21000, 512, DESC_NEXT | DESC_WRITE, 32);
    write_desc(&mut ram, 32, 0x22000, 16, DESC_NEXT, 33);
    write_desc(&mut ram, 33, 0x23000, 1, DESC_WRITE, 0);
    offer_head(&mut ram, QUEUE_MAX, 30);

    // Indirect flag rejected
    write_desc(&mut ram, 34, 0x20000, 16, DESC_INDIRECT, 0);
    offer_head(&mut ram, QUEUE_MAX, 34);

    // Status byte GPA overflow: addr = u64::MAX - 2, len = 4 -> addr + len - 1 wraps!
    write_hdr(&mut ram, 0x20000, T_IN, 0);
    write_desc(&mut ram, 35, 0x20000, 16, DESC_NEXT, 36);
    write_desc(&mut ram, 36, u64::MAX - 2, 4, DESC_WRITE, 0);
    offer_head(&mut ram, QUEUE_MAX, 35);

    // T_OUT skip=16 GPA wrap attack: addr = u64::MAX - 3, len = 528.
    // Must NEVER wrap addr + 16 into GPA 12!
    ram.write(0, &[0xCC; 64]).unwrap();
    write_hdr(&mut ram, 0x20000, T_OUT, 0);
    write_desc(&mut ram, 37, 0x20000, 16, DESC_NEXT, 38);
    write_desc(&mut ram, 38, u64::MAX - 3, 528, DESC_NEXT, 39);
    write_desc(&mut ram, 39, 0x24000, 1, DESC_WRITE, 0);
    ram.write_u8(0x24000, 0xEE).unwrap();
    offer_head(&mut ram, QUEUE_MAX, 37);

    // Sector multiplication overflow on 3-desc fast path
    write_hdr(&mut ram, 0x20100, T_IN, u64::MAX);
    write_desc(&mut ram, 40, 0x20100, 16, DESC_NEXT, 41);
    write_desc(&mut ram, 41, 0x25000, 512, DESC_NEXT | DESC_WRITE, 42);
    write_desc(&mut ram, 42, 0x26000, 1, DESC_WRITE, 0);
    ram.write_u8(0x26000, 0xEE).unwrap();
    offer_head(&mut ram, QUEUE_MAX, 40);

    blk.notify(&mut ram);
    assert_eq!(blk.stats.errors, 8, "all 8 hostile requests rejected cleanly");
    assert_eq!(ram.read_u8(0x24000), Ok(S_IOERR));
    assert_eq!(ram.read_u8(0x26000), Ok(S_IOERR));

    // Config-space OOB & u64::MAX offset reads must never panic.
    assert_eq!(blk.read(u64::MAX, 8), 0);
    assert_eq!(blk.read(0x1000, 4), 0);
    assert_eq!(blk.read(0x118, 8), 0);

    // 2. Ring GPA integer overflow (q.avail = u64::MAX - 1, q.used = u64::MAX - 2, q.desc = u64::MAX - 8).
    for (reg_lo, reg_hi, val) in [
        (0x90u64, 0x94u64, u64::MAX - 1),
        (0xA0, 0xA4, u64::MAX - 2),
        (0x80, 0x84, u64::MAX - 8),
    ] {
        let (mut b, mut r) = setup_blk(1 << 20, 4, 8);
        // Set ring address near u64::MAX.
        b.write(&mut r, 0x44, 4, 0);
        b.write(&mut r, reg_lo, 4, (val & 0xFFFF_FFFF) as u64);
        b.write(&mut r, reg_hi, 4, val >> 32);
        b.write(&mut r, 0x44, 4, 1);
        offer_head(&mut r, 8, 0);
        let _ = b.notify(&mut r);
        if reg_lo == 0x80 {
            // desc overflow fails the request cleanly (stats.errors == 1), does not panic.
            assert_eq!(b.stats.errors, 1);
        } else {
            // avail/used ring overflow triggers DEVICE_NEEDS_RESET cleanly.
            assert_ne!(b.read(0x70, 4) as u32 & STATUS_NEEDS_RESET, 0);
        }
    }
}

#[test]
fn x86_page_walk_fetch_and_linear_io_parity_and_security() {
    let mut ram = Ram::new(4 << 20).unwrap();
    boot::load(&mut ram, &synthetic_bzimage(), None, b"").unwrap();
    // Map two adjacent 4 KiB pages at 0x40_0000 -> 0x3000 and 0x40_1000 -> 0x5000.
    ram.write_u64(boot::PD + 2 * 8, 0x2000 | 3).unwrap();
    ram.write_u64(0x2000, 0x3000 | 3).unwrap();
    ram.write_u64(0x2008, 0x5000 | 3).unwrap();
    let mut st = boot::long_mode(0x40_0FFA);
    st.guest_cr3 = boot::GUEST_PML4;

    // Instruction straddling two non-contiguous physical 4 KiB pages: 6 bytes on page 0 + 9 bytes on page 1.
    let expected: [u8; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    ram.write(0x3FFA, &expected[..6]).unwrap();
    ram.write(0x5000, &expected[6..]).unwrap();
    let mut got = [0u8; 15];
    assert_eq!(x86::fetch(&ram, &st, &mut got), 15);
    assert_eq!(got, expected);

    // Partial fetch at RAM end inside a 2 MiB identity page (3 MiB RAM: 0x20_0000..0x40_0000
    // is one 2 MiB huge page, so RIP = 3 MiB - 5 hits RAM end mid-huge-page).
    let mut ram3 = Ram::new(3 << 20).unwrap();
    boot::load(&mut ram3, &synthetic_bzimage(), None, b"").unwrap();
    let mut st3 = boot::long_mode((3 << 20) - 5);
    st3.guest_cr3 = boot::GUEST_PML4;
    ram3.write((3 << 20) - 5, &[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]).unwrap();
    let mut tail = [0u8; 15];
    assert_eq!(x86::fetch(&ram3, &st3, &mut tail), 5);
    assert_eq!(&tail[..5], &[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);

    // Multi-page read_linear and write_linear across discontiguous 4 KiB pages.
    let payload: Vec<u8> = (0..5000).map(|i| (i * 17 + 3) as u8).collect();
    assert!(x86::write_linear(&mut ram, &st, 0x40_0800, &payload).is_some());
    let mut readback = vec![0u8; 5000];
    assert!(x86::read_linear(&ram, &st, 0x40_0800, &mut readback).is_some());
    assert_eq!(readback, payload);

    // Unmapped third page fails read_linear / write_linear cleanly.
    assert!(x86::read_linear(&ram, &st, 0x40_1F00, &mut [0u8; 512]).is_none());
    assert!(x86::write_linear(&mut ram, &st, 0x40_1F00, &[1u8; 512]).is_none());

    // Malformed Mmio { size: 0, sign: true } must never shift-overflow panic.
    let mut regs = Regs { rax: 0x1234, ..Regs::default() };
    let bogus = Mmio { len: 2, size: 0, op: Op::Load { reg: 0, high: false, dest: 4, sign: true } };
    x86::complete_load(&mut regs, &bogus, u64::MAX);
    assert_eq!(regs.rax, 0);
}

#[test]
fn string_io_rep_outsb_and_insw_parity_including_df_and_page_boundary() {
    let mut ram = Ram::new(4 << 20).unwrap();
    boot::load(&mut ram, &synthetic_bzimage(), None, b"").unwrap();
    // Map 0x40_0000 -> 0x3000, leave 0x40_1000 unmapped.
    ram.write_u64(boot::PD + 2 * 8, 0x2000 | 3).unwrap();
    ram.write_u64(0x2000, 0x3000 | 3).unwrap();
    ram.write_u64(0x2008, 0).unwrap();
    ram.write(0x3FF8, b"edge\nabc").unwrap();

    let mut m: Machine<MemDisk> = Machine::new(ram, None);
    let mut st = boot::long_mode(0x10_0200);
    st.guest_cr3 = boot::GUEST_PML4;

    // 1. Forward rep outsb crossing from mapped page into unmapped page: must stop at 8 bytes!
    let mut e1 = Exit {
        reason: exit::IO,
        instruction_len: 2,
        port: 0x3F8,
        io_size: 1,
        io_flags: vm::IO_STRING | vm::IO_REP,
        guest_linear: 0x40_0FF8,
        instruction_info: 2 << 7,
        ..Exit::default()
    };
    e1.regs = st.regs;
    e1.regs.rsi = 0x40_0FF8;
    e1.regs.rcx = 16;

    // 2. Forward rep outsb to 0xE9 debug port.
    m.ram.write(0x3000, b"dbg-line\n").unwrap();
    let mut e2 = Exit {
        reason: exit::IO,
        instruction_len: 2,
        port: 0xE9,
        io_size: 1,
        io_flags: vm::IO_STRING | vm::IO_REP,
        guest_linear: 0x40_0000,
        instruction_info: 2 << 7,
        ..Exit::default()
    };
    e2.regs = st.regs;
    e2.regs.rsi = 0x40_0000;
    e2.regs.rcx = 9;

    // 3. Backward (DF=1) rep insb reading UART RX bytes into 0x40_0103..0x40_0100.
    m.uart.receive(b"WXYZ");
    let mut e3 = Exit {
        reason: exit::IO,
        instruction_len: 2,
        port: 0x3F8,
        io_size: 1,
        io_flags: vm::IO_IN | vm::IO_STRING | vm::IO_REP,
        guest_linear: 0x40_0103,
        instruction_info: 2 << 7,
        ..Exit::default()
    };
    e3.regs = st.regs;
    e3.regs.rflags = 2 | (1 << 10); // DF=1
    e3.regs.rdi = 0x40_0103;
    e3.regs.rcx = 4;

    let mut cpu = OneShotVcpu::new(st, vec![e1, e2, e3]);
    let mut host = TestHost::default();
    let _ = m.run(&mut cpu, &mut host, 10);
    assert_eq!(host.lines, vec![b"edge".to_vec(), b"dbg-line".to_vec()]);
    assert_eq!(m.console_pending(), b"abc");
    // DF=1 wrote W at 0x103, X at 0x102, Y at 0x101, Z at 0x100 => memory is "ZYXW".
    assert_eq!(m.ram.slice(0x3100, 4).unwrap(), b"ZYXW");
    assert_eq!(cpu.last_regs.rcx, 0);
}

#[test]
fn pit_pic_uart_policy_edge_parity() {
    // PIT exact boundary check around 1 kHz tick + huge timestamp 128-bit fallback.
    let mut pit = Pit::new();
    let latch = (HZ + 500) / 1000; // 1193
    pit.write(0x43, 0x34, 0);
    pit.write(0x40, latch as u8, 0);
    pit.write(0x40, (latch >> 8) as u8, 0);
    // Exact boundary: ceil(1193 * 1e9 / 1_193_182) = 999_848 ns.
    assert!(!pit.poll(999_847));
    assert!(pit.poll(999_848));
    assert!(!pit.poll(999_848));
    // Large timestamp > u64::MAX / HZ (~1.54e16 ns): 128-bit fallback path.
    assert!(pit.poll(20_000_000_000_000_000));
    assert!(!pit.poll(20_000_000_000_000_000));

    // UART ring buffer wrap-around stress test.
    let mut uart = Uart::new();
    for round in 0..20u8 {
        let chunk = [round.wrapping_add(b'A'); 300];
        uart.receive(&chunk);
        for _ in 0..300 {
            assert_eq!(uart.read(0), round.wrapping_add(b'A'));
        }
        assert_eq!(uart.read(0), 0);
    }

    // PIC branchless edge + slave cascade + priority parity.
    let mut pic = Pic::new();
    for (p, v) in [
        (0x20, 0x11), (0x21, 0x30), (0x21, 0x04), (0x21, 0x01), (0x21, 0x00),
        (0xA0, 0x11), (0xA1, 0x38), (0xA1, 0x02), (0xA1, 0x01), (0xA1, 0x00),
    ] {
        pic.write(p, v);
    }
    pic.set_irq(11, true);
    pic.set_irq(5, true);
    // Slave cascades on IRQ 2, which beats IRQ 5!
    assert_eq!(pic.acknowledge(), Some(0x38 + 3));
    assert_eq!(pic.pending(), None);
    pic.write(0xA0, 0x20);
    pic.write(0x20, 0x20);
    assert_eq!(pic.acknowledge(), Some(0x35));

    // CPUID policy: WRPKRU=0 invariant (PKU bit 3 of leaf 7 ECX MUST be 0), and hidden
    // leaves must not even invoke the host callback.
    let mut host_calls = 0u32;
    let hv = policy::cpuid(0x4000_0000, 0, |_, _| {
        host_calls += 1;
        [u32::MAX; 4]
    });
    assert_eq!(hv[0], 0x4000_0000);
    assert_eq!(policy::cpuid(0xD, 0, |_, _| { host_calls += 1; [u32::MAX; 4] }), [0; 4]);
    assert_eq!(host_calls, 0, "no host CPUID call for hypervisor/hidden leaves");
    let l7 = policy::cpuid(7, 0, |_, _| [u32::MAX; 4]);
    assert_eq!(l7[2] & (1 << 3), 0, "PKU hidden (WRPKRU=0 invariant)");

    // MsrStore O(1) slots + custom fallback parity.
    let mut store = MsrStore::default();
    assert_eq!(store.read(msr::FEATURE_CONTROL), 1);
    assert_eq!(store.read(msr::MISC_ENABLE), 1);
    assert_eq!(store.read(msr::PAT), 0x0007_0406_0007_0406);
    store.write(msr::LSTAR, 0xFFFF_FFFF_8100_1234);
    store.write(msr::KERNEL_GS_BASE, 0xFFFF_8880_0000_2000);
    for i in 0..32u32 {
        store.write(0x5000 + i, 0xAA00 + i as u64);
    }
    assert_eq!(store.read(msr::LSTAR), 0xFFFF_FFFF_8100_1234);
    assert_eq!(store.read(msr::KERNEL_GS_BASE), 0xFFFF_8880_0000_2000);
    assert_eq!(store.read(0x5000), 0xAA00);
    assert_eq!(store.read(0x500F), 0xAA0F);
    assert_eq!(store.read(0x5010), 0, "fallback capped at 16 custom entries");
}

#[test]
fn malformed_mmio_stops_cleanly() {
    let (blk, mut ram) = setup_blk(4 << 20, 4, 8);
    boot::load(&mut ram, &synthetic_bzimage(), None, b"").unwrap();
    let mut m = Machine::new(ram, Some(blk));
    let st = boot::long_mode(0x10_1000);
    // 15 prefix bytes (0x66) at RIP -> undecodable.
    m.ram.write(0x10_1000, &[0x66; 15]).unwrap();
    let mut e = Exit { reason: exit::EPT_VIOLATION, guest_physical: 0xD000_0000, ..Exit::default() };
    e.regs = st.regs;
    let mut cpu = OneShotVcpu::new(st, vec![e]);
    let stop = m.run(&mut cpu, &mut TestHost::default(), 10);
    assert!(matches!(stop, Stop::Mmio { len: 15, .. }));

    // Fetch-from-MMIO qualification bit 2 set.
    let mut e2 = Exit {
        reason: exit::EPT_VIOLATION,
        guest_physical: 0xD000_0000,
        qualification: 4,
        ..Exit::default()
    };
    e2.regs = st.regs;
    let mut cpu2 = OneShotVcpu::new(st, vec![e2]);
    assert!(matches!(m.run(&mut cpu2, &mut TestHost::default(), 10), Stop::Mmio { .. }));
}

#[test]
fn perf_hot_paths_bench() {
    let scale = if cfg!(debug_assertions) { 100u64 } else { 1u64 };

    fn run_bench<F: FnMut() -> u64>(name: &str, iters: u64, mut f: F) {
        let mut acc = 0u64;
        for _ in 0..(iters / 10).max(1) {
            acc ^= f();
        }
        black_box(acc);
        let t0 = Instant::now();
        let mut sum = 0u64;
        for _ in 0..iters {
            sum = sum.wrapping_add(f());
        }
        let elapsed = t0.elapsed();
        black_box(sum);
        let ns_per = elapsed.as_nanos() as f64 / iters as f64;
        eprintln!("[drag-vmm bench] {name:<30} {iters:>8} iters | {ns_per:>8.2} ns/op");
    }

    // 1. Virtio-blk 3-desc read 512B
    {
        let (mut blk, mut ram) = setup_blk(4 << 20, 256, QUEUE_MAX);
        write_hdr(&mut ram, 0x20000, T_IN, 4);
        write_desc(&mut ram, 0, 0x20000, 16, DESC_NEXT, 1);
        write_desc(&mut ram, 1, 0x21000, 512, DESC_NEXT | DESC_WRITE, 2);
        write_desc(&mut ram, 2, 0x22000, 1, DESC_WRITE, 0);
        let mut avail_idx = 0u16;
        run_bench("virtio_blk_read_512B", 200_000 / scale, || {
            let slot = (avail_idx as u64) & 255;
            ram.write_u16(Q_AVAIL + 4 + 2 * slot, 0).unwrap();
            avail_idx = avail_idx.wrapping_add(1);
            ram.write_u16(Q_AVAIL + 2, avail_idx).unwrap();
            blk.notify(black_box(&mut ram)) as u64
        });
    }

    // 2. Virtio-blk malicious 2-node cycle DoS
    {
        let (mut blk, mut ram) = setup_blk(4 << 20, 16, QUEUE_MAX);
        write_desc(&mut ram, 0, 0x20000, 16, DESC_NEXT, 1);
        write_desc(&mut ram, 1, 0x21000, 16, DESC_NEXT, 0);
        let mut avail_idx = 0u16;
        run_bench("virtio_blk_malicious_cycle", 50_000 / scale, || {
            let slot = (avail_idx as u64) & 255;
            ram.write_u16(Q_AVAIL + 4 + 2 * slot, 0).unwrap();
            avail_idx = avail_idx.wrapping_add(1);
            ram.write_u16(Q_AVAIL + 2, avail_idx).unwrap();
            blk.notify(black_box(&mut ram)) as u64
        });
    }

    // 3. x86::fetch + decode (4-level 4K page)
    {
        let mut ram = Ram::new(4 << 20).unwrap();
        boot::load(&mut ram, &synthetic_bzimage(), None, b"").unwrap();
        ram.write_u64(boot::PD + 2 * 8, 0x2000 | 3).unwrap();
        ram.write_u64(0x2000, 0x3000 | 3).unwrap();
        ram.write(0x3100, &[0xC7, 0x43, 0x70, 1, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]).unwrap();
        let mut st = boot::long_mode(0x40_0100);
        st.guest_cr3 = boot::GUEST_PML4;
        run_bench("x86_fetch_decode_4k", 500_000 / scale, || {
            let mut bytes = [0u8; 15];
            let len = x86::fetch(black_box(&ram), black_box(&st), &mut bytes);
            x86::decode(&bytes[..len], true, true).unwrap().len as u64
        });
    }

    // 4. x86::read_linear 4096B
    {
        let mut ram = Ram::new(4 << 20).unwrap();
        boot::load(&mut ram, &synthetic_bzimage(), None, b"").unwrap();
        ram.write_u64(boot::PD + 2 * 8, 0x2000 | 3).unwrap();
        ram.write_u64(0x2000, 0x3000 | 3).unwrap();
        let mut st = boot::long_mode(0x40_0000);
        st.guest_cr3 = boot::GUEST_PML4;
        let mut buf = [0u8; 4096];
        run_bench("x86_read_linear_4096B", 10_000 / scale, || {
            x86::read_linear(black_box(&ram), black_box(&st), 0x40_0000, black_box(&mut buf)).unwrap();
            buf[0] as u64
        });
    }

    // 5. Pit::poll between ticks
    {
        let mut pit = Pit::new();
        let latch = (HZ + 500) / 1000;
        pit.write(0x43, 0x34, 0);
        pit.write(0x40, latch as u8, 0);
        pit.write(0x40, (latch >> 8) as u8, 0);
        let mut now = 0u64;
        run_bench("pit_poll_between_ticks", 2_000_000 / scale, || {
            now = now.wrapping_add(100);
            pit.poll(black_box(now)) as u64
        });
    }

    // 6. MsrStore read/write
    {
        let mut store = MsrStore::default();
        store.write(msr::DEBUGCTL, 7);
        run_bench("msr_store_read_write", 2_000_000 / scale, || {
            let v = store.read(black_box(msr::DEBUGCTL));
            store.write(msr::KERNEL_GS_BASE, v.wrapping_add(1));
            store.read(msr::PAT)
        });
    }
}
