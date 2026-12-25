// SPDX-License-Identifier: GPL-3.0-only
//! Intel RST (IMSM) RAID volumes, read only.
//!
//! When the first NVMe drive carries IMSM metadata, it is a RAID member: its
//! raw sectors belong to a volume (often Windows on RAID 0), so nothing is ever
//! written to it. If every member of a RAID 0 or RAID 1 volume is here (the
//! first drive, and the second at `SLOT_NVME_HOST_2`), the block service serves
//! that volume instead of the raw drive: BLOCK_CAPACITY is the volume's size and
//! BLOCK_READ reads volume sectors, strip by strip, from whichever drive holds
//! them. Writes stay refused in this first version.
//!
//! The second drive is driven by the small controller below: polled, one I/O
//! queue, reads through the same bounce lease as the first drive.

use super::ioq;
use sex_imsm::{Metadata, Volume, SECTOR, TAIL_SECTORS};
use sex_pdx::{serial_println, BLOCK_ERR_BAD_LEN, BLOCK_ERR_NO_DEVICE, BLOCK_CMD_RUN};

#[derive(Clone, Copy, PartialEq, Eq)]
enum State { Plain, Member, Serving }

static mut STATE: State = State::Plain;
static mut VOLUME: Volume = Volume { name: [0; 16], sectors: 0, level: 0, map_state: 0, migrating: false, start: 0,
    per_member: 0, strip: 0, members: 0, order: [0; 8], rebuilding: 0, status: 0 };
/// Which drive (0 = first, 1 = second) holds each member slot.
static mut SLOT_DRIVE: [u8; 8] = [0xFF; 8];
static mut PRESENT: u8 = 0;
static mut SECOND: Controller = Controller::empty();
static mut TAIL: [u8; TAIL_SECTORS * SECTOR] = [0; TAIL_SECTORS * SECTOR];
static mut REFUSALS: u32 = 0;

/// The first drive's raw sectors belong to a RAID volume: never write them.
pub fn writes_refused() -> bool {
    let refused = unsafe { STATE } != State::Plain;
    if refused {
        unsafe {
            if REFUSALS < 8 { serial_println!("[sexdrive.raid.write.refused] reason=raid_member_read_only"); }
            REFUSALS = REFUSALS.saturating_add(1);
        }
    }
    refused
}
pub fn serving() -> bool { unsafe { STATE == State::Serving } }

static mut RAW: bool = false;
/// True while this layer reads the first drive's own sectors.
pub fn raw() -> bool { unsafe { RAW } }
fn first_read(offset: u64, size: u64, dst_va: u64) -> u64 {
    // The member's own sectors, metadata at its end included: past the disk lens too.
    unsafe { RAW = true; super::RAW = true; }
    let status = super::nvme_read_into_mapped_va(offset, size, dst_va, 0);
    unsafe { RAW = false; super::RAW = false; }
    status
}
pub fn sectors() -> u64 { unsafe { VOLUME.sectors } }

fn read_tail(sectors: u64, read: impl Fn(u64, u64, u64) -> u64) -> Option<Metadata> {
    if sectors < TAIL_SECTORS as u64 { return None; }
    let tail = unsafe { &mut *core::ptr::addr_of_mut!(TAIL) };
    let first = sectors - TAIL_SECTORS as u64;
    let status = read(first * SECTOR as u64, tail.len() as u64, tail.as_mut_ptr() as u64);
    if status != 0 {
        serial_println!("[sexdrive.raid.tail.err] status={} lba={}", status, first);
        return None;
    }
    match sex_imsm::from_tail(tail) {
        Ok(m) => Some(m),
        Err(sex_imsm::Error::NotMember) => None,
        Err(e) => {
            // Signature present but unreadable: still somebody's RAID member.
            serial_println!("[sexdrive.raid.metadata.err] error={:?}", e);
            unsafe { STATE = State::Member; }
            None
        }
    }
}

fn text(bytes: &[u8]) -> &str { core::str::from_utf8(bytes).unwrap_or("?") }

/// After the first drive is ready: is it an Intel RAID member, and can the
/// whole volume be read? Returns true when it is a member (raw writes and the
/// write self-tests must not run).
pub fn probe(first_sectors: u64, first_serial: &[u8; 20]) -> bool {
    let Some(meta) = read_tail(first_sectors, |o, s, d| first_read(o, s, d)) else {
        if unsafe { STATE } == State::Member { return true; }
        serial_println!("[sexdrive.raid.none] imsm=0");
        return false;
    };
    unsafe { STATE = State::Member; }
    let version = text(&meta.version);
    serial_println!("[sexdrive.raid.member] imsm=1 version={} family={:#010x} generation={} disks={} volumes={} serial={}",
        version, meta.family, meta.generation, meta.disk_count, meta.volume_count, text(trim(first_serial)));
    for (i, d) in meta.disks().iter().enumerate() {
        serial_println!("[sexdrive.raid.disk] index={} serial={} sectors={} status={:#x}", i, text(d.serial()), d.sectors, d.status);
    }
    for v in meta.volumes() {
        serial_println!("[sexdrive.raid.volume] name={} level={} sectors={} strip_sectors={} members={} start={} map_state={} migrating={}",
            text(v.name()), v.level, v.sectors, v.strip, v.members, v.start, v.map_state, v.migrating as u8);
    }
    let Some(first) = meta.disk_for_serial(first_serial) else {
        serial_println!("[sexdrive.raid.serve] ok=0 reason=first_drive_not_in_disk_table");
        return true;
    };

    let mut drives = [None; 2];
    drives[0] = Some(first);
    let second = unsafe { &mut *core::ptr::addr_of_mut!(SECOND) };
    if second.init(sex_pdx::SLOT_NVME_HOST_2) {
        match read_tail(second.sectors, |o, s, d| second_read(o, s, d)) {
            Some(other) if other.same_set(&meta) => {
                drives[1] = other.disk_for_serial(&second.serial);
                serial_println!("[sexdrive.raid.second] same_set=1 disk={} serial={}",
                    drives[1].map(|d| d as i32).unwrap_or(-1), text(trim(&second.serial)));
            }
            Some(other) => serial_println!("[sexdrive.raid.second] same_set=0 family={:#010x}", other.family),
            None => serial_println!("[sexdrive.raid.second] imsm=0"),
        }
    }

    for v in meta.volumes() {
        let mut present = 0u8;
        let mut slot_drive = [0xFFu8; 8];
        for (drive, disk) in drives.iter().enumerate() {
            let Some(disk) = *disk else { continue };
            if meta.disks[disk].failed() { continue; }
            if let Some(slot) = v.slot_of(disk) { present |= 1 << slot; slot_drive[slot as usize] = drive as u8; }
        }
        match v.readable(present) {
            Ok(()) => {
                unsafe { VOLUME = *v; SLOT_DRIVE = slot_drive; PRESENT = present; STATE = State::Serving; }
                serial_println!("[sexdrive.raid.serve] ok=1 name={} level={} sectors={} present={:#b} writes=0",
                    text(v.name()), v.level, v.sectors, present);
                report_partition_table();
                return true;
            }
            Err(why) => serial_println!("[sexdrive.raid.serve] ok=0 name={} reason={:?} present={:#b}", text(v.name()), why, present),
        }
    }
    true
}

fn trim(serial: &[u8; 20]) -> &[u8] {
    let s = serial.iter().position(|&b| b > 0x20).unwrap_or(20);
    let e = serial.iter().rposition(|&b| b > 0x20).map(|e| e + 1).unwrap_or(s);
    &serial[s..e.max(s)]
}

/// Read volume sectors into `dst_va`, strip by strip.
pub fn read(offset: u64, size: u64, dst_va: u64) -> u64 {
    let sector = SECTOR as u64;
    if size == 0 || size > BLOCK_CMD_RUN || offset % sector != 0 || size % sector != 0 || dst_va == 0 || dst_va == u64::MAX {
        return BLOCK_ERR_BAD_LEN;
    }
    let (volume, present, slot_drive) = unsafe { (VOLUME, PRESENT, SLOT_DRIVE) };
    let (mut lba, mut left, mut at) = (offset / sector, size / sector, dst_va);
    while left > 0 {
        let Some(e) = volume.map(lba, left, present) else { return BLOCK_ERR_BAD_LEN; };
        let bytes = e.sectors * sector;
        let status = match slot_drive[e.member as usize] {
            0 => first_read(e.lba * sector, bytes, at),
            1 => second_read(e.lba * sector, bytes, at),
            _ => BLOCK_ERR_NO_DEVICE,
        };
        if status != 0 {
            serial_println!("[sexdrive.raid.read.err] lba={} member={} member_lba={} sectors={} status={}", lba, e.member, e.lba, e.sectors, status);
            return status;
        }
        lba += e.sectors; left -= e.sectors; at += bytes;
    }
    0
}

fn second_read(offset: u64, size: u64, dst_va: u64) -> u64 {
    unsafe { (*core::ptr::addr_of_mut!(SECOND)).read(offset, size, dst_va) }
}

/// Set when the second drive stopped answering and a controller reset did not help, or
/// helped too often: it is left alone from then on, so it can't hold up the first drive's
/// requests again.
static mut SECOND_STUCK: bool = false;
/// Resets after a command that never ended, since the last read that worked.
static mut SECOND_RESETS: u32 = 0;
const MOST_RESETS: u32 = 3;
/// How long a command of the second drive may take, in ticks (ms). The first drive's
/// requests wait behind it, so this is far less than the 30 s of the first drive.
const SECOND_TICKS: u64 = 5_000;

/// `BLOCK_SECOND`: the second drive when it is no part of a RAID volume. [`Controller`]
/// has no write command, so nothing can change what is on it.
pub fn second_drive(bring_up: bool) -> u64 {
    if unsafe { STATE != State::Plain || SECOND_STUCK } || sex_pdx::memory_region_info(sex_pdx::SLOT_NVME_HOST_2).is_err() { return 0; }
    if !bring_up { return 1; }
    let second = unsafe { &mut *core::ptr::addr_of_mut!(SECOND) };
    if !second.ready {
        let (start, first_time) = (sex_pdx::get_ticks(), second.sectors == 0);
        if !second.init(sex_pdx::SLOT_NVME_HOST_2) { return 0; }
        serial_println!("[sexdrive.nvme2.up] ms={}", sex_pdx::get_ticks().saturating_sub(start));
        if first_time { report_partitions("nvme2", second.sectors, second_read); }
    }
    second.sectors
}

/// `BLOCK_SECOND_READ`. After sleep the drive has forgotten its queues: it is brought up
/// again by the first read.
pub fn second_drive_read(offset: u64, size: u64, dst_va: u64) -> u64 {
    let sectors = second_drive(true);
    if offset.checked_add(size).is_none_or(|end| end > sectors * SECTOR as u64) { return BLOCK_ERR_NO_DEVICE; }
    let mut at = 0;
    while at < size {
        let len = (size - at).min(BLOCK_CMD_RUN);
        let status = again_after_reset(|| second_read(offset + at, len, dst_va + at));
        if status != 0 { return status; }
        at += len;
    }
    0
}

/// `read`, and once more if the drive stopped answering during it and could be reset:
/// nothing the first try asked for is still on its way then.
fn again_after_reset(read: impl Fn() -> u64) -> u64 {
    let before = unsafe { SECOND_RESETS };
    let mut status = read();
    if status != 0 && unsafe { SECOND_RESETS } != before && second_drive(true) != 0 { status = read(); }
    if status == 0 { unsafe { SECOND_RESETS = 0; } }
    status
}

/// `BLOCK_SECOND_READ_RUNS`: straight into the program memory Files lent to this
/// driver's devices at `address`.
pub fn second_drive_read_runs(runs: usize, place: &dyn Fn(usize) -> (u64, u64), size: u64, address: u64) -> u64 {
    let bytes = second_drive(true) * SECTOR as u64;
    if (0..runs).any(|i| place(i).0 + place(i).1 > bytes) { return BLOCK_ERR_NO_DEVICE; }
    again_after_reset(|| unsafe { (*core::ptr::addr_of_mut!(SECOND)).read_runs(runs, place, size, address) })
}

/// Power is going: the drive hears it (CC.SHN), so it doesn't count an unsafe shutdown.
pub fn second_shutdown() {
    let second = unsafe { &*core::ptr::addr_of!(SECOND) };
    if second.ready { second.w32(0x14, second.r32(0x14) & !(3 << 14) | 1 << 14); }
}

/// The machine sleeps or woke.
pub fn second_asleep() { if unsafe { STATE } == State::Plain { unsafe { (*core::ptr::addr_of_mut!(SECOND)).ready = false; } } }

/// Evidence for a bare-metal log: what is on the volume. Reads the first
/// 16 KiB (the MBR, the GPT header and the first 120 entries) and the backup
/// GPT header in the volume's last sector, so both ends of the mapping are used.
fn report_partition_table() { report_partitions("raid", sectors(), read); }
fn report_partitions(of: &str, sectors: u64, read: fn(u64, u64, u64) -> u64) {
    const BYTES: usize = 16 * 1024;
    static mut BUF: [u8; BYTES] = [0; BYTES];
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(BUF) };
    if read(0, BYTES as u64, buf.as_mut_ptr() as u64) != 0 { return; }
    let mbr = buf[510] == 0x55 && buf[511] == 0xAA;
    let gpt = &buf[512..520] == b"EFI PART";
    let mut entries = 0u32;
    if gpt {
        let start = u64::from_le_bytes(buf[512 + 72..512 + 80].try_into().unwrap());
        let count = u32::from_le_bytes(buf[512 + 80..512 + 84].try_into().unwrap());
        let size = u32::from_le_bytes(buf[512 + 84..512 + 88].try_into().unwrap()) as usize;
        if start == 2 && size >= 128 && size <= 512 {
            let room = (BYTES - 1024) / size;
            for i in 0..(count as usize).min(room) {
                let e = &buf[1024 + i * size..1024 + (i + 1) * size];
                if e[..16].iter().all(|&b| b == 0) { continue; }
                entries += 1;
                let mut name = [0u8; 36];
                for (k, c) in e[56..128].chunks_exact(2).enumerate() {
                    name[k] = match (c[0], c[1]) { (0, 0) => 0, (b, 0) if b.is_ascii_graphic() || b == b' ' => b, _ => b'?' };
                }
                let n = name.iter().position(|&b| b == 0).unwrap_or(36);
                let first = u64::from_le_bytes(e[32..40].try_into().unwrap());
                let last = u64::from_le_bytes(e[40..48].try_into().unwrap());
                serial_println!("[sexdrive.{}.partition] index={} first_lba={} sectors={} name={}", of, i, first, (last + 1).saturating_sub(first), text(&name[..n]));
            }
        }
    }
    let mut backup = false;
    let last = sectors.saturating_sub(1);
    if gpt && read(last * SECTOR as u64, SECTOR as u64, buf.as_mut_ptr() as u64) == 0 {
        backup = &buf[..8] == b"EFI PART" && u64::from_le_bytes(buf[24..32].try_into().unwrap()) == last;
    }
    serial_println!("[sexdrive.{}.volume.read] ok=1 mbr_signature={} gpt={} partitions={} backup_gpt_at_end={}", of, mbr as u8, gpt as u8, entries, backup as u8);
}

// ── The second drive ───────────────────────────────────────────────────────

const Q: u32 = 32;
/// Commands of one `read_runs` in flight, and the bytes of each one's PRP list: all of
/// them in one page. 255 entries would take 1 MiB commands; the lists stop at 128 KiB.
const LISTS: usize = 16;
const LIST_BYTES: u64 = super::PAGE_SIZE / LISTS as u64;
const _: () = assert!(BLOCK_CMD_RUN / super::PAGE_SIZE * 8 <= LIST_BYTES && LISTS < Q as usize);
const CID_BASE: u16 = 0x8000;

/// Where the time of bounced reads goes, in TSC cycles: waiting for the drive (and how many
/// turns), copying out, and `away`, from one read's end to the next one's start (Files, the
/// program and the messages between them; a longer pause than 2^25 cycles isn't counted).
struct Short { reads: u64, bytes: u64, wait: u64, turns: u64, copy: u64, away: u64, ended: u64 }

pub struct Controller {
    regs: u64, stride: u64, ready: bool,
    asq: (u64, u64), acq: (u64, u64), sq: (u64, u64), cq: (u64, u64), id: (u64, u64),
    /// PRP lists of `read_runs`.
    lists: (u64, u64),
    a_tail: u32, a_head: u32, a_phase: u32,
    tail: u32, head: u32, phase: u32, cid: u16,
    /// Most bytes one command may move (the drive's MDTS, at most BLOCK_CMD_RUN).
    run: u64,
    pub sectors: u64,
    /// Direct reads so far: how many, bytes, TSC cycles.
    direct: (u64, u64, u64),
    short: Short,
    pub serial: [u8; 20],
}

fn page() -> Option<(u64, u64)> {
    let phys = super::reserve_dma_phys(super::PAGE_SIZE);
    let va = super::own_dma_virtual(phys, super::PAGE_SIZE);
    if phys == 0 || va == 0 || va == u64::MAX { return None; }
    unsafe { core::ptr::write_bytes(va as *mut u8, 0, super::PAGE_SIZE as usize); }
    Some((va, phys))
}

impl Controller {
    const fn empty() -> Self {
        Controller { regs: 0, stride: 4, ready: false, asq: (0, 0), acq: (0, 0), sq: (0, 0), cq: (0, 0), id: (0, 0), lists: (0, 0),
            a_tail: 0, a_head: 0, a_phase: 1, tail: 0, head: 0, phase: 1, cid: CID_BASE, run: BLOCK_CMD_RUN, sectors: 0, direct: (0, 0, 0), short: Short { reads: 0, bytes: 0, wait: 0, turns: 0, copy: 0, away: 0, ended: 0 }, serial: [0; 20] }
    }
    fn r32(&self, at: u64) -> u32 { unsafe { core::ptr::read_volatile((self.regs + at) as *const u32) } }
    fn w32(&self, at: u64, v: u32) { unsafe { core::ptr::write_volatile((self.regs + at) as *mut u32, v) } }
    fn w64(&self, at: u64, v: u64) { self.w32(at, v as u32); self.w32(at + 4, (v >> 32) as u32); }

    fn wait_ready(&self, want: bool, ticks: u64) -> bool {
        let start = sex_pdx::get_ticks();
        loop {
            let csts = self.r32(0x1C);
            if want && csts & 2 != 0 { return false; } // fatal status; disabling is what clears it
            if (csts & 1 != 0) == want { return true; }
            if sex_pdx::get_ticks().saturating_sub(start) > ticks { return false; }
            sex_pdx::sys_yield();
        }
    }

    /// A command ran out its time. Says what the drive looks like, then stops the
    /// controller: true when it did stop, so nothing it was asked for still moves.
    fn stopped(&mut self, what: &str, in_flight: usize) -> bool {
        self.ready = false;
        let (csts, seen) = (self.r32(0x1C), unsafe { core::ptr::read_volatile((self.cq.0 + self.head as u64 * 16 + 12) as *const u32) });
        // All ones: the link to the drive is gone.
        if csts != u32::MAX { self.w32(0x14, self.r32(0x14) & !1); }
        let timeout = (self.r32(0) >> 24).max(1) as u64 * 500 + 500;
        let stopped = csts != u32::MAX && self.wait_ready(false, timeout);
        unsafe {
            SECOND_RESETS += 1;
            SECOND_STUCK = !stopped || SECOND_RESETS > MOST_RESETS;
            serial_println!("[sexdrive.nvme2.{}.err] reason=timeout in_flight={} csts={:#x} tail={} head={} phase={} seen={:#x} stopped={} resets={}",
                what, in_flight, csts, self.tail, self.head, self.phase, seen, stopped as u8, SECOND_RESETS);
        }
        stopped
    }

    /// Bring up the controller leased at `slot`: reset, admin queue, identify,
    /// one I/O queue pair. False (and logged) on any failure.
    pub fn init(&mut self, slot: u64) -> bool {
        let bytes = match sex_pdx::memory_region_info(slot) {
            Ok(info) if info.length >= 0x2000 => info.length,
            _ => { serial_println!("[sexdrive.nvme2.absent] slot={}", slot); return false; }
        };
        let va: u64;
        unsafe {
            core::arch::asm!("syscall", in("rax") 43u64, in("rdi") slot, in("rsi") 0u64, in("rdx") bytes,
                lateout("rax") va, out("rcx") _, out("r11") _);
        }
        if va == 0 || va == u64::MAX { serial_println!("[sexdrive.nvme2.err] reason=bar_map"); return false; }
        self.regs = va;
        let cap = self.r32(0) as u64 | (self.r32(4) as u64) << 32;
        self.stride = 4 << ((cap >> 32) & 0xF);
        if let Err(reason) = super::identify::capabilities(cap) { serial_println!("[sexdrive.nvme2.err] reason={} cap={:#x}", reason, cap); return false; }
        if 0x1000 + 4 * self.stride > bytes { serial_println!("[sexdrive.nvme2.err] reason=doorbells_outside_bar"); return false; }
        // CAP.TO is in 500 ms units; clock ticks are milliseconds.
        let timeout = (((cap >> 24) & 0xFF).max(1)) * 500 + 500;
        if (cap & 0xFFFF) + 1 < Q as u64 { serial_println!("[sexdrive.nvme2.err] reason=queue_too_small mqes={}", cap & 0xFFFF); return false; }
        self.w32(0x0C, u32::MAX); // mask pin interrupts: this driver polls
        if self.r32(0x14) & 1 != 0 { self.w32(0x14, self.r32(0x14) & !1); }
        if !self.wait_ready(false, timeout) { serial_println!("[sexdrive.nvme2.err] reason=disable_timeout"); return false; }
        // A drive that comes back after sleep gets the pages it had, cleared.
        for p in [&mut self.asq, &mut self.acq, &mut self.sq, &mut self.cq, &mut self.id, &mut self.lists] {
            if p.0 != 0 { unsafe { core::ptr::write_bytes(p.0 as *mut u8, 0, super::PAGE_SIZE as usize); } continue; }
            let Some(new) = page() else { serial_println!("[sexdrive.nvme2.err] reason=dma_pages"); return false; };
            *p = new;
        }
        let (asq, acq, sq, cq, id) = (self.asq, self.acq, self.sq, self.cq, self.id);
        (self.a_tail, self.a_head, self.a_phase, self.tail, self.head, self.phase) = (0, 0, 1, 0, 0, 1);
        self.w32(0x24, (Q - 1) << 16 | (Q - 1));
        self.w64(0x28, asq.1);
        self.w64(0x30, acq.1);
        self.w32(0x14, 0x0046_0001); // IOCQES 16 B, IOSQES 64 B, 4 KiB pages, NVM command set, enable
        if !self.wait_ready(true, timeout) { serial_println!("[sexdrive.nvme2.err] reason=enable_timeout csts={:#x}", self.r32(0x1C)); return false; }

        if self.admin([0x06, 0, 0, 0, 0, 0, id.1 as u32, (id.1 >> 32) as u32, 0, 0, 1, 0, 0, 0, 0, 0]) != Some(0) {
            serial_println!("[sexdrive.nvme2.err] reason=identify_controller"); return false;
        }
        for i in 0..20 { self.serial[i] = unsafe { core::ptr::read_volatile((id.0 + 4 + i as u64) as *const u8) }; }
        let page = unsafe { core::slice::from_raw_parts(id.0 as *const u8, super::PAGE_SIZE as usize) };
        if let Some(drive) = super::identify::controller(page) {
            self.run = super::identify::max_transfer(drive.mdts, BLOCK_CMD_RUN);
            let mut model = [0u8; 40];
            let m = super::identify::text(&drive.model, &mut model);
            serial_println!("[sexdrive.nvme2.drive] vendor={:04x} model=\"{}\" mdts={} max_transfer_kib={}",
                drive.vendor, core::str::from_utf8(&model[..m]).unwrap_or("?"), drive.mdts, self.run / 1024);
        }
        if self.admin([0x06, 1, 0, 0, 0, 0, id.1 as u32, (id.1 >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0]) != Some(0) {
            serial_println!("[sexdrive.nvme2.err] reason=identify_namespace"); return false;
        }
        let page = unsafe { core::slice::from_raw_parts(id.0 as *const u8, super::PAGE_SIZE as usize) };
        let size = match super::identify::namespace(page) {
            Ok(sectors) => sectors,
            Err(r) => {
                serial_println!("[sexdrive.nvme2.err] reason={} lba_bytes={} metadata_bytes={} fix={}", r.reason, r.lba_bytes, r.metadata_bytes, r.fix);
                return false;
            }
        };
        self.sectors = size;
        if self.admin([0x05, 0, 0, 0, 0, 0, cq.1 as u32, (cq.1 >> 32) as u32, 0, 0, (Q - 1) << 16 | 1, 1, 0, 0, 0, 0]) != Some(0)
            || self.admin([0x01, 0, 0, 0, 0, 0, sq.1 as u32, (sq.1 >> 32) as u32, 0, 0, (Q - 1) << 16 | 1, 1 << 16 | 1, 0, 0, 0, 0]) != Some(0) {
            serial_println!("[sexdrive.nvme2.err] reason=io_queue"); return false;
        }
        self.ready = true;
        serial_println!("[sexdrive.nvme2.ready] slot={} sectors={} stride={} serial={}", slot, size, self.stride, text(trim(&self.serial)));
        true
    }

    /// One admin command; Some(status) once it completes.
    fn admin(&mut self, mut cmd: [u32; 16]) -> Option<u32> {
        let cid = self.cid; self.cid = self.cid.wrapping_add(1) | CID_BASE;
        cmd[0] |= (cid as u32) << 16;
        let sqe = (self.asq.0 + self.a_tail as u64 * 64) as *mut u32;
        for (i, w) in cmd.iter().enumerate() { unsafe { core::ptr::write_volatile(sqe.add(i), *w); } }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        self.a_tail = (self.a_tail + 1) % Q;
        self.w32(0x1000, self.a_tail);
        let wait = super::nvme_wait(self.acq.0, self.a_head, cid, self.a_phase, false);
        let Ok(done) = wait.result else { unsafe { SECOND_STUCK = true; } return None; };
        self.a_head = (self.a_head + 1) % Q;
        if self.a_head == 0 { self.a_phase ^= 1; }
        self.w32(0x1000 + self.stride, self.a_head);
        Some((done.dw3 >> 17) & 0x7FFF)
    }

    /// Writes one read command into the queue; the doorbell is the caller's.
    fn queue_read(&mut self, cid: u16, lba: u64, sectors: u64, prp1: u64, prp2: u64) {
        let cmd = [0x02 | (cid as u32) << 16, 1, 0, 0, 0, 0, prp1 as u32, (prp1 >> 32) as u32, prp2 as u32, (prp2 >> 32) as u32,
            lba as u32, (lba >> 32) as u32, (sectors - 1) as u32, 0, 0, 0];
        let sqe = (self.sq.0 + self.tail as u64 * 64) as *mut u32;
        for (i, w) in cmd.iter().enumerate() { unsafe { core::ptr::write_volatile(sqe.add(i), *w); } }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        self.tail = (self.tail + 1) % Q;
    }

    /// `runs` of device bytes one after another to device address `to`, with up to `LISTS`
    /// commands in flight. `to` is program memory lent through the IOMMU: when a command
    /// never ends and the controller can't be stopped, Files takes the loan back and what
    /// the drive still writes goes nowhere. The PRP lists are not used again after that.
    fn read_runs(&mut self, runs: usize, place: &dyn Fn(usize) -> (u64, u64), size: u64, to: u64) -> u64 {
        if !self.ready { return BLOCK_ERR_NO_DEVICE; }
        let sector = SECTOR as u64;
        let began = unsafe { core::arch::x86_64::_rdtsc() };
        let mut batch = ioq::Batch::new(ioq::Ring::idle(Q, self.tail, self.head, self.phase), ioq::run_pieces(runs, place, self.run), LISTS);
        let mut cursor = ioq::Cursor::new();
        while !batch.finished() {
            let rung = self.tail;
            while let Some((_, slot)) = batch.next_submit() {
                let list = sex_pdx::dma_pool::DmaBuffer { virtual_address: self.lists.0 + slot as u64 * LIST_BYTES,
                    physical_address: self.lists.1 + slot as u64 * LIST_BYTES, length: LIST_BYTES };
                let next = cursor.next(runs, place, self.run).filter(|p| p.1 + p.2 <= size);
                let Some((device, at, len, prp2)) = next.and_then(|(d, at, len)| Some((d, at, len, super::prp2_in_slot(&list, to + at, len)?))) else {
                    batch.stop(); break;
                };
                let cid = self.cid; self.cid = self.cid.wrapping_add(1) | CID_BASE;
                self.queue_read(cid, device / sector, len / sector, to + at, prp2);
                batch.submitted(slot, cid);
            }
            // Only for new commands: writing the tail the drive already has is an invalid
            // doorbell write (NVMe 2.0, "Invalid Doorbell Write Value").
            if self.tail != rung { self.w32(0x1000 + 2 * self.stride, self.tail); }
            if batch.finished() { break; }
            let wait = super::nvme_wait_any(self.cq.0, batch.ring.cq_head, 0, |cid| batch.accepts(cid), batch.ring.phase, false, SECOND_TICKS);
            let Ok(done) = wait.result else {
                self.stopped("runs", batch.flight.len());
                return BLOCK_ERR_NO_DEVICE;
            };
            let _ = batch.complete(done.dw2, done.dw3);
            (self.head, self.phase) = (batch.ring.cq_head, batch.ring.phase);
            self.w32(0x1000 + 3 * self.stride, self.head);
        }
        if !batch.succeeded() {
            serial_println!("[sexdrive.nvme2.runs.err] reason=status first={:x?} errors={}", batch.first_error(), batch.errors());
            return BLOCK_ERR_NO_DEVICE;
        }
        self.direct.0 += 1;
        self.direct.1 += size;
        self.direct.2 += unsafe { core::arch::x86_64::_rdtsc() } - began;
        if self.direct.0.is_power_of_two() {
            sex_pdx::serial_record!("[sexdrive.nvme2.direct] reads={} total_mib={} total_mcycles={} runs={} commands={} in_flight_max={}",
                self.direct.0, self.direct.1 >> 20, self.direct.2 >> 20, runs, batch.submitted_pieces(), batch.most_in_flight);
        }
        0
    }

    pub fn read(&mut self, offset: u64, size: u64, dst_va: u64) -> u64 {
        let sector = SECTOR as u64;
        if !self.ready { return BLOCK_ERR_NO_DEVICE; }
        if size == 0 || size > BLOCK_CMD_RUN || offset % sector != 0 || size % sector != 0 { return BLOCK_ERR_BAD_LEN; }
        // More than this drive takes in one command: one command per piece.
        if size > self.run {
            let mut at = 0;
            while at < size {
                let len = (size - at).min(self.run);
                let status = self.read(offset + at, len, dst_va + at);
                if status != 0 { return status; }
                at += len;
            }
            return 0;
        }
        let cid = self.cid; self.cid = self.cid.wrapping_add(1) | CID_BASE;
        let now = || unsafe { core::arch::x86_64::_rdtsc() };
        let began = now();
        let Some(mut transfer) = super::prepare_bounce(false, cid) else { return BLOCK_ERR_NO_DEVICE };
        if transfer.buffer.length < size { return BLOCK_ERR_NO_DEVICE; }
        let Some(prp2) = super::prp2_for(&transfer.buffer, size) else { return BLOCK_ERR_BAD_LEN };
        let (phys, va) = (transfer.buffer.physical_address, transfer.buffer.virtual_address);
        let lba = offset / sector;
        self.queue_read(cid, lba, size / sector, phys, prp2);
        if transfer.submit().is_err() { return BLOCK_ERR_NO_DEVICE; }
        self.w32(0x1000 + 2 * self.stride, self.tail);
        let wait = super::nvme_wait_any(self.cq.0, self.head, cid, |seen| seen == cid, self.phase, false, SECOND_TICKS);
        let Ok(done) = wait.result else {
            // A stopped controller is done with the buffer, as after a completion. Without
            // that the buffer is lost, and the first drive's queue with it.
            if self.stopped("read", 1) { let _ = transfer.complete(cid, self.phase, self.phase); }
            return BLOCK_ERR_NO_DEVICE;
        };
        if transfer.complete((done.dw3 & 0xFFFF) as u16, (done.dw3 >> 16) & 1, self.phase).is_err() { return BLOCK_ERR_NO_DEVICE; }
        self.head = (self.head + 1) % Q;
        if self.head == 0 { self.phase ^= 1; }
        self.w32(0x1000 + 3 * self.stride, self.head);
        let status = (done.dw3 >> 17) & 0x7FFF;
        if status != 0 {
            serial_println!("[sexdrive.nvme2.read.err] reason=status status={:#x} lba={}", status, lba);
            return BLOCK_ERR_NO_DEVICE;
        }
        let copying = now();
        unsafe { core::ptr::copy_nonoverlapping(va as *const u8, dst_va as *mut u8, size as usize); }
        let ended = now();
        let s = &mut self.short;
        let away = began.saturating_sub(s.ended);
        *s = Short { reads: s.reads + 1, bytes: s.bytes + size, wait: s.wait + copying.saturating_sub(began), turns: s.turns + wait.turns as u64,
            copy: s.copy + ended.saturating_sub(copying), away: s.away + if away < 1 << 25 { away } else { 0 }, ended };
        if s.reads.is_power_of_two() {
            sex_pdx::serial_record!("[sexdrive.nvme2.short] reads={} total_kib={} wait_kcycles={} turns={} copy_kcycles={} away_kcycles={}",
                s.reads, s.bytes >> 10, s.wait >> 10, s.turns, s.copy >> 10, s.away >> 10);
        }
        0
    }
}
