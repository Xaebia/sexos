// SPDX-License-Identifier: GPL-3.0-only
//! Moonshot #4 L0 probe: sequential snapshot/restore of one pure Program record.
//!
//! One record window. Its only external operation is this syscall plus the slot-0
//! serial record; no capability table entries, inbox, device, clock or random
//! source are used. `run`: worldprobe (as a program record, not an app row).
//! The kernel prints `[worldsnapshot.*]` lines and this program prints the digests.
#![no_std]
#![no_main]

use sex_pdx::world_snapshot as w;

#[repr(C, align(4096))]
struct State([u8; 3 * 4096]);
/// Three 4 KiB BSS pages, aligned per page so each is its own COW unit.
static mut STATE: State = State([0u8; 3 * 4096]);

const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const BRANCHES: u64 = 3;
/// Independent host reference (the same FNV-1a over the initial three pages and
/// after each branch's three writes). A wrong restored page or register must fail.
const EXPECT_INITIAL: u64 = 0x2362_96be_ed08_ea47;
const EXPECT_BRANCH: [u64; 3] = [
    0xb122_d7b1_e412_ab5b,
    0x08d6_deea_f81b_59c6,
    0x3220_bc7a_fab1_343e,
];

fn page() -> *mut u8 {
    unsafe { core::ptr::addr_of_mut!(STATE.0).cast::<u8>() }
}

fn set_u64(off: usize, value: u64) {
    let p = unsafe { page().add(off) };
    for i in 0..8 {
        unsafe {
            core::ptr::write_volatile(p.add(i), (value >> (i * 8)) as u8);
        }
    }
}

/// FNV-1a over all three pages: a check of both the changed and the unchanged bytes.
fn digest() -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..3 * 4096 {
        let b = unsafe { core::ptr::read_volatile(page().add(i)) };
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Every branch writes one u64 in each of the three pages, so all three COW.
fn branch(tag: u64) -> u64 {
    let mut x = SEED ^ tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for p in 0..3u64 {
        x = mix(x ^ p);
        set_u64(p as usize * 4096, x);
    }
    digest()
}

fn fail(what: &str, status: u64) -> ! {
    sex_pdx::serial_record!("[worldprobe.fail] what={} status={:#x}", what, status);
    sex_pdx::task_finish(1)
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    set_u64(0, SEED);
    set_u64(4096, SEED ^ 1);
    set_u64(8192, SEED ^ 2);
    let initial = digest();
    sex_pdx::serial_record!("[worldprobe.init] digest={:#x}", initial);
    if initial != EXPECT_INITIAL {
        fail("initial digest", initial);
    }

    // First return is 0. Each RESTORE rewinds to this same instruction and makes
    // this assignment see the tag the kernel put in the restored rax.
    let tag = unsafe { w::sys_world(w::OP_SNAPSHOT, 0) };
    if w::is_error(tag) {
        fail("snapshot", tag);
    }
    let before = digest();
    sex_pdx::serial_record!(
        "[worldprobe.enter] tag={} digest={:#x} reset={}",
        tag,
        before,
        (before == initial) as u8
    );
    if before != initial {
        fail("state changed across restore", before);
    }

    if tag < BRANCHES {
        let out = branch(tag);
        sex_pdx::serial_record!("[worldprobe.branch] tag={} digest={:#x}", tag, out);
        if out != EXPECT_BRANCH[tag as usize] {
            fail("branch digest", out);
        }
        if tag + 1 < BRANCHES {
            // Normally never returns: the restored SNAPSHOT call returns tag+1.
            let status = unsafe { w::sys_world(w::OP_RESTORE, tag + 1) };
            fail("restore returned", status);
        }
    }

    let status = unsafe { w::sys_world(w::OP_DROP, 0) };
    if w::is_error(status) {
        fail("drop", status);
    }
    let final_digest = digest();
    sex_pdx::serial_record!("[worldprobe.done] digest={:#x}", final_digest);
    if final_digest != EXPECT_BRANCH[2] {
        fail("final digest", final_digest);
    }

    // ---- L1: two persistent leaf worlds over the same record window. ----
    // Restore the initial three pages, then fork. World 0 returns 0 from the
    // fork syscall; world 1 wakes at the same instruction with rax = 1. Each
    // world writes three times (COW), switches to the other world, and checks
    // that its own digest survived the switch while the other world began at
    // the initial digest.
    set_u64(0, SEED);
    set_u64(4096, SEED ^ 1);
    set_u64(8192, SEED ^ 2);
    let l1_initial = digest();
    if l1_initial != EXPECT_INITIAL {
        fail("L1 initial digest", l1_initial);
    }
    sex_pdx::serial_record!("[worldprobe.l1.init] digest={:#x}", l1_initial);

    let world = unsafe { w::sys_world(w::OP_FORK, 0) };
    if w::is_error(world) {
        fail("fork", world);
    }
    if world >= 2 {
        fail("fork returned world", world);
    }
    let start = digest();
    if start != EXPECT_INITIAL {
        fail("fork start state", start);
    }
    sex_pdx::serial_record!(
        "[worldprobe.enter] world={} digest={:#x} reset=1",
        world,
        start
    );

    if world == 0 {
        let out = branch(0);
        sex_pdx::serial_record!("[worldprobe.branch] world=0 digest={:#x}", out);
        if out != EXPECT_BRANCH[0] {
            fail("world 0 branch digest", out);
        }
        let st = unsafe { w::sys_world(w::OP_SWITCH, 1) };
        if w::is_error(st) {
            fail("world 0 switch", st);
        }
        // Resumed only after world 1 has run and switched back. Our three
        // pages must still be world 0's private COW copies.
        let after = digest();
        sex_pdx::serial_record!("[worldprobe.resume] world=0 digest={:#x}", after);
        if after != out {
            fail("world 0 state lost across switch", after);
        }
        // Give world 1 its final run; it commits world 1 and exits.
        let st2 = unsafe { w::sys_world(w::OP_SWITCH, 1) };
        fail("world 0 second switch returned", st2);
    } else {
        // World 1 starts at the fork boundary; world 0's branch writes must not
        // be visible here (start was just checked == EXPECT_INITIAL).
        let out = branch(1);
        sex_pdx::serial_record!("[worldprobe.branch] world=1 digest={:#x}", out);
        if out != EXPECT_BRANCH[1] {
            fail("world 1 branch digest", out);
        }
        let st = unsafe { w::sys_world(w::OP_SWITCH, 0) };
        if w::is_error(st) {
            fail("world 1 switch", st);
        }
        // Resumed after world 0 has run its verification pass; our COW pages
        // must still be world 1's own copies.
        let after = digest();
        sex_pdx::serial_record!("[worldprobe.resume] world=1 digest={:#x}", after);
        if after != out {
            fail("world 1 state lost across switch", after);
        }
        let status = unsafe { w::sys_world(w::OP_DROP, 0) };
        if w::is_error(status) {
            fail("L1 drop", status);
        }
        let done = digest();
        sex_pdx::serial_record!("[worldprobe.l1.done] world=1 digest={:#x}", done);
        if done != EXPECT_BRANCH[1] {
            fail("world 1 final digest", done);
        }
        sex_pdx::task_finish(0)
    }
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[worldprobe.fatal] panic");
    sex_pdx::task_finish(2)
}
