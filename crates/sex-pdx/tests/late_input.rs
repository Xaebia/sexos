// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use core::sync::atomic::AtomicU32;
use sex_pdx::late_input::*;

fn page() -> Page { unsafe { core::mem::zeroed() } }

#[test]
fn sums_run_on_across_the_ring_and_a_restarted_writer() {
    let mut p = page();
    unsafe { own(&mut p, 7) };
    assert_eq!(unsafe { newest(&p) }, None);
    for n in 1..=200u32 {
        unsafe { write(&mut p, (2, -1, (n % 50 == 0) as i32), n & 7, at(-3, 9), 1000 + n as u64) };
        unsafe { own(&mut p, 7) };
        let s = unsafe { newest(&p) }.unwrap();
        assert_eq!((s.seq, s.dx, s.dy, s.wheel), (n, 2 * n as i32, -(n as i32), (n / 50) as i32));
        assert_eq!((s.buttons, s.at, s.tsc), (n & 7, 0x0009_FFFD, 1000 + n as u64));
    }
    assert_eq!((p.magic, p.version), (MAGIC, VERSION));
}
#[test]
fn counts_wrap_and_zero_stays_free() {
    let mut p = page();
    p.head = AtomicU32::new(u32::MAX);
    p.samples[slot(u32::MAX)] = Sample { seq: u32::MAX, dx: i32::MAX, ..Sample::default() };
    unsafe { write(&mut p, (1, 0, 0), 0, 0, 5) };
    let s = unsafe { newest(&p) }.unwrap();
    assert_eq!((s.seq, s.dx), (1, i32::MIN));
    assert_eq!(s.dx.wrapping_sub(i32::MAX), 1);
}
#[test]
fn a_half_written_sample_is_not_taken() {
    let mut p = page();
    unsafe { write(&mut p, (1, 0, 0), 0, 0, 5) };
    p.samples[0].seq = 65; // the writer has lapped the reader
    assert_eq!(unsafe { newest(&p) }, None);
}
#[test]
fn a_new_run_reads_nothing_of_the_last_one() {
    let mut p = page();
    unsafe { own(&mut p, 7); write(&mut p, (5, 5, 1), 1, 3, 9); own(&mut p, 8) };
    assert_eq!(unsafe { newest(&p) }, None);
    assert!(p.samples.iter().all(|s| *s == Sample::default()));
    assert_eq!(p.run, 8);
}
#[test]
fn shell_writes_each_row_in_the_page_that_row_reads() {
    let mut rows = [page(), page(), page()];
    let base = rows.as_mut_ptr();
    unsafe {
        own(base.add(2), 9);
        write(base.add(2), (1, 1, 0), 0, 0, 5);
        // the program's view starts at its row's page (kernel `init_late_input`)
        assert!(newest(base.cast::<u8>().add(2 * PAGE as usize).cast::<Page>()).is_some());
        assert_eq!(newest(base.cast::<u8>().add(PAGE as usize).cast::<Page>()), None);
    }
}
