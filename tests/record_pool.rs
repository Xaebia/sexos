// SPDX-License-Identifier: GPL-3.0-only
//! Host test of the program record pool size rule.
#[path = "../crates/sex-program-rules/src/record_pool.rs"]
mod record_pool;
use record_pool::*;

const MIB: u64 = 1024 * 1024;
const CAPACITY: usize = 4096;

#[test]
fn a_small_machine_keeps_a_token_pool() {
    assert_eq!(sizing(0, CAPACITY), (16, 4 * MIB));
    assert_eq!(sizing(767 * MIB, CAPACITY), (16, 4 * MIB));
    assert_eq!(sizing(700 * MIB, 8), (8, 4 * MIB));
}

#[test]
fn a_two_gib_machine_leaves_the_desktop_most_of_its_memory() {
    // The editions thread measured 1 GiB taken with about 1.6 GiB free at BOOT.
    for free in [1536 * MIB, 1600 * MIB, 1700 * MIB] {
        let (records, pool) = sizing(free, CAPACITY);
        assert_eq!((records, pool), (2048, 256 * MIB), "free {free}");
        assert!(free - pool >= 1280 * MIB);
    }
}

#[test]
fn four_gib_and_larger_keep_the_full_pool() {
    // The 4,000 program gate boots with 4 GiB; the x17 has 32 GiB.
    for free in [3400 * MIB, 3600 * MIB, 31 * 1024 * MIB] {
        assert_eq!(sizing(free, CAPACITY), (CAPACITY, 1024 * MIB), "free {free}");
    }
}

#[test]
fn the_pool_only_grows_with_memory_and_never_takes_more_than_half_the_spare() {
    let mut last = 0;
    let mut free = 0;
    while free <= 40 * 1024 * MIB {
        let (records, pool) = sizing(free, CAPACITY);
        assert!(pool >= last, "shrank at {free}");
        assert!(records <= CAPACITY && records as u64 * RECORD_SHARE <= pool.max(16 * RECORD_SHARE));
        assert!(pool <= LARGEST_POOL);
        if pool > SMALLEST_POOL {
            assert!(pool <= (free - KEPT_FREE) / 2, "too large at {free}");
        }
        if free >= 768 * MIB {
            assert!(pool < free, "pool above free at {free}");
        }
        last = pool;
        free += 16 * MIB;
    }
}
