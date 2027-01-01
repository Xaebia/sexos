// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host proof for zero-copy shared-region `bitmap_batch::FILL`.
//! Verifies wire ABI compatibility, untrusted shared-memory bounds/overflow/
//! alignment safety, TOCTOU hash integrity, Outbox/Stage/Stores integration,
//! and IPC count reduction (1,154 -> 3 IPCs for full 48x48 frames).
#![allow(dead_code)]
extern crate self as sex_pdx;

#[path = "../crates/sex-pdx/src/app_catalog.rs"]
pub mod app_catalog;
#[path = "../crates/sex-pdx/src/app_lifecycle.rs"]
pub mod app_lifecycle;
#[path = "../crates/sex-pdx/src/bitmap_batch.rs"]
pub mod bitmap_batch;
#[path = "../servers/sexdisplay/src/bitmap_binding.rs"]
mod bitmap_binding;
#[path = "../servers/sexdisplay/src/bitmap_transaction.rs"]
mod bitmap_transaction;
#[path = "../servers/sexdisplay/src/bitmap_stores.rs"]
mod bitmap_stores;

mod incarnation {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Identity {
        target: u32,
        task: u32,
        surface: u64,
    }
    impl Identity {
        pub const fn new(target: u32, task: u32, surface: u64) -> Self {
            Self {
                target,
                task,
                surface,
            }
        }
        pub const fn target(self) -> u32 {
            self.target
        }
        pub const fn task(self) -> u32 {
            self.task
        }
        pub const fn surface(self) -> u64 {
            self.surface
        }
    }
}

#[path = "../apps/kaleidoscope/src/bitmap_delivery.rs"]
mod bitmap_delivery;

use bitmap_batch::{
    copy_from_region, hash, region_fill_count, write_to_region, Geometry, Request,
    BEGIN, CAPACITY, CHUNK, CLEAR, COMMIT, FILL, MAX_REGION_BYTES,
};
use bitmap_delivery::{Admission, Metadata, Operation, Outbox, Poll, Receipt};
use bitmap_stores::Stores;
use bitmap_transaction::Stage;

const ORIGINAL: incarnation::Identity = incarnation::Identity::new(15, 150, 300);

fn bound_stage() -> Stage {
    let mut stage = Stage::UNBOUND;
    let catalog = app_lifecycle::CatalogInfo {
        target_pd: 15,
        task_id: 150,
        surface_id: 300,
        coordinator_pd: 3,
    };
    assert!(stage.initialize_once(bitmap_binding::Binding::from_catalog(40, catalog).unwrap()));
    stage
}

fn geom(width: u8, height: u8, scale: u8) -> Geometry {
    Geometry {
        x: 8,
        y: 40,
        width,
        height,
        scale,
    }
}

fn meta(n: u64) -> Metadata {
    Metadata {
        viewport: n,
        source: n + 10,
    }
}

fn deliver(stage: &mut Stage, op: Operation, region: &[u8]) -> Option<bitmap_transaction::Change> {
    assert_eq!(op.surface, 300);
    let req = Request::decode(op.opcode, op.packed, op.control).expect("canonical wire request");
    if let Request::Fill {
        sequence,
        offset,
        count,
    } = req
    {
        stage.fill(15, 150, op.surface, sequence, offset, count, region);
        None
    } else {
        stage.receive(15, 150, op.surface, req)
    }
}

fn submit_all(
    stage: &mut Stage,
    out: &mut Outbox,
    pixels: &[u32],
    region: &[u8],
) -> Vec<Operation> {
    let mut ops = Vec::new();
    for _ in 0..600 {
        let before = ops.len();
        assert_eq!(
            out.poll(pixels, 4, |op| {
                ops.push(op);
                deliver(stage, op, region);
                Admission::Accepted
            }),
            Poll::Pending
        );
        if ops.len() == before {
            return ops;
        }
    }
    panic!("bitmap transaction did not reach Awaiting");
}

fn complete_ack(stage: &mut Stage, out: &mut Outbox) -> Receipt {
    assert!(stage.needs_publication());
    assert!(stage.release_after_publication());
    let mut got = None;
    stage.poll_reply(|owner, word| {
        assert_eq!(owner, 15);
        got = out.receive(1, word);
        0
    });
    got.expect("display Applied receipt")
}

#[test]
fn fill_wire_roundtrip_and_malformed_rejection() {
    let valid = [
        Request::Fill {
            sequence: 1,
            offset: 0,
            count: 1,
        },
        Request::Fill {
            sequence: 42,
            offset: 0,
            count: 2048,
        },
        Request::Fill {
            sequence: u32::MAX,
            offset: 0,
            count: CAPACITY,
        },
        Request::Fill {
            sequence: 7,
            offset: 2302,
            count: 2,
        },
        Request::Fill {
            sequence: 9,
            offset: 2302,
            count: 1,
        },
    ];
    for req in valid {
        let (op, a, b) = req.wire();
        assert_eq!(op, FILL);
        assert_eq!(Request::decode(op, a, b), Some(req));
    }

    // Legacy opcodes and wire encodings must remain bit-for-bit identical.
    assert_eq!((BEGIN, CHUNK, COMMIT, CLEAR, FILL), (0x27A, 0x27B, 0x27C, 0x27D, 0x27E));
    for req in [
        Request::Begin {
            sequence: 1,
            geometry: geom(48, 48, 4),
        },
        Request::Chunk {
            sequence: 1,
            offset: 2302,
            count: 2,
            pixels: [0x11223344, 0x55667788],
        },
        Request::Commit {
            sequence: 1,
            hash: 0xdead_beef_cafe_babe,
        },
        Request::Clear { sequence: 2 },
    ] {
        let (op, a, b) = req.wire();
        assert_eq!(Request::decode(op, a, b), Some(req));
    }

    // Malformed FILL wire messages must all decode to None without panicking.
    let invalid = [
        (FILL, 0, 1u64 << 16),                      // sequence == 0
        (FILL, 1 | (1u64 << 32), 1u64 << 16),       // reserved high bits in a
        (FILL, 1, (1u64 << 16) | (1u64 << 32)),     // reserved high bits in b
        (FILL, 1, 0),                               // count == 0
        (FILL, 1, 1 | (2u64 << 16)),                // odd offset
        (FILL, 1, (CAPACITY as u64) | (1u64 << 16)), // offset == CAPACITY
        (FILL, 1, (CAPACITY as u64 + 1) << 16),     // count > CAPACITY
        (FILL, 1, 2302 | (3u64 << 16)),             // offset + count == 2305 > CAPACITY
        (FILL, 1, 0xfffe | (0xffffu64 << 16)),      // near-u16::MAX sum
        (FILL | (1u64 << 32), 1, 1u64 << 16),       // opcode alias bit 32
        (FILL | (1u64 << 63), 1, 1u64 << 16),       // opcode alias bit 63
    ];
    for (op, a, b) in invalid {
        assert_eq!(Request::decode(op, a, b), None, "accepted malformed {op:#x} {a:#x} {b:#x}");
    }
}

#[test]
fn untrusted_region_copy_and_write_bounds_overflow_and_unaligned_safety() {
    let mut dst = [0u32; 8];
    let raw = [0u8; 32];

    // Overflow & bounds checks must return false without panicking.
    assert!(!copy_from_region(&raw, &mut dst, usize::MAX, 1));
    assert!(!copy_from_region(&raw, &mut dst, 0, usize::MAX));
    assert!(!copy_from_region(&raw, &mut dst, 0, (usize::MAX / 4) + 1));
    assert!(!copy_from_region(&raw, &mut dst, 0, 0));
    assert!(!copy_from_region(&raw[..3], &mut dst, 0, 1));
    assert!(!copy_from_region(&raw[..7], &mut dst, 0, 2));
    assert!(!copy_from_region(&raw, &mut dst, 7, 2));
    assert!(!copy_from_region(&raw, &mut dst, 8, 1));

    // Unaligned region slices (offsets 1, 2, 3 mod 4) must roundtrip accurately.
    let src = [0x0102_0304u32, 0xAABB_CCDD, 0xFF00_8040, 0xDEAD_BEEF];
    for misalign in 0..4usize {
        let mut backing = vec![0x5Au8; misalign + src.len() * 4 + 4];
        let ptr = unsafe { backing.as_mut_ptr().add(misalign) };
        assert!(unsafe { write_to_region(ptr, src.len() * 4, &src) });
        let mut out = [0u32; 4];
        assert!(copy_from_region(
            &backing[misalign..misalign + src.len() * 4],
            &mut out,
            0,
            src.len()
        ));
        assert_eq!(out, src);
    }

    // write_to_region rejects null and undersized buffers cleanly.
    assert!(!unsafe { write_to_region(core::ptr::null_mut(), 64, &src) });
    let mut small = [0u8; 15];
    assert!(!unsafe { write_to_region(small.as_mut_ptr(), small.len(), &src) });

    // region_fill_count edge cases.
    assert_eq!(region_fill_count(0, 8192), 0);
    assert_eq!(region_fill_count(CAPACITY + 1, MAX_REGION_BYTES), 0);
    assert_eq!(region_fill_count(CAPACITY, MAX_REGION_BYTES), CAPACITY);
    assert_eq!(region_fill_count(CAPACITY, 8192), 2048);
    assert_eq!(region_fill_count(2025, 8192), 2025);
    assert_eq!(region_fill_count(3, 12), 3);
    assert_eq!(region_fill_count(3, 11), 2);
    assert_eq!(region_fill_count(3, 7), 0);
    assert_eq!(region_fill_count(1, 4), 1);
    assert_eq!(region_fill_count(1, 3), 0);
}

#[test]
fn full_48x48_cuts_ipcs_from_1154_to_3_with_exact_pixel_parity() {
    let g = geom(48, 48, 4);
    let pixels: Vec<u32> = (0..CAPACITY)
        .map(|i| 0x8000_0000u32 | (((i as u32).wrapping_mul(2654435761)) & 0x00FF_FFFF))
        .collect();

    // Baseline: register-only CHUNK mode sends 1,154 IPCs.
    let mut baseline_out = Outbox::new(ORIGINAL);
    let mut baseline_stage = bound_stage();
    assert_eq!(baseline_out.queue(&pixels, g, meta(1)), Ok(1));
    let baseline_ops = submit_all(&mut baseline_stage, &mut baseline_out, &pixels, &[]);
    assert_eq!(baseline_ops.len(), 1154);
    let baseline_receipt = complete_ack(&mut baseline_stage, &mut baseline_out);
    assert_eq!(baseline_receipt.hash, hash(&pixels));

    // Shared-region FILL mode with 9,216-byte region sends 3 IPCs in ONE turn!
    let mut region = vec![0u8; MAX_REGION_BYTES];
    let region_addr = region.as_mut_ptr() as u64;
    let mut fill_out = Outbox::new(ORIGINAL);
    fill_out.use_region(region_addr, region.len());
    let mut fill_stage = bound_stage();
    assert_eq!(fill_out.queue(&pixels, g, meta(2)), Ok(1));
    assert!(!fill_out.region_busy());

    let mut fill_ops = Vec::new();
    let poll_res = fill_out.poll(&pixels, 4, |op| {
        fill_ops.push(op);
        let region_view = unsafe { core::slice::from_raw_parts(region_addr as *const u8, MAX_REGION_BYTES) };
        deliver(&mut fill_stage, op, region_view);
        Admission::Accepted
    });
    assert_eq!(poll_res, Poll::Pending);
    assert_eq!(fill_ops.len(), 3, "expected Begin + Fill + Commit = 3 IPCs");
    assert_eq!(
        Request::decode(fill_ops[0].opcode, fill_ops[0].packed, fill_ops[0].control),
        Some(Request::Begin {
            sequence: 1,
            geometry: g
        })
    );
    assert_eq!(
        Request::decode(fill_ops[1].opcode, fill_ops[1].packed, fill_ops[1].control),
        Some(Request::Fill {
            sequence: 1,
            offset: 0,
            count: CAPACITY
        })
    );
    assert_eq!(
        Request::decode(fill_ops[2].opcode, fill_ops[2].packed, fill_ops[2].control),
        Some(Request::Commit {
            sequence: 1,
            hash: hash(&pixels)
        })
    );
    assert!(fill_out.region_busy());

    let fill_receipt = complete_ack(&mut fill_stage, &mut fill_out);
    assert_eq!(fill_receipt.hash, hash(&pixels));
    assert!(!fill_out.region_busy());
    assert!(!fill_out.pending());

    // Exact 0-LSB pixel parity across all 48x48 pixels.
    for y in 0..48i64 {
        for x in 0..48i64 {
            let sx = g.x as i64 + x * g.scale as i64;
            let sy = g.y as i64 + y * g.scale as i64;
            let idx = y as usize * 48 + x as usize;
            assert_eq!(fill_stage.sample(15, 300, sx, sy), Some(pixels[idx]));
            assert_eq!(
                fill_stage.sample(15, 300, sx, sy),
                baseline_stage.sample(15, 300, sx, sy)
            );
        }
    }

    // IPC reduction factor check: 1,154 / 3 > 384x.
    assert_eq!(baseline_ops.len() / fill_ops.len(), 384);
    println!(
        "[bitmap_batch.fill.ipc] baseline_ipcs={} fill_ipcs={} speedup={:.2}x stage_bytes={} outbox_bytes={}",
        baseline_ops.len(),
        fill_ops.len(),
        baseline_ops.len() as f64 / fill_ops.len() as f64,
        core::mem::size_of::<Stage>(),
        core::mem::size_of::<Outbox>(),
    );
    assert_eq!(core::mem::size_of::<Stage>(), 18664);
    assert!(core::mem::size_of::<Outbox>() < 512);
}

#[test]
fn existing_8kib_boot_text_region_handles_48x48_tail_and_sub_2048_in_3_ipcs() {
    // 45x45 = 2,025 pixels (8,100 bytes <= 8,192 B): single Fill -> 3 IPCs!
    for (w, h, expected_ops) in [(1, 1, 3), (3, 1, 3), (32, 32, 3), (45, 45, 3), (47, 47, 84), (48, 48, 131)] {
        let g = geom(w, h, 1);
        let pixels: Vec<u32> = (0..g.len()).map(|i| 0xFF00_0000 | (i as u32 * 17)).collect();
        let mut region = vec![0u8; 8192];
        let region_addr = region.as_mut_ptr() as u64;
        let mut out = Outbox::new(ORIGINAL);
        out.use_region(region_addr, region.len());
        let mut stage = bound_stage();
        out.queue(&pixels, g, meta(1)).unwrap();

        let mut ops = Vec::new();
        for _ in 0..200 {
            let before = ops.len();
            assert_eq!(
                out.poll(&pixels, 4, |op| {
                    ops.push(op);
                    let view = unsafe { core::slice::from_raw_parts(region_addr as *const u8, 8192) };
                    deliver(&mut stage, op, view);
                    Admission::Accepted
                }),
                Poll::Pending
            );
            if ops.len() == before {
                break;
            }
        }
        assert_eq!(ops.len(), expected_ops, "unexpected IPC count for {w}x{h}");
        assert!(out.region_busy());
        let r = complete_ack(&mut stage, &mut out);
        assert_eq!(r.hash, hash(&pixels));
        assert!(!out.region_busy());
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                assert_eq!(
                    stage.sample(15, 300, g.x as i64 + x, g.y as i64 + y),
                    Some(pixels[y as usize * w as usize + x as usize])
                );
            }
        }
    }
}

#[test]
fn stage_fill_negative_controls_poison_and_preserve_prior_publication() {
    let old_g = geom(2, 1, 1);
    let old_px = [0xFF11_2233u32, 0xFF44_5566];
    let new_g = geom(4, 1, 1);
    let new_px = [0xFFAA_0001u32, 0xFFAA_0002, 0xFFAA_0003, 0xFFAA_0004];
    let mut good_region = [0u8; 64];
    assert!(unsafe { write_to_region(good_region.as_mut_ptr(), good_region.len(), &new_px) });

    // Mode 0: count == 0
    // Mode 1: odd offset
    // Mode 2: offset + count overflow
    // Mode 3: count * 4 overflow
    // Mode 4: odd count not reaching end of geometry (len=4, offset=0, count=3)
    // Mode 5: end > geometry.len()
    // Mode 6: region too short by 1 byte
    // Mode 7: overlapping second Fill
    // Mode 8: Fill overlapping prior Chunk
    // Mode 9: TOCTOU corruption before Fill (hash mismatch on Commit)
    for mode in 0..10 {
        let mut stage = bound_stage();
        let mut old_region = [0u8; 16];
        assert!(unsafe { write_to_region(old_region.as_mut_ptr(), old_region.len(), &old_px) });
        assert_eq!(
            stage.receive(15, 150, 300, Request::Begin { sequence: 1, geometry: old_g }),
            None
        );
        assert!(stage.fill(15, 150, 300, 1, 0, 2, &old_region));
        assert!(stage
            .receive(15, 150, 300, Request::Commit { sequence: 1, hash: hash(&old_px) })
            .is_some());
        assert!(stage.release_after_publication());
        stage.poll_reply(|_, _| 0);

        assert_eq!(
            stage.receive(15, 150, 300, Request::Begin { sequence: 2, geometry: new_g }),
            None
        );
        match mode {
            0 => assert!(!stage.fill(15, 150, 300, 2, 0, 0, &good_region)),
            1 => assert!(!stage.fill(15, 150, 300, 2, 1, 2, &good_region)),
            2 => assert!(!stage.fill(15, 150, 300, 2, usize::MAX, 2, &good_region)),
            3 => assert!(!stage.fill(15, 150, 300, 2, 0, (usize::MAX / 4) + 1, &good_region)),
            4 => assert!(!stage.fill(15, 150, 300, 2, 0, 3, &good_region)),
            5 => assert!(!stage.fill(15, 150, 300, 2, 0, 5, &good_region)),
            6 => assert!(!stage.fill(15, 150, 300, 2, 0, 4, &good_region[..15])),
            7 => {
                assert!(stage.fill(15, 150, 300, 2, 0, 2, &good_region));
                assert!(!stage.fill(15, 150, 300, 2, 0, 2, &good_region));
            }
            8 => {
                assert_eq!(
                    stage.receive(
                        15,
                        150,
                        300,
                        Request::Chunk {
                            sequence: 2,
                            offset: 0,
                            count: 2,
                            pixels: [new_px[0], new_px[1]],
                        },
                    ),
                    None
                );
                assert!(!stage.fill(15, 150, 300, 2, 0, 4, &good_region));
            }
            _ => {
                let mut corrupted = good_region;
                corrupted[0] ^= 1;
                assert!(stage.fill(15, 150, 300, 2, 0, 4, &corrupted));
            }
        }
        assert_eq!(
            stage.receive(15, 150, 300, Request::Commit { sequence: 2, hash: hash(&new_px) }),
            None,
            "mode {mode} must not commit"
        );
        assert_eq!(stage.geometry(), Some(old_g));
        assert_eq!(stage.sample(15, 300, 8, 40), Some(old_px[0]));
        assert_eq!(stage.sample(15, 300, 9, 40), Some(old_px[1]));
        stage.poll_reply(|_, _| panic!("poisoned mode {mode} must not emit Applied"));
    }
}

#[test]
fn toctou_mutation_after_fill_cannot_alter_committed_pixels_and_foreign_fill_cannot_poison() {
    let g = geom(4, 1, 1);
    let px = [0xFF01_0203u32, 0xFF04_0506, 0xFF07_0809, 0xFF0A_0B0C];
    let mut region = [0u8; 32];
    assert!(unsafe { write_to_region(region.as_mut_ptr(), region.len(), &px) });

    let mut stage = bound_stage();
    assert_eq!(
        stage.receive(15, 150, 300, Request::Begin { sequence: 1, geometry: g }),
        None
    );

    // Foreign owner / wrong task / wrong surface must not poison staging.
    for (owner, task, sid) in [(0, 150, 300), (9, 150, 300), (15, 15, 300), (15, 151, 300), (15, 150, 301)] {
        assert!(!stage.fill(owner, task, sid, 1, 0, 4, &[]));
    }
    // Direct receive(Request::Fill) must not mutate or poison.
    assert_eq!(
        stage.receive(15, 150, 300, Request::Fill { sequence: 1, offset: 0, count: 4 }),
        None
    );

    // Legitimate Fill copies into Display's private staging buffer.
    assert!(stage.fill(15, 150, 300, 1, 0, 4, &region));
    // Hostile sender overwrites shared region BEFORE Commit arrives.
    region.fill(0xFF);
    let change = stage
        .receive(15, 150, 300, Request::Commit { sequence: 1, hash: hash(&px) })
        .expect("Display private copy must still match Commit hash");
    assert_eq!(change.new, Some(g));
    for (i, &expected) in px.iter().enumerate() {
        assert_eq!(stage.sample(15, 300, 8 + i as i64, 40), Some(expected));
    }

    // Retired and unbound stages reject Fill without mutating.
    stage.retire(15, 150);
    assert!(!stage.fill(15, 150, 300, 2, 0, 4, &region));
    let mut unbound = Stage::UNBOUND;
    assert!(!unbound.fill(15, 150, 300, 1, 0, 4, &region));
}

#[test]
fn outbox_full_retry_clear_reject_and_region_busy_lifecycle() {
    let g = geom(4, 2, 1);
    let pixels = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut region = vec![0u8; 64];
    let region_addr = region.as_mut_ptr() as u64;

    // Admission::Full at Begin (0), Fill (1), Commit (2) preserves exact op.
    for block_at in 0..3 {
        let mut out = Outbox::new(ORIGINAL);
        out.use_region(region_addr, region.len());
        let mut stage = bound_stage();
        out.queue(&pixels, g, meta(1)).unwrap();
        let mut ops = Vec::new();
        let mut blocked = None;
        for _ in 0..10 {
            let res = out.poll(&pixels, 4, |op| {
                if ops.len() == block_at && blocked.is_none() {
                    blocked = Some(op);
                    return Admission::Full;
                }
                if ops.len() == block_at {
                    assert_eq!(Some(op), blocked);
                }
                ops.push(op);
                let view = unsafe { core::slice::from_raw_parts(region_addr as *const u8, 64) };
                deliver(&mut stage, op, view);
                Admission::Accepted
            });
            if res == Poll::Pending && ops.len() == 3 {
                break;
            }
        }
        assert_eq!(ops.len(), 3);
        assert!(out.region_busy());
        let r = complete_ack(&mut stage, &mut out);
        assert_eq!(r.hash, hash(&pixels));
        assert!(!out.region_busy());
    }

    // Mutated pixels after Full on Fill are rejected with InvalidPixels and release region_busy.
    let mut out = Outbox::new(ORIGINAL);
    out.use_region(region_addr, region.len());
    out.queue(&pixels, g, meta(1)).unwrap();
    assert_eq!(out.poll(&pixels, 1, |_| Admission::Accepted), Poll::Pending); // Begin
    assert_eq!(out.poll(&pixels, 1, |_| Admission::Full), Poll::Deferred);    // Fill deferred
    assert!(out.region_busy());
    let mut bad = pixels;
    bad[0] ^= 1;
    assert_eq!(out.poll(&bad, 4, |_| panic!("must not send changed fill")), Poll::InvalidPixels);
    assert!(!out.region_busy());
    assert!(!out.pending());

    // Clear and close release region_busy cleanly.
    out.queue(&pixels, g, meta(2)).unwrap();
    assert_eq!(out.poll(&pixels, 1, |_| Admission::Accepted), Poll::Pending);
    assert_eq!(out.poll(&pixels, 1, |_| Admission::Full), Poll::Deferred);
    assert!(out.region_busy());
    out.close();
    assert!(!out.region_busy());
    assert!(!out.pending());
}

#[test]
fn multi_browser_stores_fill_isolation() {
    const COUNT: usize = app_catalog::count(app_catalog::App::Browser);
    let mut stores = Stores::<COUNT>::UNBOUND;
    let bindings: Vec<_> = app_catalog::INCARNATIONS
        .iter()
        .filter(|r| r.app == app_catalog::App::Browser)
        .map(|row| {
            bitmap_binding::Binding::from_catalog(
                row.lifecycle_slot,
                app_lifecycle::CatalogInfo {
                    target_pd: row.target,
                    task_id: row.target * 10,
                    surface_id: row.surface,
                    coordinator_pd: 3,
                },
            )
            .unwrap()
        })
        .collect();
    for &b in &bindings {
        assert!(stores.initialize_once(b));
    }

    let g = geom(4, 1, 1);
    for &b in &bindings {
        let px = [0xFF00_0000 | b.target(), 0xFF01_0000 | b.target(), 0xFF02_0000 | b.target(), 0xFF03_0000 | b.target()];
        let mut region = [0u8; 32];
        assert!(unsafe { write_to_region(region.as_mut_ptr(), region.len(), &px) });
        assert_eq!(
            stores.receive(b.target(), b.task(), b.surface(), Request::Begin { sequence: 1, geometry: g }),
            None
        );
        assert!(stores.fill(b.target(), b.task(), b.surface(), 1, 0, 4, &region));
        assert!(stores
            .receive(b.target(), b.task(), b.surface(), Request::Commit { sequence: 1, hash: hash(&px) })
            .is_some());
    }
    for &b in &bindings {
        assert_eq!(stores.sample(b.target(), b.surface(), 8, 40), Some(0xFF00_0000 | b.target()));
        assert_eq!(stores.sample(b.target(), b.surface(), 11, 40), Some(0xFF03_0000 | b.target()));
    }
}

#[test]
fn production_display_and_kaleidoscope_wire_fill_and_region_exclusion() {
    let display = include_str!("../servers/sexdisplay/src/main.rs");
    assert!(display.contains("sex_pdx::bitmap_batch::FILL"));
    assert!(display.contains("BITMAP_STORES.fill("));
    let branch = &display[display.find("                sex_pdx::bitmap_batch::BEGIN |").unwrap()..];
    let branch = &branch[..branch.find("                sex_pdx::text_batch::BEGIN |").unwrap()];
    assert!(branch.contains("sex_pdx::bitmap_batch::Request::Fill { sequence, offset, count }"));
    assert!(branch.contains("text_region_of(msg.caller_pd)"));
    assert!(branch.find("bitmap_binding_live(&lifecycle,binding)").unwrap() < branch.find("BITMAP_STORES.fill(").unwrap());

    let browser = include_str!("../apps/kaleidoscope/src/main.rs");
    assert!(browser.contains("app.bitmap.use_region(region, sex_pdx::text_region::BYTES as usize);"));
    assert!(browser.contains("!self.ui.pending() || self.bitmap.region_busy()"));
    assert!(browser.contains("if !self.bitmap.region_busy()"));
}
