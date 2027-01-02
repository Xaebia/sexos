// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial security/wraparound, and `--release` `black_box` benchmarks for `sex-io-ring`.

use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use sex_io_ring::{
    Cqe, DoorbellLine, ExchangeError, ExchangeHandle, ExchangePacket, ExchangePool, IoRing, OpCode,
    RingFull, SlotState, Sqe, WaitBackend, WaitDoorbell, WaitOutcome, WaitPolicy, WaitTier,
    IO_RING_MAGIC, IO_RING_VERSION,
};

#[test]
fn wrap_boundary_bulk_copy_scatter_and_inplace_parity() {
    const N: usize = 16;
    let mut ring: IoRing<N, N> = IoRing::new();
    let (mut client, mut worker) = ring.split();

    let mut sq_oracle: VecDeque<u64> = VecDeque::new();
    let mut cq_oracle: VecDeque<u64> = VecDeque::new();
    let mut next_tag = 1u64;

    // Exercise every starting slot offset (0..N) and every batch size (0..=N+4)
    // across submit_batch, submit_batch_exact, submit_batch_scatter, submit_with,
    // drain_submissions, drain_submissions_with, complete_batch, complete_batch_scatter,
    // complete_with, drain_completions, and drain_completions_with.
    for start_offset in 0..N {
        // Advance ring cursor to exact `start_offset`.
        for _ in 0..start_offset {
            client.submit(Sqe::nop(next_tag)).unwrap();
            let got = worker.try_pop_sqe().unwrap();
            assert_eq!(got.user_data, next_tag);
            worker.complete(Cqe::ok(next_tag, 16)).unwrap();
            let cqe = client.try_complete().unwrap();
            assert_eq!(cqe.user_data, next_tag);
            next_tag += 1;
        }

        for batch_size in 0..=(N + 4) {
            let mut batch = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                let tag = next_tag + i as u64;
                batch.push(Sqe::read(
                    (i % 7) as u32,
                    tag * 512,
                    0x1000_0000 + tag,
                    (i as u32) * 64,
                    tag,
                ));
            }

            // Test 1: submit_batch_exact fails cleanly when batch_size > N.
            if batch_size > N {
                assert_eq!(client.submit_batch_exact(&batch), Err(RingFull));
                assert_eq!(client.sq_free(), N);
            } else {
                assert_eq!(client.submit_batch_exact(&batch), Ok(()));
                for sqe in &batch {
                    sq_oracle.push_back(sqe.user_data);
                }
                next_tag += batch_size as u64;
                assert_eq!(worker.sq_ready(), batch_size);

                // Drain via alternating drain_submissions / drain_submissions_with.
                if (start_offset + batch_size) % 2 == 0 {
                    let mut out = vec![Sqe::nop(0); batch_size + 3];
                    let popped = worker.drain_submissions(&mut out);
                    assert_eq!(popped, batch_size);
                    for sqe in &out[..popped] {
                        assert_eq!(sqe.user_data, sq_oracle.pop_front().unwrap());
                    }
                } else {
                    let mut count = 0usize;
                    let popped = worker.drain_submissions_with(batch_size + 3, |sqe| {
                        assert_eq!(sqe.user_data, sq_oracle.pop_front().unwrap());
                        count += 1;
                    });
                    assert_eq!(popped, batch_size);
                    assert_eq!(count, batch_size);
                }
                assert!(sq_oracle.is_empty());
            }

            // Test 2: submit_batch (partial allowed when batch_size > N) + scatter-gather CQ.
            if batch_size == 0 {
                assert_eq!(client.submit_batch(&batch), Ok(0));
            } else {
                let pushed = client.submit_batch(&batch).unwrap();
                assert_eq!(pushed, batch_size.min(N));
                for sqe in &batch[..pushed] {
                    sq_oracle.push_back(sqe.user_data);
                }
                next_tag += batch_size as u64;

                let mut popped_sq = vec![Sqe::nop(0); N];
                let popped = worker.drain_submissions(&mut popped_sq);
                assert_eq!(popped, pushed);

                let cqes: Vec<Cqe> = popped_sq[..popped]
                    .iter()
                    .map(|s| Cqe::ok(s.user_data, s.len))
                    .collect();
                let split1 = popped / 3;
                let split2 = (2 * popped) / 3;
                let chunks: [&[Cqe]; 4] = [
                    &cqes[..split1],
                    &[],
                    &cqes[split1..split2],
                    &cqes[split2..popped],
                ];
                let completed = worker.complete_batch_scatter(&chunks).unwrap();
                assert_eq!(completed, popped);
                for c in &cqes {
                    cq_oracle.push_back(c.user_data);
                }

                // Reap completions with alternating drain_completions / drain_completions_with.
                if (start_offset ^ batch_size) & 1 == 0 {
                    let mut out_cq = vec![Cqe::default(); N + 2];
                    let reaped = client.drain_completions(&mut out_cq);
                    assert_eq!(reaped, popped);
                    for cqe in &out_cq[..reaped] {
                        assert_eq!(cqe.user_data, cq_oracle.pop_front().unwrap());
                        assert_eq!(cqe.user_data, sq_oracle.pop_front().unwrap());
                    }
                } else {
                    let reaped = client.drain_completions_with(N + 2, |cqe| {
                        assert_eq!(cqe.user_data, cq_oracle.pop_front().unwrap());
                        assert_eq!(cqe.user_data, sq_oracle.pop_front().unwrap());
                    });
                    assert_eq!(reaped, popped);
                }
                assert!(sq_oracle.is_empty());
                assert!(cq_oracle.is_empty());
            }

            // Test 3: scatter-gather SQ submission + in-place complete_with.
            if batch_size > 0 {
                let s1 = batch_size / 2;
                let pushed = client
                    .submit_batch_scatter(&[&batch[..s1], &[], &batch[s1..]])
                    .unwrap();
                assert_eq!(pushed, batch_size.min(N));
                let mut popped_sq = vec![Sqe::nop(0); N];
                let popped = worker.drain_submissions(&mut popped_sq);
                assert_eq!(popped, pushed);

                let comp = worker.complete_with(popped, |i| {
                    Cqe::ok(popped_sq[i].user_data, popped_sq[i].len)
                });
                assert_eq!(comp, popped);
                let mut out_cq = vec![Cqe::default(); N];
                let reaped = client.drain_completions(&mut out_cq);
                assert_eq!(reaped, popped);
                for i in 0..popped {
                    assert_eq!(out_cq[i].user_data, batch[i].user_data);
                }
            }
        }
    }
    drop((client, worker));
    assert!(ring.validate_shared());
}

#[test]
fn sqe_raw_bytes_wire_roundtrip_and_invalid_opcode_rejection() {
    let all_ops = [
        Sqe::nop(0x1122_3344_5566_7788),
        Sqe::read(7, 0xDEAD_BEEF_0000_1000, 0x8000_4000, 65536, 1)
            .with_fixed_buf(12)
            .with_personality(5)
            .with_flags(sex_io_ring::sqe_flags::ZERO_COPY | sex_io_ring::sqe_flags::LINK),
        Sqe::write(8, 4096, 0x9000_0000, 8192, 2).with_flags(sex_io_ring::sqe_flags::DRAIN),
        Sqe::fsync(9, 1, 3),
        Sqe::net_send(10, 0xA000_0000, 1500, 0x40, 4).with_flags(sex_io_ring::sqe_flags::ASYNC),
        Sqe::net_recv(11, 0xB000_0000, 9000, 0x80, 5),
        Sqe::poll(12, 0x001F, 6),
    ];

    for sqe in all_ops {
        let raw = sqe.to_raw_bytes();
        assert_eq!(raw[0], sqe.opcode.as_u8());
        let decoded = Sqe::from_raw_bytes(&raw).expect("valid opcode must decode");
        assert_eq!(decoded, sqe);
    }

    // Every unknown opcode discriminant 7..=255 MUST be rejected without UB.
    for bad_op in 7u8..=255u8 {
        let mut raw = Sqe::nop(42).to_raw_bytes();
        raw[0] = bad_op;
        assert_eq!(OpCode::from_u8(bad_op), None);
        assert_eq!(Sqe::from_raw_bytes(&raw), None);
    }
}

#[test]
fn adversarial_untrusted_shared_memory_header_and_index_validation() {
    let mut ring: IoRing<16, 16> = IoRing::with_pku_domain(3);
    assert!(ring.validate_header());
    assert!(ring.validate_indices());
    assert!(ring.validate_shared());
    assert_eq!(ring.header().magic, IO_RING_MAGIC);
    assert_eq!(ring.header().version, IO_RING_VERSION);

    // Populate 4 entries, then corrupt shared-memory indices via documented ABI offsets
    // (IoRingHeader = 64B, SqRing: tail@0, head@64; CqRing: tail@0, head@64).
    for i in 0..4u64 {
        ring.submit(Sqe::nop(i)).unwrap();
        ring.complete(Cqe::ok(i, 64)).unwrap();
    }

    // Verify ABI layout invariant before simulating a rogue PKU domain writing raw atomics.
    let sq_base = ring.sq() as *const _ as *const u8;
    let cq_base = ring.cq() as *const _ as *const u8;
    // SAFETY: `SqRing` and `CqRing` are `#[repr(C, align(64))]` with `tail: CachePadded<AtomicU32>`
    // at offset 0 and `head: CachePadded<AtomicU32>` at offset 64 (verified in lib ABI tests).
    let (sq_tail, sq_head, cq_tail, cq_head) = unsafe {
        (
            &*(sq_base.cast::<AtomicU32>()),
            &*(sq_base.add(64).cast::<AtomicU32>()),
            &*(cq_base.cast::<AtomicU32>()),
            &*(cq_base.add(64).cast::<AtomicU32>()),
        )
    };

    // Malicious peer writes extreme bogus tail = u32::MAX (wraps backwards by 1 from head=0).
    sq_tail.store(u32::MAX, Ordering::Release);
    cq_tail.store(u32::MAX, Ordering::Release);
    assert!(!ring.validate_indices());
    assert!(!ring.validate_shared());
    assert_eq!(ring.sq().len(), 0);
    assert_eq!(ring.cq().len(), 0);

    {
        let mut client = ring.claim_client().unwrap();
        let mut worker = ring.claim_worker().unwrap();
        let mut sq_buf = [Sqe::nop(0); 32];
        let mut cq_buf = [Cqe::default(); 32];
        assert_eq!(worker.try_pop_sqe(), None);
        assert_eq!(worker.drain_submissions(&mut sq_buf), 0);
        assert_eq!(client.try_complete(), None);
        assert_eq!(client.drain_completions(&mut cq_buf), 0);
        assert_eq!(sq_head.load(Ordering::Acquire), 0);
        assert_eq!(cq_head.load(Ordering::Acquire), 0);
    }

    // Malicious peer jumps tail ahead by capacity + 1 (= 17).
    sq_tail.store(17, Ordering::Release);
    cq_tail.store(17, Ordering::Release);
    assert!(!ring.validate_indices());
    {
        let mut client = ring.claim_client().unwrap();
        let mut worker = ring.claim_worker().unwrap();
        let mut sq_buf = [Sqe::nop(0); 32];
        let mut cq_buf = [Cqe::default(); 32];
        assert_eq!(worker.drain_submissions(&mut sq_buf), 0);
        assert_eq!(client.drain_completions(&mut cq_buf), 0);
    }

    // Restore valid indices and verify ring is fully consistent again.
    sq_tail.store(4, Ordering::Release);
    cq_tail.store(4, Ordering::Release);
    assert!(ring.validate_shared());
    let mut sq_buf = [Sqe::nop(0); 8];
    let mut cq_buf = [Cqe::default(); 8];
    assert_eq!(ring.drain_submissions(&mut sq_buf), 4);
    assert_eq!(ring.drain_completions(&mut cq_buf), 4);
    for i in 0..4 {
        assert_eq!(sq_buf[i].user_data, i as u64);
        assert_eq!(cq_buf[i].user_data, i as u64);
    }
}

#[test]
fn exchange_pool_bitset_and_overflow_capacities_and_batch_ops() {
    fn verify_pool<const N: usize>() {
        let pool: ExchangePool<N> = ExchangePool::with_slab(0x5000_0000, 4096);
        assert_eq!(pool.capacity(), N);
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), N);

        // Batch-allocate entire pool + request extras to verify exact cap.
        let mut slots: Vec<Option<ExchangeHandle>> = (0..(N + 5)).map(|_| None).collect();
        let got = pool.alloc_batch(1, 3, 1024, &mut slots);
        assert_eq!(got, N);
        assert_eq!(pool.live_count(), N);
        assert_eq!(pool.free_count(), 0);
        assert!(pool.alloc(1, 3, 1024).is_none());

        // Transfer half with unchanged len (single-CAS fast path) and half with changed len.
        let mut packets = Vec::with_capacity(N);
        for (i, entry) in slots.iter_mut().take(N).enumerate() {
            let h = entry.take().expect("allocated slot");
            assert_eq!(h.slot(), i as u16);
            assert_eq!(h.phys_or_offset(), pool.slot_offset(i as u16));
            let pkt = if i % 2 == 0 {
                pool.try_transfer(h, 2, 5).expect("same-len transfer")
            } else {
                pool.try_transfer_with_len(h, 2, 5, 2048)
                    .expect("changed-len transfer")
            };
            packets.push(pkt);
        }

        // Claim all packets back into `slots`.
        for (i, pkt) in packets.into_iter().enumerate() {
            let h = pool.claim(pkt, 2).expect("claim");
            assert_eq!(h.len(), if i % 2 == 0 { 1024 } else { 2048 });
            // Immediate double-claim must fail!
            assert_eq!(pool.claim(pkt, 2), Err(ExchangeError::AlreadyClaimed));
            slots[i] = Some(h);
        }

        // Mix a foreign-pool handle into the batch release and verify:
        // 1. All N valid handles are released cleanly (zero leaks!)
        // 2. Foreign handle is restored untouched in its slot and Err(WrongPool) returned!
        let foreign: ExchangePool<4> = ExchangePool::with_slab(0x9000_0000, 4096);
        let foreign_h = foreign.alloc(1, 1, 64).expect("foreign alloc");
        slots[N] = Some(foreign_h);

        let (released, err) = pool
            .try_release_batch(&mut slots)
            .expect_err("foreign handle must report error");
        assert_eq!(released, N);
        assert_eq!(
            err,
            ExchangeError::WrongPool {
                expected: pool.pool_id(),
                actual: foreign.pool_id(),
            }
        );
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), N);

        // Verify every descriptor reports Free and len == 0.
        for s in 0..N {
            let d = pool.slot_descriptor(s as u16).unwrap();
            assert_eq!(d.state(), SlotState::Free);
            assert_eq!(d.len(), 0);
        }

        // Foreign handle was returned untouched and releases cleanly on its own pool.
        let returned_foreign = slots[N].take().expect("foreign handle preserved");
        foreign.release(returned_foreign);
        assert_eq!(foreign.live_count(), 0);

        // Re-allocate whole pool from recycled bitset + overflow freelist to prove conservation.
        let got2 = pool.alloc_batch(4, 2, 512, &mut slots[..N]);
        assert_eq!(got2, N);
        assert_eq!(pool.live_count(), N);
        let rel2 = pool.try_release_batch(&mut slots[..N]).expect("clean release");
        assert_eq!(rel2, N);
        assert_eq!(pool.live_count(), 0);
    }

    verify_pool::<1>();
    verify_pool::<7>();
    verify_pool::<63>();
    verify_pool::<64>();
    verify_pool::<65>();
    verify_pool::<128>();
}

#[test]
fn adversarial_exchange_packet_forgery_and_doorbell_policy_extremes() {
    let pool: ExchangePool<16> = ExchangePool::with_slab(0x7000_0000, 4096);
    let h = pool.alloc(1, 2, 1000).unwrap();
    let pkt = pool.transfer(h, 9, 4);

    // Zero generation, out-of-range slot, u16::MAX slot, wrong domain, wrong pkey, wrong len.
    let mut bad = pkt;
    bad.slot = u16::MAX;
    assert_eq!(pool.claim(bad, 9), Err(ExchangeError::InvalidSlot));

    bad = pkt;
    bad.generation = 0;
    assert!(matches!(
        pool.claim(bad, 9),
        Err(ExchangeError::StaleGeneration { .. })
    ));

    bad = pkt;
    bad.len = u32::MAX;
    assert!(matches!(
        pool.claim(bad, 9),
        Err(ExchangeError::LengthMismatch { .. })
    ));

    // Cleanly claim & release.
    let h2 = pool.claim(pkt, 9).unwrap();
    pool.release(h2);
    assert_eq!(pool.live_count(), 0);

    // Adversarial WaitPolicy boundaries: zero spins/tsc/rounds and u64::MAX tsc_delta.
    let line = DoorbellLine::new(5);
    let zero_policy = WaitPolicy {
        hot_spins: 0,
        max_tsc_delta: 0,
        max_monitor_rounds: 0,
        backend_override: Some(WaitBackend::PauseSpin),
        umwait_control: u32::MAX, // reserved bits must be masked cleanly
        mwaitx_hint: u32::MAX,
        tier3_yields: 0,
    };
    let hal = WaitDoorbell::with_policy(zero_policy);
    hal.timed_pause(0);
    hal.timed_pause(u64::MAX); // capped safely, must not hang!
    assert_eq!(hal.wait_until_ne(&line, 5, || {}), WaitOutcome::TimedOut);
    assert_eq!(
        hal.wait_until_ne(&line, 4, || {}),
        WaitOutcome::Woken {
            value: 5,
            tier: WaitTier::Immediate,
            backend: WaitBackend::PauseSpin,
        }
    );

    // Verify wire round-trip of arbitrary ExchangePacket bit patterns.
    let edge_pkt = ExchangePacket {
        slot: 65534,
        dst_domain: 0xBEEF,
        pkey: 15,
        flags: 0xAA,
        reserved: 0x55AA,
        generation: u32::MAX,
        len: 0x7FFF_FFFF,
    };
    assert_eq!(
        ExchangePacket::from_bytes(edge_pkt.to_bytes()),
        edge_pkt
    );
    let sqe = edge_pkt.attach_to_sqe(Sqe::net_recv(1, 0, 0, 0, 99));
    assert_eq!(ExchangePacket::from_sqe(&sqe), Some(edge_pkt));
    assert_eq!(ExchangePacket::from_cqe(edge_pkt.to_cqe()), edge_pkt);
}

#[test]
fn io_ring_release_benchmarks() {
    #[cfg(debug_assertions)]
    const SCALE: usize = 20;
    #[cfg(not(debug_assertions))]
    const SCALE: usize = 1;

    // 1. Single-thread SQ+CQ batch-32 round-trip
    {
        const BATCH: usize = 32;
        let ops = 1_000_000 / SCALE;
        let rounds = ops / BATCH;
        let mut ring: IoRing<256, 256> = IoRing::new();
        let (mut client, mut worker) = ring.split();
        let mut sq_in = [Sqe::nop(0); BATCH];
        let mut sq_out = [Sqe::nop(0); BATCH];
        let mut cq_in = [Cqe::default(); BATCH];
        let mut cq_out = [Cqe::default(); BATCH];
        for i in 0..BATCH {
            sq_in[i] = Sqe::read(1, (i as u64) * 4096, 0x4000_0000, 4096, i as u64);
        }
        let mut acc = 0u64;
        let start = Instant::now();
        for r in 0..rounds {
            sq_in[0].user_data = r as u64;
            let pushed = client.submit_batch(black_box(&sq_in)).unwrap();
            let popped = worker.drain_submissions(&mut sq_out[..pushed]);
            for i in 0..popped {
                cq_in[i] = Cqe::ok(sq_out[i].user_data, sq_out[i].len);
            }
            let comp = worker.complete_batch(&cq_in[..popped]).unwrap();
            let reaped = client.drain_completions(&mut cq_out[..comp]);
            acc = acc
                .wrapping_add(cq_out[0].user_data)
                .wrapping_add(reaped as u64);
        }
        black_box(acc);
        let dt = start.elapsed();
        let total = (rounds * BATCH) as f64;
        eprintln!(
            "[perf] st_batch32: {:.2} ns/op ({:.1} Mops/s)",
            dt.as_nanos() as f64 / total,
            (total / dt.as_secs_f64()) / 1e6
        );
    }

    // 2. Single-thread zero-copy in-place batch-32 (`submit_with` / `drain_*_with` / `complete_with`)
    {
        const BATCH: usize = 32;
        let ops = 1_000_000 / SCALE;
        let rounds = ops / BATCH;
        let mut ring: IoRing<256, 256> = IoRing::new();
        let (mut client, mut worker) = ring.split();
        let mut acc = 0u64;
        let start = Instant::now();
        for r in 0..rounds {
            let base = (r * BATCH) as u64;
            let pushed = client.submit_with(BATCH, |i| {
                Sqe::read(1, (base + i as u64) * 4096, 0x4000_0000, 4096, base + i as u64)
            });
            let mut sum_len = 0u32;
            let popped = worker.drain_submissions_with(pushed, |sqe| {
                sum_len = sum_len.wrapping_add(sqe.len);
            });
            let comp = worker.complete_with(popped, |i| Cqe::ok(base + i as u64, sum_len));
            let reaped = client.drain_completions_with(comp, |cqe| {
                acc = acc.wrapping_add(cqe.user_data);
            });
            debug_assert_eq!(reaped, BATCH);
        }
        black_box(acc);
        let dt = start.elapsed();
        let total = (rounds * BATCH) as f64;
        eprintln!(
            "[perf] st_inplace_batch32: {:.2} ns/op ({:.1} Mops/s)",
            dt.as_nanos() as f64 / total,
            (total / dt.as_secs_f64()) / 1e6
        );
    }

    // 3. Multithreaded 2-core SPSC batch-32 round-trip
    {
        const BATCH: usize = 32;
        let total_ops = (1_000_000 / SCALE) as u64;
        let ring = Arc::new(IoRing::<256, 256>::new());
        let ring_w = Arc::clone(&ring);
        let wh = thread::spawn(move || {
            let mut worker = ring_w.claim_worker().unwrap();
            let mut sq_buf = [Sqe::nop(0); BATCH];
            let mut cq_buf = [Cqe::default(); BATCH];
            let mut processed = 0u64;
            while processed < total_ops {
                let n = worker.drain_submissions(&mut sq_buf);
                if n == 0 {
                    core::hint::spin_loop();
                    continue;
                }
                for i in 0..n {
                    cq_buf[i] = Cqe::ok(sq_buf[i].user_data, sq_buf[i].len);
                }
                let mut sent = 0;
                while sent < n {
                    match worker.complete_batch(&cq_buf[sent..n]) {
                        Ok(k) => sent += k,
                        Err(RingFull) => core::hint::spin_loop(),
                    }
                }
                processed += n as u64;
            }
            processed
        });
        let mut client = ring.claim_client().unwrap();
        let start = Instant::now();
        let mut submitted = 0u64;
        let mut completed = 0u64;
        let mut sq_batch = [Sqe::nop(0); BATCH];
        let mut cq_batch = [Cqe::default(); BATCH];
        while completed < total_ops {
            if submitted < total_ops {
                let want = ((total_ops - submitted) as usize).min(BATCH);
                for (i, slot) in sq_batch.iter_mut().take(want).enumerate() {
                    let tag = submitted + i as u64;
                    *slot = Sqe::read(1, tag * 4096, 0x4000_0000, 4096, tag);
                }
                if let Ok(pushed) = client.submit_batch(&sq_batch[..want]) {
                    submitted += pushed as u64;
                }
            }
            let reaped = client.drain_completions(&mut cq_batch);
            for cqe in &cq_batch[..reaped] {
                assert_eq!(cqe.user_data, completed);
                completed += 1;
            }
        }
        let dt = start.elapsed();
        assert_eq!(wh.join().unwrap(), total_ops);
        eprintln!(
            "[perf] mt_spsc_batch32: {:.2} ns/op ({:.1} Mops/s)",
            dt.as_nanos() as f64 / total_ops as f64,
            (total_ops as f64 / dt.as_secs_f64()) / 1e6
        );
    }

    // 4. ExchangePool<64> full linear ownership lifecycle
    {
        let ops = 500_000 / SCALE;
        let pool: ExchangePool<64> = ExchangePool::with_slab(0x1000_0000, 4096);
        let mut acc = 0u64;
        let start = Instant::now();
        for i in 0..ops {
            let h = pool
                .alloc(1, 2, black_box(((i & 1023) + 64) as u32))
                .unwrap();
            let pkt = pool.transfer(h, 2, 3);
            let h2 = pool.claim(pkt, 2).unwrap();
            acc = acc
                .wrapping_add(h2.phys_or_offset())
                .wrapping_add(h2.generation() as u64);
            pool.release(h2);
        }
        black_box(acc);
        let dt = start.elapsed();
        eprintln!(
            "[perf] exchange_pool64_cycle: {:.2} ns/op ({:.1} Mops/s)",
            dt.as_nanos() as f64 / ops as f64,
            (ops as f64 / dt.as_secs_f64()) / 1e6
        );
    }

    // 5. ExchangePool<64> batch-16 alloc + release
    {
        const B: usize = 16;
        let rounds = (200_000 / SCALE) / B;
        let pool: ExchangePool<64> = ExchangePool::with_slab(0x1000_0000, 4096);
        let mut handles: [Option<ExchangeHandle>; B] = core::array::from_fn(|_| None);
        let mut acc = 0u64;
        let start = Instant::now();
        for _ in 0..rounds {
            let n = pool.alloc_batch(1, 2, black_box(512), &mut handles);
            debug_assert_eq!(n, B);
            acc = acc.wrapping_add(handles[0].as_ref().unwrap().generation() as u64);
            let r = pool.try_release_batch(&mut handles).unwrap();
            debug_assert_eq!(r, B);
        }
        black_box(acc);
        let dt = start.elapsed();
        let total = (rounds * B) as f64;
        eprintln!(
            "[perf] exchange_pool64_batch16: {:.2} ns/slot ({:.1} Mslots/s)",
            dt.as_nanos() as f64 / total,
            (total / dt.as_secs_f64()) / 1e6
        );
    }
}
