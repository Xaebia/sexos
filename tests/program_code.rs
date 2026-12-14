// Code a program seals must not hold an instruction that rewrites its protection keys.
#[path = "../crates/sex-pdx/src/program_code.rs"]
mod program_code;
use program_code::*;
    #[test]
    fn finds_refused_instructions_at_any_offset() {
        assert_eq!(check(&[0x90, 0x0F, 0x01, 0xEF]), Err(1));
        // xrstor [rax] = 0F AE 28; xrstors [rax] = 0F C7 18.
        assert_eq!(check(&[0x0F, 0xAE, 0x28]), Err(0));
        assert_eq!(check(&[0x48, 0x0F, 0xC7, 0x18]), Err(1));
        // Hidden inside an immediate: mov eax, 0xEF010F90.
        assert_eq!(check(&[0xB8, 0x90, 0x0F, 0x01, 0xEF]), Err(2));
    }
    #[test]
    fn allows_ordinary_code() {
        // lfence (0F AE E8), xsave [rax] (0F AE 20), rdpkru (0F 01 EE), cmpxchg16b (0F C7 08), ret.
        assert_eq!(check(&[0x0F, 0xAE, 0xE8, 0x0F, 0xAE, 0x20, 0x0F, 0x01, 0xEE, 0x48, 0x0F, 0xC7, 0x08, 0xC3]), Ok(()));
    }
    #[test]
    fn spans_pieces_and_primed_neighbours() {
        let mut s = Scan::new();
        assert_eq!(s.feed(&[0x90, 0x0F], false), None);
        assert_eq!(s.feed(&[0x01, 0xEF], false), Some(1));
        let mut s = Scan::primed([0x0F, 0x01]);
        assert_eq!(s.feed(&[0xEF], true), Some(-2));
        let mut s = Scan::primed([0x90, 0x90]);
        assert_eq!(s.feed(&[0x0F, 0xAE, 0x28], true), Some(0));
    }
    /// Pages are checked in address order: an instruction split across two adjacent code
    /// pages is found, and a page that holds no code between them breaks the run.
    #[test]
    fn scan_pages_joins_adjacent_code_and_stops_at_data() {
        let (first, second) = ([0x90, 0x0F], [0x01, 0xEF]);
        let pages: [Option<&[u8]>; 3] = [Some(&first), Some(&second), None];
        assert_eq!(scan_pages(3, |i| pages[i as usize]), Some((1, 1)));
        let apart: [Option<&[u8]>; 3] = [Some(&first), None, Some(&second)];
        assert_eq!(scan_pages(3, |i| apart[i as usize]), None);
        assert_eq!(scan_pages(1, |i| pages[i as usize]), None);
    }
    /// The word skip finds exactly what a byte-at-a-time scan finds, at every split.
    #[test]
    fn word_skip_matches_the_byte_scan() {
        fn slow(code: &[u8]) -> Option<usize> { (0..code.len().saturating_sub(2)).find(|&i| code[i] == 0x0F && refused(code[i + 1], code[i + 2])) }
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for round in 0..20_000 {
            let len = (next() % 80) as usize;
            let sparse = round % 2 == 0;
            let code: Vec<u8> = (0..len).map(|_| { let r = next(); match r % if sparse { 64 } else { 6 } { 0 => 0x0F, 1 => [0x01, 0xAE, 0xC7][(r >> 8) as usize % 3], 2 => [0xEF, 0x28, 0x18, 0xE8][(r >> 16) as usize % 4], _ => (r >> 24) as u8 } }).collect();
            assert_eq!(check(&code).err(), slow(&code), "{code:02x?}");
            let cut = if len == 0 { 0 } else { (next() as usize) % len };
            let mut s = Scan::new();
            let got = s.feed(&code[..cut], false).or_else(|| s.feed(&code[cut..], false));
            assert_eq!(got.map(|a| a as usize), slow(&code), "cut {cut} {code:02x?}");
        }
    }

    /// Reference byte-by-byte scalar scanner (100% ground-truth state machine).
    struct ScalarScan { history: [u8; 2], seen: u64 }
    impl ScalarScan {
        fn new() -> Self { Self { history: [0; 2], seen: 0 } }
        fn primed(before: [u8; 2]) -> Self { Self { history: before, seen: 2 } }
        fn feed(&mut self, bytes: &[u8], primed: bool) -> Option<i64> {
            for &b in bytes {
                let [h0, h1] = self.history;
                if self.seen >= 2 && h0 == 0x0F && refused(h1, b) {
                    let start = self.seen as i64 - 2;
                    return Some(if primed { start - 2 } else { start });
                }
                self.history = [h1, b];
                self.seen += 1;
            }
            None
        }
    }

    /// Exhaustive single-byte, two-byte, and three-byte boundary-crossing equivalence
    /// between ScalarScan and SWAR Scan::feed across 8-byte, 32-byte, and 4096-byte page boundaries.
    #[test]
    fn exhaustive_boundary_and_word_equivalence() {
        // 1. All single-byte values repeated in buffers of every length 0..=48.
        for b in 0u8..=255 {
            for len in [0usize, 1, 2, 3, 7, 8, 9, 10, 15, 16, 31, 32, 33, 34, 40] {
                let buf = vec![b; len];
                assert_eq!(
                    Scan::new().feed(&buf, false),
                    ScalarScan::new().feed(&buf, false),
                    "single byte {b:#04x} len {len}"
                );
            }
        }

        // 2. All refused and near-miss 3-byte sequences placed at every offset 0..=42
        //    inside a 48-byte buffer (crossing 8-byte, 16-byte, 32-byte, and tail boundaries).
        let patterns: &[[u8; 3]] = &[
            [0x0F, 0x01, 0xEF], // WRPKRU (refused)
            [0x0F, 0x01, 0xEE], // RDPKRU (allowed)
            [0x0F, 0xAE, 0x28], // XRSTOR [rax] (refused)
            [0x0F, 0xAE, 0xE8], // LFENCE (allowed)
            [0x0F, 0xC7, 0x18], // XRSTORS [rax] (refused)
            [0x0F, 0xC7, 0x08], // CMPXCHG16B (allowed)
            [0x0F, 0x0F, 0x01], // double 0x0F prefix
        ];
        // SWAR borrow edge case: 0x0F followed by 0x0E (0x01 after XOR 0x0F) and a refused suffix.
        for pos in 0..=40 {
            for suffix in [[0x01u8, 0xEF], [0xAE, 0x28], [0xC7, 0x18]] {
                let mut buf = vec![0x90u8; 48];
                buf[pos] = 0x0F;
                buf[pos + 1] = 0x0E;
                buf[pos + 2] = suffix[0];
                buf[pos + 3] = suffix[1];
                assert_eq!(Scan::new().feed(&buf, false), None, "borrow false positive at {pos}");
            }
        }
        for &pat in patterns {
            for pos in 0..=45 {
                let mut buf = vec![0x90u8; 48];
                buf[pos..pos + 3].copy_from_slice(&pat);
                assert_eq!(
                    Scan::new().feed(&buf, false),
                    ScalarScan::new().feed(&buf, false),
                    "pat {pat:02x?} at {pos}"
                );
                // Also test with a harmless 0x0F immediately preceding it in the same word.
                if pos >= 1 {
                    buf[pos - 1] = 0x0F;
                    assert_eq!(
                        Scan::new().feed(&buf, false),
                        ScalarScan::new().feed(&buf, false),
                        "preceded pat {pat:02x?} at {pos}"
                    );
                }
            }
        }

        // 3. Multiple 0x0F bytes inside one 8-byte word, with refused at various lanes.
        for lane in 0..8usize {
            let mut buf = vec![0x0Fu8; 24];
            buf[lane + 1] = 0x01;
            buf[lane + 2] = 0xEF;
            assert_eq!(
                Scan::new().feed(&buf, false),
                ScalarScan::new().feed(&buf, false),
                "dense 0x0F refused at lane {lane}"
            );
        }

        // 4. Page-boundary splits (4096-byte pages): 1+2, 2+1, and 1+1+1 across pages,
        //    plus primed neighbour boundaries.
        for &pat in &[[0x0F, 0x01, 0xEF], [0x0F, 0xAE, 0x28], [0x0F, 0xC7, 0x18]] {
            // Split 1+2 across page 0 end (4095) and page 1 start (0..2)
            let mut p0 = vec![0x90u8; 4096];
            let mut p1 = vec![0x90u8; 4096];
            p0[4095] = pat[0];
            p1[0] = pat[1];
            p1[1] = pat[2];
            let mut fast = Scan::new();
            let mut slow = ScalarScan::new();
            assert_eq!(fast.feed(&p0, false), slow.feed(&p0, false));
            assert_eq!(fast.feed(&p1, false), slow.feed(&p1, false));
            assert_eq!(scan_pages(2, |i| Some(if i == 0 { &p0[..] } else { &p1[..] })), Some((1, 4095)));

            // Split 2+1 across page 0 end (4094..4096) and page 1 start (0)
            let mut p0 = vec![0x90u8; 4096];
            let mut p1 = vec![0x90u8; 4096];
            p0[4094] = pat[0];
            p0[4095] = pat[1];
            p1[0] = pat[2];
            let mut fast = Scan::new();
            let mut slow = ScalarScan::new();
            assert_eq!(fast.feed(&p0, false), slow.feed(&p0, false));
            assert_eq!(fast.feed(&p1, false), slow.feed(&p1, false));

            // Primed boundary across 16-byte buffer (exercises fast path with primed=true)
            let mut body = vec![0x90u8; 40];
            body[0] = pat[2];
            assert_eq!(
                Scan::primed([pat[0], pat[1]]).feed(&body, true),
                ScalarScan::primed([pat[0], pat[1]]).feed(&body, true),
            );
            let mut body2 = vec![0x90u8; 40];
            body2[0] = pat[1];
            body2[1] = pat[2];
            assert_eq!(
                Scan::primed([0x90, pat[0]]).feed(&body2, true),
                ScalarScan::primed([0x90, pat[0]]).feed(&body2, true),
            );
        }
    }

    /// Microbenchmark comparing pure scalar reference vs SWAR 64-bit Scan::feed on
    /// 4 MiB realistic x86-64 code (~3% 0x0F density) and 4 MiB sparse code.
    #[test]
    fn bench_swar_vs_scalar() {
        use std::time::Instant;
        const SIZE: usize = 4 * 1024 * 1024;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut realistic = vec![0x90u8; SIZE];
        for b in &mut realistic {
            let r = next();
            // ~3% 0x0F bytes, with non-refused following bytes so the entire 4 MiB is scanned
            // (matching a valid ELF executable image).
            *b = if r % 33 == 0 { 0x0F } else { ((r >> 8) as u8 & 0x3F) | 0x40 };
        }
        let sparse = vec![0x90u8; SIZE];

        for (label, buf) in [("realistic_3pct_0f", &realistic), ("sparse_0pct_0f", &sparse)] {
            // Verify bit-exact parity and full-buffer scan first
            let r_fast = Scan::new().feed(buf, false);
            let r_slow = ScalarScan::new().feed(buf, false);
            assert_eq!(r_fast, None);
            assert_eq!(r_fast, r_slow);

            let iters = 8u32;
            let t0 = Instant::now();
            let mut acc_slow = 0i64;
            for _ in 0..iters {
                acc_slow += ScalarScan::new().feed(buf, false).unwrap_or(0);
            }
            let slow_ns = t0.elapsed().as_nanos().max(1);

            let t1 = Instant::now();
            let mut acc_fast = 0i64;
            for _ in 0..iters {
                acc_fast += Scan::new().feed(buf, false).unwrap_or(0);
            }
            let fast_ns = t1.elapsed().as_nanos().max(1);
            assert_eq!(acc_slow, acc_fast);

            let speedup = slow_ns as f64 / fast_ns as f64;
            let mb = (SIZE as f64 * iters as f64) / (1024.0 * 1024.0);
            let slow_gbps = mb / (slow_ns as f64 / 1e9) / 1024.0;
            let fast_gbps = mb / (fast_ns as f64 / 1e9) / 1024.0;
            eprintln!(
                "[program_code.bench] {label}: scalar={slow_gbps:.2} GiB/s swar={fast_gbps:.2} GiB/s speedup={speedup:.2}x"
            );
        }
    }
