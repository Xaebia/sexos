// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive oracle, adversarial O(N+M), and hardware guard-page verification for
//! `sex_libc::{string, string_ext}` SWAR, 256-bit LUT, and Two-Way implementations.

use core::ffi::{c_char, c_int, c_void};
use core::ptr::null_mut;
use sex_libc::string::{
    memchr, strcat, strcasecmp, strchr, strcmp, strcoll, strcpy, strcspn, strncasecmp, strncmp,
    strncpy, strnlen, strpbrk, strrchr, strspn, strstr, strtok_r,
};
use sex_libc::string_ext::{
    memccpy, memmem, mempcpy, memrchr, stpcpy, stpncpy, strcasestr, strchrnul, strlcat, strlcpy,
    strncat, strsep,
};

// ── Verbatim byte-by-byte reference oracles ──────────────────────────────────

unsafe fn oracle_strlen(s: *const c_char) -> usize {
    let mut n = 0;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe fn oracle_strnlen(s: *const c_char, max: usize) -> usize {
    let mut n = 0;
    while n < max && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe fn oracle_strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    for i in 0..n {
        let (x, y) = unsafe { (*a.add(i) as u8, *b.add(i) as u8) };
        if x != y || x == 0 {
            return x as c_int - y as c_int;
        }
    }
    0
}

unsafe fn oracle_strncasecmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    for i in 0..n {
        let (x, y) = unsafe {
            (
                (*a.add(i) as u8).to_ascii_lowercase(),
                (*b.add(i) as u8).to_ascii_lowercase(),
            )
        };
        if x != y || x == 0 {
            return x as c_int - y as c_int;
        }
    }
    0
}

unsafe fn oracle_strchr(s: *const c_char, c: c_int) -> *mut c_char {
    let c = c as u8;
    let mut p = s;
    loop {
        let x = unsafe { *p } as u8;
        if x == c {
            return p as *mut c_char;
        }
        if x == 0 {
            return null_mut();
        }
        p = unsafe { p.add(1) };
    }
}

unsafe fn oracle_strchrnul(s: *const c_char, c: c_int) -> *mut c_char {
    let mut p = s;
    while unsafe { *p } != 0 && unsafe { *p } as u8 != c as u8 {
        p = unsafe { p.add(1) };
    }
    p as *mut c_char
}

unsafe fn oracle_strrchr(s: *const c_char, c: c_int) -> *mut c_char {
    let c = c as u8;
    let n = unsafe { oracle_strlen(s) };
    for i in (0..=n).rev() {
        if unsafe { *s.add(i) } as u8 == c {
            return unsafe { s.add(i) } as *mut c_char;
        }
    }
    null_mut()
}

unsafe fn oracle_memchr(s: *const u8, c: c_int, n: usize) -> *mut u8 {
    for i in 0..n {
        if unsafe { *s.add(i) } == c as u8 {
            return unsafe { s.add(i) } as *mut u8;
        }
    }
    null_mut()
}

unsafe fn oracle_memrchr(s: *const u8, c: c_int, n: usize) -> *mut u8 {
    for i in (0..n).rev() {
        if unsafe { *s.add(i) } == c as u8 {
            return unsafe { s.add(i) } as *mut u8;
        }
    }
    null_mut()
}

fn oracle_in_set(set: &[u8], c: u8) -> bool {
    set.contains(&c)
}

fn oracle_strspn(s: &[u8], accept: &[u8]) -> usize {
    s.iter().take_while(|&&b| oracle_in_set(accept, b)).count()
}

fn oracle_strcspn(s: &[u8], reject: &[u8]) -> usize {
    s.iter().take_while(|&&b| !oracle_in_set(reject, b)).count()
}

fn oracle_strstr(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn oracle_strcasestr(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle))
}

/// Helper: places `bytes` (plus trailing NUL if `nul == true`) at alignment offset `align`
/// (`0..=15`) inside an aligned backing buffer filled with sentinel `0xA5` outside the slice.
struct AlignedBuf {
    raw: Vec<u64>,
    offset: usize,
}

impl AlignedBuf {
    fn new(bytes: &[u8], align: usize, nul: bool) -> Self {
        let extra = usize::from(nul);
        let total = align + bytes.len() + extra + 16;
        let words = total.div_ceil(8);
        let mut raw = vec![0xA5A5_A5A5_A5A5_A5A5u64; words];
        let base = raw.as_mut_ptr().cast::<u8>();
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(align), bytes.len());
            if nul {
                *base.add(align + bytes.len()) = 0;
            }
        }
        Self { raw, offset: align }
    }

    fn as_cptr(&self) -> *const c_char {
        unsafe { self.raw.as_ptr().cast::<u8>().add(self.offset).cast::<c_char>() }
    }

    fn as_mut_cptr(&mut self) -> *mut c_char {
        unsafe { self.raw.as_mut_ptr().cast::<u8>().add(self.offset).cast::<c_char>() }
    }

    fn as_u8ptr(&self) -> *const u8 {
        unsafe { self.raw.as_ptr().cast::<u8>().add(self.offset) }
    }

    fn as_vptr(&self) -> *const c_void {
        self.as_u8ptr().cast::<c_void>()
    }
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u8(&mut self) -> u8 {
        (self.next() & 0xFF) as u8
    }
    fn next_nonzero_u8(&mut self) -> u8 {
        let b = self.next_u8();
        if b == 0 { 1 } else { b }
    }
}

// ── 1. SWAR length and character-search tests ────────────────────────────────

#[test]
fn strnlen_all_alignments_lengths_and_limits() {
    let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);
    for len in 0..=130 {
        let data: Vec<u8> = (0..len)
            .map(|i| match i % 7 {
                0 => 0x01,
                1 => 0x7F,
                2 => 0x80,
                3 => 0x81,
                4 => 0xFE,
                5 => 0xFF,
                _ => rng.next_nonzero_u8(),
            })
            .collect();
        for align in 0..=15 {
            let buf = AlignedBuf::new(&data, align, true);
            let p = buf.as_cptr();
            // Unbounded (`usize::MAX`)
            assert_eq!(unsafe { strnlen(p, usize::MAX) }, len);
            // Boundary limits: 0, 1, len-1, len, len+1, len+9
            let mut limits = vec![0, 1, 7, 8, 9, 15, 16, len, len + 1, len + 9];
            if len > 0 {
                limits.push(len - 1);
            }
            if len > 8 {
                limits.push(len - 8);
            }
            for max in limits {
                let got = unsafe { strnlen(p, max) };
                let exp = unsafe { oracle_strnlen(p, max) };
                assert_eq!(got, exp, "strnlen len={len} align={align} max={max}");
            }
        }
    }
    // n == 0 must not dereference pointer.
    assert_eq!(unsafe { strnlen(core::ptr::null(), 0) }, 0);
}

#[test]
fn strchr_strrchr_strchrnul_memchr_memrchr_exhaustive() {
    // Include critical SWAR borrow-trap bytes: 0x00, 0x01, 0x02, 0x7F, 0x80, 0x81, 0xFE, 0xFF.
    let special_bytes: [u8; 12] = [0x00, 0x01, 0x02, 0x60, 0x61, 0x7E, 0x7F, 0x80, 0x81, 0xC0, 0xFE, 0xFF];

    for len in 0..=130 {
        // Fill with non-zero pattern containing borrow-trap neighbors.
        let mut cdata: Vec<u8> = (0..len)
            .map(|i| {
                let b = ((i * 37 + 1) & 0xFF) as u8;
                if b == 0 { 0x01 } else { b }
            })
            .collect();
        // Inject specific borrow-trap pairs near start, middle, and end.
        if len >= 2 {
            cdata[0] = 0x61;
            cdata[1] = 0x60; // 'a' followed by '`' (0x61 ^ 0x60 = 0x01!)
        }
        if len >= 10 {
            cdata[len - 2] = 0x80;
            cdata[len - 1] = 0x81;
        }
        for align in 0..=15 {
            let buf = AlignedBuf::new(&cdata, align, true);
            let cp = buf.as_cptr();
            let vp = buf.as_vptr();
            let up = buf.as_u8ptr();
            for &b in &special_bytes {
                // Also test c_int truncation (negative and > 255).
                for c_val in [b as c_int, (b as c_int) | 0x300, (b as i8) as c_int] {
                    assert_eq!(
                        unsafe { strchr(cp, c_val) },
                        unsafe { oracle_strchr(cp, c_val) },
                        "strchr len={len} align={align} b={b:#x} c_val={c_val}"
                    );
                    assert_eq!(
                        unsafe { strchrnul(cp, c_val) },
                        unsafe { oracle_strchrnul(cp, c_val) },
                        "strchrnul len={len} align={align} b={b:#x} c_val={c_val}"
                    );
                    assert_eq!(
                        unsafe { strrchr(cp, c_val) },
                        unsafe { oracle_strrchr(cp, c_val) },
                        "strrchr len={len} align={align} b={b:#x} c_val={c_val}"
                    );
                    assert_eq!(
                        unsafe { memchr(vp, c_val, len) },
                        unsafe { oracle_memchr(up, c_val, len).cast::<c_void>() },
                        "memchr len={len} align={align} b={b:#x} c_val={c_val}"
                    );
                    assert_eq!(
                        unsafe { memrchr(vp, c_val, len) },
                        unsafe { oracle_memrchr(up, c_val, len).cast::<c_void>() },
                        "memrchr len={len} align={align} b={b:#x} c_val={c_val}"
                    );
                }
            }
        }
    }

    // Explicit borrow-trap torture test for memrchr/memchr across ALL 256 byte values and all 8 lanes!
    for target in 0u8..=255 {
        let trap = target ^ 0x01; // XOR with target produces 0x01 right next to 0x00!
        let filler = target ^ 0x55;
        for lane in 0..8usize {
            let mut data = [filler; 24];
            // Place target at `8 + lane`, and trap right after at `8 + lane + 1`!
            data[8 + lane] = target;
            if 8 + lane + 1 < 24 {
                data[8 + lane + 1] = trap;
            }
            for align in 0..=7 {
                let buf = AlignedBuf::new(&data, align, false);
                let got_r = unsafe { memrchr(buf.as_vptr(), target as c_int, data.len()) };
                let exp_r = unsafe { oracle_memrchr(buf.as_u8ptr(), target as c_int, data.len()) };
                assert_eq!(
                    got_r,
                    exp_r.cast::<c_void>(),
                    "memrchr borrow trap target={target:#x} lane={lane} align={align}"
                );
                let got_f = unsafe { memchr(buf.as_vptr(), target as c_int, data.len()) };
                let exp_f = unsafe { oracle_memchr(buf.as_u8ptr(), target as c_int, data.len()) };
                assert_eq!(
                    got_f,
                    exp_f.cast::<c_void>(),
                    "memchr borrow trap target={target:#x} lane={lane} align={align}"
                );
            }
        }
    }

    // n == 0 must return null without dereferencing.
    assert!(unsafe { memchr(core::ptr::null(), b'a' as c_int, 0) }.is_null());
    assert!(unsafe { memrchr(core::ptr::null(), b'a' as c_int, 0) }.is_null());
    assert!(unsafe { memccpy(null_mut(), core::ptr::null(), b'a' as c_int, 0) }.is_null());
}

// ── 2. SWAR comparison tests (all 256 alignment pairs, high bits, case fold) ─

#[test]
fn strcmp_strncmp_strcasecmp_strncasecmp_all_alignments() {
    // All 16 x 16 = 256 alignment pairs across varied lengths and diff positions.
    let base: Vec<u8> = (0..64)
        .map(|i| match i % 8 {
            0 => b'A' + (i as u8 % 26),
            1 => b'a' + (i as u8 % 26),
            2 => 0x7F,
            3 => 0x80,
            4 => 0xC1, // 'A' | 0x80 — must NOT case-fold to 0xE1!
            5 => 0x01,
            6 => 0xFF,
            _ => b'[',
        })
        .collect();

    for align_a in 0..=15 {
        for align_b in 0..=15 {
            // Equal strings
            let ba = AlignedBuf::new(&base, align_a, true);
            let bb = AlignedBuf::new(&base, align_b, true);
            assert_eq!(unsafe { strcmp(ba.as_cptr(), bb.as_cptr()) }, 0);
            assert_eq!(unsafe { strcasecmp(ba.as_cptr(), bb.as_cptr()) }, 0);

            // Differing bytes at key positions across alignments
            for &pos in &[0usize, 1, 7, 8, 9, 15, 16, 23, 31, 63] {
                let mut other = base.clone();
                other[pos] = other[pos].wrapping_add(1);
                if other[pos] == 0 {
                    other[pos] = 1;
                }
                let bo = AlignedBuf::new(&other, align_b, true);
                let got = unsafe { strcmp(ba.as_cptr(), bo.as_cptr()) };
                let exp = unsafe { oracle_strncmp(ba.as_cptr(), bo.as_cptr(), usize::MAX) };
                assert_eq!(got, exp, "strcmp a={align_a} b={align_b} pos={pos}");

                for &n in &[0usize, pos, pos + 1, pos + 8, 64, 80] {
                    let got_n = unsafe { strncmp(ba.as_cptr(), bo.as_cptr(), n) };
                    let exp_n = unsafe { oracle_strncmp(ba.as_cptr(), bo.as_cptr(), n) };
                    assert_eq!(got_n, exp_n, "strncmp a={align_a} b={align_b} pos={pos} n={n}");

                    let got_c = unsafe { strncasecmp(ba.as_cptr(), bo.as_cptr(), n) };
                    let exp_c = unsafe { oracle_strncasecmp(ba.as_cptr(), bo.as_cptr(), n) };
                    assert_eq!(got_c, exp_c, "strncasecmp a={align_a} b={align_b} pos={pos} n={n}");
                }
            }
        }
    }

    // Unsigned-char sign semantics & ASCII case boundaries across ALL 256 byte pairs vs oracle.
    let edge_bytes: [u8; 16] = [
        0x00, 0x01, b'@', b'A', b'M', b'Z', b'[', b'`', b'a', b'm', b'z', b'{', 0x7F, 0x80, 0xC1,
        0xFF,
    ];
    for &x in &edge_bytes {
        for &y in &edge_bytes {
            for prefix_len in [0usize, 3, 8, 15, 24] {
                let mut a = vec![b'X'; prefix_len];
                let mut b = vec![b'x'; prefix_len];
                a.push(x);
                b.push(y);
                a.push(b'!');
                b.push(b'?');
                // Test both aligned and misaligned (offset 0 vs 3)
                for (aa, ab) in [(0, 0), (0, 3), (5, 2), (7, 1)] {
                    let ba = AlignedBuf::new(&a, aa, true);
                    let bb = AlignedBuf::new(&b, ab, true);
                    assert_eq!(
                        unsafe { strcasecmp(ba.as_cptr(), bb.as_cptr()) },
                        unsafe { oracle_strncasecmp(ba.as_cptr(), bb.as_cptr(), usize::MAX) },
                        "strcasecmp x={x:#x} y={y:#x} pfx={prefix_len} aa={aa} ab={ab}"
                    );
                    // For strcmp use identical prefix 'X'
                    let mut a_exact = vec![b'X'; prefix_len];
                    let mut b_exact = vec![b'X'; prefix_len];
                    a_exact.push(x);
                    b_exact.push(y);
                    a_exact.push(b'!');
                    b_exact.push(b'?');
                    let bae = AlignedBuf::new(&a_exact, aa, true);
                    let bbe = AlignedBuf::new(&b_exact, ab, true);
                    assert_eq!(
                        unsafe { strcmp(bae.as_cptr(), bbe.as_cptr()) },
                        unsafe { oracle_strncmp(bae.as_cptr(), bbe.as_cptr(), usize::MAX) },
                        "strcmp x={x:#x} y={y:#x} pfx={prefix_len} aa={aa} ab={ab}"
                    );
                }
            }
        }
    }

    // Specific C unsigned char check: 0x80 > 0x7F, 0xFF > 0x01.
    let s80 = AlignedBuf::new(&[0x80], 0, true);
    let s7f = AlignedBuf::new(&[0x7F], 0, true);
    assert!(unsafe { strcmp(s80.as_cptr(), s7f.as_cptr()) } > 0);
    assert!(unsafe { strcasecmp(s80.as_cptr(), s7f.as_cptr()) } > 0);
    // n == 0 must not dereference pointers.
    assert_eq!(unsafe { strncmp(core::ptr::null(), core::ptr::null(), 0) }, 0);
    assert_eq!(unsafe { strncasecmp(core::ptr::null(), core::ptr::null(), 0) }, 0);
}

// ── 3. 256-bit LUT set-scan tests (strspn, strcspn, strpbrk, strtok_r, strsep)

#[test]
fn set_scan_functions_exhaustive() {
    let all_non_nul: Vec<u8> = (1u8..=255).collect();
    let sets: Vec<Vec<u8>> = vec![
        vec![],
        vec![b','],
        vec![0x80],
        vec![0xFF],
        vec![b' ', b'\t', b'\r', b'\n'],
        vec![b',', b';', b':', b'|', 0x80, 0xFF, 0x01],
        all_non_nul.clone(),
        (128u8..=255).collect(),
    ];

    let inputs: Vec<Vec<u8>> = vec![
        vec![],
        b"   \t\nhello,world;foo".to_vec(),
        b",,,,,,,".to_vec(),
        vec![0x80, 0x81, 0xFF, 0x01, b'a', b'b', 0xFE],
        (1u8..=255).collect(),
        vec![b'a'; 129],
    ];

    for set in &sets {
        let sbuf = AlignedBuf::new(set, 3, true);
        for inp in &inputs {
            for align in [0usize, 1, 7, 8, 13] {
                let ibuf = AlignedBuf::new(inp, align, true);
                let got_spn = unsafe { strspn(ibuf.as_cptr(), sbuf.as_cptr()) };
                let exp_spn = oracle_strspn(inp, set);
                assert_eq!(got_spn, exp_spn, "strspn align={align} set_len={}", set.len());

                let got_cspn = unsafe { strcspn(ibuf.as_cptr(), sbuf.as_cptr()) };
                let exp_cspn = oracle_strcspn(inp, set);
                assert_eq!(got_cspn, exp_cspn, "strcspn align={align} set_len={}", set.len());

                let got_pbrk = unsafe { strpbrk(ibuf.as_cptr(), sbuf.as_cptr()) };
                let exp_pbrk = if exp_cspn == inp.len() {
                    null_mut()
                } else {
                    unsafe { ibuf.as_cptr().add(exp_cspn) as *mut c_char }
                };
                assert_eq!(got_pbrk, exp_pbrk, "strpbrk align={align} set_len={}", set.len());
            }
        }
    }

    // strtok_r and strsep: consecutive delimiters, empty tokens, empty delim, multi-byte delim, high bytes.
    let cases: &[(&[u8], &[u8])] = &[
        (b"", b","),
        (b",,,", b","),
        (b"a,b,,c,", b","),
        (b",,alpha,,beta,gamma,,", b","),
        (b"  foo\t\nbar ; baz ", b" \t\n;"),
        (b"no_delims_here", b",;:"),
        (b"whole string", b""),
        (&[0x80, b'a', 0xFF, 0x80, b'b', b'c', 0xFF], &[0x80, 0xFF]),
    ];

    for &(input, delim) in cases {
        let dbuf = AlignedBuf::new(delim, 1, true);

        // strtok_r: skips leading & consecutive delimiters, never emits empty tokens.
        let mut tbuf = AlignedBuf::new(input, 5, true);
        let mut save = null_mut();
        let mut got_toks: Vec<Vec<u8>> = Vec::new();
        let mut tok = unsafe { strtok_r(tbuf.as_mut_cptr(), dbuf.as_cptr(), &mut save) };
        while !tok.is_null() {
            let n = unsafe { oracle_strlen(tok) };
            let slice = unsafe { core::slice::from_raw_parts(tok.cast::<u8>(), n) };
            got_toks.push(slice.to_vec());
            tok = unsafe { strtok_r(null_mut(), dbuf.as_cptr(), &mut save) };
        }
        let exp_toks: Vec<Vec<u8>> = if delim.is_empty() {
            if input.is_empty() { vec![] } else { vec![input.to_vec()] }
        } else {
            input
                .split(|b| delim.contains(b))
                .filter(|s| !s.is_empty())
                .map(|s| s.to_vec())
                .collect()
        };
        assert_eq!(got_toks, exp_toks, "strtok_r input={input:?} delim={delim:?}");

        // strsep: preserves empty tokens between consecutive delimiters and at boundaries.
        let mut sbuf = AlignedBuf::new(input, 3, true);
        let mut cursor = sbuf.as_mut_cptr();
        let mut got_seps: Vec<Vec<u8>> = Vec::new();
        loop {
            let t = unsafe { strsep(&mut cursor, dbuf.as_cptr()) };
            if t.is_null() {
                break;
            }
            let n = unsafe { oracle_strlen(t) };
            let slice = unsafe { core::slice::from_raw_parts(t.cast::<u8>(), n) };
            got_seps.push(slice.to_vec());
        }
        let exp_seps: Vec<Vec<u8>> = if delim.is_empty() {
            vec![input.to_vec()]
        } else {
            input.split(|b| delim.contains(b)).map(|s| s.to_vec()).collect()
        };
        assert_eq!(got_seps, exp_seps, "strsep input={input:?} delim={delim:?}");
    }

    // strsep with *sp == NULL returns NULL.
    let mut null_cursor: *mut c_char = null_mut();
    let d = AlignedBuf::new(b",", 0, true);
    assert!(unsafe { strsep(&mut null_cursor, d.as_cptr()) }.is_null());
}

// ── 4. Two-Way substring search (`strstr`, `strcasestr`, `memmem`) ───────────

#[test]
fn substring_search_exhaustive_oracle() {
    // All periodic and non-periodic binary needles of lengths 0..=9 (hits every Two-Way branch!).
    let mut hay = Vec::new();
    let mut rng = XorShift64(0xCAFE_BABE_DEAD_BEEF);
    // Structured periodic + random binary haystack (length 260)
    hay.extend_from_slice(b"xxbaabaabaabaa");
    hay.extend_from_slice(b"xxbaabaaabaabaa");
    hay.extend_from_slice(b"abcaabcabcaabcab");
    hay.extend_from_slice(b"abaababaaabaababaa");
    for _ in 0..200 {
        hay.push(if rng.next() & 1 == 0 { b'a' } else { b'b' });
    }
    let hbuf = AlignedBuf::new(&hay, 5, true);

    // Every single binary needle of length 0..=8 (511 needles!)
    for len in 0..=8 {
        for mask in 0u32..(1u32 << len) {
            let needle: Vec<u8> = (0..len)
                .map(|bit| if (mask >> bit) & 1 == 0 { b'a' } else { b'b' })
                .collect();
            let nbuf = AlignedBuf::new(&needle, len % 8, true);

            let exp = oracle_strstr(&hay, &needle);
            let got_ss = unsafe { strstr(hbuf.as_cptr(), nbuf.as_cptr()) };
            let got_mm = unsafe { memmem(hbuf.as_vptr(), hay.len(), nbuf.as_vptr(), needle.len()) };

            match exp {
                Some(idx) => {
                    assert_eq!(got_ss as usize - hbuf.as_cptr() as usize, idx, "strstr {needle:?}");
                    assert_eq!(got_mm as usize - hbuf.as_vptr() as usize, idx, "memmem {needle:?}");
                }
                None => {
                    assert!(got_ss.is_null(), "strstr expected null for {needle:?}");
                    assert!(got_mm.is_null(), "memmem expected null for {needle:?}");
                }
            }
        }
    }

    // Specific tricky periodic patterns from Crochemore-Perrin / musl analysis
    let tricky: &[(&[u8], &[u8])] = &[
        (b"xxbaabaaabaabaa", b"aabaabaa"),
        (b"zzabaababaabaababaa", b"abaababaa"),
        (b"zzabcaabcabcaabcab", b"abcaabcab"),
        (b"gcagagaggcagagag", b"gcagagag"),
        (b"a", b"ab"),
        (b"ab", b"abc"),
        (b"abc", b"abcd"),
        (b"abcd", b"abcde"),
        (b"", b""),
        (b"abc", b""),
        (b"", b"a"),
        (b"aaaaa", b"aaaa"),
        (b"baaaaa", b"aaaa"),
        (b"aaaaab", b"aaaab"),
    ];
    for &(h, n) in tricky {
        for align in [0usize, 1, 7, 8, 15] {
            let hb = AlignedBuf::new(h, align, true);
            let nb = AlignedBuf::new(n, (align + 3) % 16, true);
            let exp = oracle_strstr(h, n);
            let got_ss = unsafe { strstr(hb.as_cptr(), nb.as_cptr()) };
            let got_cs = unsafe { strcasestr(hb.as_cptr(), nb.as_cptr()) };
            let got_mm = unsafe { memmem(hb.as_vptr(), h.len(), nb.as_vptr(), n.len()) };
            let norm = |p: *mut c_char| {
                if p.is_null() { None } else { Some(p as usize - hb.as_cptr() as usize) }
            };
            assert_eq!(norm(got_ss), exp, "strstr h={h:?} n={n:?} align={align}");
            assert_eq!(norm(got_cs), exp, "strcasestr h={h:?} n={n:?} align={align}");
            let mm_idx = if got_mm.is_null() {
                None
            } else {
                Some(got_mm as usize - hb.as_vptr() as usize)
            };
            assert_eq!(mm_idx, exp, "memmem h={h:?} n={n:?} align={align}");
        }
    }

    // Binary memmem with embedded NUL bytes and high-bit bytes.
    let bin_hay: Vec<u8> = vec![0x00, 0x01, 0x00, 0xFF, 0x80, 0x00, 0x01, 0x00, 0xFF, 0x80, 0x42];
    for start in 0..bin_hay.len() {
        for end in start..=bin_hay.len() {
            let needle = &bin_hay[start..end];
            let hb = AlignedBuf::new(&bin_hay, 3, false);
            let nb = AlignedBuf::new(needle, 5, false);
            let got = unsafe { memmem(hb.as_vptr(), bin_hay.len(), nb.as_vptr(), needle.len()) };
            let exp = oracle_strstr(&bin_hay, needle);
            let got_idx = if got.is_null() { None } else { Some(got as usize - hb.as_vptr() as usize) };
            assert_eq!(got_idx, exp, "binary memmem {needle:?}");
        }
    }
    // memmem with nl == 0 returns hay without dereferencing.
    let sentinel = 0x1234usize as *const c_void;
    assert_eq!(unsafe { memmem(sentinel, 0, core::ptr::null(), 0) }, sentinel as *mut c_void);

    // Long needles (> 255 bytes) exercising u8 shift saturation + ByteSet full-l jumps!
    for needle_len in [255usize, 256, 300, 777] {
        let mut long_hay = vec![b'z'; 3000];
        let mut long_needle: Vec<u8> = (0..needle_len)
            .map(|i| b'a' + (i % 13) as u8)
            .collect();
        // Inject near-match prefix then true match at 1850
        long_hay[500..500 + needle_len - 1].copy_from_slice(&long_needle[..needle_len - 1]);
        long_hay[1850..1850 + needle_len].copy_from_slice(&long_needle);
        let hb = AlignedBuf::new(&long_hay, 2, true);
        let nb = AlignedBuf::new(&long_needle, 6, true);
        let got_ss = unsafe { strstr(hb.as_cptr(), nb.as_cptr()) };
        assert_eq!(got_ss as usize - hb.as_cptr() as usize, 1850);
        let got_mm = unsafe { memmem(hb.as_vptr(), long_hay.len(), nb.as_vptr(), long_needle.len()) };
        assert_eq!(got_mm as usize - hb.as_vptr() as usize, 1850);
        // Uppercase the needle and test strcasestr
        for b in &mut long_needle {
            *b = b.to_ascii_uppercase();
        }
        let nbu = AlignedBuf::new(&long_needle, 4, true);
        let got_cs = unsafe { strcasestr(hb.as_cptr(), nbu.as_cptr()) };
        assert_eq!(got_cs as usize - hb.as_cptr() as usize, 1850);
    }
}

#[test]
fn strcasestr_ascii_case_and_high_bit_boundaries() {
    // Verify 0xC1 ('A'|0x80) does NOT match 'a'/'A'/0xE1 ('a'|0x80), and '@'/'['/'`'/'{' don't cross-match.
    let hay = [
        b'@', b'[', b'`', b'{', 0xC1, 0xE1, b'H', b'e', b'L', b'l', b'O', b'w', b'O', b'r', b'L',
        b'd',
    ];
    let hb = AlignedBuf::new(&hay, 3, true);
    let probes: &[&[u8]] = &[
        b"@",
        b"[",
        b"`",
        b"{",
        &[0xC1],
        &[0xE1],
        b"a",
        b"A",
        b"hello",
        b"HELLO",
        b"HeLlOwOrLd",
        b"world",
        b"wO",
        b"OwO",
        b"lOwO",
        b"lOwOr",
        b"missing",
        &[0xC1, b'a'],
    ];
    for &p in probes {
        let nb = AlignedBuf::new(p, 1, true);
        let got = unsafe { strcasestr(hb.as_cptr(), nb.as_cptr()) };
        let got_idx = if got.is_null() { None } else { Some(got as usize - hb.as_cptr() as usize) };
        assert_eq!(got_idx, oracle_strcasestr(&hay, p), "strcasestr probe={p:?}");
    }
}

#[test]
fn twoway_linear_time_adversarial_periodic_and_fibonacci() {
    // 1. Classic quadratic killer: "a"^4095 + "b" in "a"^200_000 + "b"
    // Naive O(N*M) would perform ~820M byte comparisons; Two-Way performs ~400k (~< 5ms).
    let n_len = 4096usize;
    let h_len = 200_000usize;
    let mut hay = vec![b'a'; h_len];
    hay.push(b'b');
    let mut needle = vec![b'a'; n_len - 1];
    needle.push(b'b');
    let hb = AlignedBuf::new(&hay, 0, true);
    let nb = AlignedBuf::new(&needle, 0, true);

    let t0 = std::time::Instant::now();
    let r_ss = unsafe { strstr(hb.as_cptr(), nb.as_cptr()) };
    let r_mm = unsafe { memmem(hb.as_vptr(), hay.len(), nb.as_vptr(), needle.len()) };
    let r_cs = unsafe { strcasestr(hb.as_cptr(), nb.as_cptr()) };
    let elapsed = t0.elapsed();

    let expected = h_len + 1 - n_len;
    assert_eq!(r_ss as usize - hb.as_cptr() as usize, expected);
    assert_eq!(r_mm as usize - hb.as_vptr() as usize, expected);
    assert_eq!(r_cs as usize - hb.as_cptr() as usize, expected);
    assert!(
        elapsed.as_millis() < 500,
        "Two-Way quadratic regression: took {elapsed:?} for 200k x 4k periodic search"
    );

    // 2. Alternating-case periodic killer for strcasestr: "aB"^2000 + "C" in "Ab"^100_000 + "c"
    let mut ahay = Vec::with_capacity(200_001);
    for _ in 0..100_000 {
        ahay.extend_from_slice(b"Ab");
    }
    ahay.push(b'c');
    let mut aneedle = Vec::with_capacity(4_001);
    for _ in 0..2_000 {
        aneedle.extend_from_slice(b"aB");
    }
    aneedle.push(b'C');
    let ahb = AlignedBuf::new(&ahay, 1, true);
    let anb = AlignedBuf::new(&aneedle, 3, true);
    let r_acs = unsafe { strcasestr(ahb.as_cptr(), anb.as_cptr()) };
    assert_eq!(r_acs as usize - ahb.as_cptr() as usize, 200_001 - 4_001);

    // 3. Fibonacci string: classic Boyer-Moore / naive pathological input!
    let mut f_prev = b"a".to_vec();
    let mut f_curr = b"ab".to_vec();
    let mut fib_needle = Vec::new();
    for step in 2..=23 {
        let mut next = f_curr.clone();
        next.extend_from_slice(&f_prev);
        f_prev = f_curr;
        f_curr = next;
        if step == 17 {
            fib_needle = f_curr.clone();
            // Flip last char so it doesn't match until we append an exact copy at the end!
            *fib_needle.last_mut().unwrap() = b'c';
        }
    }
    let mut fib_hay = f_curr;
    let fib_match_at = fib_hay.len();
    fib_hay.extend_from_slice(&fib_needle);
    let fhb = AlignedBuf::new(&fib_hay, 3, true);
    let fnb = AlignedBuf::new(&fib_needle, 5, true);
    let r_fib_ss = unsafe { strstr(fhb.as_cptr(), fnb.as_cptr()) };
    let r_fib_mm = unsafe { memmem(fhb.as_vptr(), fib_hay.len(), fnb.as_vptr(), fib_needle.len()) };
    assert_eq!(r_fib_ss as usize - fhb.as_cptr() as usize, fib_match_at);
    assert_eq!(r_fib_mm as usize - fhb.as_vptr() as usize, fib_match_at);
}

#[test]
fn memccpy_exact_semantics() {
    for len in 0..=66 {
        let src: Vec<u8> = (0..len).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        for align in [0usize, 1, 7, 8] {
            let sbuf = AlignedBuf::new(&src, align, false);
            for target in [0x00u8, 0x05, 0x7F, 0x80, 0xFF] {
                let mut dst = vec![0xCCu8; len + 16];
                let ret = unsafe {
                    memccpy(
                        dst.as_mut_ptr().cast(),
                        sbuf.as_vptr(),
                        target as c_int,
                        len,
                    )
                };
                match src.iter().position(|&b| b == target) {
                    Some(idx) => {
                        assert_eq!(ret as usize - dst.as_ptr() as usize, idx + 1);
                        assert_eq!(&dst[..=idx], &src[..=idx]);
                        assert!(dst[idx + 1..].iter().all(|&b| b == 0xCC));
                    }
                    None => {
                        assert!(ret.is_null());
                        assert_eq!(&dst[..len], &src[..]);
                        assert!(dst[len..].iter().all(|&b| b == 0xCC));
                    }
                }
            }
        }
    }
}

#[test]
fn copy_concat_and_strcoll_regression() {
    let src = AlignedBuf::new(b"hello_swar_world_1234567890", 3, true);
    let mut dst = [0xAAu8 as c_char; 64];
    unsafe {
        assert_eq!(strcpy(dst.as_mut_ptr(), src.as_cptr()), dst.as_mut_ptr());
        assert_eq!(strcmp(dst.as_ptr(), src.as_cptr()), 0);
        assert_eq!(strcoll(dst.as_ptr(), src.as_cptr()), 0);

        let suffix = AlignedBuf::new(b"_tail", 5, true);
        strcat(dst.as_mut_ptr(), suffix.as_cptr());
        let expected = AlignedBuf::new(b"hello_swar_world_1234567890_tail", 1, true);
        assert_eq!(strcmp(dst.as_ptr(), expected.as_cptr()), 0);

        let mut pad = [0x55u8 as c_char; 16];
        strncpy(pad.as_mut_ptr(), suffix.as_cptr(), 10);
        assert_eq!(strnlen(pad.as_ptr(), 10), 5);
        for i in 5..10 {
            assert_eq!(pad[i], 0);
        }
        assert_eq!(pad[10] as u8, 0x55);

        let mut b2 = [0u8 as c_char; 32];
        let end = stpcpy(b2.as_mut_ptr(), suffix.as_cptr());
        assert_eq!(end as usize - b2.as_ptr() as usize, 5);
        let end2 = stpncpy(end, src.as_cptr(), 4);
        assert_eq!(end2 as usize - b2.as_ptr() as usize, 9);

        let mut b3 = [0u8 as c_char; 8];
        assert_eq!(strlcpy(b3.as_mut_ptr(), src.as_cptr(), 8), 27);
        assert_eq!(strnlen(b3.as_ptr(), 8), 7);
        assert_eq!(strlcat(b3.as_mut_ptr(), suffix.as_cptr(), 8), 12);

        let mut b4 = [0u8 as c_char; 16];
        strcpy(b4.as_mut_ptr(), suffix.as_cptr());
        strncat(b4.as_mut_ptr(), src.as_cptr(), 5);
        assert_eq!(strcmp(b4.as_ptr(), AlignedBuf::new(b"_tailhello", 0, true).as_cptr()), 0);

        let mut b5 = [0u8; 8];
        let p = mempcpy(b5.as_mut_ptr().cast(), b"abcd".as_ptr().cast(), 4);
        assert_eq!(p as usize - b5.as_ptr() as usize, 4);
        assert_eq!(&b5[..4], b"abcd");
        assert_eq!(mempcpy(b5.as_mut_ptr().cast(), core::ptr::null(), 0), b5.as_mut_ptr().cast());
    }
}

// ── 5. Hardware MMU guard-page boundary safety tests (Linux & macOS) ─────────

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn hardware_guard_page_zero_overread_and_lazy_strstr() {
    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "macos")]
    const MAP_ANON: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const MAP_ANON: c_int = 0x20;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;

    extern "C" {
        fn sysconf(name: c_int) -> isize;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
    assert!(page >= 4096 && page.is_power_of_two());

    // Allocate 3 pages: [PROT_NONE guard] [RW data page] [PROT_NONE guard]
    let total = page * 3;
    let base = unsafe {
        mmap(
            null_mut(),
            total,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(base, usize::MAX as *mut c_void, "mmap failed");

    struct GuardMap(*mut c_void, usize);
    impl Drop for GuardMap {
        fn drop(&mut self) {
            unsafe {
                munmap(self.0, self.1);
            }
        }
    }
    let _guard = GuardMap(base, total);

    let data_start = unsafe { base.cast::<u8>().add(page) };
    let data_end = unsafe { data_start.add(page) };
    assert_eq!(unsafe { mprotect(base, page, PROT_NONE) }, 0);
    assert_eq!(unsafe { mprotect(data_end.cast(), page, PROT_NONE) }, 0);

    // A) End-of-page C strings: NUL sits at `data_end - 1` (immediately before PROT_NONE!).
    let needle_miss = AlignedBuf::new(b"XYZ_NEVER_MATCH", 0, true);
    let needle_short = AlignedBuf::new(b"ZZZ", 0, true);
    let delim = AlignedBuf::new(b",;:", 0, true);

    for len in 0..=65 {
        let start = unsafe { data_end.sub(len + 1) };
        unsafe {
            core::ptr::write_bytes(start, b'a', len);
            *data_end.sub(1) = 0;
        }
        let cp = start.cast::<c_char>();

        assert_eq!(unsafe { strnlen(cp, usize::MAX) }, len);
        assert_eq!(unsafe { strnlen(cp, len + 32) }, len);
        assert!(unsafe { strchr(cp, b'z' as c_int) }.is_null());
        assert_eq!(unsafe { strchr(cp, 0) } as usize, unsafe { data_end.sub(1) } as usize);
        assert_eq!(unsafe { strchrnul(cp, b'z' as c_int) } as usize, unsafe { data_end.sub(1) } as usize);
        assert_eq!(unsafe { strrchr(cp, 0) } as usize, unsafe { data_end.sub(1) } as usize);
        assert!(unsafe { strrchr(cp, b'z' as c_int) }.is_null());
        assert_eq!(unsafe { strcmp(cp, cp) }, 0);
        assert_eq!(unsafe { strcasecmp(cp, cp) }, 0);
        assert_eq!(unsafe { strspn(cp, AlignedBuf::new(b"a", 0, true).as_cptr()) }, len);
        assert_eq!(unsafe { strspn(cp, AlignedBuf::new(b"ab", 0, true).as_cptr()) }, len);
        assert_eq!(unsafe { strcspn(cp, delim.as_cptr()) }, len);
        assert!(unsafe { strpbrk(cp, delim.as_cptr()) }.is_null());
        assert!(unsafe { strstr(cp, needle_miss.as_cptr()) }.is_null());
        assert!(unsafe { strstr(cp, needle_short.as_cptr()) }.is_null());
        assert!(unsafe { strcasestr(cp, needle_miss.as_cptr()) }.is_null());
        assert!(unsafe { strcasestr(cp, needle_short.as_cptr()) }.is_null());

        // Compare against misaligned string at start-of-page (adjacent to leading PROT_NONE guard!)
        for lead_off in 0..=7 {
            let lead = unsafe { data_start.add(lead_off) };
            unsafe {
                core::ptr::write_bytes(lead, b'A', len);
                *lead.add(len) = 0;
            }
            let lcp = lead.cast::<c_char>();
            assert_eq!(unsafe { strcasecmp(cp, lcp) }, 0);
            assert_eq!(unsafe { strcasecmp(lcp, cp) }, 0);
            assert_eq!(unsafe { strncasecmp(cp, lcp, len + 16) }, 0);
            assert_eq!(unsafe { strncasecmp(lcp, cp, len + 16) }, 0);
        }
    }

    // B) Bounded non-NUL-terminated buffers flush against BOTH leading and trailing PROT_NONE!
    for n in 0..=65 {
        let tail_start = unsafe { data_end.sub(n) };
        unsafe { core::ptr::write_bytes(tail_start, b'M', n) };
        let lead_start = data_start;
        unsafe { core::ptr::write_bytes(lead_start, b'm', n) };

        assert_eq!(unsafe { strnlen(tail_start.cast(), n) }, n);
        assert_eq!(unsafe { strnlen(lead_start.cast(), n) }, n);
        assert!(unsafe { memchr(tail_start.cast(), b'Z' as c_int, n) }.is_null());
        assert!(unsafe { memchr(lead_start.cast(), b'Z' as c_int, n) }.is_null());
        assert!(unsafe { memrchr(tail_start.cast(), b'Z' as c_int, n) }.is_null());
        assert!(unsafe { memrchr(lead_start.cast(), b'Z' as c_int, n) }.is_null());
        assert_eq!(unsafe { strncmp(tail_start.cast(), tail_start.cast(), n) }, 0);
        assert_eq!(unsafe { strncasecmp(tail_start.cast(), lead_start.cast(), n) }, 0);
        assert_eq!(unsafe { strncasecmp(lead_start.cast(), tail_start.cast(), n) }, 0);
        // Misaligned bounded non-NUL buffers right against BOTH guards!
        for off in 1..=7 {
            if n + off <= page {
                let lead_off = unsafe { data_start.add(off) };
                unsafe { core::ptr::write_bytes(lead_off, b'M', n) };
                assert_eq!(unsafe { strncmp(tail_start.cast(), lead_off.cast(), n) }, 0);
                assert_eq!(unsafe { strncmp(lead_off.cast(), tail_start.cast(), n) }, 0);
            }
        }
    }

    // C) Lazy lookahead proof for `strstr` and `strcasestr`:
    // Fill the ENTIRE RW page with non-NUL 'x' (NO NUL byte anywhere before the PROT_NONE page!),
    // place a 12-byte needle at byte 5. Any upfront `strlen(hay)` would SIGSEGV on Page 2!
    unsafe {
        core::ptr::write_bytes(data_start, b'x', page);
        core::ptr::copy_nonoverlapping(b"FOUND_NEEDLE".as_ptr(), data_start.add(5), 12);
    }
    let lazy_n = AlignedBuf::new(b"FOUND_NEEDLE", 0, true);
    let lazy_n_lower = AlignedBuf::new(b"found_needle", 0, true);
    let hit_ss = unsafe { strstr(data_start.cast(), lazy_n.as_cptr()) };
    let hit_cs = unsafe { strcasestr(data_start.cast(), lazy_n_lower.as_cptr()) };
    assert_eq!(hit_ss as usize - data_start as usize, 5);
    assert_eq!(hit_cs as usize - data_start as usize, 5);
}
