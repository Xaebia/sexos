// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, edge/overflow/FD-limit security tests, and BEFORE->AFTER
//! `black_box` benchmarks for `sex-std`'s core PAL data structures and parsers.
use core::hint::black_box;
use sex_std::{args, elf_so, fd_table, net_ready, path, ring};
use std::collections::VecDeque;
use std::time::Instant;

// ---- Naive BEFORE reference implementations -----------------------------------------

fn ref_args_split(line: &[u8]) -> Vec<Vec<u8>> {
    let mut words = Vec::new();
    let mut word: Option<Vec<u8>> = None;
    let mut quoted = false;
    let mut i = 0;
    while i < line.len() {
        let b = line[i];
        match b {
            b'"' => { quoted = !quoted; word.get_or_insert_with(Vec::new); }
            b'\\' if quoted && matches!(line.get(i + 1), Some(b'"' | b'\\')) => {
                i += 1;
                word.get_or_insert_with(Vec::new).push(line[i]);
            }
            b' ' | b'\t' | b'\n' | b'\r' if !quoted => {
                if let Some(w) = word.take() { words.push(w); }
            }
            _ => word.get_or_insert_with(Vec::new).push(b),
        }
        i += 1;
    }
    if let Some(w) = word { words.push(w); }
    words
}

fn ref_args_join(words: &[&[u8]]) -> Vec<u8> {
    let mut line = Vec::new();
    for (i, word) in words.iter().enumerate() {
        if i > 0 { line.push(b' '); }
        if !word.is_empty() && !word.iter().any(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'"')) {
            line.extend_from_slice(word);
            continue;
        }
        line.push(b'"');
        for &b in word.iter() {
            if b == b'"' || b == b'\\' { line.push(b'\\'); }
            line.push(b);
        }
        line.push(b'"');
    }
    line
}

fn ref_path_resolve_from(base: &[u8], p: &[u8]) -> Result<Vec<u8>, path::Refused> {
    if p.contains(&0) { return Err(path::Refused::NotUtf8OrNul); }
    let absolute = p.first() == Some(&b'/') || p.starts_with(b"@/") || p == b"@";
    let mut parts: Vec<&[u8]> = if absolute { Vec::new() } else { base.split(|b| *b == b'/').filter(|x| !x.is_empty()).collect() };
    let mut granted = parts.first() == Some(&&b"@"[..]);
    for (i, part) in p.split(|b| *b == b'/').enumerate() {
        match part {
            b"" | b"." => {}
            b"@" if i == 0 => { parts.push(part); granted = true; }
            b".." => {
                if parts.is_empty() || granted && parts.len() == 1 { return Err(path::Refused::AboveFolder); }
                parts.pop();
            }
            x => parts.push(x),
        }
    }
    Ok(parts.join(&b'/'))
}

fn ref_text_window_push_trim(buf: &mut Vec<u8>, bytes: &[u8], cap: usize) {
    buf.extend_from_slice(bytes);
    if buf.len() > cap {
        let cut = buf.len() - cap;
        let at = buf[cut..].iter().position(|b| *b == b'\n').map_or(cut, |p| cut + p + 1);
        buf.drain(..at);
    }
}

fn ref_fd_insert(slots: &mut Vec<Option<u32>>, val: u32) -> i32 {
    match slots.iter().position(Option::is_none) {
        Some(i) => { slots[i] = Some(val); i as i32 }
        None => { slots.push(Some(val)); (slots.len() - 1) as i32 }
    }
}

fn ref_fd_dupfd(slots: &mut Vec<Option<u32>>, min_fd: i32, val: u32) -> i32 {
    let mut below = Vec::new();
    let d = loop {
        let d = ref_fd_insert(slots, val);
        if d >= min_fd { break d; }
        below.push(d);
    };
    for b in below {
        slots[b as usize] = None;
    }
    d
}

fn put_le(b: &mut [u8], at: usize, v: u64, n: usize) {
    b[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
}

fn gnu_hash_ref(name: &[u8]) -> u32 {
    let mut h = 5381u32;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
    }
    h
}

fn sysv_hash_ref(name: &[u8]) -> u32 {
    let mut h = 0u32;
    for &b in name {
        h = (h << 4).wrapping_add(b as u32);
        let g = h & 0xF000_0000;
        if g != 0 { h ^= g >> 24; }
        h &= !g;
    }
    h
}

/// Builds a valid synthetic ET_DYN ELF image with `n_exports` exported symbols
/// and either `DT_GNU_HASH` (`use_gnu = true`) or `DT_HASH` (`use_gnu = false`).
fn build_hashed_so(names: &[Vec<u8>], use_gnu: bool) -> (elf_so::Layout, Vec<u8>) {
    let sym_count = 1 + names.len();
    let strtab_off = 0x1000usize;
    let mut strtab = vec![0u8];
    let mut name_offs = Vec::with_capacity(names.len());
    for name in names {
        name_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(name);
        strtab.push(0);
    }
    let symtab_off = (strtab_off + strtab.len()).next_multiple_of(8);
    let symtab_len = sym_count * 24;
    let hash_off = (symtab_off + symtab_len).next_multiple_of(8);

    // Order symbols by GNU hash bucket if building DT_GNU_HASH.
    let nbuckets = (names.len() / 2).max(16).next_power_of_two();
    let mut order: Vec<(usize, u32)> = names.iter().enumerate().map(|(i, n)| (i, gnu_hash_ref(n))).collect();
    if use_gnu {
        order.sort_by_key(|&(_, h)| h as usize % nbuckets);
    }

    let mut hash_bytes = Vec::new();
    if use_gnu {
        let symoffset = 1u32;
        let bloom_size = 8usize;
        let bloom_shift = 6u32;
        let mut bloom = vec![0u64; bloom_size];
        let mut buckets = vec![0u32; nbuckets];
        let mut chains = vec![0u32; names.len()];
        for (pos, &(_, h)) in order.iter().enumerate() {
            let sym_idx = symoffset + pos as u32;
            let b_idx = (h as usize / 64) % bloom_size;
            bloom[b_idx] |= (1u64 << (h & 63)) | (1u64 << ((h >> bloom_shift) & 63));
            let bucket = h as usize % nbuckets;
            if buckets[bucket] == 0 {
                buckets[bucket] = sym_idx;
            }
            let is_last = pos + 1 == order.len() || (order[pos + 1].1 as usize % nbuckets) != bucket;
            chains[pos] = (h & !1) | u32::from(is_last);
        }
        hash_bytes.extend_from_slice(&(nbuckets as u32).to_le_bytes());
        hash_bytes.extend_from_slice(&symoffset.to_le_bytes());
        hash_bytes.extend_from_slice(&(bloom_size as u32).to_le_bytes());
        hash_bytes.extend_from_slice(&bloom_shift.to_le_bytes());
        for w in bloom { hash_bytes.extend_from_slice(&w.to_le_bytes()); }
        for b in buckets { hash_bytes.extend_from_slice(&b.to_le_bytes()); }
        for c in chains { hash_bytes.extend_from_slice(&c.to_le_bytes()); }
    } else {
        let mut buckets = vec![0u32; nbuckets];
        let mut chains = vec![0u32; sym_count];
        for (pos, &(orig_idx, _)) in order.iter().enumerate() {
            let sym_idx = (1 + pos) as u32;
            let h = sysv_hash_ref(&names[orig_idx]);
            let bucket = h as usize % nbuckets;
            chains[sym_idx as usize] = buckets[bucket];
            buckets[bucket] = sym_idx;
        }
        hash_bytes.extend_from_slice(&(nbuckets as u32).to_le_bytes());
        hash_bytes.extend_from_slice(&(sym_count as u32).to_le_bytes());
        for b in buckets { hash_bytes.extend_from_slice(&b.to_le_bytes()); }
        for c in chains { hash_bytes.extend_from_slice(&c.to_le_bytes()); }
    }

    let ro_end = (hash_off + hash_bytes.len()).next_multiple_of(elf_so::PAGE);
    let code_off = ro_end;
    let total_size = code_off + elf_so::PAGE;
    let mut file = vec![0u8; total_size];
    file[..6].copy_from_slice(b"\x7fELF\x02\x01");
    put_le(&mut file, 16, 3, 2);
    put_le(&mut file, 18, 62, 2);
    put_le(&mut file, 32, 64, 8);
    put_le(&mut file, 54, 56, 2);
    put_le(&mut file, 56, 3, 2);
    let mut ph = |i: usize, kind: u64, flags: u64, off: u64, len: u64| {
        let p = 64 + i * 56;
        put_le(&mut file, p, kind, 4);
        put_le(&mut file, p + 4, flags, 4);
        put_le(&mut file, p + 8, off, 8);
        put_le(&mut file, p + 16, off, 8);
        put_le(&mut file, p + 32, len, 8);
        put_le(&mut file, p + 40, len, 8);
        put_le(&mut file, p + 48, 8, 8);
    };
    ph(0, 1, 4, 0, ro_end as u64);
    ph(1, 1, 5, code_off as u64, elf_so::PAGE as u64);
    ph(2, 2, 6, 0x400, 0x100);

    file[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
    for (pos, &(orig_idx, _)) in order.iter().enumerate() {
        let s_at = symtab_off + (1 + pos) * 24;
        put_le(&mut file, s_at, name_offs[orig_idx] as u64, 4);
        file[s_at + 4] = 0x12; // STB_GLOBAL | STT_FUNC
        put_le(&mut file, s_at + 6, 1, 2);
        put_le(&mut file, s_at + 8, (code_off + (orig_idx * 4) % 0xF00) as u64, 8);
    }
    file[hash_off..hash_off + hash_bytes.len()].copy_from_slice(&hash_bytes);

    let hash_tag = if use_gnu { 0x6fff_fef5u64 } else { 4u64 };
    let dyn_entries = [
        (5u64, strtab_off as u64),
        (10, strtab.len() as u64),
        (6, symtab_off as u64),
        (11, 24),
        (hash_tag, hash_off as u64),
        (0, 0),
    ];
    for (i, (tag, val)) in dyn_entries.into_iter().enumerate() {
        put_le(&mut file, 0x400 + i * 16, tag, 8);
        put_le(&mut file, 0x408 + i * 16, val, 8);
    }

    let layout = elf_so::Layout::read(&file).unwrap();
    let mut image = vec![0u8; layout.size];
    layout.copy(&file, &mut image);
    (layout, image)
}

// ---- Parity Tests -------------------------------------------------------------------

#[test]
fn args_split_join_parity_and_c1_safety() {
    let cases: &[&[u8]] = &[
        b"",
        b"   \t\r\n  ",
        b"rg -n needle src/lib.rs",
        br#"open "My file.pdf" -p 3"#,
        br#""" "" x"#,
        br#""a\"b\\" c\d"#,
        br#""\a\b\c" "trailing\"#,
        br#"pre"mid space"post"#,
        // C1 & UTF-8 high bytes (>= 0x7F): DEL, C1 CSI (0x9B), UTF-8 multi-byte, raw 0xFF
        b"cmd \x7f\x80\x9b\x9f \xc3\xa9 \"quoted \x7f\x9b\xff\" \xfe",
        b"\"unclosed \x9b\x80 value",
    ];
    for &case in cases {
        assert_eq!(args::split(case), ref_args_split(case), "split mismatch on {:?}", case);
    }

    let word_sets: &[&[&[u8]]] = &[
        &[],
        &[b""],
        &[b"a", b"b c", b"", br#"q"x"#, br"back\slash", br#"\""#, b"tab\there"],
        &[b"\x7f\x80\x9b", b"c1 \x9b[31m", b"\xff\\\xfe\""],
    ];
    for &words in word_sets {
        let fast = args::join(words);
        let orig = ref_args_join(words);
        assert_eq!(fast, orig, "join mismatch on {:?}", words);
        let back = args::split(&fast);
        let expected: Vec<Vec<u8>> = words.iter().map(|w| w.to_vec()).collect();
        assert_eq!(back, expected);
    }
}

#[test]
fn path_resolve_parity_deep_and_security() {
    let bases: &[&[u8]] = &[b"", b"notes/2026", b"@/mnt/data/work", b"@/solo"];
    let paths: &[&[u8]] = &[
        b"",
        b"/",
        b".",
        b"./a/./b//c/",
        b"../sibling",
        b"../../..",
        b"/a/b/../c",
        b"/a/../../escape",
        b"@",
        b"@/",
        b"@/grant/sub/../file",
        b"@/grant/../..",
        b"a\0b",
        b"utf8/\xc3\xa9/\x7f\x9b/file",
    ];
    for &base in bases {
        for &p in paths {
            assert_eq!(
                path::resolve_from(base, p),
                ref_path_resolve_from(base, p),
                "resolve_from({:?}, {:?}) mismatch",
                base,
                p
            );
        }
    }

    // Deep path > 32 inline parts (exercises stack->heap spill and pop across boundary).
    let mut deep = Vec::new();
    for i in 0..48 {
        deep.extend_from_slice(format!("d{i}/").as_bytes());
    }
    deep.extend_from_slice(b"../../tail/./leaf");
    assert_eq!(path::resolve_from(b"root", &deep), ref_path_resolve_from(b"root", &deep));

    // resolve_below security boundary
    assert_eq!(path::resolve_below(b"a/b/../c").unwrap(), b"a/c");
    assert_eq!(path::resolve_below(b".."), Err(path::Refused::AboveFolder));
    assert_eq!(path::resolve_below(b"a/../../b"), Err(path::Refused::AboveFolder));
    assert_eq!(path::resolve_below(b"a\0b"), Err(path::Refused::NotUtf8OrNul));
    assert_eq!(path::resolve_below(b"@/x").unwrap(), b"@/x");
}

#[test]
fn ring_byte_ring_parity_wrap_and_dgram() {
    let mut fast = ring::ByteRing::new();
    let mut naive = VecDeque::<u8>::new();
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    for step in 0..400 {
        // Write a chunk (including bytes 0x00..=0xFF / C1 >= 0x7F)
        let wlen = (next() as usize % 512) + 1;
        let data: Vec<u8> = (0..wlen).map(|i| ((step + i) & 0xFF) as u8).collect();
        let w_fast = fast.write_bounded(&data, 4096);
        let w_naive = data.len().min(4096usize.saturating_sub(naive.len()));
        naive.extend(&data[..w_naive]);
        assert_eq!(w_fast, w_naive);
        assert_eq!(fast.len(), naive.len());

        // Peek at random skip across wrap boundaries
        let skip = next() as usize % (naive.len() + 4);
        let plen = next() as usize % 300;
        let mut pf = vec![0u8; plen];
        let nf = fast.peek_at(skip, &mut pf);
        let pn: Vec<u8> = naive.iter().skip(skip).take(plen).copied().collect();
        assert_eq!(nf, pn.len());
        assert_eq!(&pf[..nf], &pn[..]);

        // Read a partial chunk
        let rlen = (next() as usize % 400) + 1;
        let mut rf = vec![0u8; rlen];
        let got = fast.read_into(&mut rf);
        let mut rn = vec![0u8; rlen];
        let n_naive = rlen.min(naive.len());
        for (to, b) in rn[..n_naive].iter_mut().zip(naive.drain(..n_naive)) { *to = b; }
        assert_eq!(got, n_naive);
        assert_eq!(&rf[..got], &rn[..n_naive]);
    }
    // Drain remainder
    let mut rem_f = vec![0u8; fast.len() + 16];
    let n = fast.read_into(&mut rem_f);
    let rem_n: Vec<u8> = naive.drain(..).collect();
    assert_eq!(&rem_f[..n], &rem_n[..]);
    assert!(fast.is_empty());
}

#[test]
fn text_window_bit_exact_parity_with_vec_drain() {
    let cap = 256usize;
    let mut win = ring::TextWindow::new();
    let mut naive = Vec::<u8>::new();
    for i in 0..300 {
        let chunk = match i % 5 {
            0 => {
                let mut v = format!("line {i}: hello world ").into_bytes();
                v.extend_from_slice(b"\x7f\x9b\n");
                v
            }
            1 => vec![b'X'; 73], // no newline
            2 => b"\n\n".to_vec(),
            3 => vec![b'Y'; 300], // larger than cap without newline
            _ => format!("seg-{i}-end\n").into_bytes(),
        };
        win.push_bytes(&chunk);
        win.trim_to_cap(cap);
        ref_text_window_push_trim(&mut naive, &chunk, cap);
        assert_eq!(win.as_slice(), &naive[..], "mismatch at step {i}");
    }
    // Backspace pop parity
    for _ in 0..10 {
        assert_eq!(win.pop(), naive.pop());
    }
    assert_eq!(win.take_all(), naive);
    assert!(win.is_empty());
}

#[test]
fn fd_table_parity_and_security_limits() {
    let mut tbl = fd_table::FdTable::<u32>::new();
    tbl.init_stdio(0, 1, 2);
    let mut naive: Vec<Option<u32>> = vec![Some(0), Some(1), Some(2)];

    // Lowest-free-FD parity across multiple 64-bit bitmap words
    for i in 0..200u32 {
        assert_eq!(tbl.insert(100 + i).unwrap(), ref_fd_insert(&mut naive, 100 + i));
    }
    for &fd in &[0, 3, 63, 64, 65, 127, 128, 199] {
        assert_eq!(tbl.remove(fd), naive[fd as usize].take());
    }
    for i in 0..12u32 {
        assert_eq!(tbl.insert(500 + i).unwrap(), ref_fd_insert(&mut naive, 500 + i));
    }

    // F_DUPFD / insert_at_least parity across gaps and word boundaries
    for &min_fd in &[0, 3, 63, 64, 100, 250, 250, 512, 129] {
        let a = tbl.insert_at_least(min_fd, 9000 + min_fd as u32).unwrap();
        let b = ref_fd_dupfd(&mut naive, min_fd, 9000 + min_fd as u32);
        assert_eq!(a, b, "insert_at_least({min_fd}) mismatch");
    }

    // Every slot matches reference table
    for fd in 0..naive.len() as i32 {
        assert_eq!(tbl.get(fd).copied(), naive[fd as usize]);
    }

    // Security & overflow bounds
    assert_eq!(tbl.get(-1), None);
    assert_eq!(tbl.get(i32::MIN), None);
    assert_eq!(tbl.remove(-1), None);
    assert_eq!(tbl.insert_at_least(-1, 1), Err(fd_table::InsertAtError::Invalid));
    assert_eq!(tbl.insert_at_least(i32::MIN, 1), Err(fd_table::InsertAtError::Invalid));
    assert_eq!(tbl.insert_at_least(fd_table::MAX_FDS as i32, 1), Err(fd_table::InsertAtError::Invalid));
    assert_eq!(tbl.insert_at_least(i32::MAX, 1), Err(fd_table::InsertAtError::Invalid));

    // Exact MAX_FDS - 1 boundary + EMFILE exhaustion at MAX_FDS
    let top = (fd_table::MAX_FDS - 1) as i32;
    assert_eq!(tbl.insert_at_least(top, 42), Ok(top));
    assert_eq!(tbl.insert_at_least(top, 43), Err(fd_table::InsertAtError::TooMany));
    assert_eq!(tbl.remove(top), Some(42));
    assert_eq!(tbl.insert_at_least(top, 44), Ok(top));
}

#[test]
fn elf_so_hash_lookup_parity_and_malformed_safety() {
    let mut names: Vec<Vec<u8>> = (0..512).map(|i| format!("sym_export_{i:04}").into_bytes()).collect();
    // Include C1 / high-byte symbol name to verify unsigned byte hashing.
    names.push(b"sym_\x80\x9b\xff".to_vec());

    for use_gnu in [true, false] {
        let (layout, image) = build_hashed_so(&names, use_gnu);
        let dyn_tbl = elf_so::Dynamic::read(&image, &layout).unwrap();
        assert_eq!(dyn_tbl.symbols, names.len() + 1);
        for name in &names {
            let found = dyn_tbl.export(&image, name).expect("exported symbol must be found");
            assert_eq!(found.name, name.as_slice());
            assert!(found.defined && !found.local);
        }
        assert!(dyn_tbl.export(&image, b"definitely_missing_symbol").is_none());
        assert!(dyn_tbl.export(&image, b"").is_none());
    }

    // Malformed / overflow-check safety: phoff near usize::MAX must never panic
    let mut bad = vec![0u8; 64];
    bad[..6].copy_from_slice(b"\x7fELF\x02\x01");
    put_le(&mut bad, 16, 3, 2);
    put_le(&mut bad, 18, 62, 2);
    put_le(&mut bad, 32, u64::MAX - 8, 8);
    put_le(&mut bad, 54, 56, 2);
    put_le(&mut bad, 56, 1, 2);
    assert!(elf_so::Layout::read(&bad).is_err());

    // Cyclic SysV DT_HASH chain must terminate cleanly without hanging
    let (layout, mut image) = build_hashed_so(&names[..8], false);
    // Locate DT_HASH offset from dynamic table at 0x400..0x500
    let mut hash_off = 0usize;
    for at in (0x400..0x500).step_by(16) {
        let tag = u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
        if tag == 4 {
            hash_off = u64::from_le_bytes(image[at + 8..at + 16].try_into().unwrap()) as usize;
            break;
        }
    }
    let nbuckets = u32::from_le_bytes(image[hash_off..hash_off + 4].try_into().unwrap()) as usize;
    let buckets_at = hash_off + 8;
    let chains_at = buckets_at + nbuckets * 4;
    // Create a self-cycle 1 -> 1 in every bucket & chain entry.
    for b in 0..nbuckets {
        put_le(&mut image, buckets_at + b * 4, 1, 4);
    }
    put_le(&mut image, chains_at + 4, 1, 4);
    let dyn_tbl = elf_so::Dynamic::read(&image, &layout).unwrap();
    assert!(dyn_tbl.export(&image, b"nonexistent_cyclic_probe").is_none());
}

#[test]
fn net_ready_eventfd_overflow_and_semaphore() {
    let e = net_ready::EventFd::new(u64::MAX, net_ready::EFD_NONBLOCK);
    assert_eq!(e.count(), net_ready::EVENT_MAX);
    assert_eq!(e.try_write(1), net_ready::Step::Wait);
    assert_eq!(e.try_read(), net_ready::Step::Done(net_ready::EVENT_MAX));
    assert_eq!(e.try_read(), net_ready::Step::Wait);
}

// ---- BEFORE -> AFTER black_box Benchmarks -------------------------------------------

#[test]
fn bench_before_vs_after() {
    // 1. Pipe / Inbox ByteRing vs naive byte-at-a-time VecDeque::drain loop
    let payload: Vec<u8> = (0..4096).map(|i| (i & 0xFF) as u8).collect();
    let iters = 20_000usize;
    let t0 = Instant::now();
    {
        let mut q = VecDeque::<u8>::with_capacity(4096);
        let mut out = [0u8; 4096];
        let mut acc = 0usize;
        for _ in 0..iters {
            q.extend(black_box(&payload[..]));
            let n = out.len().min(q.len());
            for (to, b) in out.iter_mut().zip(q.drain(..n)) { *to = b; }
            acc ^= out[0] as usize ^ out[n - 1] as usize;
        }
        black_box(acc);
    }
    let pipe_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut q = ring::ByteRing::with_capacity(4096);
        let mut out = [0u8; 4096];
        let mut acc = 0usize;
        for _ in 0..iters {
            q.write_slice(black_box(&payload[..]));
            let n = q.read_into(&mut out);
            acc ^= out[0] as usize ^ out[n - 1] as usize;
        }
        black_box(acc);
    }
    let pipe_after = t1.elapsed();

    // 2. Console TextWindow vs naive Vec::drain per write
    let line = b"2026-12-01 [info] compiler worker step completed ok\n";
    let cap = 16 * 1024;
    let win_iters = 5_000usize;
    let t0 = Instant::now();
    {
        let mut v = Vec::new();
        for _ in 0..win_iters {
            ref_text_window_push_trim(&mut v, black_box(line), cap);
        }
        black_box(v.len());
    }
    let win_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut w = ring::TextWindow::new();
        for _ in 0..win_iters {
            w.push_bytes(black_box(line));
            w.trim_to_cap(cap);
        }
        black_box(w.len());
    }
    let win_after = t1.elapsed();

    // 3. FdTable insert + F_DUPFD vs naive O(N) scan + dup/close loop
    let fd_iters = 10_000usize;
    let t0 = Instant::now();
    {
        let mut naive: Vec<Option<u32>> = (0..512).map(Some).collect();
        let mut sum = 0i64;
        for i in 0..fd_iters {
            let d = ref_fd_dupfd(&mut naive, 600, i as u32);
            sum += d as i64;
            naive[d as usize] = None;
        }
        black_box(sum);
    }
    let fd_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut tbl = fd_table::FdTable::new();
        for i in 0..512u32 { tbl.insert(i); }
        let mut sum = 0i64;
        for i in 0..fd_iters {
            let d = tbl.insert_at_least(600, i as u32).unwrap();
            sum += d as i64;
            tbl.remove(d);
        }
        black_box(sum);
    }
    let fd_after = t1.elapsed();

    // 3b. FdTable insert/remove (512 open FDs) vs naive O(N) scan
    let fd_ins_iters = 50_000usize;
    let t0 = Instant::now();
    {
        let mut naive: Vec<Option<u32>> = (0..512).map(Some).collect();
        let mut sum = 0i64;
        for i in 0..fd_ins_iters {
            let d = ref_fd_insert(&mut naive, i as u32);
            sum += d as i64;
            naive[d as usize] = None;
        }
        black_box(sum);
    }
    let fd_ins_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut tbl = fd_table::FdTable::new();
        for i in 0..512u32 { tbl.insert(i); }
        let mut sum = 0i64;
        for i in 0..fd_ins_iters {
            let d = tbl.insert(i as u32).unwrap();
            sum += d as i64;
            tbl.remove(d);
        }
        black_box(sum);
    }
    let fd_ins_after = t1.elapsed();

    // 4. Path resolve_from vs naive heap Vec<&[u8]>
    let path_iters = 100_000usize;
    let t0 = Instant::now();
    {
        let mut acc = 0usize;
        for _ in 0..path_iters {
            let r = ref_path_resolve_from(black_box(b"workspace/src/core"), black_box(b"../util/./path_norm.rs")).unwrap();
            acc ^= r.len();
        }
        black_box(acc);
    }
    let path_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut acc = 0usize;
        for _ in 0..path_iters {
            let r = path::resolve_from(black_box(b"workspace/src/core"), black_box(b"../util/./path_norm.rs")).unwrap();
            acc ^= r.len();
        }
        black_box(acc);
    }
    let path_after = t1.elapsed();

    // 5. ELF Dynamic::export (DT_GNU_HASH O(1) vs O(N) linear scan over 1024 symbols)
    let syms: Vec<Vec<u8>> = (0..1024).map(|i| format!("sexos_exported_symbol_{i:04}").into_bytes()).collect();
    let (layout, image) = build_hashed_so(&syms, true);
    let dyn_tbl = elf_so::Dynamic::read(&image, &layout).unwrap();
    let probe = b"sexos_exported_symbol_0999";
    let elf_iters = 10_000usize;
    let t0 = Instant::now();
    {
        let mut acc = 0usize;
        for _ in 0..elf_iters {
            let hit = (1..dyn_tbl.symbols as u32)
                .filter_map(|i| dyn_tbl.symbol(&image, i).ok())
                .find(|s| s.defined && !s.local && s.name == black_box(&probe[..]));
            acc ^= hit.map_or(0, |s| s.value);
        }
        black_box(acc);
    }
    let elf_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut acc = 0usize;
        for _ in 0..elf_iters {
            let hit = dyn_tbl.export(&image, black_box(&probe[..]));
            acc ^= hit.map_or(0, |s| s.value);
        }
        black_box(acc);
    }
    let elf_after = t1.elapsed();

    // 6. Args split/join vs naive byte-by-byte
    let cmdline = br#"rustc --edition=2021 --crate-name sex_std "path/with spaces/file.rs" -C "opt-level=3" -L dependency=/tmp/target/deps"#;
    let args_iters = 50_000usize;
    let t0 = Instant::now();
    {
        let mut acc = 0usize;
        for _ in 0..args_iters {
            let w = ref_args_split(black_box(cmdline));
            let refs: Vec<&[u8]> = w.iter().map(|v| v.as_slice()).collect();
            acc ^= ref_args_join(&refs).len();
        }
        black_box(acc);
    }
    let args_before = t0.elapsed();

    let t1 = Instant::now();
    {
        let mut acc = 0usize;
        for _ in 0..args_iters {
            let w = args::split(black_box(cmdline));
            let refs: Vec<&[u8]> = w.iter().map(|v| v.as_slice()).collect();
            acc ^= args::join(&refs).len();
        }
        black_box(acc);
    }
    let args_after = t1.elapsed();

    let ratio = |b: std::time::Duration, a: std::time::Duration| b.as_secs_f64() / a.as_secs_f64().max(1e-9);
    println!(
        "[bench] pipe_ring(4KiB x{iters}):       BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        pipe_before.as_secs_f64() * 1e3, pipe_after.as_secs_f64() * 1e3, ratio(pipe_before, pipe_after)
    );
    println!(
        "[bench] console_window(16KiB x{win_iters}): BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        win_before.as_secs_f64() * 1e3, win_after.as_secs_f64() * 1e3, ratio(win_before, win_after)
    );
    println!(
        "[bench] fd_table_dupfd(600 x{fd_iters}):   BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        fd_before.as_secs_f64() * 1e3, fd_after.as_secs_f64() * 1e3, ratio(fd_before, fd_after)
    );
    println!(
        "[bench] fd_table_insert(512 x{fd_ins_iters}): BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        fd_ins_before.as_secs_f64() * 1e3, fd_ins_after.as_secs_f64() * 1e3, ratio(fd_ins_before, fd_ins_after)
    );
    println!(
        "[bench] path_resolve(x{path_iters}):       BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        path_before.as_secs_f64() * 1e3, path_after.as_secs_f64() * 1e3, ratio(path_before, path_after)
    );
    println!(
        "[bench] elf_gnu_hash(1024sym x{elf_iters}): BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        elf_before.as_secs_f64() * 1e3, elf_after.as_secs_f64() * 1e3, ratio(elf_before, elf_after)
    );
    println!(
        "[bench] args_split_join(x{args_iters}):     BEFORE={:.2}ms -> AFTER={:.2}ms ({:.2}x)",
        args_before.as_secs_f64() * 1e3, args_after.as_secs_f64() * 1e3, ratio(args_before, args_after)
    );
}
