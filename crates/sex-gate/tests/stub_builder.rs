// SPDX-License-Identifier: GPL-3.0-only
//! Host tests for `sex_gate` stub building and ERIM WRPKRU invariants.
use sex_gate::*;

fn sample() -> Stub {
    Stub {
        at: 0x4000_0000,
        matrix: 0x5000_0000,
        id: 7,
        frame_key: 13,
        caller_pkru: pkru(1 << 0 | 1 << 3, 1 << 13),
        callee_pkru: pkru(1 << 2, 1 << 13),
        caller: 3,
        callee: 2,
        entry: 0x4100_0000,
        areas: 0x6000_0000_0000,
    }
}

#[test]
fn template_has_exactly_four_wrpkru_each_checked() {
    let hits = key_bytes(&template::TEMPLATE);
    let found: [usize; 4] = core::array::from_fn(|i| hits[i].unwrap());
    assert_eq!(found, template::WRPKRU);
    assert!(hits[4].is_none());
    for w in template::WRPKRU {
        // wrpkru; cmp eax, imm32; jne rel32
        assert_eq!(template::TEMPLATE[w + 3], 0x3d, "cmp eax after WRPKRU at {w:#x}");
        // jne to ud2 (short or near form).
        let t = &template::TEMPLATE;
        let target = match t[w + 8] {
            0x75 => w + 10 + (t[w + 9] as i8 as isize as usize),
            0x0f if t[w + 9] == 0x85 => w + 14 + (i32::from_le_bytes(t[w + 10..w + 14].try_into().unwrap()) as isize as usize),
            _ => panic!("no jne after the check at {w:#x}"),
        };
        assert_eq!(&t[target..target + 2], &[0x0f, 0x0b], "jne after WRPKRU at {w:#x} must go to ud2");
        // The immediate loaded into eax before the write is the one it is checked against.
        assert_eq!(template::TEMPLATE[w - 9], 0xb8, "mov eax, imm32 before WRPKRU at {w:#x}");
        assert_eq!(template::TEMPLATE[w - 8..w - 4], template::TEMPLATE[w + 4..w + 8]);
    }
}

#[test]
fn writes_are_g_e_g_c_in_order() {
    let s = sample();
    let b = build(&s).unwrap();
    let imm = |w: usize| u32::from_le_bytes(b[w + 4..w + 8].try_into().unwrap());
    let [a, e, g, c] = template::WRPKRU;
    assert_eq!(imm(a), gate_pkru(13));
    assert_eq!(imm(e), s.callee_pkru);
    assert_eq!(imm(g), gate_pkru(13));
    assert_eq!(imm(c), s.caller_pkru);
}

#[test]
fn every_site_is_patched() {
    let b = build(&sample()).unwrap();
    let other = Stub {
        at: 0x4000_1000, matrix: 0x5000_0040, id: 9, frame_key: 12,
        caller_pkru: pkru(1 << 5, 1 << 12), callee_pkru: pkru(1 << 6, 1 << 12),
        caller: 5, callee: 6, entry: 0x4200_0000, areas: 0x6100_0000_0000,
    };
    let o = build(&other).unwrap();
    for &(field, at, width, _) in template::SITES {
        assert_ne!(b[at..at + width as usize], o[at..at + width as usize], "{field:?} at {at:#x} not patched");
    }
    let mut same = b;
    for &(_, at, width, _) in template::SITES {
        same[at..at + width as usize].copy_from_slice(&o[at..at + width as usize]);
    }
    assert_eq!(same, o, "bytes outside the sites must not depend on the parameters");
    // Entry rel32 points at the callee.
    let s = sample();
    let at = template::SITES.iter().find(|x| x.0 == Field::Entry).unwrap().1;
    let rel = i32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as i64;
    assert_eq!(s.at as i64 + template::RETURN as i64 + rel, s.entry as i64);
}

#[test]
fn g_value_opens_only_the_frame_key() {
    let g = gate_pkru(13);
    for k in 0..16 {
        let bits = (g >> (2 * k)) & 3;
        assert_eq!(bits, if k == 13 { 0 } else { 3 }, "key {k}");
    }
}

#[test]
fn rejects_bad_inputs() {
    let ok = sample();
    assert_eq!(build(&Stub { id: 0, ..ok }).unwrap_err(), Error::BadId);
    assert_eq!(build(&Stub { id: 0x8000_0000, ..ok }).unwrap_err(), Error::BadId);
    assert_eq!(build(&Stub { frame_key: 0, ..ok }).unwrap_err(), Error::BadFrameKey);
    assert_eq!(build(&Stub { callee_pkru: pkru(1 << 2 | 1 << 13, 0), ..ok }).unwrap_err(), Error::FrameKeyNotReadOnly);
    assert_eq!(build(&Stub { caller_pkru: pkru(1 << 3, 0), ..ok }).unwrap_err(), Error::FrameKeyNotReadOnly);
    assert_eq!(build(&Stub { callee: 3, ..ok }).unwrap_err(), Error::SameDomain);
    assert_eq!(build(&Stub { callee: 63, ..ok }).unwrap_err(), Error::BadDomain);
    assert_eq!(build(&Stub { entry: 0x4000_0000 + (3u64 << 31), ..ok }).unwrap_err(), Error::EntryOutOfRange);
}

#[test]
fn rejects_immediates_that_make_key_bytes() {
    // A matrix address whose bytes hold 0F 01 EF would plant a fifth WRPKRU.
    let s = Stub { matrix: 0x0000_00ef_010f_0000, ..sample() };
    assert!(matches!(build(&s), Err(Error::KeyBytes(_))));
    // XRSTOR (0F AE /5 with a memory operand, e.g. 0F AE 28).
    let s = Stub { matrix: 0x0000_0028_ae0f_0000, ..sample() };
    assert!(matches!(build(&s), Err(Error::KeyBytes(_))));
}
