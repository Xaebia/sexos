// SPDX-License-Identifier: GPL-3.0-only
//! The single-block DES that VNC Authentication needs (FIPS 46-3, encryption only).
//! DES is broken as a cipher; RFB uses it only to answer a challenge, and Lurk says so.

const P: [u8; 32] = [16,7,20,21,29,12,28,17,1,15,23,26,5,18,31,10,2,8,24,14,32,27,3,9,19,13,30,6,22,11,4,25];
const PC1: [u8; 56] = [57,49,41,33,25,17,9,1,58,50,42,34,26,18,10,2,59,51,43,35,27,19,11,3,60,52,44,36,63,55,47,39,31,23,15,7,62,54,46,38,30,22,14,6,61,53,45,37,29,21,13,5,28,20,12,4];
const PC2: [u8; 48] = [14,17,11,24,1,5,3,28,15,6,21,10,23,19,12,4,26,8,16,7,27,20,13,2,41,52,31,37,47,55,30,40,51,45,33,48,44,49,39,56,34,53,46,42,50,36,29,32];
const SHIFTS: [u8; 16] = [1,1,2,2,2,2,2,2,1,2,2,2,2,2,2,1];
const S: [[u8; 64]; 8] = [
    [14,4,13,1,2,15,11,8,3,10,6,12,5,9,0,7,0,15,7,4,14,2,13,1,10,6,12,11,9,5,3,8,4,1,14,8,13,6,2,11,15,12,9,7,3,10,5,0,15,12,8,2,4,9,1,7,5,11,3,14,10,0,6,13],
    [15,1,8,14,6,11,3,4,9,7,2,13,12,0,5,10,3,13,4,7,15,2,8,14,12,0,1,10,6,9,11,5,0,14,7,11,10,4,13,1,5,8,12,6,9,3,2,15,13,8,10,1,3,15,4,2,11,6,7,12,0,5,14,9],
    [10,0,9,14,6,3,15,5,1,13,12,7,11,4,2,8,13,7,0,9,3,4,6,10,2,8,5,14,12,11,15,1,13,6,4,9,8,15,3,0,11,1,2,12,5,10,14,7,1,10,13,0,6,9,8,7,4,15,14,3,11,5,2,12],
    [7,13,14,3,0,6,9,10,1,2,8,5,11,12,4,15,13,8,11,5,6,15,0,3,4,7,2,12,1,10,14,9,10,6,9,0,12,11,7,13,15,1,3,14,5,2,8,4,3,15,0,6,10,1,13,8,9,4,5,11,12,7,2,14],
    [2,12,4,1,7,10,11,6,8,5,3,15,13,0,14,9,14,11,2,12,4,7,13,1,5,0,15,10,3,9,8,6,4,2,1,11,10,13,7,8,15,9,12,5,6,3,0,14,11,8,12,7,1,14,2,13,6,15,0,9,10,4,5,3],
    [12,1,10,15,9,2,6,8,0,13,3,4,14,7,5,11,10,15,4,2,7,12,9,5,6,1,13,14,0,11,3,8,9,14,15,5,2,8,12,3,7,0,4,10,1,13,11,6,4,3,2,12,9,5,15,10,11,14,1,7,6,0,8,13],
    [4,11,2,14,15,0,8,13,3,12,9,7,5,10,6,1,13,0,11,7,4,9,1,10,14,3,5,12,2,15,8,6,1,4,11,13,12,3,7,14,10,15,6,8,0,5,9,2,6,11,13,8,1,4,10,7,9,5,0,15,14,2,3,12],
    [13,2,8,4,6,15,11,1,10,9,3,14,5,0,12,7,1,15,13,8,10,3,7,4,12,5,6,11,0,14,9,2,7,11,4,1,9,12,14,2,0,6,10,13,15,3,5,8,2,1,14,7,4,10,8,13,15,12,9,0,3,5,6,11],
];

const fn permute_const(input: u64, width: u32, table: &[u8]) -> u64 {
    let mut out = 0u64;
    let mut i = 0;
    while i < table.len() {
        out = (out << 1) | ((input >> (width - table[i] as u32)) & 1);
        i += 1;
    }
    out
}

/// Fused S-box + P permutation tables: `SP[box][six_bits] == P(S_box(six_bits) << (28 - 4*box))`.
const SP: [[u32; 64]; 8] = {
    let mut sp = [[0u32; 64]; 8];
    let mut b = 0;
    while b < 8 {
        let mut six = 0;
        while six < 64 {
            let row = ((six & 0x20) >> 4) | (six & 1);
            let col = (six >> 1) & 0x0F;
            let sval = S[b][row * 16 + col] as u64;
            let f = sval << (28 - 4 * b);
            sp[b][six] = permute_const(f, 32, &P) as u32;
            six += 1;
        }
        b += 1;
    }
    sp
};

/// 7-bit-per-byte PC1 table (LSB of each key byte is DES parity and ignored): 8 lookups total.
const PC1_TBL: [[u64; 128]; 8] = {
    let mut tbl = [[0u64; 128]; 8];
    let mut byte_idx = 0;
    while byte_idx < 8 {
        let shift = (7 - byte_idx) * 8 + 1;
        let mut v = 0;
        while v < 128 {
            tbl[byte_idx][v] = permute_const((v as u64) << shift, 64, &PC1);
            v += 1;
        }
        byte_idx += 1;
    }
    tbl
};

/// 7-bit-chunk PC2 table (4 chunks of 7 bits in `c` + 4 chunks of 7 bits in `d`): 8 lookups per round.
const PC2_TBL: [[u64; 128]; 8] = {
    let mut tbl = [[0u64; 128]; 8];
    let mut chunk = 0;
    while chunk < 8 {
        let shift = (7 - chunk) * 7;
        let mut v = 0;
        while v < 128 {
            tbl[chunk][v] = permute_const((v as u64) << shift, 56, &PC2);
            v += 1;
        }
        chunk += 1;
    }
    tbl
};

#[inline]
fn key_schedule(key: [u8; 8]) -> [u64; 16] {
    let k = PC1_TBL[0][(key[0] >> 1) as usize]
        | PC1_TBL[1][(key[1] >> 1) as usize]
        | PC1_TBL[2][(key[2] >> 1) as usize]
        | PC1_TBL[3][(key[3] >> 1) as usize]
        | PC1_TBL[4][(key[4] >> 1) as usize]
        | PC1_TBL[5][(key[5] >> 1) as usize]
        | PC1_TBL[6][(key[6] >> 1) as usize]
        | PC1_TBL[7][(key[7] >> 1) as usize];
    let mut c = ((k >> 28) as u32) & 0x0FFF_FFFF;
    let mut d = (k as u32) & 0x0FFF_FFFF;
    let mut subkeys = [0u64; 16];
    for (i, &s) in SHIFTS.iter().enumerate() {
        c = ((c << s) | (c >> (28 - s))) & 0x0FFF_FFFF;
        d = ((d << s) | (d >> (28 - s))) & 0x0FFF_FFFF;
        subkeys[i] = PC2_TBL[0][((c >> 21) & 0x7F) as usize]
            | PC2_TBL[1][((c >> 14) & 0x7F) as usize]
            | PC2_TBL[2][((c >> 7) & 0x7F) as usize]
            | PC2_TBL[3][(c & 0x7F) as usize]
            | PC2_TBL[4][((d >> 21) & 0x7F) as usize]
            | PC2_TBL[5][((d >> 14) & 0x7F) as usize]
            | PC2_TBL[6][((d >> 7) & 0x7F) as usize]
            | PC2_TBL[7][(d & 0x7F) as usize];
    }
    subkeys
}

#[inline]
fn encrypt_block_with_subkeys(subkeys: &[u64; 16], block: [u8; 8]) -> [u8; 8] {
    let b = u64::from_be_bytes(block);
    // Initial Permutation (IP) via 5-step SWAR bit transpose.
    let mut l = (b >> 32) as u32;
    let mut r = b as u32;
    let mut t = ((l >> 4) ^ r) & 0x0F0F_0F0F;
    r ^= t;
    l ^= t << 4;
    t = ((l >> 16) ^ r) & 0x0000_FFFF;
    r ^= t;
    l ^= t << 16;
    t = ((r >> 2) ^ l) & 0x3333_3333;
    l ^= t;
    r ^= t << 2;
    t = ((r >> 8) ^ l) & 0x00FF_00FF;
    l ^= t;
    r ^= t << 8;
    t = ((l >> 1) ^ r) & 0x5555_5555;
    r ^= t;
    l ^= t << 1;

    // 16 Feistel rounds using direct E-extraction + fused SP tables.
    for &sk in subkeys {
        let rr = r.rotate_right(1);
        let rl = r.rotate_left(1);
        let s0 = ((rr >> 26) as usize ^ (sk >> 42) as usize) & 0x3F;
        let s1 = ((r >> 23) as usize ^ (sk >> 36) as usize) & 0x3F;
        let s2 = ((r >> 19) as usize ^ (sk >> 30) as usize) & 0x3F;
        let s3 = ((r >> 15) as usize ^ (sk >> 24) as usize) & 0x3F;
        let s4 = ((r >> 11) as usize ^ (sk >> 18) as usize) & 0x3F;
        let s5 = ((r >> 7) as usize ^ (sk >> 12) as usize) & 0x3F;
        let s6 = ((r >> 3) as usize ^ (sk >> 6) as usize) & 0x3F;
        let s7 = (rl as usize ^ sk as usize) & 0x3F;
        let f = SP[0][s0]
            | SP[1][s1]
            | SP[2][s2]
            | SP[3][s3]
            | SP[4][s4]
            | SP[5][s5]
            | SP[6][s6]
            | SP[7][s7];
        let next_r = l ^ f;
        l = r;
        r = next_r;
    }

    // Final swap (r, l) followed by inverse IP (FP) via 5-step SWAR.
    let (mut l, mut r) = (r, l);
    t = ((l >> 1) ^ r) & 0x5555_5555;
    r ^= t;
    l ^= t << 1;
    t = ((r >> 8) ^ l) & 0x00FF_00FF;
    l ^= t;
    r ^= t << 8;
    t = ((r >> 2) ^ l) & 0x3333_3333;
    l ^= t;
    r ^= t << 2;
    t = ((l >> 16) ^ r) & 0x0000_FFFF;
    r ^= t;
    l ^= t << 16;
    t = ((l >> 4) ^ r) & 0x0F0F_0F0F;
    r ^= t;
    l ^= t << 4;

    (((l as u64) << 32) | (r as u64)).to_be_bytes()
}

/// Encrypts one block with one key, both as DES writes them (big-endian, parity bits ignored).
pub fn encrypt_block(key: [u8; 8], block: [u8; 8]) -> [u8; 8] {
    let subkeys = key_schedule(key);
    encrypt_block_with_subkeys(&subkeys, block)
}

/// The VNC Authentication answer: the 16-byte challenge encrypted with the password
/// (its first eight bytes, zero padded), each key byte's bits reversed as VNC does.
pub fn vnc_response(password: &[u8], challenge: &[u8; 16]) -> [u8; 16] {
    let mut key = [0u8; 8];
    for (k, p) in key.iter_mut().zip(password) {
        *k = p.reverse_bits();
    }
    let subkeys = key_schedule(key);
    let mut out = [0u8; 16];
    let b0: [u8; 8] = challenge[0..8].try_into().unwrap();
    let b1: [u8; 8] = challenge[8..16].try_into().unwrap();
    out[0..8].copy_from_slice(&encrypt_block_with_subkeys(&subkeys, b0));
    out[8..16].copy_from_slice(&encrypt_block_with_subkeys(&subkeys, b1));
    out
}
