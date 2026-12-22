// SPDX-License-Identifier: GPL-3.0-only
// Independent host reference for apps/worldprobe's three-page FNV-1a digests.
// The program hard-codes the same expectations; a restore that loses or keeps a
// changed page, or changes any other byte, fails against these numbers.
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn set_u64(state: &mut [u8; 3 * 4096], off: usize, value: u64) {
    state[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn fnv(state: &[u8; 3 * 4096]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in state { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}

#[test]
fn worldprobe_digests_match_the_program_constants() {
    let mut s = [0u8; 3 * 4096];
    set_u64(&mut s, 0, SEED);
    set_u64(&mut s, 4096, SEED ^ 1);
    set_u64(&mut s, 8192, SEED ^ 2);
    assert_eq!(fnv(&s), 0x2362_96be_ed08_ea47);
    let want = [0xb122_d7b1_e412_ab5b, 0x08d6_deea_f81b_59c6, 0x3220_bc7a_fab1_343e];
    for (tag, expect) in want.iter().enumerate() {
        let mut x = SEED ^ (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for p in 0..3u64 { x = mix(x ^ p); set_u64(&mut s, p as usize * 4096, x); }
        assert_eq!(fnv(&s), *expect, "branch {tag}");
    }
}
