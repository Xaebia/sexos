use core::hash::Hasher;
use sex_pdx::fnv::{
    fnv1a_64, fnv1a_64_extend, Fnv1a64, FNV1A_OFFSET_BASIS, FNV1A_PRIME,
};

#[test]
fn ietf_fnv1a_64_vectors() {
    assert_eq!(FNV1A_OFFSET_BASIS, 0xcbf2_9ce4_8422_2325);
    assert_eq!(FNV1A_PRIME, 0x0000_0100_0000_01b3);
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
    assert_eq!(
        fnv1a_64(b"http://www.isthe.com/chongo/tech/comp/fnv/"),
        0xc6f9_daeb_559e_ef7e
    );
    assert_eq!(fnv1a_64(b"\x00"), 0xaf63_bd4c_8601_b7df);
    assert_eq!(fnv1a_64(b"\xff\x00\xab\xcd"), 0x6723_0d64_8fe4_efda);
}

#[test]
fn streaming_extend_and_hasher_equivalence() {
    let data = b"The quick brown fox jumps over the lazy dog";
    let expected = fnv1a_64(data);

    let mut streamed = Fnv1a64::new();
    streamed.update(&data[..10]);
    streamed.update(&data[10..25]);
    for &b in &data[25..] {
        streamed.write_byte(b);
    }
    assert_eq!(streamed.finish(), expected);

    let extended = fnv1a_64_extend(fnv1a_64(&data[..16]), &data[16..]);
    assert_eq!(extended, expected);

    let mut hasher = Fnv1a64::default();
    Hasher::write(&mut hasher, &data[..20]);
    Hasher::write(&mut hasher, &data[20..]);
    assert_eq!(Hasher::finish(&hasher), expected);
}
