// SPDX-License-Identifier: GPL-3.0-only
//! Correctness matrix and `--release` throughput micro-benchmark for `sex_js::webcrypto_subtle`.

use core::hint::black_box;
use std::time::Instant;

use sex_js::webcrypto_subtle::{
    aes_gcm_decrypt, aes_gcm_encrypt, hmac_sha384, hmac_sha512, hmac_verify, sha256, sha384,
    sha512, AesGcmParams, CryptoError, GenerateKeyAlgorithm, HashAlgorithm, KeyUsage, Sha256,
    Sha384, Sha512, SubtleCrypto,
};

fn hex_decode(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        let hi = match b[i] {
            b'0'..=b'9' => b[i] - b'0',
            b'a'..=b'f' => b[i] - b'a' + 10,
            b'A'..=b'F' => b[i] - b'A' + 10,
            _ => panic!("invalid hex"),
        };
        let lo = match b[i + 1] {
            b'0'..=b'9' => b[i + 1] - b'0',
            b'a'..=b'f' => b[i + 1] - b'a' + 10,
            b'A'..=b'F' => b[i + 1] - b'A' + 10,
            _ => panic!("invalid hex"),
        };
        out.push((hi << 4) | lo);
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &x in bytes {
        s.push(HEX[(x >> 4) as usize] as char);
        s.push(HEX[(x & 0x0f) as usize] as char);
    }
    s
}

#[test]
fn sha_streaming_and_hmac_vectors() {
    // FIPS 180-4 empty digests
    assert_eq!(
        hex_encode(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_encode(&sha384(b"")),
        "38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da274edebfe76f65fbd51ad2f14898b95b"
    );
    assert_eq!(
        hex_encode(&sha512(b"")),
        "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
    );

    // Streaming split across arbitrary chunk sizes (including 64/128-byte block boundaries)
    let data: Vec<u8> = (0..1031).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
    for chunk in [1usize, 7, 63, 64, 65, 111, 112, 127, 128, 129, 513] {
        let mut h256 = Sha256::new();
        let mut h384 = Sha384::new();
        let mut h512 = Sha512::new();
        for part in data.chunks(chunk) {
            h256.update(part);
            h384.update(part);
            h512.update(part);
        }
        assert_eq!(h256.finalize(), sha256(&data), "sha256 chunk={chunk}");
        assert_eq!(h384.finalize(), sha384(&data), "sha384 chunk={chunk}");
        assert_eq!(h512.finalize(), sha512(&data), "sha512 chunk={chunk}");
    }

    // RFC 4231 Test Case 2 (Jefe) for HMAC-SHA-384 and HMAC-SHA-512
    let mac384 = hmac_sha384(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        hex_encode(&mac384),
        "af45d2e376484031617f78d2b58a6b1b9c7ef464f5a01b47e42ec3736322445e8e2240ca5e69e2c78b3239ecfab21649"
    );
    assert!(hmac_verify(
        HashAlgorithm::Sha384,
        b"Jefe",
        b"what do ya want for nothing?",
        &mac384
    ));

    let mac512 = hmac_sha512(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        hex_encode(&mac512),
        "164b7a7bfcf819e2e395fbe73b56e0a387bd64222e831fd610270cd7ea2505549758bf75c05a994a6d034f65f8f0e6fdcaeab1a34d4a6b4b636e070a38bce737"
    );
    assert!(hmac_verify(
        HashAlgorithm::Sha512,
        b"Jefe",
        b"what do ya want for nothing?",
        &mac512
    ));

    // RFC 4231 Test Case 6 (131-byte key > 128-byte SHA-512 block)
    let key6 = [0xaau8; 131];
    let msg6 = b"Test Using Larger Than Block-Size Key - Hash Key First";
    assert_eq!(
        hex_encode(&hmac_sha384(&key6, msg6)),
        "4ece084485813e9088d2c63a041bc5b44f9ef1012a2b588f3cd11f05033ac4c60c2ef6ab4030fe8296248df163f44952"
    );
    assert_eq!(
        hex_encode(&hmac_sha512(&key6, msg6)),
        "80b24263c7c1a3ebb71493c1dd7be8b49b46d1f41b4aeec1121b013783f8f3526b56d037e05f2598bd0fd2215d6a1e5295e64f73f63f0aec8b915a985d786598"
    );
}

#[test]
fn aes_gcm_non96_iv_and_truncated_tags_matrix() {
    // NIST SP 800-38D Test Case 6 (AES-128-GCM, 60-byte IV)
    let key128 = hex_decode("feffe9928665731c6d6a8f9467308308");
    let iv60 = hex_decode(
        "9313225df88406e555909c5aff5269aa6a7a9538534f7da1e4c303d2a318a728\
         c3c0c95156809539fcf0e2429a6b525416aedbf5a0de6a57a637b39b",
    );
    let pt = hex_decode(
        "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
         1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
    );
    let aad = hex_decode("feedfacedeadbeeffeedfacedeadbeefabaddad2");
    let expected_ct6 = hex_decode(
        "8ce24998625615b603a033aca13fb894be9112a5c3a211a8ba262a3cca7e2ca7\
         01e4a9a4fba43c90ccdcb281d48c7c6fd62875d2aca417034c34aee5",
    );
    let expected_tag6 = hex_decode("619cc5aefffe0bfa462af43c1699d050");

    let out6 = aes_gcm_encrypt(&key128, &iv60, &aad, &pt, 128).unwrap();
    assert_eq!(&out6[..pt.len()], expected_ct6.as_slice());
    assert_eq!(&out6[pt.len()..], expected_tag6.as_slice());
    assert_eq!(aes_gcm_decrypt(&key128, &iv60, &aad, &out6, 128).unwrap(), pt);

    // NIST SP 800-38D Test Case 18 (AES-256-GCM, 60-byte IV)
    let key256 = hex_decode(
        "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
    );
    let expected_ct18 = hex_decode(
        "5a8def2f0c9e53f1f75d7853659e2a20eeb2b22aafde6419a058ab4f6f746bf4\
         0fc0c3b780f244452da3ebf1c5d82cdea2418997200ef82e44ae7e3f",
    );
    let expected_tag18 = hex_decode("a44a8266ee1c8eb0c8b5d4cf5ae9f19a");
    let out18 = aes_gcm_encrypt(&key256, &iv60, &aad, &pt, 128).unwrap();
    assert_eq!(&out18[..pt.len()], expected_ct18.as_slice());
    assert_eq!(&out18[pt.len()..], expected_tag18.as_slice());
    assert_eq!(aes_gcm_decrypt(&key256, &iv60, &aad, &out18, 128).unwrap(), pt);

    // All valid truncated tag lengths across both 12-byte IV and non-12-byte IV, 128/256-bit keys
    let iv12 = hex_decode("cafebabefacedbaddecaf888");
    let large_pt: Vec<u8> = (0..(16 * 1024 + 13)).map(|i| (i * 29 + 7) as u8).collect();
    for key in [key128.as_slice(), key256.as_slice()] {
        for iv in [iv12.as_slice(), &iv60[..8], iv60.as_slice()] {
            let full = aes_gcm_encrypt(key, iv, &aad, &large_pt, 128).unwrap();
            for tag_bits in [32usize, 64, 96, 104, 112, 120, 128] {
                let tag_len = tag_bits / 8;
                let enc = aes_gcm_encrypt(key, iv, &aad, &large_pt, tag_bits).unwrap();
                assert_eq!(enc.len(), large_pt.len() + tag_len);
                assert_eq!(&enc[..], &full[..large_pt.len() + tag_len]);
                assert_eq!(
                    aes_gcm_decrypt(key, iv, &aad, &enc, tag_bits).unwrap(),
                    large_pt
                );

                // Tamper first byte, last tag byte, and AAD
                let mut bad_ct = enc.clone();
                bad_ct[0] ^= 1;
                assert_eq!(
                    aes_gcm_decrypt(key, iv, &aad, &bad_ct, tag_bits),
                    Err(CryptoError::OperationError)
                );
                let mut bad_tag = enc.clone();
                *bad_tag.last_mut().unwrap() ^= 1;
                assert_eq!(
                    aes_gcm_decrypt(key, iv, &aad, &bad_tag, tag_bits),
                    Err(CryptoError::OperationError)
                );
                let mut bad_aad = aad.clone();
                bad_aad[0] ^= 1;
                assert_eq!(
                    aes_gcm_decrypt(key, iv, &bad_aad, &enc, tag_bits),
                    Err(CryptoError::OperationError)
                );
            }
        }
    }

    // Invalid parameter checks
    assert_eq!(
        aes_gcm_encrypt(&key128, &[], &aad, b"x", 128),
        Err(CryptoError::OperationError)
    );
    assert_eq!(
        aes_gcm_decrypt(&key128, &[], &aad, &[0u8; 16], 128),
        Err(CryptoError::OperationError)
    );
    assert_eq!(
        aes_gcm_encrypt(&[0u8; 24], &iv12, &aad, b"x", 128),
        Err(CryptoError::DataError)
    );
    for bad_tag in [0usize, 16, 40, 88, 136] {
        assert_eq!(
            aes_gcm_encrypt(&key128, &iv12, &aad, b"x", bad_tag),
            Err(CryptoError::OperationError)
        );
    }
    assert_eq!(
        aes_gcm_decrypt(&key128, &iv12, &aad, &[0u8; 15], 128),
        Err(CryptoError::OperationError)
    );

    // SubtleCrypto truncated tag roundtrip
    let mut subtle = SubtleCrypto::new([0x33u8; 32]);
    let key = subtle
        .generate_key(
            GenerateKeyAlgorithm::AesGcm { length: 256 },
            false,
            KeyUsage::ENCRYPT | KeyUsage::DECRYPT,
        )
        .unwrap();
    let p = AesGcmParams {
        iv: &iv12,
        additional_data: b"ctx",
        tag_length: Some(96),
    };
    let ct = subtle.encrypt(&p, &key, b"subtle truncated tag").unwrap();
    assert_eq!(ct.len(), 20 + 12);
    assert_eq!(subtle.decrypt(&p, &key, &ct).unwrap(), b"subtle truncated tag");
}

#[test]
fn crypto_hw_throughput_bench() {
    let sha_buf = vec![0x5au8; 1024 * 1024];
    let sha_iters = 16usize;
    let sha_bytes = (sha_buf.len() * sha_iters) as f64;

    let t0 = Instant::now();
    for _ in 0..sha_iters {
        black_box(sha256(black_box(&sha_buf)));
    }
    let dt256 = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..sha_iters {
        black_box(sha384(black_box(&sha_buf)));
    }
    let dt384 = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..sha_iters {
        black_box(sha512(black_box(&sha_buf)));
    }
    let dt512 = t0.elapsed().as_secs_f64();

    let gcm_buf = vec![0xa5u8; 256 * 1024];
    let gcm_iters = 8usize;
    let gcm_bytes = (gcm_buf.len() * gcm_iters) as f64;
    let key128 = [0x11u8; 16];
    let key256 = [0x22u8; 32];
    let iv12 = [0x33u8; 12];
    let iv16 = [0x44u8; 16];
    let aad = b"header-aad-bytes";

    let t0 = Instant::now();
    let mut ct128 = Vec::new();
    for _ in 0..gcm_iters {
        ct128 = aes_gcm_encrypt(black_box(&key128), black_box(&iv12), aad, black_box(&gcm_buf), 128)
            .unwrap();
        black_box(&ct128);
    }
    let dt_enc128 = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..gcm_iters {
        black_box(
            aes_gcm_decrypt(black_box(&key128), black_box(&iv12), aad, black_box(&ct128), 128)
                .unwrap(),
        );
    }
    let dt_dec128 = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut ct256 = Vec::new();
    for _ in 0..gcm_iters {
        ct256 = aes_gcm_encrypt(black_box(&key256), black_box(&iv12), aad, black_box(&gcm_buf), 128)
            .unwrap();
        black_box(&ct256);
    }
    let dt_enc256 = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..gcm_iters {
        black_box(
            aes_gcm_decrypt(black_box(&key256), black_box(&iv12), aad, black_box(&ct256), 128)
                .unwrap(),
        );
    }
    let dt_dec256 = t0.elapsed().as_secs_f64();

    let gen_iters = 4usize;
    let gen_bytes = (gcm_buf.len() * gen_iters) as f64;
    let t0 = Instant::now();
    let mut ct_gen = Vec::new();
    for _ in 0..gen_iters {
        ct_gen = aes_gcm_encrypt(black_box(&key256), black_box(&iv16), aad, black_box(&gcm_buf), 96)
            .unwrap();
        black_box(&ct_gen);
    }
    let dt_enc_gen = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..gen_iters {
        black_box(
            aes_gcm_decrypt(black_box(&key256), black_box(&iv16), aad, black_box(&ct_gen), 96)
                .unwrap(),
        );
    }
    let dt_dec_gen = t0.elapsed().as_secs_f64();

    let mib_s = |bytes: f64, dt: f64| (bytes / (1024.0 * 1024.0)) / dt;
    eprintln!(
        "BENCH sha256={:.1} MiB/s ({:.2} ms) sha384={:.1} MiB/s ({:.2} ms) sha512={:.1} MiB/s ({:.2} ms)",
        mib_s(sha_bytes, dt256), dt256 * 1e3,
        mib_s(sha_bytes, dt384), dt384 * 1e3,
        mib_s(sha_bytes, dt512), dt512 * 1e3,
    );
    eprintln!(
        "BENCH aes128gcm_enc={:.1} MiB/s ({:.2} ms) aes128gcm_dec={:.1} MiB/s ({:.2} ms)",
        mib_s(gcm_bytes, dt_enc128), dt_enc128 * 1e3,
        mib_s(gcm_bytes, dt_dec128), dt_dec128 * 1e3,
    );
    eprintln!(
        "BENCH aes256gcm_enc={:.1} MiB/s ({:.2} ms) aes256gcm_dec={:.1} MiB/s ({:.2} ms)",
        mib_s(gcm_bytes, dt_enc256), dt_enc256 * 1e3,
        mib_s(gcm_bytes, dt_dec256), dt_dec256 * 1e3,
    );
    eprintln!(
        "BENCH aes256gcm_iv16_t96_enc={:.1} MiB/s ({:.2} ms) aes256gcm_iv16_t96_dec={:.1} MiB/s ({:.2} ms)",
        mib_s(gen_bytes, dt_enc_gen), dt_enc_gen * 1e3,
        mib_s(gen_bytes, dt_dec_gen), dt_dec_gen * 1e3,
    );
}
