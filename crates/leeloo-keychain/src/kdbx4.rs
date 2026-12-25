// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Standard KeePass KDBX 4.0 binary container encoder and decoder (`#![no_std]` + `alloc`).
//!
//! Interoperable with KeePassXC, KeePass 2.x, and `chastity-core` (`keepass` 0.17):
//! - Outer encryption: AES-256-CBC (export default) and ChaCha20 (import)
//! - Compression: GZip RFC 1952 (export default, via `miniz_oxide`) and None
//! - KDF: Argon2id (export default), Argon2d, and AES-KDF (KDBX3/KDBX4 UUIDs)
//! - Integrity: Header SHA-256, Header HMAC-SHA256, and HMAC-SHA256 block stream
//! - Inner stream cipher: ChaCha20 (export default), Salsa20, and Plain for `Protected="True"` XML fields

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use aes::cipher::{BlockCipherEncrypt, KeyInit};
use aes::Aes256;
use argon2::{Algorithm, Argon2, Params, Version};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use cbc::cipher::{block_padding::Pkcs7, BlockModeDecrypt, BlockModeEncrypt, KeyIvInit};
use chacha20::cipher::StreamCipher;
use chacha20::ChaCha20;
use hmac::{Hmac, Mac};
use salsa20::Salsa20;
use sha2::{Digest, Sha256, Sha512};

use crate::{wipe, ZeroVec};

struct ZeroArr<const N: usize>([u8; N]);
impl<const N: usize> Drop for ZeroArr<N> {
    fn drop(&mut self) {
        wipe(&mut self.0);
    }
}

struct ZeroString(String);
impl Drop for ZeroString {
    fn drop(&mut self) {
        wipe_string(&mut self.0);
    }
}

fn wipe_string(s: &mut String) {
    // SAFETY: All-zero bytes are valid UTF-8, and `clear()` sets len to 0 immediately after.
    unsafe { wipe(s.as_bytes_mut()) };
    s.clear();
}

struct EntryVecGuard(Vec<KdbxEntry>);
impl EntryVecGuard {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn into_inner(mut self) -> Vec<KdbxEntry> {
        core::mem::take(&mut self.0)
    }
}
impl Drop for EntryVecGuard {
    fn drop(&mut self) {
        for e in &mut self.0 {
            e.wipe_secrets();
        }
    }
}

pub const KDBX_SIG1: u32 = 0x9AA2_D903;
pub const KDBX_SIG2: u32 = 0xB54B_FB67;
pub const KDBX4_MAJOR: u16 = 4;
pub const KDBX4_MINOR: u16 = 1;

const HEADER_END: u8 = 0;
const HEADER_COMMENT: u8 = 1;
const HEADER_OUTER_ENCRYPTION_ID: u8 = 2;
const HEADER_COMPRESSION_ID: u8 = 3;
const HEADER_MASTER_SEED: u8 = 4;
const HEADER_ENCRYPTION_IV: u8 = 7;
const HEADER_KDF_PARAMS: u8 = 11;
const HEADER_PUBLIC_CUSTOM_DATA: u8 = 12;

const INNER_HEADER_END: u8 = 0x00;
const INNER_HEADER_RANDOM_STREAM_ID: u8 = 0x01;
const INNER_HEADER_RANDOM_STREAM_KEY: u8 = 0x02;
const INNER_HEADER_BINARY_ATTACHMENTS: u8 = 0x03;

const CIPHER_AES256: [u8; 16] = [
    0x31, 0xc1, 0xf2, 0xe6, 0xbf, 0x71, 0x43, 0x50,
    0xbe, 0x58, 0x05, 0x21, 0x6a, 0xfc, 0x5a, 0xff,
];
const CIPHER_CHACHA20: [u8; 16] = [
    0xd6, 0x03, 0x8a, 0x2b, 0x8b, 0x6f, 0x4c, 0xb5,
    0xa5, 0x24, 0x33, 0x9a, 0x31, 0xdb, 0xb5, 0x9a,
];

const KDF_AES_KDBX3: [u8; 16] = [
    0xc9, 0xd9, 0xf3, 0x9a, 0x62, 0x8a, 0x44, 0x60,
    0xbf, 0x74, 0x0d, 0x08, 0xc1, 0x8a, 0x4f, 0xea,
];
const KDF_AES_KDBX4: [u8; 16] = [
    0x7c, 0x02, 0xbb, 0x82, 0x79, 0xa7, 0x4a, 0xc0,
    0x92, 0x7d, 0x11, 0x4a, 0x00, 0x64, 0x82, 0x38,
];
const KDF_ARGON2D: [u8; 16] = [
    0xef, 0x63, 0x6d, 0xdf, 0x8c, 0x29, 0x44, 0x4b,
    0x91, 0xf7, 0xa9, 0xa4, 0x03, 0xe3, 0x0a, 0x0c,
];
const KDF_ARGON2ID: [u8; 16] = [
    0x9e, 0x29, 0x8b, 0x19, 0x56, 0xdb, 0x47, 0x73,
    0xb2, 0x3d, 0xfc, 0x3e, 0xc6, 0xf0, 0xa1, 0xe6,
];

const VD_VERSION: u16 = 0x0100;
const VD_END: u8 = 0x00;
const VD_U32: u8 = 0x04;
const VD_U64: u8 = 0x05;
const VD_BOOL: u8 = 0x08;
const VD_I32: u8 = 0x0C;
const VD_I64: u8 = 0x0D;
const VD_STR: u8 = 0x18;
const VD_BYTES: u8 = 0x42;

const MAX_ARGON2_MEMORY: u64 = 128 * 1024 * 1024;
const MAX_ARGON2_ITERS: u64 = 1024;
const MAX_ARGON2_PARALLELISM: u32 = 64;
/// Caps combined Argon2 memory * iterations to 16 GiB-passes (64 MiB * 256 or 128 MiB * 128).
/// KeePassXC picks the iterations by timing the computer (1 s by default, up to 5 s), so
/// dozens of passes over 64 MiB are common in real databases.
const MAX_ARGON2_WORK: u64 = 16 * 1024 * 1024 * 1024;
const MAX_KDF_SALT_LEN: usize = 1024;
const MAX_AES_KDF_ROUNDS: u64 = 20_000_000;
const MAX_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;
const HMAC_BLOCK_SIZE: usize = 1024 * 1024;

// Export Argon2id parameters: 64 MiB, 3 passes, 1 lane (KeePassXC standard Argon2id).
const EXPORT_ARGON2_MEM_BYTES: u64 = 64 * 1024 * 1024;
const EXPORT_ARGON2_ITERS: u64 = 3;
const EXPORT_ARGON2_PAR: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KdbxEntry {
    pub title: String,
    pub username: String,
    pub password: String,
    pub url: String,
    pub notes: String,
    pub otp: String,
    pub kind: String,
    pub apps: String,
}

impl KdbxEntry {
    /// Wipes sensitive fields (`password`, `otp`, `notes`) in place.
    pub fn wipe_secrets(&mut self) {
        wipe_string(&mut self.password);
        wipe_string(&mut self.otp);
        wipe_string(&mut self.notes);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KdbxError {
    EmptyPassphrase,
    InvalidFormat,
    UnsupportedVersion,
    WrongPassphraseOrCorrupt,
}

#[derive(Clone, Copy)]
enum OuterCipher {
    Aes256Cbc,
    ChaCha20,
}

enum InnerCipher {
    Plain,
    Salsa20(Salsa20),
    ChaCha20(ChaCha20),
}

impl Drop for InnerCipher {
    fn drop(&mut self) {
        match self {
            Self::Plain => {}
            Self::Salsa20(c) => {
                *c = Salsa20::new((&[0u8; 32]).into(), (&[0u8; 8]).into());
                core::hint::black_box(c);
                core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            }
            Self::ChaCha20(c) => {
                *c = ChaCha20::new((&[0u8; 32]).into(), (&[0u8; 12]).into());
                core::hint::black_box(c);
                core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            }
        }
    }
}

impl InnerCipher {
    fn from_id_and_key(id: u32, key: &[u8]) -> Result<Self, KdbxError> {
        match id {
            0 => Ok(Self::Plain),
            2 => {
                let mut hashed = Sha256::digest(key);
                let mut k = ZeroArr([0u8; 32]);
                k.0.copy_from_slice(&hashed);
                wipe(&mut hashed);
                let iv = [0xE8, 0x30, 0x09, 0x4B, 0x97, 0x20, 0x5D, 0x2A];
                Ok(Self::Salsa20(Salsa20::new((&k.0).into(), (&iv).into())))
            }
            3 => {
                let mut hashed = Sha512::digest(key);
                let mut k = ZeroArr([0u8; 32]);
                let mut n = ZeroArr([0u8; 12]);
                k.0.copy_from_slice(&hashed[0..32]);
                n.0.copy_from_slice(&hashed[32..44]);
                wipe(&mut hashed);
                Ok(Self::ChaCha20(ChaCha20::new((&k.0).into(), (&n.0).into())))
            }
            _ => Err(KdbxError::UnsupportedVersion),
        }
    }

    fn apply(&mut self, buf: &mut [u8]) {
        match self {
            Self::Plain => {}
            Self::Salsa20(c) => c.apply_keystream(buf),
            Self::ChaCha20(c) => c.apply_keystream(buf),
        }
    }
}

enum KdfSpec<'a> {
    Argon2 {
        algorithm: Algorithm,
        version: Version,
        memory_bytes: u64,
        iterations: u64,
        parallelism: u32,
        salt: &'a [u8],
    },
    Aes {
        rounds: u64,
        seed: [u8; 32],
    },
}

struct EntropyRng {
    key: [u8; 32],
    counter: u64,
}

impl Drop for EntropyRng {
    fn drop(&mut self) {
        wipe(&mut self.key);
    }
}

impl EntropyRng {
    fn from_40(mut entropy: [u8; 40]) -> Self {
        let mut h = Sha256::new();
        h.update(&entropy);
        h.update(b"leeloo-kdbx4-rng");
        wipe(&mut entropy);
        let mut d = h.finalize();
        let mut key = [0u8; 32];
        key.copy_from_slice(&d);
        wipe(&mut d);
        Self { key, counter: 0 }
    }

    fn fill(&mut self, out: &mut [u8]) {
        let mut pos = 0usize;
        while pos < out.len() {
            let mut h = Sha256::new();
            h.update(&self.key);
            h.update(&self.counter.to_le_bytes());
            self.counter += 1;
            let mut blk = h.finalize();
            let take = (out.len() - pos).min(32);
            out[pos..pos + take].copy_from_slice(&blk[..take]);
            wipe(&mut blk);
            pos += take;
        }
    }

    fn uuid_v4_b64(&mut self) -> String {
        let mut u = [0u8; 16];
        self.fill(&mut u);
        u[6] = (u[6] & 0x0F) | 0x40;
        u[8] = (u[8] & 0x3F) | 0x80;
        B64.encode(u)
    }
}

/// Encodes `entries` as a standard KeePass KDBX 4.1 binary container:
/// AES-256-CBC outer cipher, GZip compression, Argon2id KDF, HMAC-SHA256 block stream,
/// and ChaCha20 inner stream encryption on `Password` and `otp` fields.
pub fn encode_kdbx4(
    entries: &[KdbxEntry],
    passphrase: &str,
    mut entropy40: [u8; 40],
) -> Result<Vec<u8>, KdbxError> {
    if passphrase.is_empty() {
        wipe(&mut entropy40);
        return Err(KdbxError::EmptyPassphrase);
    }
    let mut rng = EntropyRng::from_40(entropy40);
    wipe(&mut entropy40);
    let mut master_seed = [0u8; 32];
    let mut kdf_salt = [0u8; 32];
    let mut outer_iv = [0u8; 16];
    let mut inner_stream_key = ZeroArr([0u8; 64]);
    rng.fill(&mut master_seed);
    rng.fill(&mut kdf_salt);
    rng.fill(&mut outer_iv);
    rng.fill(&mut inner_stream_key.0);

    // Build KDF VariantDictionary (Argon2id)
    let mut vd = Vec::with_capacity(128);
    vd.extend_from_slice(&VD_VERSION.to_le_bytes());
    vd_put_bytes(&mut vd, "$UUID", &KDF_ARGON2ID);
    vd_put_u64(&mut vd, "M", EXPORT_ARGON2_MEM_BYTES);
    vd_put_bytes(&mut vd, "S", &kdf_salt);
    vd_put_u64(&mut vd, "I", EXPORT_ARGON2_ITERS);
    vd_put_u32(&mut vd, "P", EXPORT_ARGON2_PAR);
    vd_put_u32(&mut vd, "V", 0x13);
    vd.push(VD_END);

    // Outer header
    let mut header = Vec::with_capacity(256);
    header.extend_from_slice(&KDBX_SIG1.to_le_bytes());
    header.extend_from_slice(&KDBX_SIG2.to_le_bytes());
    header.extend_from_slice(&KDBX4_MINOR.to_le_bytes());
    header.extend_from_slice(&KDBX4_MAJOR.to_le_bytes());
    write_tlv(&mut header, HEADER_OUTER_ENCRYPTION_ID, &CIPHER_AES256);
    write_tlv(&mut header, HEADER_COMPRESSION_ID, &1u32.to_le_bytes()); // GZip
    write_tlv(&mut header, HEADER_MASTER_SEED, &master_seed);
    write_tlv(&mut header, HEADER_ENCRYPTION_IV, &outer_iv);
    write_tlv(&mut header, HEADER_KDF_PARAMS, &vd);
    write_tlv(&mut header, HEADER_END, &[]);

    let header_sha256 = Sha256::digest(&header);

    let composite_key = composite_key_password(passphrase.as_bytes());
    let kdf = KdfSpec::Argon2 {
        algorithm: Algorithm::Argon2id,
        version: Version::V0x13,
        memory_bytes: EXPORT_ARGON2_MEM_BYTES,
        iterations: EXPORT_ARGON2_ITERS,
        parallelism: EXPORT_ARGON2_PAR,
        salt: &kdf_salt,
    };
    let transformed_key = derive_transformed_key(&kdf, &composite_key.0)?;
    let master_key = derive_master_key(&master_seed, &transformed_key.0);
    let hmac_key = derive_hmac_key(&master_seed, &transformed_key.0);
    let header_hmac_key = derive_block_hmac_key(u64::MAX, &hmac_key.0);
    let header_hmac = hmac_sha256(&header_hmac_key.0, &[&header]);

    // Inner cipher + XML payload
    let mut inner_cipher = InnerCipher::from_id_and_key(3, &inner_stream_key.0)?;
    let xml = ZeroString(build_xml(entries, &mut rng, Some(&mut inner_cipher)));

    let mut payload = ZeroVec::with_capacity(96 + xml.0.len());
    write_tlv(&mut payload.0, INNER_HEADER_RANDOM_STREAM_ID, &3u32.to_le_bytes());
    write_tlv(&mut payload.0, INNER_HEADER_RANDOM_STREAM_KEY, &inner_stream_key.0);
    write_tlv(&mut payload.0, INNER_HEADER_END, &[]);
    payload.0.extend_from_slice(xml.0.as_bytes());

    let compressed = gzip_compress(&payload.0);
    let mut encrypted = vec![0u8; compressed.0.len() + 16];
    let mut enc = cbc::Encryptor::<Aes256>::new_from_slices(&master_key.0, &outer_iv)
        .map_err(|_| KdbxError::InvalidFormat)?;
    let ct_res = enc
        .encrypt_padded_b2b::<Pkcs7>(&compressed.0, &mut encrypted)
        .map(|ct| ct.len());
    // Overwrite AES-256 key schedule before dropping.
    enc = cbc::Encryptor::<Aes256>::new_from_slices(&[0u8; 32], &[0u8; 16]).unwrap();
    core::hint::black_box(&enc);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    let ct_len = ct_res.map_err(|_| KdbxError::InvalidFormat)?;
    encrypted.truncate(ct_len);

    let mut out = Vec::with_capacity(header.len() + 64 + encrypted.len() + 128);
    out.extend_from_slice(&header);
    out.extend_from_slice(&header_sha256);
    out.extend_from_slice(&header_hmac);
    write_hmac_block_stream(&mut out, &encrypted, &hmac_key.0);
    Ok(out)
}

/// Decodes a standard KeePass KDBX 4.x binary container (`Argon2d`, `Argon2id`, `AES-KDF`;
/// `AES-256-CBC` and `ChaCha20`; `GZip` and `None`; inner `Plain`, `Salsa20`, `ChaCha20`).
pub fn decode_kdbx4(data: &[u8], passphrase: &str) -> Result<Vec<KdbxEntry>, KdbxError> {
    if passphrase.is_empty() {
        return Err(KdbxError::EmptyPassphrase);
    }
    if data.len() < 12 + 64 {
        return Err(KdbxError::InvalidFormat);
    }
    let sig1 = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let sig2 = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if sig1 != KDBX_SIG1 || sig2 != KDBX_SIG2 {
        return Err(KdbxError::InvalidFormat);
    }
    let _minor = u16::from_le_bytes(data[8..10].try_into().unwrap());
    let major = u16::from_le_bytes(data[10..12].try_into().unwrap());
    if major != KDBX4_MAJOR {
        return Err(KdbxError::UnsupportedVersion);
    }

    let mut pos = 12usize;
    let mut outer_cipher: Option<OuterCipher> = None;
    let mut gzip_compressed: Option<bool> = None;
    let mut master_seed: Option<[u8; 32]> = None;
    let mut outer_iv: Option<&[u8]> = None;
    let mut kdf_spec: Option<KdfSpec<'_>> = None;

    loop {
        let id = *data.get(pos).ok_or(KdbxError::InvalidFormat)?;
        let len_end = pos.checked_add(5).ok_or(KdbxError::InvalidFormat)?;
        let len_bytes = data.get(pos + 1..len_end).ok_or(KdbxError::InvalidFormat)?;
        let len = u32::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        let val_end = len_end.checked_add(len).ok_or(KdbxError::InvalidFormat)?;
        let val = data.get(len_end..val_end).ok_or(KdbxError::InvalidFormat)?;
        pos = val_end;
        match id {
            HEADER_END => break,
            HEADER_COMMENT | HEADER_PUBLIC_CUSTOM_DATA => {}
            HEADER_OUTER_ENCRYPTION_ID => {
                if outer_cipher.is_some() {
                    return Err(KdbxError::InvalidFormat);
                }
                outer_cipher = Some(if val == CIPHER_AES256 {
                    OuterCipher::Aes256Cbc
                } else if val == CIPHER_CHACHA20 {
                    OuterCipher::ChaCha20
                } else {
                    return Err(KdbxError::UnsupportedVersion);
                });
            }
            HEADER_COMPRESSION_ID => {
                if gzip_compressed.is_some() || val.len() != 4 {
                    return Err(KdbxError::InvalidFormat);
                }
                let cid = u32::from_le_bytes(val.try_into().unwrap());
                gzip_compressed = Some(match cid {
                    0 => false,
                    1 => true,
                    _ => return Err(KdbxError::UnsupportedVersion),
                });
            }
            HEADER_MASTER_SEED => {
                if master_seed.is_some() || val.len() != 32 {
                    return Err(KdbxError::InvalidFormat);
                }
                let mut s = [0u8; 32];
                s.copy_from_slice(val);
                master_seed = Some(s);
            }
            HEADER_ENCRYPTION_IV => {
                if outer_iv.is_some() {
                    return Err(KdbxError::InvalidFormat);
                }
                outer_iv = Some(val);
            }
            HEADER_KDF_PARAMS => {
                if kdf_spec.is_some() {
                    return Err(KdbxError::InvalidFormat);
                }
                kdf_spec = Some(parse_kdf_vd(val)?);
            }
            _ => return Err(KdbxError::InvalidFormat),
        }
    }

    let outer_cipher = outer_cipher.ok_or(KdbxError::InvalidFormat)?;
    let gzip = gzip_compressed.ok_or(KdbxError::InvalidFormat)?;
    let master_seed = master_seed.ok_or(KdbxError::InvalidFormat)?;
    let outer_iv = outer_iv.ok_or(KdbxError::InvalidFormat)?;
    let kdf_spec = kdf_spec.ok_or(KdbxError::InvalidFormat)?;

    // Validate IV length before spending KDF compute.
    let expected_iv_len = match outer_cipher {
        OuterCipher::Aes256Cbc => 16,
        OuterCipher::ChaCha20 => 12,
    };
    if outer_iv.len() != expected_iv_len {
        return Err(KdbxError::InvalidFormat);
    }

    let header_data = &data[..pos];
    let sha_end = pos.checked_add(32).ok_or(KdbxError::InvalidFormat)?;
    let hmac_end = sha_end.checked_add(32).ok_or(KdbxError::InvalidFormat)?;
    let header_sha256 = data.get(pos..sha_end).ok_or(KdbxError::InvalidFormat)?;
    let header_hmac = data.get(sha_end..hmac_end).ok_or(KdbxError::InvalidFormat)?;
    let block_stream = data.get(hmac_end..).ok_or(KdbxError::InvalidFormat)?;

    if !ct_eq(header_sha256, Sha256::digest(header_data).as_slice()) {
        return Err(KdbxError::WrongPassphraseOrCorrupt);
    }

    let composite_key = composite_key_password(passphrase.as_bytes());
    let transformed_key = derive_transformed_key(&kdf_spec, &composite_key.0)?;
    let master_key = derive_master_key(&master_seed, &transformed_key.0);
    let hmac_key = derive_hmac_key(&master_seed, &transformed_key.0);
    let header_hmac_key = derive_block_hmac_key(u64::MAX, &hmac_key.0);
    if !ct_eq(&hmac_sha256(&header_hmac_key.0, &[header_data]), header_hmac) {
        return Err(KdbxError::WrongPassphraseOrCorrupt);
    }

    let encrypted = read_hmac_block_stream(block_stream, &hmac_key.0)?;
    let compressed = match outer_cipher {
        OuterCipher::Aes256Cbc => {
            if encrypted.is_empty() || encrypted.len() % 16 != 0 {
                return Err(KdbxError::InvalidFormat);
            }
            let mut dec = cbc::Decryptor::<Aes256>::new_from_slices(&master_key.0, outer_iv)
                .map_err(|_| KdbxError::InvalidFormat)?;
            let mut buf = ZeroVec(encrypted);
            let plain_res = dec.decrypt_padded::<Pkcs7>(&mut buf.0).map(|p| p.len());
            // Overwrite AES-256 key schedule before dropping.
            dec = cbc::Decryptor::<Aes256>::new_from_slices(&[0u8; 32], &[0u8; 16]).unwrap();
            core::hint::black_box(&dec);
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            let plain_len = plain_res.map_err(|_| KdbxError::WrongPassphraseOrCorrupt)?;
            wipe(&mut buf.0[plain_len..]);
            buf.0.truncate(plain_len);
            buf
        }
        OuterCipher::ChaCha20 => {
            let mut buf = ZeroVec(encrypted);
            let mut c = ChaCha20::new_from_slices(&master_key.0, outer_iv)
                .map_err(|_| KdbxError::InvalidFormat)?;
            c.apply_keystream(&mut buf.0);
            c = ChaCha20::new((&[0u8; 32]).into(), (&[0u8; 12]).into());
            core::hint::black_box(&c);
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            buf
        }
    };

    let payload = if gzip { gzip_decompress(&compressed.0)? } else { compressed };

    // Parse KDBX4 inner header
    let mut ipos = 0usize;
    let mut inner_id: Option<u32> = None;
    let mut inner_key: Option<&[u8]> = None;
    loop {
        let id = *payload.0.get(ipos).ok_or(KdbxError::InvalidFormat)?;
        let len_end = ipos.checked_add(5).ok_or(KdbxError::InvalidFormat)?;
        let len_bytes = payload.0.get(ipos + 1..len_end).ok_or(KdbxError::InvalidFormat)?;
        let len = u32::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        let val_end = len_end.checked_add(len).ok_or(KdbxError::InvalidFormat)?;
        let val = payload.0.get(len_end..val_end).ok_or(KdbxError::InvalidFormat)?;
        ipos = val_end;
        match id {
            INNER_HEADER_END => break,
            INNER_HEADER_RANDOM_STREAM_ID => {
                if inner_id.is_some() || val.len() != 4 {
                    return Err(KdbxError::InvalidFormat);
                }
                inner_id = Some(u32::from_le_bytes(val.try_into().unwrap()));
            }
            INNER_HEADER_RANDOM_STREAM_KEY => {
                if inner_key.is_some() {
                    return Err(KdbxError::InvalidFormat);
                }
                inner_key = Some(val);
            }
            INNER_HEADER_BINARY_ATTACHMENTS => {}
            _ => return Err(KdbxError::InvalidFormat),
        }
    }

    let inner_id = inner_id.ok_or(KdbxError::InvalidFormat)?;
    let inner_key = match inner_id {
        0 => inner_key.unwrap_or(&[]),
        _ => match inner_key {
            Some(k) if !k.is_empty() => k,
            _ => return Err(KdbxError::InvalidFormat),
        },
    };
    let mut inner_cipher = InnerCipher::from_id_and_key(inner_id, inner_key)?;
    let xml = core::str::from_utf8(&payload.0[ipos..]).map_err(|_| KdbxError::InvalidFormat)?;
    decode_xml_with_cipher(xml, Some(&mut inner_cipher))
}

/// Formats entries as KeePass 2.x plaintext XML.
pub fn encode_xml(entries: &[KdbxEntry], entropy40: [u8; 40]) -> String {
    let mut rng = EntropyRng::from_40(entropy40);
    build_xml(entries, &mut rng, None)
}

/// Parses KeePass 2.x plaintext XML `<Entry>` items.
pub fn decode_xml(xml: &str) -> Result<Vec<KdbxEntry>, KdbxError> {
    decode_xml_with_cipher(xml, None)
}

fn build_xml(
    entries: &[KdbxEntry],
    rng: &mut EntropyRng,
    mut inner_cipher: Option<&mut InnerCipher>,
) -> String {
    let group_uuid = rng.uuid_v4_b64();
    let est: usize = 512usize.saturating_add(entries.iter().fold(0usize, |acc, e| {
        acc.saturating_add(384)
            .saturating_add(e.title.len().saturating_mul(2))
            .saturating_add(e.username.len().saturating_mul(2))
            .saturating_add(e.password.len().saturating_mul(2))
            .saturating_add(e.url.len().saturating_mul(2))
            .saturating_add(e.notes.len().saturating_mul(2))
            .saturating_add(e.otp.len().saturating_mul(2))
            .saturating_add(e.kind.len().saturating_mul(2))
            .saturating_add(e.apps.len().saturating_mul(2))
    }));
    let mut out = String::with_capacity(est);
    out.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<KeePassFile>\n");
    out.push_str("<Meta><Generator>Leeloo Keychain (SexOS)</Generator><DatabaseName>Leeloo Keychain</DatabaseName></Meta>\n");
    out.push_str("<Root><Group><UUID>");
    out.push_str(&group_uuid);
    out.push_str("</UUID><Name>Leeloo Keychain</Name>\n");
    for e in entries {
        let entry_uuid = rng.uuid_v4_b64();
        out.push_str("<Entry><UUID>");
        out.push_str(&entry_uuid);
        out.push_str("</UUID>\n");
        push_kv_xml(&mut out, "Title", &e.title, None);
        push_kv_xml(&mut out, "UserName", &e.username, None);
        push_kv_xml(&mut out, "Password", &e.password, inner_cipher.as_deref_mut());
        push_kv_xml(&mut out, "URL", &e.url, None);
        if !e.kind.is_empty() {
            push_kv_xml(&mut out, "LeelooKind", &e.kind, None);
        }
        if !e.apps.is_empty() {
            push_kv_xml(&mut out, "LeelooApps", &e.apps, None);
        }
        if !e.otp.is_empty() {
            push_kv_xml(&mut out, "otp", &e.otp, inner_cipher.as_deref_mut());
        }
        push_kv_xml(&mut out, "Notes", &e.notes, None);
        out.push_str("</Entry>\n");
    }
    out.push_str("</Group></Root></KeePassFile>\n");
    out
}

fn push_kv_xml(out: &mut String, k: &str, v: &str, inner_cipher: Option<&mut InnerCipher>) {
    out.push_str("<String><Key>");
    out.push_str(&xml_escape(k));
    if let Some(cipher) = inner_cipher {
        let mut buf = ZeroVec(v.as_bytes().to_vec());
        cipher.apply(&mut buf.0);
        out.push_str("</Key><Value Protected=\"True\">");
        out.push_str(&B64.encode(&buf.0));
        out.push_str("</Value></String>\n");
    } else {
        out.push_str("</Key><Value>");
        let esc = ZeroString(xml_escape(v));
        out.push_str(&esc.0);
        out.push_str("</Value></String>\n");
    }
}

/// Linear tag walker so `<Value Protected="True">` advances the inner stream cipher in exact
/// document order across both live `<Entry>` blocks and any `<History><Entry>` blocks.
fn decode_xml_with_cipher(
    xml: &str,
    mut inner_cipher: Option<&mut InnerCipher>,
) -> Result<Vec<KdbxEntry>, KdbxError> {
    if !xml.contains("<KeePassFile") && !xml.contains("<Entry") {
        return Err(KdbxError::InvalidFormat);
    }
    let mut entries = EntryVecGuard::new();
    let mut history_depth = 0usize;
    let mut entry_stack = EntryVecGuard::new();
    let mut pos = 0usize;

    while let Some(rel_lt) = xml[pos..].find('<') {
        let tag_start = pos + rel_lt;
        let Some(rel_gt) = xml[tag_start..].find('>') else {
            return Err(KdbxError::InvalidFormat);
        };
        let tag_end = tag_start + rel_gt + 1;
        let tag = &xml[tag_start + 1..tag_end - 1].trim();
        pos = tag_end;

        let self_closing = tag.ends_with('/');
        let tag_name = tag
            .trim_end_matches('/')
            .split(|c: char| c.is_ascii_whitespace())
            .next()
            .unwrap_or("");

        match tag_name {
            "History" if !self_closing => history_depth = history_depth.saturating_add(1),
            "/History" => history_depth = history_depth.saturating_sub(1),
            "Entry" if !self_closing && history_depth == 0 => {
                entry_stack.0.push(KdbxEntry {
                    title: String::new(),
                    username: String::new(),
                    password: String::new(),
                    url: String::new(),
                    notes: String::new(),
                    otp: String::new(),
                    kind: String::from("password"),
                    apps: String::new(),
                });
            }
            "/Entry" if history_depth == 0 => {
                if let Some(mut e) = entry_stack.0.pop() {
                    if !e.title.is_empty() {
                        entries.0.push(e);
                    } else {
                        e.wipe_secrets();
                    }
                }
            }
            "String" if !self_closing => {
                let Some(close_rel) = xml[pos..].find("</String>") else {
                    return Err(KdbxError::InvalidFormat);
                };
                let block = &xml[pos..pos + close_rel];
                pos += close_rel + "</String>".len();

                let k = xml_tag_value(block, "Key").map(|(t, _)| t).unwrap_or_default();
                let (v_raw, protected) = xml_tag_value(block, "Value").unwrap_or((String::new(), false));
                let mut v = ZeroString(v_raw);
                if protected {
                    if let Some(cipher) = inner_cipher.as_deref_mut() {
                        let mut dec = ZeroVec(B64.decode(v.0.trim()).map_err(|_| KdbxError::InvalidFormat)?);
                        wipe_string(&mut v.0);
                        cipher.apply(&mut dec.0);
                        let plain = String::from_utf8(dec.into_inner()).map_err(|e| {
                            let mut bytes = e.into_bytes();
                            wipe(&mut bytes);
                            KdbxError::WrongPassphraseOrCorrupt
                        })?;
                        v = ZeroString(plain);
                    }
                }
                if history_depth == 0 {
                    if let Some(cur) = entry_stack.0.last_mut() {
                        match k.as_str() {
                            "Title" => cur.title = core::mem::take(&mut v.0),
                            "UserName" => cur.username = core::mem::take(&mut v.0),
                            "Password" => {
                                wipe_string(&mut cur.password);
                                cur.password = core::mem::take(&mut v.0);
                            }
                            "URL" => cur.url = core::mem::take(&mut v.0),
                            "Notes" => {
                                wipe_string(&mut cur.notes);
                                cur.notes = core::mem::take(&mut v.0);
                            }
                            "otp" | "TOTP" | "TOTP Secret" => {
                                wipe_string(&mut cur.otp);
                                cur.otp = core::mem::take(&mut v.0);
                            }
                            "LeelooKind" if !v.0.is_empty() => cur.kind = core::mem::take(&mut v.0),
                            "LeelooApps" => cur.apps = core::mem::take(&mut v.0),
                            _ => {}
                        }
                    }
                }
                // `v` is automatically wiped on drop if not moved into `cur`.
            }
            _ => {}
        }
    }
    Ok(entries.into_inner())
}

fn xml_tag_value(block: &str, tag: &str) -> Option<(String, bool)> {
    let open_plain = format!("<{tag}>");
    let open_attr = format!("<{tag} ");
    let open_self = format!("<{tag}");
    let close = format!("</{tag}>");

    if let Some(i) = block.find(&open_plain) {
        let start = i + open_plain.len();
        let end = block[start..].find(&close)?;
        return Some((xml_unescape(&block[start..start + end]), false));
    }
    if let Some(i) = block.find(&open_attr) {
        let gt = block[i..].find('>')?;
        let attrs = &block[i + open_attr.len()..i + gt];
        let protected = attrs.contains("Protected=\"True\"") || attrs.contains("Protected='True'");
        if attrs.ends_with('/') {
            return Some((String::new(), protected));
        }
        let start = i + gt + 1;
        let end = block[start..].find(&close)?;
        return Some((xml_unescape(&block[start..start + end]), protected));
    }
    if block.contains(&format!("{open_self}/>")) {
        return Some((String::new(), false));
    }
    None
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

fn xml_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        if let Some(after) = rest.strip_prefix("&lt;") {
            out.push('<');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&gt;") {
            out.push('>');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&quot;") {
            out.push('"');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&apos;") {
            out.push('\'');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("&amp;") {
            out.push('&');
            rest = after;
        } else {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

fn write_tlv(out: &mut Vec<u8>, id: u8, val: &[u8]) {
    out.push(id);
    out.extend_from_slice(&(val.len() as u32).to_le_bytes());
    out.extend_from_slice(val);
}

fn vd_put_u32(vd: &mut Vec<u8>, key: &str, v: u32) {
    vd.push(VD_U32);
    vd.extend_from_slice(&(key.len() as u32).to_le_bytes());
    vd.extend_from_slice(key.as_bytes());
    vd.extend_from_slice(&4u32.to_le_bytes());
    vd.extend_from_slice(&v.to_le_bytes());
}

fn vd_put_u64(vd: &mut Vec<u8>, key: &str, v: u64) {
    vd.push(VD_U64);
    vd.extend_from_slice(&(key.len() as u32).to_le_bytes());
    vd.extend_from_slice(key.as_bytes());
    vd.extend_from_slice(&8u32.to_le_bytes());
    vd.extend_from_slice(&v.to_le_bytes());
}

fn vd_put_bytes(vd: &mut Vec<u8>, key: &str, v: &[u8]) {
    vd.push(VD_BYTES);
    vd.extend_from_slice(&(key.len() as u32).to_le_bytes());
    vd.extend_from_slice(key.as_bytes());
    vd.extend_from_slice(&(v.len() as u32).to_le_bytes());
    vd.extend_from_slice(v);
}

fn parse_kdf_vd(buf: &[u8]) -> Result<KdfSpec<'_>, KdbxError> {
    if buf.len() < 3 {
        return Err(KdbxError::InvalidFormat);
    }
    let ver = u16::from_le_bytes(buf[0..2].try_into().unwrap());
    if ver != VD_VERSION {
        return Err(KdbxError::UnsupportedVersion);
    }
    let mut pos = 2usize;
    let mut saw_end = false;
    let mut uuid: Option<[u8; 16]> = None;
    let mut mem: Option<u64> = None;
    let mut salt: Option<&[u8]> = None;
    let mut iters: Option<u64> = None;
    let mut par: Option<u32> = None;
    let mut kdf_ver: Option<u32> = None;
    let mut rounds: Option<u64> = None;

    while pos < buf.len() {
        let ty = buf[pos];
        pos += 1;
        if ty == VD_END {
            saw_end = true;
            break;
        }
        let klen_end = pos.checked_add(4).ok_or(KdbxError::InvalidFormat)?;
        let klen = u32::from_le_bytes(
            buf.get(pos..klen_end).ok_or(KdbxError::InvalidFormat)?.try_into().unwrap(),
        ) as usize;
        pos = klen_end;
        let key_end = pos.checked_add(klen).ok_or(KdbxError::InvalidFormat)?;
        let key = buf.get(pos..key_end).ok_or(KdbxError::InvalidFormat)?;
        pos = key_end;
        let vlen_end = pos.checked_add(4).ok_or(KdbxError::InvalidFormat)?;
        let vlen = u32::from_le_bytes(
            buf.get(pos..vlen_end).ok_or(KdbxError::InvalidFormat)?.try_into().unwrap(),
        ) as usize;
        pos = vlen_end;
        let val_end = pos.checked_add(vlen).ok_or(KdbxError::InvalidFormat)?;
        let val = buf.get(pos..val_end).ok_or(KdbxError::InvalidFormat)?;
        pos = val_end;

        match (ty, key) {
            (VD_BYTES, b"$UUID") => {
                if uuid.is_some() || val.len() != 16 {
                    return Err(KdbxError::InvalidFormat);
                }
                let mut u = [0u8; 16];
                u.copy_from_slice(val);
                uuid = Some(u);
            }
            (VD_U64, b"M") => {
                if mem.is_some() || val.len() != 8 {
                    return Err(KdbxError::InvalidFormat);
                }
                mem = Some(u64::from_le_bytes(val.try_into().unwrap()));
            }
            (VD_BYTES, b"S") => {
                if salt.is_some() || val.len() > MAX_KDF_SALT_LEN {
                    return Err(KdbxError::InvalidFormat);
                }
                salt = Some(val);
            }
            (VD_U64, b"I") => {
                if iters.is_some() || val.len() != 8 {
                    return Err(KdbxError::InvalidFormat);
                }
                iters = Some(u64::from_le_bytes(val.try_into().unwrap()));
            }
            (VD_U32, b"P") => {
                if par.is_some() || val.len() != 4 {
                    return Err(KdbxError::InvalidFormat);
                }
                par = Some(u32::from_le_bytes(val.try_into().unwrap()));
            }
            (VD_U32, b"V") => {
                if kdf_ver.is_some() || val.len() != 4 {
                    return Err(KdbxError::InvalidFormat);
                }
                kdf_ver = Some(u32::from_le_bytes(val.try_into().unwrap()));
            }
            (VD_U64, b"R") => {
                if rounds.is_some() || val.len() != 8 {
                    return Err(KdbxError::InvalidFormat);
                }
                rounds = Some(u64::from_le_bytes(val.try_into().unwrap()));
            }
            (VD_BOOL | VD_I32 | VD_I64 | VD_U32 | VD_U64 | VD_STR | VD_BYTES, _) => {}
            _ => return Err(KdbxError::InvalidFormat),
        }
    }

    if !saw_end || pos != buf.len() {
        return Err(KdbxError::InvalidFormat);
    }

    let uuid = uuid.ok_or(KdbxError::InvalidFormat)?;
    if uuid == KDF_ARGON2ID || uuid == KDF_ARGON2D {
        let alg = if uuid == KDF_ARGON2ID { Algorithm::Argon2id } else { Algorithm::Argon2d };
        let version = match kdf_ver.ok_or(KdbxError::InvalidFormat)? {
            0x10 => Version::V0x10,
            0x13 => Version::V0x13,
            _ => return Err(KdbxError::UnsupportedVersion),
        };
        let memory_bytes = mem.ok_or(KdbxError::InvalidFormat)?;
        let iterations = iters.ok_or(KdbxError::InvalidFormat)?;
        let parallelism = par.ok_or(KdbxError::InvalidFormat)?;
        let salt = salt.ok_or(KdbxError::InvalidFormat)?;
        let min_mem = 8u64.saturating_mul(1024).saturating_mul(u64::from(parallelism));
        if memory_bytes > MAX_ARGON2_MEMORY
            || memory_bytes < min_mem
            || memory_bytes % 1024 != 0
            || parallelism == 0
            || parallelism > MAX_ARGON2_PARALLELISM
            || iterations == 0
            || iterations > MAX_ARGON2_ITERS
            || memory_bytes.saturating_mul(iterations) > MAX_ARGON2_WORK
            || salt.len() < 8
        {
            return Err(KdbxError::InvalidFormat);
        }
        Ok(KdfSpec::Argon2 { algorithm: alg, version, memory_bytes, iterations, parallelism, salt })
    } else if uuid == KDF_AES_KDBX3 || uuid == KDF_AES_KDBX4 {
        let rounds = rounds.ok_or(KdbxError::InvalidFormat)?;
        let s = salt.ok_or(KdbxError::InvalidFormat)?;
        if s.len() != 32 || rounds == 0 || rounds > MAX_AES_KDF_ROUNDS {
            return Err(KdbxError::InvalidFormat);
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(s);
        Ok(KdfSpec::Aes { rounds, seed })
    } else {
        Err(KdbxError::UnsupportedVersion)
    }
}

fn composite_key_password(passphrase: &[u8]) -> ZeroArr<32> {
    let mut inner = Sha256::digest(passphrase);
    let mut outer = Sha256::digest(&inner);
    wipe(&mut inner);
    let mut out = ZeroArr([0u8; 32]);
    out.0.copy_from_slice(&outer);
    wipe(&mut outer);
    out
}

fn derive_transformed_key(kdf: &KdfSpec<'_>, composite_key: &[u8; 32]) -> Result<ZeroArr<32>, KdbxError> {
    match kdf {
        KdfSpec::Argon2 { algorithm, version, memory_bytes, iterations, parallelism, salt } => {
            let m_kib = u32::try_from(*memory_bytes / 1024).map_err(|_| KdbxError::InvalidFormat)?;
            let t_cost = u32::try_from(*iterations).map_err(|_| KdbxError::InvalidFormat)?;
            let params = Params::new(m_kib, t_cost, *parallelism, Some(32))
                .map_err(|_| KdbxError::InvalidFormat)?;
            let a2 = Argon2::new(*algorithm, *version, params);
            let mut out = ZeroArr([0u8; 32]);
            a2.hash_password_into(composite_key, salt, &mut out.0)
                .map_err(|_| KdbxError::InvalidFormat)?;
            Ok(out)
        }
        KdfSpec::Aes { rounds, seed } => {
            let cipher = Aes256::new(seed.into());
            let mut b1 = aes::cipher::Array::default();
            let mut b2 = aes::cipher::Array::default();
            b1.copy_from_slice(&composite_key[..16]);
            b2.copy_from_slice(&composite_key[16..]);
            for _ in 0..*rounds {
                cipher.encrypt_block(&mut b1);
                cipher.encrypt_block(&mut b2);
            }
            let mut h = Sha256::new();
            h.update(&b1);
            h.update(&b2);
            wipe(&mut b1);
            wipe(&mut b2);
            let mut d = h.finalize();
            let mut out = ZeroArr([0u8; 32]);
            out.0.copy_from_slice(&d);
            wipe(&mut d);
            Ok(out)
        }
    }
}

fn derive_master_key(master_seed: &[u8; 32], transformed: &[u8; 32]) -> ZeroArr<32> {
    let mut h = Sha256::new();
    h.update(master_seed);
    h.update(transformed);
    let mut d = h.finalize();
    let mut out = ZeroArr([0u8; 32]);
    out.0.copy_from_slice(&d);
    wipe(&mut d);
    out
}

fn derive_hmac_key(master_seed: &[u8; 32], transformed: &[u8; 32]) -> ZeroArr<64> {
    let mut h = Sha512::new();
    h.update(master_seed);
    h.update(transformed);
    h.update(&[0x01]);
    let mut d = h.finalize();
    let mut out = ZeroArr([0u8; 64]);
    out.0.copy_from_slice(&d);
    wipe(&mut d);
    out
}

fn derive_block_hmac_key(block_index: u64, hmac_key: &[u8; 64]) -> ZeroArr<64> {
    let mut h = Sha512::new();
    h.update(&block_index.to_le_bytes());
    h.update(hmac_key);
    let mut d = h.finalize();
    let mut out = ZeroArr([0u8; 64]);
    out.0.copy_from_slice(&d);
    wipe(&mut d);
    out
}

fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    type HmacSha256 = Hmac<Sha256>;
    let mut hm = <HmacSha256 as Mac>::new_from_slice(key).expect("hmac key");
    for p in parts {
        hm.update(p);
    }
    let mut bytes = hm.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    wipe(&mut bytes);
    out
}

fn write_hmac_block_stream(out: &mut Vec<u8>, data: &[u8], hmac_key: &[u8; 64]) {
    let mut pos = 0usize;
    let mut idx = 0u64;
    while pos < data.len() {
        let len = (data.len() - pos).min(HMAC_BLOCK_SIZE);
        let blk = &data[pos..pos + len];
        let idx_le = idx.to_le_bytes();
        let len_le = (len as u32).to_le_bytes();
        let key = derive_block_hmac_key(idx, hmac_key);
        let tag = hmac_sha256(&key.0, &[&idx_le, &len_le, blk]);
        out.extend_from_slice(&tag);
        out.extend_from_slice(&len_le);
        out.extend_from_slice(blk);
        pos += len;
        idx += 1;
    }
    let idx_le = idx.to_le_bytes();
    let zero_le = 0u32.to_le_bytes();
    let key = derive_block_hmac_key(idx, hmac_key);
    let tag = hmac_sha256(&key.0, &[&idx_le, &zero_le]);
    out.extend_from_slice(&tag);
    out.extend_from_slice(&zero_le);
}

fn read_hmac_block_stream(data: &[u8], hmac_key: &[u8; 64]) -> Result<Vec<u8>, KdbxError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut idx = 0u64;
    while pos < data.len() {
        let tag_end = pos.checked_add(32).ok_or(KdbxError::InvalidFormat)?;
        let hdr_end = tag_end.checked_add(4).ok_or(KdbxError::InvalidFormat)?;
        let tag = data.get(pos..tag_end).ok_or(KdbxError::InvalidFormat)?;
        let len_bytes = data.get(tag_end..hdr_end).ok_or(KdbxError::InvalidFormat)?;
        let len = u32::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        let blk_end = hdr_end.checked_add(len).ok_or(KdbxError::InvalidFormat)?;
        let blk = data.get(hdr_end..blk_end).ok_or(KdbxError::InvalidFormat)?;
        let new_len = out.len().checked_add(len).ok_or(KdbxError::InvalidFormat)?;
        if new_len > MAX_DECOMPRESSED_BYTES {
            return Err(KdbxError::InvalidFormat);
        }
        let key = derive_block_hmac_key(idx, hmac_key);
        let expected = hmac_sha256(&key.0, &[&idx.to_le_bytes(), len_bytes, blk]);
        if !ct_eq(&expected, tag) {
            return Err(KdbxError::WrongPassphraseOrCorrupt);
        }
        pos = blk_end;
        idx = idx.checked_add(1).ok_or(KdbxError::InvalidFormat)?;
        if len == 0 {
            if pos != data.len() {
                return Err(KdbxError::InvalidFormat);
            }
            return Ok(out);
        }
        out.extend_from_slice(blk);
    }
    Err(KdbxError::InvalidFormat)
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn gzip_compress(raw: &[u8]) -> ZeroVec {
    let deflated = ZeroVec(miniz_oxide::deflate::compress_to_vec(raw, 6));
    let mut out = ZeroVec::with_capacity(10 + deflated.0.len() + 8);
    out.0.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
    out.0.extend_from_slice(&deflated.0);
    out.0.extend_from_slice(&crc32(raw).to_le_bytes());
    out.0.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out
}

fn gzip_decompress(gz: &[u8]) -> Result<ZeroVec, KdbxError> {
    if gz.len() < 18 || gz[0] != 0x1F || gz[1] != 0x8B || gz[2] != 0x08 {
        return Err(KdbxError::InvalidFormat);
    }
    let flg = gz[3];
    // RFC 1952 reserves bits 5..7; they must be zero.
    if flg & 0xE0 != 0 {
        return Err(KdbxError::InvalidFormat);
    }
    let mut pos = 10usize;
    if flg & 0x04 != 0 {
        let xlen_end = pos.checked_add(2).ok_or(KdbxError::InvalidFormat)?;
        let xlen = u16::from_le_bytes(gz.get(pos..xlen_end).ok_or(KdbxError::InvalidFormat)?.try_into().unwrap()) as usize;
        pos = xlen_end.checked_add(xlen).ok_or(KdbxError::InvalidFormat)?;
    }
    if flg & 0x08 != 0 {
        while *gz.get(pos).ok_or(KdbxError::InvalidFormat)? != 0 {
            pos = pos.checked_add(1).ok_or(KdbxError::InvalidFormat)?;
        }
        pos = pos.checked_add(1).ok_or(KdbxError::InvalidFormat)?;
    }
    if flg & 0x10 != 0 {
        while *gz.get(pos).ok_or(KdbxError::InvalidFormat)? != 0 {
            pos = pos.checked_add(1).ok_or(KdbxError::InvalidFormat)?;
        }
        pos = pos.checked_add(1).ok_or(KdbxError::InvalidFormat)?;
    }
    if flg & 0x02 != 0 {
        let hcrc_end = pos.checked_add(2).ok_or(KdbxError::InvalidFormat)?;
        let hcrc_bytes = gz.get(pos..hcrc_end).ok_or(KdbxError::InvalidFormat)?;
        let expected_hcrc = u16::from_le_bytes(hcrc_bytes.try_into().unwrap());
        if (crc32(&gz[..pos]) as u16) != expected_hcrc {
            return Err(KdbxError::WrongPassphraseOrCorrupt);
        }
        pos = hcrc_end;
    }
    if pos.checked_add(8).map_or(true, |end| end > gz.len()) {
        return Err(KdbxError::InvalidFormat);
    }
    let deflated = &gz[pos..gz.len() - 8];
    let trailer = &gz[gz.len() - 8..];
    let expected_crc = u32::from_le_bytes(trailer[0..4].try_into().unwrap());
    let expected_isize = u32::from_le_bytes(trailer[4..8].try_into().unwrap());
    let raw = ZeroVec(
        miniz_oxide::inflate::decompress_to_vec_with_limit(deflated, MAX_DECOMPRESSED_BYTES)
            .map_err(|_| KdbxError::InvalidFormat)?,
    );
    if crc32(&raw.0) != expected_crc || (raw.0.len() as u32) != expected_isize {
        return Err(KdbxError::WrongPassphraseOrCorrupt);
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kdbx4_round_trip_history_and_tamper_checks() {
        let entries = vec![
            KdbxEntry {
                title: "github.com".into(),
                username: "ada".into(),
                password: "correct-horse-battery-staple".into(),
                url: "https://github.com/login".into(),
                notes: "work & dev <account>".into(),
                otp: "otpauth://totp/Leeloo:ada?secret=GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ&issuer=Leeloo".into(),
                kind: "password".into(),
                apps: "web".into(),
            },
            KdbxEntry {
                title: "fastmail.com".into(),
                username: "ada@example.org".into(),
                password: "second-entry-secret-!@#".into(),
                url: "fastmail.com".into(),
                notes: String::new(),
                otp: String::new(),
                kind: "password".into(),
                apps: "valentine".into(),
            },
        ];

        assert_eq!(encode_kdbx4(&entries, "", [1u8; 40]), Err(KdbxError::EmptyPassphrase));
        let blob = encode_kdbx4(&entries, "master-key-123", [0x44; 40]).unwrap();
        assert_eq!(&blob[0..4], &KDBX_SIG1.to_le_bytes());
        assert_eq!(&blob[4..8], &KDBX_SIG2.to_le_bytes());

        let decoded = decode_kdbx4(&blob, "master-key-123").unwrap();
        assert_eq!(decoded, entries);
        assert_eq!(decode_kdbx4(&blob, "wrong-key"), Err(KdbxError::WrongPassphraseOrCorrupt));

        let mut tampered = blob.clone();
        let last = tampered.len() - 10;
        tampered[last] ^= 0x01;
        assert_eq!(decode_kdbx4(&tampered, "master-key-123"), Err(KdbxError::WrongPassphraseOrCorrupt));
    }

    #[test]
    fn xml_skips_history_entries_while_preserving_stream_cipher() {
        let mut enc = InnerCipher::from_id_and_key(3, &[0x55; 64]).unwrap();
        let mut dec = InnerCipher::from_id_and_key(3, &[0x55; 64]).unwrap();
        let mut hist_pw = b"old-pw".to_vec();
        enc.apply(&mut hist_pw);
        let mut live_pw = b"new-pw".to_vec();
        enc.apply(&mut live_pw);
        let xml = format!(
            "<KeePassFile><Root><Group><UUID>AAAAAAAAAAAAAAAAAAAAAA==</UUID><Name>R</Name>\
            <Entry><UUID>BBBBBBBBBBBBBBBBBBBBBB==</UUID>\
            <String><Key>Title</Key><Value>site</Value></String>\
            <History><Entry><UUID>CCCCCCCCCCCCCCCCCCCCCC==</UUID>\
            <String><Key>Title</Key><Value>site</Value></String>\
            <String><Key>Password</Key><Value Protected=\"True\">{}</Value></String>\
            </Entry></History>\
            <String><Key>Password</Key><Value Protected=\"True\">{}</Value></String>\
            </Entry></Group></Root></KeePassFile>",
            B64.encode(&hist_pw),
            B64.encode(&live_pw),
        );
        let parsed = decode_xml_with_cipher(&xml, Some(&mut dec)).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].password, "new-pw");
    }

    fn build_argon2_vd(mem: u64, iters: u64, par: u32, ver: u32, salt: &[u8]) -> Vec<u8> {
        let mut vd = Vec::new();
        vd.extend_from_slice(&VD_VERSION.to_le_bytes());
        vd_put_bytes(&mut vd, "$UUID", &KDF_ARGON2ID);
        vd_put_u64(&mut vd, "M", mem);
        vd_put_bytes(&mut vd, "S", salt);
        vd_put_u64(&mut vd, "I", iters);
        vd_put_u32(&mut vd, "P", par);
        vd_put_u32(&mut vd, "V", ver);
        vd.push(VD_END);
        vd
    }

    #[test]
    fn kdbx4_rejects_argon2_and_aes_kdf_dos_parameters() {
        let salt = [0x11u8; 32];
        // Valid modest Argon2id config succeeds.
        assert!(parse_kdf_vd(&build_argon2_vd(64 * 1024 * 1024, 3, 1, 0x13, &salt)).is_ok());
        // Excessive iterations (CPU DoS) and u64->u32 truncation wrap must be rejected.
        assert_eq!(
            parse_kdf_vd(&build_argon2_vd(64 * 1024, u32::MAX as u64, 1, 0x13, &salt)).err(),
            Some(KdbxError::InvalidFormat)
        );
        assert_eq!(
            parse_kdf_vd(&build_argon2_vd(64 * 1024, (1u64 << 32) + 1, 1, 0x13, &salt)).err(),
            Some(KdbxError::InvalidFormat)
        );
        // Excessive parallelism must be rejected.
        assert_eq!(
            parse_kdf_vd(&build_argon2_vd(64 * 1024 * 1024, 1, MAX_ARGON2_PARALLELISM + 1, 0x13, &salt)).err(),
            Some(KdbxError::InvalidFormat)
        );
        // Combined memory * iterations > MAX_ARGON2_WORK (16 GiB-passes) must be rejected.
        assert_eq!(
            parse_kdf_vd(&build_argon2_vd(MAX_ARGON2_MEMORY, 129, 1, 0x13, &salt)).err(),
            Some(KdbxError::InvalidFormat)
        );
        // Non-KiB multiple memory and too-short salt must be rejected.
        assert_eq!(
            parse_kdf_vd(&build_argon2_vd(8 * 1024 + 1, 1, 1, 0x13, &salt)).err(),
            Some(KdbxError::InvalidFormat)
        );
        assert_eq!(
            parse_kdf_vd(&build_argon2_vd(64 * 1024, 1, 1, 0x13, &[1, 2, 3])).err(),
            Some(KdbxError::InvalidFormat)
        );
        // Missing VD_END terminator must be rejected.
        let mut truncated = build_argon2_vd(64 * 1024, 1, 1, 0x13, &salt);
        truncated.pop();
        assert_eq!(parse_kdf_vd(&truncated).err(), Some(KdbxError::InvalidFormat));

        // AES-KDF with 0 rounds or > MAX_AES_KDF_ROUNDS must be rejected.
        let mut aes_vd = Vec::new();
        aes_vd.extend_from_slice(&VD_VERSION.to_le_bytes());
        vd_put_bytes(&mut aes_vd, "$UUID", &KDF_AES_KDBX4);
        vd_put_bytes(&mut aes_vd, "S", &salt);
        vd_put_u64(&mut aes_vd, "R", 0);
        aes_vd.push(VD_END);
        assert_eq!(parse_kdf_vd(&aes_vd).err(), Some(KdbxError::InvalidFormat));

        let mut aes_dos = Vec::new();
        aes_dos.extend_from_slice(&VD_VERSION.to_le_bytes());
        vd_put_bytes(&mut aes_dos, "$UUID", &KDF_AES_KDBX4);
        vd_put_bytes(&mut aes_dos, "S", &salt);
        vd_put_u64(&mut aes_dos, "R", MAX_AES_KDF_ROUNDS + 1);
        aes_dos.push(VD_END);
        assert_eq!(parse_kdf_vd(&aes_dos).err(), Some(KdbxError::InvalidFormat));
    }

    #[test]
    fn kdbx4_accepts_rounds_that_keepassxc_measures() {
        // KeePassXC picks the rounds by timing the computer, so 64 MiB with dozens of
        // rounds is an ordinary database, not an attack.
        let salt = [0x11u8; 32];
        for iters in [16, 24, 60, 200] {
            assert!(parse_kdf_vd(&build_argon2_vd(64 * 1024 * 1024, iters, 2, 0x13, &salt)).is_ok(), "{iters} rounds");
        }
    }

    #[test]
    fn kdbx4_rejects_untrusted_length_overflows_and_trailing_bytes() {
        // Outer header TLV with u32::MAX length must fail cleanly without overflow.
        let mut bad_hdr = vec![0u8; 80];
        bad_hdr[0..4].copy_from_slice(&KDBX_SIG1.to_le_bytes());
        bad_hdr[4..8].copy_from_slice(&KDBX_SIG2.to_le_bytes());
        bad_hdr[8..10].copy_from_slice(&KDBX4_MINOR.to_le_bytes());
        bad_hdr[10..12].copy_from_slice(&KDBX4_MAJOR.to_le_bytes());
        bad_hdr[12] = HEADER_COMMENT;
        bad_hdr[13..17].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_kdbx4(&bad_hdr, "pw"), Err(KdbxError::InvalidFormat));

        // VariantDictionary with u32::MAX key length must fail cleanly.
        let mut bad_vd = Vec::new();
        bad_vd.extend_from_slice(&VD_VERSION.to_le_bytes());
        bad_vd.push(VD_BYTES);
        bad_vd.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(parse_kdf_vd(&bad_vd).err(), Some(KdbxError::InvalidFormat));

        // HMAC block stream with u32::MAX block length must fail cleanly.
        let mut bad_stream = vec![0u8; 40];
        bad_stream[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(read_hmac_block_stream(&bad_stream, &[0u8; 64]), Err(KdbxError::InvalidFormat));

        // Trailing unauthenticated bytes after valid HMAC terminator block must be rejected.
        let mut stream = Vec::new();
        let key = [0x77u8; 64];
        write_hmac_block_stream(&mut stream, b"ciphertext-block", &key);
        assert_eq!(read_hmac_block_stream(&stream, &key).unwrap(), b"ciphertext-block");
        stream.push(0xAA);
        assert_eq!(read_hmac_block_stream(&stream, &key), Err(KdbxError::InvalidFormat));
    }

    #[test]
    fn kdbx4_rejects_gzip_bomb_and_malformed_gzip_headers() {
        // Compress 33 MiB of zeros (> MAX_DECOMPRESSED_BYTES = 32 MiB) into a small gzip stream.
        let huge = vec![0u8; MAX_DECOMPRESSED_BYTES + 1024];
        let bomb = gzip_compress(&huge);
        assert!(bomb.0.len() < 128 * 1024, "gzip bomb should be compact");
        assert_eq!(gzip_decompress(&bomb.0).err(), Some(KdbxError::InvalidFormat));

        // Reserved FLG bits set must be rejected.
        let mut bad_flg = gzip_compress(b"hello").0.clone();
        bad_flg[3] |= 0x20;
        assert_eq!(gzip_decompress(&bad_flg).err(), Some(KdbxError::InvalidFormat));

        // Corrupt CRC32 must be rejected.
        let mut bad_crc = gzip_compress(b"hello secret").0.clone();
        let crc_pos = bad_crc.len() - 8;
        bad_crc[crc_pos] ^= 0xFF;
        assert_eq!(gzip_decompress(&bad_crc).err(), Some(KdbxError::WrongPassphraseOrCorrupt));
    }

    #[test]
    fn kdbx4_xml_unescape_and_wipe_secrets() {
        assert_eq!(xml_unescape("a &amp;lt; b &lt;c&gt; &quot;d&quot; &apos;e&apos;"), "a &lt; b <c> \"d\" 'e'");
        let mut e = KdbxEntry {
            title: "t".into(),
            username: "u".into(),
            password: "super-secret-password".into(),
            url: "https://example.com".into(),
            notes: "recovery-code-123".into(),
            otp: "otpauth://totp/secret".into(),
            kind: "password".into(),
            apps: "web".into(),
        };
        e.wipe_secrets();
        assert!(e.password.is_empty());
        assert!(e.otp.is_empty());
        assert!(e.notes.is_empty());
    }

    #[test]
    fn kdbx4_rejects_duplicate_headers_and_bad_iv_before_kdf() {
        let salt = [0x22u8; 32];
        // Even with max-cost Argon2id params, invalid IV length must fail immediately before KDF.
        let vd = build_argon2_vd(MAX_ARGON2_MEMORY, 4, 1, 0x13, &salt);
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&KDBX_SIG1.to_le_bytes());
        hdr.extend_from_slice(&KDBX_SIG2.to_le_bytes());
        hdr.extend_from_slice(&KDBX4_MINOR.to_le_bytes());
        hdr.extend_from_slice(&KDBX4_MAJOR.to_le_bytes());
        write_tlv(&mut hdr, HEADER_OUTER_ENCRYPTION_ID, &CIPHER_AES256);
        write_tlv(&mut hdr, HEADER_COMPRESSION_ID, &1u32.to_le_bytes());
        write_tlv(&mut hdr, HEADER_MASTER_SEED, &[0x33u8; 32]);
        write_tlv(&mut hdr, HEADER_ENCRYPTION_IV, &[0x44u8; 12]); // Wrong IV len for AES-256-CBC
        write_tlv(&mut hdr, HEADER_KDF_PARAMS, &vd);
        write_tlv(&mut hdr, HEADER_END, &[]);
        let mut blob = hdr.clone();
        blob.extend_from_slice(&Sha256::digest(&hdr));
        blob.extend_from_slice(&[0u8; 32]);
        assert_eq!(decode_kdbx4(&blob, "pw"), Err(KdbxError::InvalidFormat));

        // Duplicate MASTER_SEED header must be rejected.
        let mut dup = Vec::new();
        dup.extend_from_slice(&KDBX_SIG1.to_le_bytes());
        dup.extend_from_slice(&KDBX_SIG2.to_le_bytes());
        dup.extend_from_slice(&KDBX4_MINOR.to_le_bytes());
        dup.extend_from_slice(&KDBX4_MAJOR.to_le_bytes());
        write_tlv(&mut dup, HEADER_MASTER_SEED, &[0x33u8; 32]);
        write_tlv(&mut dup, HEADER_MASTER_SEED, &[0x44u8; 32]);
        write_tlv(&mut dup, HEADER_END, &[]);
        dup.extend_from_slice(&[0u8; 64]);
        assert_eq!(decode_kdbx4(&dup, "pw"), Err(KdbxError::InvalidFormat));
    }
}
