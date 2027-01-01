//! The standard security handler (ISO 32000-2 7.6.4): files encrypted with an empty user
//! password, the usual case for "print protected" PDFs and many forms, open and save.
//!
//! Revisions 2 to 4 (RC4 40-128 bit, AES-128) and 5 to 6 (AES-256) are read. Strings and
//! streams are decrypted as objects load; objects an edit writes are encrypted again with
//! the same file key, so the update stays readable by every reader. A file that needs a
//! password to open is still refused.

use aes::cipher::{generic_array::GenericArray, BlockDecrypt, BlockEncrypt, KeyInit};
use md5::{Digest as _, Md5};
use sha2::{Sha256, Sha384, Sha512};

use crate::cos::{Dict, ObjId, Object};
use crate::Error;

const PAD: [u8; 32] = [
    0x28, 0xbf, 0x4e, 0x5e, 0x4e, 0x75, 0x8a, 0x41, 0x64, 0x00, 0x4e, 0x56, 0xff, 0xfa, 0x01, 0x08,
    0x2e, 0x2e, 0x00, 0xb6, 0xd0, 0x68, 0x3e, 0x80, 0x2f, 0x0c, 0xa9, 0xfe, 0x64, 0x53, 0x69, 0x7a,
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    Identity,
    Rc4,
    Aes128,
    Aes256,
}

/// The file key and the methods for strings and streams.
#[derive(Clone, Debug)]
pub(crate) struct Security {
    key: Vec<u8>,
    strings: Method,
    streams: Method,
    encrypt_metadata: bool,
    /// The /Encrypt dictionary's own object, which is never encrypted.
    pub dict_id: Option<u32>,
}

fn bytes(d: &Dict, k: &[u8]) -> Vec<u8> {
    match d.get(k) {
        Some(Object::Str(s)) => s.clone(),
        _ => Vec::new(),
    }
}

fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }
    let mut s: [u8; 256] = core::array::from_fn(|i| i as u8);
    let mut j = 0u8;
    let klen = key.len();
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % klen]);
        s.swap(i, j as usize);
    }
    let (mut i, mut j) = (0u8, 0u8);
    let mut out = Vec::with_capacity(data.len());
    for &b in data {
        i = i.wrapping_add(1);
        let si = s[i as usize];
        j = j.wrapping_add(si);
        let sj = s[j as usize];
        s[i as usize] = sj;
        s[j as usize] = si;
        out.push(b ^ s[si.wrapping_add(sj) as usize]);
    }
    out
}

/// AES-CBC; `pad` adds or strips PKCS#7 padding. Keys are 16 or 32 bytes.
fn aes_cbc(key: &[u8], iv: &[u8], data: &[u8], encrypt: bool, pad: bool) -> Option<Vec<u8>> {
    enum C {
        A(aes::Aes128),
        B(aes::Aes256),
    }
    let c = match key.len() {
        16 => C::A(aes::Aes128::new(GenericArray::from_slice(key))),
        32 => C::B(aes::Aes256::new(GenericArray::from_slice(key))),
        _ => return None,
    };
    let mut prev: [u8; 16] = iv.try_into().ok()?;
    let mut out = Vec::with_capacity(data.len() + 16);
    if encrypt {
        if !pad && data.len() % 16 != 0 {
            return None;
        }
        let chunks = data.chunks_exact(16);
        let rem = chunks.remainder();
        for block in chunks {
            let mut b = GenericArray::clone_from_slice(block);
            for (x, p) in b.iter_mut().zip(prev) {
                *x ^= p;
            }
            match &c {
                C::A(a) => a.encrypt_block(&mut b),
                C::B(a) => a.encrypt_block(&mut b),
            }
            prev.copy_from_slice(&b);
            out.extend_from_slice(&b);
        }
        if pad {
            let pad_len = 16 - rem.len();
            let mut last = [pad_len as u8; 16];
            last[..rem.len()].copy_from_slice(rem);
            let mut b = GenericArray::from(last);
            for (x, p) in b.iter_mut().zip(prev) {
                *x ^= p;
            }
            match &c {
                C::A(a) => a.encrypt_block(&mut b),
                C::B(a) => a.encrypt_block(&mut b),
            }
            out.extend_from_slice(&b);
        }
    } else {
        // Readers forgive a trailing partial block; so do we.
        for block in data.chunks_exact(16) {
            let mut b = GenericArray::clone_from_slice(block);
            match &c {
                C::A(a) => a.decrypt_block(&mut b),
                C::B(a) => a.decrypt_block(&mut b),
            }
            for (x, p) in b.iter_mut().zip(prev) {
                *x ^= p;
            }
            prev.copy_from_slice(block);
            out.extend_from_slice(&b);
        }
        if pad {
            let n = *out.last()? as usize;
            if (1..=16).contains(&n)
                && out.len() >= n
                && out[out.len() - n..].iter().all(|&b| b as usize == n)
            {
                out.truncate(out.len() - n);
            }
        }
    }
    Some(out)
}

/// Algorithm 2.B (revision 6); revision 5 is the plain SHA-256.
fn hash_r6(password: &[u8], salt: &[u8], udata: &[u8], r: i64) -> [u8; 32] {
    let mut k: Vec<u8> = Sha256::new()
        .chain_update(password)
        .chain_update(salt)
        .chain_update(udata)
        .finalize()
        .to_vec();
    if r == 5 {
        return k[..32].try_into().unwrap();
    }
    let mut k1 = Vec::with_capacity(64 * (password.len() + 64 + udata.len()));
    let mut i = 0usize;
    loop {
        k1.clear();
        for _ in 0..64 {
            k1.extend_from_slice(password);
            k1.extend_from_slice(&k);
            k1.extend_from_slice(udata);
        }
        let e = aes_cbc(&k[..16], &k[16..32], &k1, true, false).unwrap_or_default();
        let m: u32 = e[..16].iter().map(|&b| b as u32).sum::<u32>() % 3;
        k = match m {
            0 => Sha256::digest(&e).to_vec(),
            1 => Sha384::digest(&e).to_vec(),
            _ => Sha512::digest(&e).to_vec(),
        };
        i += 1;
        if i >= 64 && (*e.last().unwrap_or(&0) as usize) <= i - 32 {
            break;
        }
    }
    k[..32].try_into().unwrap()
}

impl Security {
    /// Reads the /Encrypt dictionary; refuses handlers other than Standard and files that
    /// need a password to open.
    pub fn new(enc: &Dict, id0: &[u8], dict_id: Option<u32>) -> Result<Security, Error> {
        if enc.get(b"Filter").and_then(Object::as_name) != Some(b"Standard") {
            return Err(Error::Encrypted);
        }
        let v = enc.get(b"V").and_then(Object::as_int).unwrap_or(0);
        let r = enc.get(b"R").and_then(Object::as_int).unwrap_or(2);
        let encrypt_metadata = !matches!(enc.get(b"EncryptMetadata"), Some(Object::Bool(false)));
        let method = |name: Option<&[u8]>| -> Method {
            let Some(name) = name else {
                return Method::Identity;
            };
            if name == b"Identity" {
                return Method::Identity;
            }
            let cf = enc
                .get(b"CF")
                .and_then(Object::as_dict)
                .and_then(|cf| cf.get(name))
                .and_then(Object::as_dict);
            match cf.and_then(|f| f.get(b"CFM")).and_then(Object::as_name) {
                Some(b"AESV2") => Method::Aes128,
                Some(b"AESV3") => Method::Aes256,
                Some(b"None") => Method::Identity,
                _ => Method::Rc4,
            }
        };
        let (strings, streams) = if v >= 4 {
            (
                method(enc.get(b"StrF").and_then(Object::as_name)),
                method(enc.get(b"StmF").and_then(Object::as_name)),
            )
        } else {
            (Method::Rc4, Method::Rc4)
        };
        let o = bytes(enc, b"O");
        if std::env::var("ENCDBG").is_ok() {
            let u = bytes(enc, b"U");
            eprintln!(
                "U {:02x?} O {:02x?}",
                &u[..48.min(u.len())],
                &o[..48.min(o.len())]
            );
        }
        let u = bytes(enc, b"U");
        let key = if r >= 5 {
            if u.len() < 48 || o.len() < 48 {
                return Err(Error::Encrypted);
            }
            // The empty password as the user password, else as the owner password
            // (files that only restrict printing or copying often have neither set).
            let (ik, wrapped) = if hash_r6(b"", &u[32..40], &[], r) == u[..32] {
                (hash_r6(b"", &u[40..48], &[], r), bytes(enc, b"UE"))
            } else if hash_r6(b"", &o[32..40], &u[..48], r) == o[..32] {
                (hash_r6(b"", &o[40..48], &u[..48], r), bytes(enc, b"OE"))
            } else {
                return Err(Error::Encrypted);
            };
            aes_cbc(
                &ik,
                &[0; 16],
                wrapped.get(..32).ok_or(Error::Encrypted)?,
                false,
                false,
            )
            .ok_or(Error::Encrypted)?
        } else {
            let n = if r == 2 {
                5
            } else {
                (enc.get(b"Length").and_then(Object::as_int).unwrap_or(40) / 8).clamp(5, 16)
                    as usize
            };
            let p = enc.get(b"P").and_then(Object::as_int).unwrap_or(0) as i32;
            let o32 = o.get(..32).ok_or(Error::Encrypted)?;
            // Algorithm 2: the file key from a (padded) user password.
            let file_key = |padded: &[u8]| {
                let mut h = Md5::new();
                h.update(padded);
                h.update(o32);
                h.update(p.to_le_bytes());
                h.update(id0);
                if r >= 4 && !encrypt_metadata {
                    h.update([0xff; 4]);
                }
                let mut k = h.finalize().to_vec();
                if r >= 3 {
                    for _ in 0..50 {
                        k = Md5::digest(&k[..n]).to_vec();
                    }
                }
                k.truncate(n);
                k
            };
            // Algorithms 4 and 5: does this key open the file?
            let opens = |k: &[u8]| {
                if r == 2 {
                    rc4(k, &PAD) == u.get(..32).unwrap_or(&[])
                } else {
                    let mut x = rc4(k, &Md5::new().chain_update(PAD).chain_update(id0).finalize());
                    let mut ki = [0u8; 16];
                    for i in 1..=19u8 {
                        for (dst, &b) in ki[..k.len()].iter_mut().zip(k) {
                            *dst = b ^ i;
                        }
                        x = rc4(&ki[..k.len()], &x);
                    }
                    u.len() >= 16 && x[..16] == u[..16]
                }
            };
            let k = file_key(&PAD);
            if opens(&k) {
                k
            } else {
                // Algorithm 7: an empty owner password reveals the user password in /O.
                let mut ok = Md5::digest(PAD).to_vec();
                if r >= 3 {
                    for _ in 0..50 {
                        ok = Md5::digest(&ok).to_vec();
                    }
                }
                ok.truncate(n);
                let user = if r == 2 {
                    rc4(&ok, o32)
                } else {
                    let mut x = o32.to_vec();
                    let mut ki = [0u8; 16];
                    for i in (0..=19u8).rev() {
                        for (dst, &b) in ki[..ok.len()].iter_mut().zip(&ok) {
                            *dst = b ^ i;
                        }
                        x = rc4(&ki[..ok.len()], &x);
                    }
                    x
                };
                let k = file_key(&user);
                if !opens(&k) {
                    return Err(Error::Encrypted);
                }
                k
            }
        };
        Ok(Security {
            key,
            strings,
            streams,
            encrypt_metadata,
            dict_id,
        })
    }

    #[inline]
    fn object_key(&self, id: ObjId, m: Method) -> ([u8; 32], usize) {
        let mut out = [0u8; 32];
        if m == Method::Aes256 {
            let n = self.key.len().min(32);
            out[..n].copy_from_slice(&self.key[..n]);
            return (out, n);
        }
        let mut h = Md5::new();
        h.update(&self.key);
        h.update(&id.0.to_le_bytes()[..3]);
        h.update(id.1.to_le_bytes());
        if m == Method::Aes128 {
            h.update(b"sAlT");
        }
        let digest = h.finalize();
        let n = (self.key.len() + 5).min(16);
        out[..n].copy_from_slice(&digest[..n]);
        (out, n)
    }

    fn apply(&self, id: ObjId, m: Method, data: &[u8], encrypt: bool) -> Vec<u8> {
        match m {
            Method::Identity => data.to_vec(),
            Method::Rc4 => {
                let (kbuf, klen) = self.object_key(id, m);
                rc4(&kbuf[..klen], data)
            }
            Method::Aes128 | Method::Aes256 => {
                let (kbuf, klen) = self.object_key(id, m);
                let key = &kbuf[..klen];
                if encrypt {
                    // The IV needs to differ between strings, not to be secret: derive it
                    // from the object and the text, so saves are reproducible.
                    let iv = Sha256::new()
                        .chain_update(key)
                        .chain_update(id.0.to_le_bytes())
                        .chain_update(data)
                        .finalize();
                    let mut out = Vec::with_capacity(data.len() + 32);
                    out.extend_from_slice(&iv[..16]);
                    if let Some(enc) = aes_cbc(key, &iv[..16], data, true, true) {
                        out.extend_from_slice(&enc);
                    }
                    out
                } else if data.len() >= 16 {
                    aes_cbc(key, &data[..16], &data[16..], false, true).unwrap_or_default()
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Decrypts (or, with `encrypt`, encrypts) every string and stream of object `id`.
    pub fn crypt(&self, id: ObjId, obj: &mut Object, encrypt: bool) {
        if Some(id.0) == self.dict_id {
            return;
        }
        self.walk(id, obj, encrypt, false);
    }

    fn walk(&self, id: ObjId, obj: &mut Object, encrypt: bool, keep: bool) {
        match obj {
            Object::Str(s) if !keep => *s = self.apply(id, self.strings, s, encrypt),
            Object::Array(a) => {
                for o in a {
                    self.walk(id, o, encrypt, false);
                }
            }
            Object::Dict(d) => self.walk_dict(id, d, encrypt),
            Object::Stream(s) => {
                let ty = s.dict.get(b"Type").and_then(Object::as_name);
                let plain =
                    ty == Some(b"XRef") || (ty == Some(b"Metadata") && !self.encrypt_metadata);
                if !plain {
                    s.data = self.apply(id, self.streams, &s.data, encrypt);
                }
                self.walk_dict(id, &mut s.dict, encrypt);
            }
            _ => {}
        }
    }

    fn walk_dict(&self, id: ObjId, d: &mut Dict, encrypt: bool) {
        // A signature's /Contents is never encrypted: its bytes are the signature itself.
        let sig = d.get(b"ByteRange").is_some();
        for (k, v) in d.0.iter_mut() {
            self.walk(id, v, encrypt, sig && k == b"Contents");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rc4_matches_its_test_vector() {
        assert_eq!(
            rc4(b"Key", b"Plaintext"),
            [0xbb, 0xf3, 0x16, 0xe8, 0xd9, 0x40, 0xaf, 0x0a, 0xd3]
        );
    }

    #[test]
    fn aes_cbc_round_trips_with_padding() {
        let key = [7u8; 16];
        let iv = [9u8; 16];
        for n in [0, 1, 15, 16, 17, 40] {
            let data: Vec<u8> = (0..n as u8).collect();
            let enc = aes_cbc(&key, &iv, &data, true, true).unwrap();
            assert_eq!(enc.len() % 16, 0);
            assert_eq!(aes_cbc(&key, &iv, &enc, false, true).unwrap(), data);
        }
    }
}
