// SPDX-License-Identifier: GPL-3.0-only
//! Key exchange maths shared by the client and the server, without I/O.
//!
//! `mlkem768x25519-sha256` (draft-ietf-sshm-mlkem-hybrid-kex, OpenSSH 9.9+ and its
//! default since 10.0): the client sends an ML-KEM-768 encapsulation key followed by
//! an X25519 public key; the server answers with an ML-KEM ciphertext followed by its
//! own X25519 public key. The shared secret is SHA-256(K_mlkem || K_x25519) and, unlike
//! the classic exchange, is encoded as an SSH `string`, not an `mpint`.
//!
//! `curve25519-sha256` (RFC 8731) is the classic exchange; SexOS's server only offers
//! it when asked to (old clients), because a recorded session could be broken later by
//! a quantum computer.
use crate::wire::Writer;
use crate::Error;
use alloc::vec::Vec;
use ed25519_compact::x25519;
use ml_kem::array::Array;
use ml_kem::{Decapsulate, KeyExport, MlKem1024, MlKem768};
use p384::ecdh::diffie_hellman as p384_dh;
use p384::elliptic_curve::sec1::ToEncodedPoint;
use p384::{PublicKey as P384PublicKey, SecretKey as P384SecretKey};
use sha2::{Digest, Sha256, Sha384};

/// IETF standard hybrid Level-5 KEX (`draft-ietf-sshm-mlkem-hybrid-kex`): ML-KEM-1024 + NIST P-384 + SHA-384.
pub const MLKEM1024_NISTP384: &str = "mlkem1024nistp384-sha384";
/// SexOS hybrid Level-5 KEX: ML-KEM-1024 + X25519 + SHA-384.
pub const MLKEM1024: &str = "mlkem1024x25519-sha384@sexos.org";
pub const MLKEM: &str = "mlkem768x25519-sha256";
pub const CURVE: &str = "curve25519-sha256";
pub const CURVE_LIBSSH: &str = "curve25519-sha256@libssh.org";

const EK1024: usize = 1568;
const CT1024: usize = 1568;
const P384_PK: usize = 97;
const EK: usize = 1184;
const CT: usize = 1088;
const X: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method { Mlkem1024NistP384, Mlkem1024, Mlkem, Curve }

impl Method {
    pub fn from_name(name: &str) -> Option<Method> {
        match name {
            MLKEM1024_NISTP384 => Some(Method::Mlkem1024NistP384),
            MLKEM1024 => Some(Method::Mlkem1024),
            MLKEM => Some(Method::Mlkem),
            CURVE | CURVE_LIBSSH => Some(Method::Curve),
            _ => None,
        }
    }
}

/// The client's half in flight: kept between sending Q_C and reading Q_S.
pub struct ClientSecret { method: Method, x: [u8; 32], p384: [u8; 48], kem_seed: [u8; 64] }

fn p384_gen(rng: &mut dyn FnMut(&mut [u8])) -> Result<([u8; 48], Vec<u8>), Error> {
    let mut raw = [0u8; 48];
    for _ in 0..16 {
        rng(&mut raw);
        if let Ok(sk) = P384SecretKey::from_slice(&raw) {
            let pk = sk.public_key().to_encoded_point(false);
            return Ok((raw, pk.as_bytes().to_vec()));
        }
    }
    Err(Error::Protocol)
}

fn p384_shared(secret: &[u8; 48], theirs: &[u8]) -> Result<[u8; 48], Error> {
    if theirs.len() != P384_PK || theirs[0] != 0x04 { return Err(Error::Protocol); }
    let sk = P384SecretKey::from_slice(secret).map_err(|_| Error::Protocol)?;
    let pk = P384PublicKey::from_sec1_bytes(theirs).map_err(|_| Error::Protocol)?;
    let ss = p384_dh(sk.to_nonzero_scalar(), pk.as_affine());
    let mut out = [0u8; 48];
    out.copy_from_slice(ss.raw_secret_bytes().as_slice());
    Ok(out)
}

fn x25519(secret: &[u8; 32], theirs: &[u8]) -> Result<[u8; 32], Error> {
    let ours = x25519::SecretKey::new(*secret);
    // `dh` refuses low-order points (an all-zero shared secret).
    let shared = x25519::PublicKey::from_slice(theirs).and_then(|p| p.dh(&ours)).map_err(|_| Error::Protocol)?;
    Ok(*shared)
}

fn x25519_public(secret: &[u8; 32]) -> Result<[u8; 32], Error> {
    Ok(*x25519::SecretKey::new(*secret).recover_public_key().map_err(|_| Error::Protocol)?)
}

/// K as it goes into the exchange hash and key derivation.
fn encode_k(method: Method, pq: &[u8], classic: &[u8]) -> Vec<u8> {
    let mut w = Writer::new();
    match method {
        Method::Mlkem1024NistP384 | Method::Mlkem1024 => {
            let k: [u8; 48] = Sha384::new().chain_update(pq).chain_update(classic).finalize().into();
            w.string(&k);
        }
        Method::Mlkem => { let k: [u8; 32] = Sha256::new().chain_update(pq).chain_update(classic).finalize().into(); w.string(&k); }
        Method::Curve => { w.mpint(classic); }
    }
    w.finish()
}

/// Client: Q_C and the secret to finish with. `rng` fills buffers with random bytes.
pub fn client_init(method: Method, rng: &mut dyn FnMut(&mut [u8])) -> Result<(ClientSecret, Vec<u8>), Error> {
    let mut s = ClientSecret { method, x: [0; 32], p384: [0; 48], kem_seed: [0; 64] };
    let mut q_c = Vec::new();
    match method {
        Method::Mlkem1024NistP384 => {
            rng(&mut s.kem_seed);
            let dk = ml_kem::DecapsulationKey::<MlKem1024>::from_seed(Array::from(s.kem_seed));
            q_c.extend_from_slice(&dk.encapsulation_key().to_bytes());
            let (raw, pk) = p384_gen(rng)?;
            s.p384 = raw;
            q_c.extend_from_slice(&pk);
        }
        Method::Mlkem1024 => {
            rng(&mut s.x);
            rng(&mut s.kem_seed);
            let dk = ml_kem::DecapsulationKey::<MlKem1024>::from_seed(Array::from(s.kem_seed));
            q_c.extend_from_slice(&dk.encapsulation_key().to_bytes());
            q_c.extend_from_slice(&x25519_public(&s.x)?);
        }
        Method::Mlkem => {
            rng(&mut s.x);
            rng(&mut s.kem_seed);
            let dk = ml_kem::DecapsulationKey::<MlKem768>::from_seed(Array::from(s.kem_seed));
            q_c.extend_from_slice(&dk.encapsulation_key().to_bytes());
            q_c.extend_from_slice(&x25519_public(&s.x)?);
        }
        Method::Curve => {
            rng(&mut s.x);
            q_c.extend_from_slice(&x25519_public(&s.x)?);
        }
    }
    Ok((s, q_c))
}

/// Client: K (encoded) from the server's Q_S.
pub fn client_finish(s: &ClientSecret, q_s: &[u8]) -> Result<Vec<u8>, Error> {
    match s.method {
        Method::Mlkem1024NistP384 => {
            if q_s.len() != CT1024 + P384_PK { return Err(Error::Protocol); }
            let dk = ml_kem::DecapsulationKey::<MlKem1024>::from_seed(Array::from(s.kem_seed));
            let ct = ml_kem::Ciphertext::<MlKem1024>::try_from(&q_s[..CT1024]).map_err(|_| Error::Protocol)?;
            let pq = dk.decapsulate(&ct);
            let cl = p384_shared(&s.p384, &q_s[CT1024..])?;
            Ok(encode_k(Method::Mlkem1024NistP384, &pq, &cl))
        }
        Method::Mlkem1024 => {
            if q_s.len() != CT1024 + X { return Err(Error::Protocol); }
            let dk = ml_kem::DecapsulationKey::<MlKem1024>::from_seed(Array::from(s.kem_seed));
            let ct = ml_kem::Ciphertext::<MlKem1024>::try_from(&q_s[..CT1024]).map_err(|_| Error::Protocol)?;
            let pq = dk.decapsulate(&ct);
            Ok(encode_k(Method::Mlkem1024, &pq, &x25519(&s.x, &q_s[CT1024..])?))
        }
        Method::Mlkem => {
            if q_s.len() != CT + X { return Err(Error::Protocol); }
            let dk = ml_kem::DecapsulationKey::<MlKem768>::from_seed(Array::from(s.kem_seed));
            let ct = ml_kem::Ciphertext::<MlKem768>::try_from(&q_s[..CT]).map_err(|_| Error::Protocol)?;
            let pq = dk.decapsulate(&ct);
            Ok(encode_k(Method::Mlkem, &pq, &x25519(&s.x, &q_s[CT..])?))
        }
        Method::Curve => {
            if q_s.len() != X { return Err(Error::Protocol); }
            Ok(encode_k(Method::Curve, &[], &x25519(&s.x, q_s)?))
        }
    }
}

/// Server: (Q_S, K encoded) from the client's Q_C.
pub fn server_reply(method: Method, q_c: &[u8], rng: &mut dyn FnMut(&mut [u8])) -> Result<(Vec<u8>, Vec<u8>), Error> {
    match method {
        Method::Mlkem1024NistP384 => {
            if q_c.len() != EK1024 + P384_PK { return Err(Error::Protocol); }
            let key = Array::try_from(&q_c[..EK1024]).map_err(|_| Error::Protocol)?;
            let ek = ml_kem::EncapsulationKey::<MlKem1024>::new(&key).map_err(|_| Error::Protocol)?;
            let mut m = [0u8; 32];
            rng(&mut m);
            let (ct, pq) = ek.encapsulate_deterministic(&Array::from(m));
            let (raw, ours_pk) = p384_gen(rng)?;
            let cl = p384_shared(&raw, &q_c[EK1024..])?;
            let mut q_s = Vec::with_capacity(CT1024 + P384_PK);
            q_s.extend_from_slice(&ct);
            q_s.extend_from_slice(&ours_pk);
            Ok((q_s, encode_k(Method::Mlkem1024NistP384, &pq, &cl)))
        }
        Method::Mlkem1024 => {
            if q_c.len() != EK1024 + X { return Err(Error::Protocol); }
            let mut x = [0u8; 32];
            rng(&mut x);
            let ours = x25519_public(&x)?;
            let key = Array::try_from(&q_c[..EK1024]).map_err(|_| Error::Protocol)?;
            let ek = ml_kem::EncapsulationKey::<MlKem1024>::new(&key).map_err(|_| Error::Protocol)?;
            let mut m = [0u8; 32];
            rng(&mut m);
            let (ct, pq) = ek.encapsulate_deterministic(&Array::from(m));
            let classic = x25519(&x, &q_c[EK1024..])?;
            let mut q_s = Vec::with_capacity(CT1024 + X);
            q_s.extend_from_slice(&ct);
            q_s.extend_from_slice(&ours);
            Ok((q_s, encode_k(Method::Mlkem1024, &pq, &classic)))
        }
        Method::Mlkem => {
            if q_c.len() != EK + X { return Err(Error::Protocol); }
            let mut x = [0u8; 32];
            rng(&mut x);
            let ours = x25519_public(&x)?;
            let key = Array::try_from(&q_c[..EK]).map_err(|_| Error::Protocol)?;
            // `new` checks the key is well formed (FIPS 203 section 7.2 modulus check).
            let ek = ml_kem::EncapsulationKey::<MlKem768>::new(&key).map_err(|_| Error::Protocol)?;
            let mut m = [0u8; 32];
            rng(&mut m);
            let (ct, pq) = ek.encapsulate_deterministic(&Array::from(m));
            let classic = x25519(&x, &q_c[EK..])?;
            let mut q_s = Vec::with_capacity(CT + X);
            q_s.extend_from_slice(&ct);
            q_s.extend_from_slice(&ours);
            Ok((q_s, encode_k(Method::Mlkem, &pq, &classic)))
        }
        Method::Curve => {
            if q_c.len() != X { return Err(Error::Protocol); }
            let mut x = [0u8; 32];
            rng(&mut x);
            let ours = x25519_public(&x)?;
            Ok((ours.to_vec(), encode_k(Method::Curve, &[], &x25519(&x, q_c)?)))
        }
    }
}

/// RFC 4253 section 7.2: `n` bytes of key material for letter `x`.
pub fn derive(k: &[u8], h: &[u8; 32], session_id: &[u8; 32], x: u8, n: usize) -> Vec<u8> {
    let first: [u8; 32] = Sha256::new().chain_update(k).chain_update(h).chain_update([x]).chain_update(session_id).finalize().into();
    let mut v = first.to_vec();
    while v.len() < n { let more: [u8; 32] = Sha256::new().chain_update(k).chain_update(h).chain_update(&v).finalize().into(); v.extend_from_slice(&more); }
    v.truncate(n);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rng(seed: u64) -> impl FnMut(&mut [u8]) { let mut n = seed; move |b: &mut [u8]| for x in b { n ^= n << 13; n ^= n >> 7; n ^= n << 17; *x = n as u8; } }

    #[test]
    fn both_sides_agree() {
        for method in [Method::Mlkem1024NistP384, Method::Mlkem1024, Method::Mlkem, Method::Curve] {
            let (mut a, mut b) = (rng(1), rng(2));
            let (s, q_c) = client_init(method, &mut a).unwrap();
            let (q_s, k_server) = server_reply(method, &q_c, &mut b).unwrap();
            assert_eq!(client_finish(&s, &q_s).unwrap(), k_server);
            let want = match method {
                Method::Mlkem1024NistP384 => EK1024 + P384_PK,
                Method::Mlkem1024 => EK1024 + X,
                Method::Mlkem => EK + X,
                Method::Curve => X,
            };
            assert_eq!(q_c.len(), want);
        }
    }

    #[test]
    fn rejects_bad_sizes_and_low_order_points() {
        let mut r = rng(3);
        assert!(server_reply(Method::Mlkem, &[0u8; 100], &mut r).is_err());
        assert!(server_reply(Method::Curve, &[0u8; 32], &mut r).is_err(), "the zero point gives an all-zero secret");
        // ML-KEM keys with coefficients >= q fail the FIPS 203 modulus check.
        let mut q_c = alloc::vec![0xffu8; EK + X];
        q_c[EK..].copy_from_slice(&x25519_public(&[9; 32]).unwrap());
        assert!(server_reply(Method::Mlkem, &q_c, &mut r).is_err());
    }
}
