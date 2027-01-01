// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The two CTAP2 commands Wink sends to the phone, and their replies.

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::cbor::{
    self, bytes_len, head_len, take_int_key, take_text_key, text_len, write_array_head, write_bool,
    write_bytes, write_int, write_map_head, write_text, write_uint, Value,
};
use crate::{Error, Result};

pub const MAKE_CREDENTIAL: u8 = 0x01;
pub const GET_ASSERTION: u8 = 0x02;
pub const GET_INFO: u8 = 0x04;

/// COSE algorithms SexOS accepts for a phone passkey.
pub const ES256: i64 = -7;
pub const EDDSA: i64 = -8;

/// WebAuthn's PRF salt: SHA-256("WebAuthn PRF" ‖ 0 ‖ input), so the same passkey gives the
/// same secret here as on the web.
pub fn prf_salt(input: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"WebAuthn PRF\0");
    h.update(input);
    h.finalize().into()
}

/// Exact CBOR byte length of `{"id": bstr(id), "type": "public-key"}`.
#[inline]
const fn cred_descriptor_len(id_len: usize) -> usize {
    // 0xa2 (1) + "id" (3) + bstr(id) + "type" (5) + "public-key" (11)
    1 + 3 + bytes_len(id_len) + 5 + 11
}

/// Writes `{"id": bstr(id), "type": "public-key"}` directly without allocating.
#[inline]
fn write_cred_descriptor(out: &mut Vec<u8>, id: &[u8]) {
    out.extend_from_slice(&[0xA2, 0x62, b'i', b'd']);
    write_bytes(out, id);
    out.extend_from_slice(b"\x64type\x6apublic-key");
}

/// `authenticatorGetAssertion`: sign in.
pub struct GetAssertion<'a> {
    pub rp_id: &'a str,
    pub client_data_hash: [u8; 32],
    /// The account's saved passkeys; the phone uses the one it holds.
    pub allow: &'a [&'a [u8]],
    /// Ask for the PRF value too (opens the encrypted home); the salt from [`prf_salt`].
    pub prf_salt: Option<[u8; 32]>,
}

impl GetAssertion<'_> {
    /// Encodes the CBOR request directly into `out` (appending without intermediate allocations).
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let mut entries = 3usize;
        let mut extra = 0usize;
        if !self.allow.is_empty() {
            entries += 1;
            extra += 1 + head_len(self.allow.len() as u64)
                + self.allow.iter().map(|id| cred_descriptor_len(id.len())).sum::<usize>();
        }
        if self.prf_salt.is_some() {
            entries += 1;
            // key 4 (1) + {"prf": {"eval": {"first": bstr(32)}}} (1+4+1+5+1+6+34 = 52)
            extra += 53;
        }
        // head(1) + key1(1)+rp_id + key2(1)+bstr32(34) + extra + key5(1)+{"up":true,"uv":true}(1+3+1+3+1=9)
        let exact = 1 + 1 + text_len(self.rp_id) + 1 + 34 + extra + 10;
        out.reserve(exact);

        write_map_head(out, entries);
        write_uint(out, 1);
        write_text(out, self.rp_id);
        write_uint(out, 2);
        write_bytes(out, &self.client_data_hash);
        if !self.allow.is_empty() {
            write_uint(out, 3);
            write_array_head(out, self.allow.len());
            for id in self.allow {
                write_cred_descriptor(out, id);
            }
        }
        if let Some(salt) = &self.prf_salt {
            out.extend_from_slice(b"\x04\xA1\x63prf\xA1\x64eval\xA1\x65first");
            write_bytes(out, salt);
        }
        out.extend_from_slice(b"\x05\xA2\x62up\xF5\x62uv\xF5");
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }
}

/// The phone's answer to [`GetAssertion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assertion {
    pub credential_id: Vec<u8>,
    pub auth_data: Vec<u8>,
    pub signature: Vec<u8>,
    pub user_handle: Option<Vec<u8>>,
    /// The PRF output, when asked for and the phone supports it. Not covered by the
    /// signature: it arrives only over the encrypted tunnel.
    pub prf: Option<[u8; 32]>,
}

/// Strips and checks the CTAP status byte.
pub fn status(reply: &[u8]) -> Result<&[u8]> {
    match reply.split_first() {
        Some((0, body)) => Ok(body),
        Some((&code, _)) => Err(Error::Ctap(code)),
        None => Err(Error::Malformed),
    }
}

impl Assertion {
    /// `reply` starts with the CTAP status byte. `allow` fills in the credential ID when the
    /// phone leaves it out (allowed when exactly one was offered).
    pub fn parse(reply: &[u8], allow: &[&[u8]]) -> Result<Assertion> {
        let mut m = Value::decode(status(reply)?)?.into_map().ok_or(Error::Malformed)?;
        let credential_id = match take_int_key(&mut m, 1) {
            Some(c) => {
                let mut cm = c.into_map().ok_or(Error::Malformed)?;
                take_text_key(&mut cm, "id").and_then(Value::into_bytes).ok_or(Error::Malformed)?
            }
            None if allow.len() == 1 => allow[0].to_vec(),
            None => return Err(Error::Malformed),
        };
        let auth_data = take_int_key(&mut m, 2).and_then(Value::into_bytes).ok_or(Error::Malformed)?;
        let signature = take_int_key(&mut m, 3).and_then(Value::into_bytes).ok_or(Error::Malformed)?;
        let user_handle = take_int_key(&mut m, 4)
            .and_then(Value::into_map)
            .and_then(|mut u| take_text_key(&mut u, "id"))
            .and_then(Value::into_bytes);
        let prf = take_int_key(&mut m, 8)
            .and_then(Value::into_map)
            .and_then(|mut u| take_text_key(&mut u, "prf"))
            .and_then(Value::into_map)
            .and_then(|mut p| take_text_key(&mut p, "results"))
            .and_then(Value::into_map)
            .and_then(|mut r| take_text_key(&mut r, "first"))
            .and_then(|v| match v {
                Value::Bytes(b) => Some(<[u8; 32]>::try_from(b.as_slice()).map_err(|_| Error::Malformed)),
                _ => None,
            })
            .transpose()?;
        Ok(Assertion { credential_id, auth_data, signature, user_handle, prf })
    }

    pub fn encode_reply_into(&self, out: &mut Vec<u8>) {
        let mut entries = 3usize;
        let mut extra = 0usize;
        if let Some(u) = &self.user_handle {
            entries += 1;
            extra += 1 + 1 + 3 + bytes_len(u.len());
        }
        if self.prf.is_some() {
            entries += 1;
            // key 8 (1) + {"prf": {"results": {"first": bstr(32)}}} (1+4+1+8+1+6+34 = 55)
            extra += 56;
        }
        let exact = 1 // status byte 0
            + 1 // map head
            + 1 + cred_descriptor_len(self.credential_id.len())
            + 1 + bytes_len(self.auth_data.len())
            + 1 + bytes_len(self.signature.len())
            + extra;
        out.reserve(exact);

        out.push(0);
        write_map_head(out, entries);
        write_uint(out, 1);
        write_cred_descriptor(out, &self.credential_id);
        write_uint(out, 2);
        write_bytes(out, &self.auth_data);
        write_uint(out, 3);
        write_bytes(out, &self.signature);
        if let Some(u) = &self.user_handle {
            out.extend_from_slice(b"\x04\xA1\x62id");
            write_bytes(out, u);
        }
        if let Some(p) = &self.prf {
            out.extend_from_slice(b"\x08\xA1\x63prf\xA1\x67results\xA1\x65first");
            write_bytes(out, p);
        }
    }

    pub fn encode_reply(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_reply_into(&mut out);
        out
    }
}

/// `authenticatorMakeCredential`: add the phone to an account as a new passkey.
pub struct MakeCredential<'a> {
    pub client_data_hash: [u8; 32],
    pub rp_id: &'a str,
    pub rp_name: &'a str,
    /// A random, stable handle for the account (never the name or an email).
    pub user_id: &'a [u8],
    pub user_name: &'a str,
    pub display_name: &'a str,
    /// Passkeys already on this account, so the same phone is not added twice.
    pub exclude: &'a [&'a [u8]],
}

impl MakeCredential<'_> {
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let entries = if self.exclude.is_empty() { 6 } else { 7 };
        let exclude_len = if self.exclude.is_empty() {
            0
        } else {
            1 + head_len(self.exclude.len() as u64)
                + self.exclude.iter().map(|id| cred_descriptor_len(id.len())).sum::<usize>()
        };
        let exact = 1 // map head
            + 1 + 34 // key 1 + cdh
            + 1 + 1 + 3 + text_len(self.rp_id) + 5 + text_len(self.rp_name) // key 2
            + 1 + 1 + 3 + bytes_len(self.user_id.len()) + 5 + text_len(self.user_name) + 12 + text_len(self.display_name) // key 3
            + 1 + 1 + 2 * (1 + 4 + cbor::int_len(ES256) + 5 + 11) // key 4 (pubKeyCredParams)
            + exclude_len
            + 21 // key 6: {"prf": {}, "hmac-secret": true}
            + 10; // key 7: {"rk": true, "uv": true}
        out.reserve(exact);

        write_map_head(out, entries);
        write_uint(out, 1);
        write_bytes(out, &self.client_data_hash);

        out.extend_from_slice(b"\x02\xA2\x62id");
        write_text(out, self.rp_id);
        out.extend_from_slice(b"\x64name");
        write_text(out, self.rp_name);

        out.extend_from_slice(b"\x03\xA3\x62id");
        write_bytes(out, self.user_id);
        out.extend_from_slice(b"\x64name");
        write_text(out, self.user_name);
        out.extend_from_slice(b"\x6BdisplayName");
        write_text(out, self.display_name);

        out.extend_from_slice(b"\x04\x82");
        for alg in [ES256, EDDSA] {
            out.extend_from_slice(b"\xA2\x63alg");
            write_int(out, alg);
            out.extend_from_slice(b"\x64type\x6apublic-key");
        }

        if !self.exclude.is_empty() {
            write_uint(out, 5);
            write_array_head(out, self.exclude.len());
            for id in self.exclude {
                write_cred_descriptor(out, id);
            }
        }
        // Turn PRF on for this passkey (both spellings; an authenticator ignores what it lacks).
        out.extend_from_slice(b"\x06\xA2\x63prf\xA0\x6Bhmac-secret\xF5");
        out.extend_from_slice(b"\x07\xA2\x62rk\xF5\x62uv\xF5");
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }
}

/// The phone's answer to [`MakeCredential`]: attestation format and authenticator data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attestation { pub fmt: String, pub auth_data: Vec<u8>, pub prf_enabled: bool }

impl Attestation {
    pub fn parse(reply: &[u8]) -> Result<Attestation> {
        let mut m = Value::decode(status(reply)?)?.into_map().ok_or(Error::Malformed)?;
        let fmt = take_int_key(&mut m, 1).and_then(Value::into_text).ok_or(Error::Malformed)?;
        let auth_data = take_int_key(&mut m, 2).and_then(Value::into_bytes).ok_or(Error::Malformed)?;
        let prf_enabled = take_int_key(&mut m, 6)
            .and_then(Value::into_map)
            .and_then(|mut u| take_text_key(&mut u, "prf"))
            .and_then(Value::into_map)
            .and_then(|mut p| take_text_key(&mut p, "enabled"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        Ok(Attestation { fmt, auth_data, prf_enabled })
    }

    pub fn encode_reply_into(&self, out: &mut Vec<u8>) {
        let entries = if self.prf_enabled { 4 } else { 3 };
        let exact = 1 // status byte
            + 1 // map head
            + 1 + text_len(&self.fmt)
            + 1 + bytes_len(self.auth_data.len())
            + 2 // key 3 + empty map
            + if self.prf_enabled { 16 } else { 0 };
        out.reserve(exact);

        out.push(0);
        write_map_head(out, entries);
        write_uint(out, 1);
        write_text(out, &self.fmt);
        write_uint(out, 2);
        write_bytes(out, &self.auth_data);
        out.extend_from_slice(b"\x03\xA0");
        if self.prf_enabled {
            out.extend_from_slice(b"\x06\xA1\x63prf\xA1\x67enabled");
            write_bool(out, true);
        }
    }

    pub fn encode_reply(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_reply_into(&mut out);
        out
    }
}

/// What the phone's getInfo says Wink cares about.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Info { pub versions: Vec<String>, pub prf: bool, pub aaguid: Option<[u8; 16]> }

impl Info {
    pub fn parse(get_info: &[u8]) -> Result<Info> {
        let mut m = Value::decode(get_info)?.into_map().ok_or(Error::Malformed)?;
        let versions = take_int_key(&mut m, 1)
            .and_then(Value::into_array)
            .ok_or(Error::Malformed)?
            .into_iter()
            .filter_map(Value::into_text)
            .collect();
        let prf = take_int_key(&mut m, 2)
            .and_then(Value::into_array)
            .is_some_and(|e| e.iter().any(|x| matches!(x.as_text(), Some("prf") | Some("hmac-secret"))));
        let aaguid = take_int_key(&mut m, 3)
            .and_then(Value::into_bytes)
            .and_then(|b| b.as_slice().try_into().ok());
        Ok(Info { versions, prf, aaguid })
    }
}
