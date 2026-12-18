// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Backup and restore through Leeloo Multipass (`sex_config::trousseau`): Files keeps
//! the trousseau key and is the only one that reads and writes the files a backup
//! holds. Only the program run from `/data/settings` (Tatami) may ask.
extern crate alloc;
use alloc::vec::Vec;
use sex_config::trousseau::{Disk, Trousseau};

struct Own {
    entropy: [Option<[u8; 16]>; 2],
    used: usize,
}
impl Disk for Own {
    fn read(&mut self, path: &str, max: usize) -> Option<Vec<u8>> {
        // One read buffer outside the heap; only what the file holds is copied in.
        static mut BUF: [u8; sex_config::trousseau::BUNDLE_MAX + 1] = [0; sex_config::trousseau::BUNDLE_MAX + 1];
        let buf = unsafe { &mut *core::ptr::addr_of_mut!(BUF) };
        let cap = (max + 1).min(buf.len());
        let n = crate::fs_service::read_own(path.as_bytes(), &mut buf[..cap])?;
        let out = (n < cap && n <= max).then(|| buf[..n].to_vec());
        for b in buf[..n].iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
        out
    }
    fn write(&mut self, path: &str, data: &[u8]) -> bool { crate::fs_service::replace_own(path.as_bytes(), data) }
    fn random(&mut self) -> [u8; 16] {
        let idx = self.used.min(1);
        self.used += 1;
        self.entropy[idx]
            .take()
            .or_else(crate::password_store::try_random16)
            .expect("HARDWARE_ENTROPY_VERIFIED")
    }
    fn now(&mut self) -> u64 { sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0) }
}

static mut TROUSSEAU: Trousseau = Trousseau::new();
static mut VERIFIED_PHRASE_KEY: Option<[u8; 32]> = None;

/// Consumes a verified 32-byte Trousseau key proved via `PHRASE_ACCESS` or `RESTORE`.
pub fn take_verified_phrase_key() -> Option<[u8; 32]> {
    unsafe { core::ptr::addr_of_mut!(VERIFIED_PHRASE_KEY).as_mut().and_then(|k| k.take()) }
}

/// Serves one request; the reply word, or None for a PUT_WORD (which gets none).
pub fn handle(caller: u32, arg0: u64, arg1: u64) -> Option<u64> {
    let settings = crate::fs_service::program_is(caller, b"tatami");
    let verb = sex_config::wire::decode_request(arg0).map_or(0, |(v, _)| v);
    let entropy = if matches!(verb, sex_config::trousseau::MAKE_KEY | sex_config::trousseau::SEAL) {
        match (crate::password_store::try_random16(), crate::password_store::try_random16()) {
            (Some(a), Some(b)) => [Some(a), Some(b)],
            _ => return Some(sex_config::trousseau::reply(sex_config::trousseau::NOT_SAVED, 0)),
        }
    } else {
        [None, None]
    };
    let mut own = Own { entropy, used: 0 };
    let word = unsafe { (*core::ptr::addr_of_mut!(TROUSSEAU)).serve(&mut own, settings, arg0, arg1) }?;
    let (status, value) = sex_config::trousseau::decode_reply(word).unwrap_or((0xFF, 0));
    if settings && status == sex_config::trousseau::OK && matches!(verb, sex_config::trousseau::RESTORE | sex_config::trousseau::PHRASE_ACCESS) {
        if let Some(mut raw) = own.read(sex_config::trousseau::KEY_PATH, 64) {
            if raw.len() == 32 {
                let mut k = [0u8; 32];
                k.copy_from_slice(&raw);
                unsafe { VERIFIED_PHRASE_KEY = Some(k); }
            }
            for b in raw.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
        }
    }
    // Never the words or the access token: only what was asked and how it went.
    let shown = if matches!(verb, sex_config::trousseau::SEAL | sex_config::trousseau::RESTORE | sex_config::trousseau::STATE) { value } else { 0 };
    sex_pdx::serial_record!("[files.trousseau] caller={} verb={} status={} value={}", caller, verb, status, shown);
    Some(word)
}
