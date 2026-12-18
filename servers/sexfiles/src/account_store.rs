// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Accounts on this computer (`sex_config::account`): Leeloo Multipass records in
//! `/system/accounts/`. The lock screen reads the name it shows and signs in with a
//! phone (Wink); only Settings may name the account or add a phone.
use sex_config::account::{Accounts, Disk};

struct Own {
    entropy: [Option<[u8; 16]>; 2],
    used: usize,
}
impl Disk for Own {
    fn read(&mut self, path: &str, out: &mut [u8]) -> Option<usize> { crate::fs_service::read_own(path.as_bytes(), out) }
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
    fn password_set(&mut self) -> bool { crate::password_store::is_set() }
}

static mut ACCOUNTS: Accounts = Accounts::new();

/// Serves one request; the reply word, or None for a PUT (which gets none).
pub fn handle(caller: u32, arg0: u64, arg1: u64) -> Option<u64> {
    let settings = crate::fs_service::program_is(caller, b"tatami");
    let lock = caller == sex_pdx::shell_ready::SHELL_PD_ID;
    let verb = sex_config::wire::decode_request(arg0).map_or(0, |(v, _)| v);
    let entropy = if matches!(verb, sex_config::account::SET_NAME | sex_config::account::CHALLENGE) {
        match (crate::password_store::try_random16(), crate::password_store::try_random16()) {
            (Some(a), Some(b)) => [Some(a), Some(b)],
            _ => return Some(sex_config::account::reply(sex_config::account::NOT_SAVED, 0)),
        }
    } else {
        [None, None]
    };
    let mut own = Own { entropy, used: 0 };
    let mut word = unsafe { (*core::ptr::addr_of_mut!(ACCOUNTS)).serve(&mut own, settings, lock, arg0, arg1) }?;
    let (mut status, _) = sex_config::account::decode_reply(word).unwrap_or((0xFF, 0));
    // A good phone sign-in still leaves a locked encrypted home shut (its key needs the
    // password until the phone's PRF secret can open it): say so rather than open a
    // session with no files.
    if verb == sex_config::account::SIGN_IN && status == sex_config::account::OK && crate::fs_service::home_locked() {
        status = sex_config::account::HOME_LOCKED;
        word = sex_config::account::reply(status, 0);
    }
    sex_pdx::serial_record!("[files.account] caller={} verb={} status={}", caller, verb, status);
    // A new or renamed account: the folder layout may move into its home now.
    if verb == sex_config::account::SET_NAME && status == sex_config::account::OK { crate::layout::account_changed(); }
    Some(word)
}

/// The first account's handle (`andreas`), the name of its folder under `/Home`.
pub fn first_handle(out: &mut [u8; 32]) -> Option<usize> {
    let mut own = Own { entropy: [None, None], used: 0 };
    let a = Accounts::first(&mut own)?;
    let h = a.handle.as_bytes();
    if h.is_empty() || h.len() > out.len() { return None; }
    out[..h.len()].copy_from_slice(h);
    Some(h.len())
}

/// Whether any user account (or phone passkey record) exists on disk.
pub fn has_account() -> bool {
    let mut own = Own { entropy: [None, None], used: 0 };
    Accounts::first(&mut own).is_some()
        || crate::fs_service::read_own(sex_config::account::ORDER.as_bytes(), &mut [0u8; 32]).is_some_and(|n| n > 0)
}
