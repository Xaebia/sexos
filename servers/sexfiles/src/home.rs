// SPDX-License-Identifier: GPL-3.0-only
//! The encrypted home. `/home` is a SexOS filesystem of its own, kept in one file of the
//! system disk (`/.home.sexcrypt`) and encrypted block by block with XTS-AES-256 under a
//! random 512-bit key; the key is stored only wrapped by the person's password through
//! Argon2id (`sex-crypt`). Until the password is given, `/home` is an empty folder and
//! every path under it answers LOCKED: nothing in it can be read, by Files or anyone.
//!
//! Inside, it is sexfs as on the system disk: copy-on-write, checksummed, with its own
//! commits. Its blocks are written into the file through the system filesystem, and its
//! flush commits that one too, so a power cut leaves both whole. Locking writes it out,
//! forgets the key, and ends every grant into `/home`.
//!
//! The key lives in Files' memory (sealed inside `Shibari` `VolumeVault`) while home is
//! unlocked, as the plaintext it serves does: Files is the storage server that already sees
//! every file, and the kernel never holds either. Unencrypted `/store` volumes coexist
//! seamlessly with `/.home.sexcrypt` and full-volume encryption via
//! `sexfs::crypt::{mount_store_coexist, migrate_unencrypted_to_encrypted}`.
use crate::fs_service::Disk as FsDisk;
use alloc::vec;
use leeloo_keychain::volume_vault::VolumeVault;
use sex_crypt::{Cost, HardwareEntropy, Xts, HEADER, KEY};
use sex_pdx::fs as w;
use sex_pdx::home_lock as h;
use sexfs::{Device, Error, Fs, Memory, Slot, BLOCK};
use shibari::{Knot, Owner};

/// The system filesystem, lent for the length of one request on `/home`.
static mut MAIN: *mut Fs<'static, FsDisk> = core::ptr::null_mut();
static mut HOME: Option<Fs<'static, HomeDev>> = None;
static mut VAULT: Option<VolumeVault> = None;
static mut HOME_KNOT: Option<Knot> = None;
const FILES_PD: u32 = 11;
const FILES_OWNER: Owner = Owner(FILES_PD);
/// Blocks the home filesystem keeps in memory.
const CACHE: usize = 256;

pub struct HomeDev { id: u64, blocks: u64, xts: Xts }
impl HomeDev {
    fn main() -> Result<&'static mut Fs<'static, FsDisk>, ()> {
        let p = unsafe { MAIN };
        if p.is_null() { return Err(()); }
        Ok(unsafe { &mut *p })
    }
    /// Data block `n` sits after the header block.
    fn at(n: u64) -> u64 { (n + 1) * BLOCK as u64 }
}
impl Device for HomeDev {
    fn blocks(&self) -> u64 { self.blocks }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        let fs = Self::main()?;
        let mut done = 0;
        while done < BLOCK {
            match fs.read(self.id, Self::at(block) + done as u64, &mut out[done..]) {
                Ok(0) => { out[done..].fill(0); break; }
                Ok(n) => done += n,
                Err(_) => return Err(()),
            }
        }
        // A block never written reads as zeros, as on a fresh disk.
        if out.iter().all(|b| *b == 0) { return Ok(()); }
        self.xts.decrypt(block, out);
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        let fs = Self::main()?;
        let mut sealed = *data;
        self.xts.encrypt(block, &mut sealed);
        let mut done = 0;
        while done < BLOCK {
            match fs.write(self.id, Self::at(block) + done as u64, &sealed[done..], 0) {
                Ok(0) | Err(_) => return Err(()),
                Ok(n) => done += n,
            }
        }
        crate::fs_service::wrote(BLOCK as u64);
        Ok(())
    }
    /// Home's commit is durable once the system filesystem's is.
    fn flush(&mut self) -> Result<(), ()> { Self::main()?.commit().map_err(|_| ()) }
}

fn memory(blocks: u64) -> Memory<'static> {
    let words = (blocks as usize).div_ceil(64) + 1;
    Memory {
        cache: vec![[0u8; BLOCK]; CACHE].leak(),
        slots: vec![Slot::EMPTY; CACHE].leak(),
        used: vec![0u64; words].leak(),
        pending: vec![0u64; words].leak(),
        scratch: alloc::boxed::Box::leak(alloc::boxed::Box::new([0u8; BLOCK])),
    }
}

/// Fail-closed hardware entropy (`asm!` `rdseed`/`rdrand`, never timer-only).
fn random(out: &mut [u8]) -> Option<()> {
    sex_crypt::hardware_entropy(out).ok()
}

fn vault() -> Result<&'static mut VolumeVault, u8> {
    let v = unsafe { &mut *core::ptr::addr_of_mut!(VAULT) };
    if v.is_none() {
        let mut salt = [0u8; 8];
        random(&mut salt).ok_or(w::UNSUPPORTED)?;
        *v = Some(VolumeVault::new(u64::from_le_bytes(salt), 4));
    }
    Ok(v.as_mut().unwrap())
}

/// Runs `f` with the system filesystem lent to home's device.
fn lend<T>(main: &mut Fs<'static, FsDisk>, f: impl FnOnce() -> T) -> T {
    unsafe { MAIN = main; }
    let out = f();
    unsafe { MAIN = core::ptr::null_mut(); }
    out
}
/// Work on home runs on its own stack. Files' own stack is small and already deep when a
/// request arrives; the key derivation, and a write that passes through two file systems
/// (home's, then the system disk's), need more than is left.
const DEEP: usize = 256 * 1024;
static mut DEEP_STACK: *mut u8 = core::ptr::null_mut();
static mut DEEP_IN: bool = false;
fn deep<R>(f: impl FnOnce() -> R) -> R {
    // Already on it: one stack, so no second switch.
    if unsafe { DEEP_IN } { return f(); }
    let base = unsafe {
        if DEEP_STACK.is_null() { DEEP_STACK = alloc::vec![0u8; DEEP].leak().as_mut_ptr(); }
        DEEP_STACK
    };
    let mut f = Some(f);
    let mut out: Option<R> = None;
    let mut body = || out = Some((f.take().unwrap())());
    let mut call: &mut dyn FnMut() = &mut body;
    extern "C" fn enter(call: *mut &mut dyn FnMut()) { unsafe { (*call)() } }
    let top = (base as usize + DEEP) & !15;
    // SAFETY: the stack is ours alone (Files serves one request at a time), and r12 is
    // callee-saved, so it brings the old stack pointer back across the call.
    unsafe {
        DEEP_IN = true;
        core::arch::asm!("mov r12, rsp", "mov rsp, {top}", "call {enter}", "mov rsp, r12",
            top = in(reg) top, enter = in(reg) enter as extern "C" fn(*mut &mut dyn FnMut()) as usize, in("rdi") &mut call as *mut &mut dyn FnMut(),
            out("r12") _, clobber_abi("C"));
        DEEP_IN = false;
    }
    out.unwrap()
}
fn home() -> &'static mut Option<Fs<'static, HomeDev>> { unsafe { &mut *core::ptr::addr_of_mut!(HOME) } }

pub fn owns(path: &[u8]) -> bool { path == h::HOME || path.starts_with(b"/home/") }
pub fn state(main: &mut Fs<'static, FsDisk>) -> u32 {
    if home().is_some() { h::STATE_UNLOCKED } else if main.open(h::IMAGE).is_ok() { h::STATE_LOCKED } else { h::STATE_NONE }
}

/// One of SETUP, UNLOCK, LOCK, STATE. `secret` is the password, copied out of the region.
pub fn control(main: &mut Fs<'static, FsDisk>, kind: u8, mib: u64, secret: &[u8]) -> Result<u32, u8> {
    deep(|| control_here(main, kind, mib, secret))
}
fn control_here(main: &mut Fs<'static, FsDisk>, kind: u8, mib: u64, secret: &[u8]) -> Result<u32, u8> {
    match kind {
        h::STATE => Ok(state(main)),
        h::SETUP => setup(main, mib, secret),
        h::UNLOCK => unlock(main, secret),
        h::LOCK => lock(main),
        h::CHANGE => change(main, mib as usize, secret),
        h::RECOVER => recover(main, mib as usize, secret),
        _ => Err(w::INVALID),
    }
}
/// The header, built on the heap: Argon2id `m=64 MiB, t=3` runs on Files' deep stack.
#[inline(never)]
fn setup(main: &mut Fs<'static, FsDisk>, mib: u64, password: &[u8]) -> Result<u32, u8> {
    if main.open(h::IMAGE).is_ok() { return Err(w::EXISTS); }
    if password.len() < h::PASSWORD_MIN { return Err(w::NAME); }
    if !(16..=1 << 20).contains(&mib) { return Err(w::INVALID); }
    // Nothing may already be in `/home`: it would vanish under the volume.
    if let Ok(st) = main.open(h::HOME) {
        let mut name = [0u8; sexfs::NAME_MAX];
        if main.read_dir(st.id, 0, &mut name).map_err(crate::fs_service::status)?.is_some() { return Err(w::NOT_EMPTY); }
    }
    let v = vault()?;
    let start = sex_pdx::get_ticks();
    let mut rng = HardwareEntropy;
    let (header, master, recovery_key) = sex_crypt::header_with_recovery_entropy(password, Cost::PASSKEY_DEFAULT, &mut rng).map_err(crypt_status)?;
    let knot = v.tie_volume_key(FILES_PD, FILES_OWNER, "sexfs:/home", master).map_err(|_| w::NO_SPACE)?;
    let blocks = mib * 1024 * 1024 / BLOCK as u64;
    let now = sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0);
    let made = (|| -> Result<u64, Error> {
        if main.open(h::HOME).is_err() { main.mkdir(h::HOME, now)?; }
        let id = main.create(h::IMAGE, now)?;
        main.write(id, 0, &header[..], now)?;
        main.truncate(id, HomeDev::at(blocks), now)?;
        escrow_recovery_key(main, &recovery_key, now)?;
        main.commit()?;
        Ok(id)
    })();
    let id = match made { Ok(id) => id, Err(e) => { let _ = main.rollback(); let _ = v.lock_volume(FILES_PD, FILES_OWNER, knot); return Err(crate::fs_service::status(e)); } };
    let dev = v.with_volume_key(FILES_PD, FILES_OWNER, knot, |k| HomeDev { id, blocks, xts: Xts::new(k) }).map_err(|_| w::DENIED)?;
    let formatted = lend(main, || Fs::format(dev, memory(blocks)).and_then(|mut fs| { fs.commit()?; Ok(fs) }));
    match formatted {
        Ok(fs) => {
            *home() = Some(fs);
            unsafe { HOME_KNOT = Some(knot); }
            sex_pdx::serial_record!("[files.home.setup] mib={} kdf_ms={} cost_kib={} shibari=1", mib, sex_pdx::get_ticks().saturating_sub(start), Cost::PASSKEY_DEFAULT.memory_kib);
            Ok(0)
        }
        Err(e) => {
            let _ = v.lock_volume(FILES_PD, FILES_OWNER, knot);
            sex_pdx::serial_record!("[files.home.setup.failed] error={:?}", e);
            Err(crate::fs_service::status(e))
        }
    }
}
#[inline(never)]
fn unlock(main: &mut Fs<'static, FsDisk>, password: &[u8]) -> Result<u32, u8> {
    if home().is_some() { return Ok(0); }
    let v = vault()?;
    let st = main.open(h::IMAGE).map_err(|_| w::NOT_FOUND)?;
    let mut header = vec![0u8; HEADER];
    let n = main.read(st.id, 0, &mut header).map_err(crate::fs_service::status)?;
    if n != HEADER { return Err(w::CORRUPT); }
    let start = sex_pdx::get_ticks();
    let master = match sex_crypt::unlock_zeroizing(&header, password) {
        Ok(k) => k,
        Err(e) => {
            sex_pdx::serial_record!("[files.home.unlock.refused] why={:?} ms={}", e, sex_pdx::get_ticks().saturating_sub(start));
            return Err(crypt_status(e));
        }
    };
    let knot = v.tie_volume_key(FILES_PD, FILES_OWNER, "sexfs:/home", master).map_err(|_| w::NO_SPACE)?;
    let blocks = (st.size / BLOCK as u64).saturating_sub(1);
    let dev = v.with_volume_key(FILES_PD, FILES_OWNER, knot, |k| HomeDev { id: st.id, blocks, xts: Xts::new(k) }).map_err(|_| w::DENIED)?;
    match lend(main, || Fs::mount(dev, memory(blocks))) {
        Ok(fs) => {
            let s = fs.statfs();
            *home() = Some(fs);
            unsafe { HOME_KNOT = Some(knot); }
            sex_pdx::serial_record!("[files.home.unlocked] ms={} total={} free={} generation={} shibari=1", sex_pdx::get_ticks().saturating_sub(start), s.total, s.free, s.generation);
            Ok(0)
        }
        Err(e) => {
            let _ = v.lock_volume(FILES_PD, FILES_OWNER, knot);
            sex_pdx::serial_record!("[files.home.mount.failed] error={:?}", e);
            Err(crate::fs_service::status(e))
        }
    }
}
/// A new password for the same key: only the header changes.
#[inline(never)]
fn change(main: &mut Fs<'static, FsDisk>, old_len: usize, both: &[u8]) -> Result<u32, u8> {
    if old_len > both.len() { return Err(w::INVALID); }
    let (old, new) = both.split_at(old_len);
    if new.len() < h::PASSWORD_MIN { return Err(w::NAME); }
    let st = main.open(h::IMAGE).map_err(|_| w::NOT_FOUND)?;
    let mut header = vec![0u8; HEADER];
    if main.read(st.id, 0, &mut header).map_err(crate::fs_service::status)? != HEADER { return Err(w::CORRUPT); }
    let start = sex_pdx::get_ticks();
    let mut rng = HardwareEntropy;
    let next = match sex_crypt::rewrap_with_entropy(&header, old, new, &mut rng) {
        Ok(h) => h,
        Err(e) => {
            sex_pdx::serial_record!("[files.home.change.refused] why={:?}", e);
            return Err(crypt_status(e));
        }
    };
    let now = sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0);
    let written = main.write(st.id, 0, &next, now).and_then(|_| main.commit());
    if let Err(e) = written { let _ = main.rollback(); return Err(crate::fs_service::status(e)); }
    sex_pdx::serial_record!("[files.home.changed] ms={}", sex_pdx::get_ticks().saturating_sub(start));
    Ok(0)
}
/// Seals the 32-byte `/home` recovery key into `/system/home.recovery.escrow` under the
/// owner's verified Trousseau backup key when present.
fn escrow_recovery_key(main: &mut Fs<'static, FsDisk>, recovery_key: &[u8; 32], now: u64) -> Result<(), Error> {
    let Ok(st) = main.open(sex_config::trousseau::KEY_PATH.as_bytes()) else { return Ok(()) };
    if st.size != 32 { return Ok(()); }
    let mut tkey = [0u8; 32];
    let n = main.read(st.id, 0, &mut tkey)?;
    if n != 32 {
        for b in tkey.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
        return Ok(());
    }
    let mut nonce = [0u8; 16];
    if random(&mut nonce).is_none() {
        for b in tkey.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
        return Err(Error::Io);
    }
    let blob = VolumeVault::seal_recovery_escrow(FILES_PD, FILES_OWNER, &tkey, recovery_key, nonce);
    for b in tkey.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
    let Ok(blob) = blob else { return Err(Error::Corrupt) };
    if main.open(b"/system").is_err() { let _ = main.mkdir(b"/system", now); }
    let id = if let Ok(existing) = main.open(h::ESCROW_PATH) {
        main.truncate(existing.id, 0, now)?;
        existing.id
    } else {
        main.create(h::ESCROW_PATH, now)?
    };
    main.write(id, 0, &blob, now)?;
    sex_pdx::serial_record!("[files.home.escrow.sealed] bytes={}", blob.len());
    Ok(())
}
/// Resets a lost `/home` passphrase using either a raw 32-byte recovery key (`key_len == 32`)
/// or the Keyholder/Trousseau escrow after proving the 24-word recovery phrase (`key_len == 0`).
#[inline(never)]
fn recover(main: &mut Fs<'static, FsDisk>, key_len: usize, both: &[u8]) -> Result<u32, u8> {
    if key_len > both.len() || (key_len != 0 && key_len != sex_crypt::RECOVERY_KEY_BYTES) {
        return Err(w::INVALID);
    }
    let (raw_key, new_pw) = both.split_at(key_len);
    if new_pw.len() < h::PASSWORD_MIN { return Err(w::NAME); }
    let st = main.open(h::IMAGE).map_err(|_| w::NOT_FOUND)?;
    let mut header = vec![0u8; HEADER];
    if main.read(st.id, 0, &mut header).map_err(crate::fs_service::status)? != HEADER { return Err(w::CORRUPT); }
    let mut rec_key = zeroize::Zeroizing::new([0u8; sex_crypt::RECOVERY_KEY_BYTES]);
    if key_len == sex_crypt::RECOVERY_KEY_BYTES {
        rec_key.copy_from_slice(raw_key);
    } else {
        let mut tkey = crate::trousseau_store::take_verified_phrase_key().ok_or(w::DENIED)?;
        let est = main.open(h::ESCROW_PATH).map_err(|_| {
            for b in tkey.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
            w::NOT_FOUND
        })?;
        let mut blob = vec![0u8; (est.size as usize).min(256)];
        let n = main.read(est.id, 0, &mut blob).map_err(|e| {
            for b in tkey.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
            crate::fs_service::status(e)
        })?;
        let unsealed = VolumeVault::unseal_recovery_escrow(FILES_PD, FILES_OWNER, &tkey, &blob[..n]);
        for b in tkey.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
        match unsealed {
            Ok(k) => rec_key.copy_from_slice(&*k),
            Err(_) => return Err(w::DENIED),
        }
    }
    let start = sex_pdx::get_ticks();
    let mut rng = HardwareEntropy;
    let next = match sex_crypt::rewrap_with_recovery_entropy(&header, &*rec_key, new_pw, &mut rng) {
        Ok(h) => h,
        Err(e) => {
            sex_pdx::serial_record!("[files.home.recover.refused] why={:?}", e);
            return Err(crypt_status(e));
        }
    };
    let now = sex_pdx::civil_time_ms().map(|ms| ms / 1000).unwrap_or(0);
    let written = main.write(st.id, 0, &next, now).and_then(|_| main.commit());
    if let Err(e) = written { let _ = main.rollback(); return Err(crate::fs_service::status(e)); }
    sex_pdx::serial_record!("[files.home.recovered] ms={}", sex_pdx::get_ticks().saturating_sub(start));
    Ok(0)
}
#[inline(never)]
fn lock(main: &mut Fs<'static, FsDisk>) -> Result<u32, u8> {
    let Some(mut fs) = home().take() else { return Ok(0) };
    let r = lend(main, || fs.commit());
    if let Err(e) = r { *home() = Some(fs); sex_pdx::serial_record!("[files.home.lock.failed] error={:?}", e); return Err(crate::fs_service::status(e)); }
    drop(fs);
    if let Some(knot) = unsafe { HOME_KNOT.take() } {
        if let Ok(v) = vault() { let _ = v.lock_volume(FILES_PD, FILES_OWNER, knot); }
    }
    crate::fs_service::revoke_under(h::HOME);
    sex_pdx::serial_record!("[files.home.locked] shibari_wiped=1");
    Ok(0)
}
fn crypt_status(e: sex_crypt::Error) -> u8 {
    match e {
        sex_crypt::Error::WrongPassword => h::WRONG_PASSWORD,
        sex_crypt::Error::PermissionDenied => w::DENIED,
        sex_crypt::Error::NoEntropy => w::UNSUPPORTED,
        sex_crypt::Error::NotEncrypted | sex_crypt::Error::Corrupt => w::CORRUPT,
        sex_crypt::Error::NoMemory => w::NO_SPACE,
    }
}

/// A request on `/home` or under it; `inner` is the path inside the volume.
pub fn run(main: &mut Fs<'static, FsDisk>, r: w::Request, path: &[u8], data: &mut [u8]) -> Result<u32, u8> {
    deep(|| run_here(main, r, path, data))
}
fn run_here(main: &mut Fs<'static, FsDisk>, r: w::Request, path: &[u8], data: &mut [u8]) -> Result<u32, u8> {
    let strip = |p: &[u8]| -> alloc::vec::Vec<u8> { let i = &p[h::HOME.len().min(p.len())..]; if i.is_empty() { b"/".to_vec() } else { i.to_vec() } };
    // A rename's two halves both lose the prefix.
    let inner = match path.iter().position(|b| *b == 0) {
        Some(i) if matches!(r.kind, w::RENAME | w::SAVE_VERSION) => { let mut v = strip(&path[..i]); v.push(0); v.extend_from_slice(&strip(&path[i + 1..])); v }
        _ => strip(path),
    };
    let inner = &inner[..];
    let Some(fs) = home().as_mut() else {
        // Locked: the folder is there and empty, and nothing in it can be reached.
        return match (r.kind, inner == b"/") {
            (w::STAT, true) => { data[..32].fill(0); data[0] = 1; Ok(32) }
            (w::LIST, true) => { data[..8].fill(0); Ok(w::LIST_HEAD as u32) }
            _ => Err(h::LOCKED),
        };
    };
    if matches!(r.kind, w::REMOVE | w::RENAME) && inner == b"/" { return Err(w::DENIED); }
    let read_only = matches!(r.kind, w::STAT | w::LIST | w::READ | w::STATFS | w::VERSIONS | w::VERSION_READ);
    let result = lend(main, || crate::fs_service::run_on(fs, r, inner, data));
    match result {
        // Writes wait for home's next commit, which the system's batching drives.
        Ok(v) => Ok(v),
        Err(e) => {
            if !read_only && !matches!(e, Error::Io | Error::Corrupt | Error::Poisoned) { let _ = lend(main, || fs.rollback()); }
            Err(crate::fs_service::status(e))
        }
    }
}
/// A handle request inside the volume (`fs_service::handles`): `rel` walked from the
/// object `base`, by the volume's own ids; a RENAME's second half from `to_base`.
pub fn run_from(main: &mut Fs<'static, FsDisk>, r: w::Request, base: u64, rel: &[u8], to_base: u64, data: &mut [u8]) -> Result<u32, u8> {
    deep(|| {
        let Some(fs) = home().as_mut() else { return Err(h::LOCKED) };
        let read_only = matches!(r.kind, w::STAT | w::LIST | w::READ) || r.kind == w::OPEN && r.offset & (w::open::CREATE | w::open::TRUNC) == 0;
        lend(main, || crate::fs_service::run_from(fs, r, base, rel, to_base, data)).map_err(|e| {
            if !read_only && !matches!(e, Error::Io | Error::Corrupt | Error::Poisoned) { let _ = lend(main, || fs.rollback()); }
            crate::fs_service::status(e)
        })
    })
}
/// A rename with one half in `/home` and the other outside: another disk.
pub fn crosses(a: &[u8], b: &[u8]) -> bool { owns(a) != owns(b) }
/// SYNC with no path: home is written out too.
pub fn sync(main: &mut Fs<'static, FsDisk>) {
    if home().is_some() { deep(|| sync_here(main)) }
}
fn sync_here(main: &mut Fs<'static, FsDisk>) {
    if let Some(fs) = home().as_mut() { if let Err(e) = lend(main, || fs.commit()) { sex_pdx::serial_record!("[files.home.sync.failed] error={:?}", e); } }
}
