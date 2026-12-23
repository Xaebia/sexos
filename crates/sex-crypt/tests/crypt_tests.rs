// SPDX-License-Identifier: GPL-3.0-only
use sex_crypt::{
    authorize_volume_caller, cost, has_recovery_slot, header, header_with_entropy,
    header_with_recovery_entropy, rewrap, rewrap_with_entropy, rewrap_with_recovery_entropy,
    unlock, unlock_with_recovery_zeroizing, unlock_zeroizing, Cost, EntropySource, Error, Xts,
    HEADER, KEY,
};

#[test]
fn test_header_validation_and_corruption() {
    let fast_cost = Cost { memory_kib: 64, passes: 1, lanes: 1 };
    let salt = [0x55u8; 32];
    let master = [0xA5u8; KEY];
    let pwd = b"supersecretpassphrase";

    let h = header(pwd, &salt, &master, fast_cost).unwrap();
    assert_eq!(cost(&h).unwrap(), fast_cost);

    // Header too short
    assert_eq!(cost(&h[..HEADER - 1]), Err(Error::NotEncrypted));

    // Wrong magic
    let mut bad_magic = h;
    bad_magic[..8].copy_from_slice(b"BADMAGIC");
    assert_eq!(cost(&bad_magic), Err(Error::NotEncrypted));

    // Unsupported version
    let mut bad_ver = h;
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(cost(&bad_ver), Err(Error::Corrupt));

    // Memory bound too low (< 8 KiB)
    let mut bad_mem_low = h;
    bad_mem_low[12..16].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(cost(&bad_mem_low), Err(Error::Corrupt));

    // Passes bound too high (> 16)
    let mut bad_passes = h;
    bad_passes[16..20].copy_from_slice(&20u32.to_le_bytes());
    assert_eq!(cost(&bad_passes), Err(Error::Corrupt));

    // Lanes bound zero
    let mut bad_lanes = h;
    bad_lanes[20..24].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(cost(&bad_lanes), Err(Error::Corrupt));

    // Tampered checksum in header (bytes 128..160)
    let mut bad_check = h;
    bad_check[130] ^= 0xFF;
    assert_eq!(unlock(&bad_check, pwd), Err(Error::WrongPassword));

    // Tampered ciphertext in header (bytes 64..128)
    let mut bad_cipher = h;
    bad_cipher[70] ^= 0xFF;
    assert_eq!(unlock(&bad_cipher, pwd), Err(Error::WrongPassword));
}

#[test]
fn test_xts_sector_isolation() {
    let key = [0x33u8; KEY];
    let xts = Xts::new(&key);

    let plain = vec![0x42u8; 512]; // one standard sector

    let mut cipher_unit0 = plain.clone();
    xts.encrypt(0, &mut cipher_unit0);

    let mut cipher_unit1 = plain.clone();
    xts.encrypt(1, &mut cipher_unit1);

    // Encrypting the same plaintext under different sector unit numbers must yield different ciphertexts
    assert_ne!(cipher_unit0, cipher_unit1);

    // Decrypting cipher_unit0 using unit 1 must produce corrupted data, not original plaintext
    let mut decrypt_wrong_unit = cipher_unit0.clone();
    xts.decrypt(1, &mut decrypt_wrong_unit);
    assert_ne!(decrypt_wrong_unit, plain);

    // Decrypting with correct unit must recover plaintext
    let mut decrypt_correct = cipher_unit0;
    xts.decrypt(0, &mut decrypt_correct);
    assert_eq!(decrypt_correct, plain);
}

#[test]
fn test_rewrap_and_key_preservation() {
    let fast_cost = Cost { memory_kib: 64, passes: 1, lanes: 1 };
    let salt1 = [1u8; 32];
    let salt2 = [2u8; 32];
    let master: [u8; KEY] = core::array::from_fn(|i| (i as u8).wrapping_mul(7));

    let pwd1 = b"initial password";
    let pwd2 = b"new rotated password";

    let h1 = header(pwd1, &salt1, &master, fast_cost).unwrap();
    assert_eq!(unlock(&h1, pwd1).unwrap(), master);

    // Rewrap with new password
    let h2 = rewrap(&h1, pwd1, pwd2, &salt2).unwrap();

    // Old password must fail on new header
    assert_eq!(unlock(&h2, pwd1), Err(Error::WrongPassword));

    // New password recovers identical master key
    let recovered = unlock(&h2, pwd2).unwrap();
    assert_eq!(recovered, master);
}

struct MockEntropy {
    fail: bool,
    seed: u8,
}

impl EntropySource for MockEntropy {
    fn fill_entropy(&mut self, out: &mut [u8]) -> Result<(), Error> {
        if self.fail {
            return Err(Error::NoEntropy);
        }
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.seed.wrapping_add((i as u8).wrapping_mul(17)).wrapping_add(1);
        }
        self.seed = self.seed.wrapping_add(31);
        Ok(())
    }
}

#[test]
fn test_fail_closed_entropy_and_passkey_argon2id_64mib_t3() {
    let mut broken_rng = MockEntropy { fail: true, seed: 0 };
    assert_eq!(
        header_with_entropy(b"passkey-prf-secret", Cost::PASSKEY_DEFAULT, &mut broken_rng).err(),
        Some(Error::NoEntropy)
    );
    assert_eq!(Cost::PASSKEY_DEFAULT.memory_kib, 64 * 1024);
    assert_eq!(Cost::PASSKEY_DEFAULT.passes, 3);

    let mut rng = MockEntropy { fail: false, seed: 7 };
    let (hdr, master) = header_with_entropy(b"passkey-prf-secret", Cost::PASSKEY_DEFAULT, &mut rng).unwrap();
    assert_eq!(cost(&hdr).unwrap(), Cost::PASSKEY_DEFAULT);

    // Wrong passkey returns explicit auth error
    let err = unlock_zeroizing(&hdr, b"wrong-passkey").unwrap_err();
    assert_eq!(err, Error::WrongPassword);
    assert!(err.is_auth_denied());

    // Empty passkey refused
    assert_eq!(
        header_with_entropy(b"", Cost::PASSKEY_DEFAULT, &mut rng).err(),
        Some(Error::PermissionDenied)
    );

    // Correct passkey unlocks identical master key
    let unlocked = unlock_zeroizing(&hdr, b"passkey-prf-secret").unwrap();
    assert_eq!(&*unlocked, &*master);

    // Rewrap fails closed when entropy fails
    assert_eq!(
        rewrap_with_entropy(&hdr, b"passkey-prf-secret", b"new-passkey", &mut broken_rng).err(),
        Some(Error::NoEntropy)
    );
    let hdr2 = rewrap_with_entropy(&hdr, b"passkey-prf-secret", b"new-passkey", &mut rng).unwrap();
    assert_eq!(&*unlock_zeroizing(&hdr2, b"new-passkey").unwrap(), &*master);
}

#[test]
fn test_xts_wipe_zeroes_key_schedule_and_caller_auth() {
    assert_eq!(authorize_volume_caller(0, true), Err(Error::PermissionDenied));
    assert_eq!(authorize_volume_caller(11, false), Err(Error::PermissionDenied));
    assert_eq!(authorize_volume_caller(11, true), Ok(()));

    let key = [0xA5u8; KEY];
    let mut xts = Xts::new(&key);
    xts.wipe();
    let bytes = unsafe {
        core::slice::from_raw_parts((&xts as *const Xts).cast::<u8>(), core::mem::size_of::<Xts>())
    };
    assert!(bytes.iter().all(|&b| b == 0), "Xts key schedule must be zeroed in RAM");
}

#[test]
fn test_recovery_slot_unlock_rewrap_preservation_and_lost_passkey_reset() {
    let fast_cost = Cost { memory_kib: 64, passes: 1, lanes: 1 };
    let mut rng = MockEntropy { fail: false, seed: 19 };
    let (hdr, master, rec_key) =
        header_with_recovery_entropy(b"initial-passkey", fast_cost, &mut rng).unwrap();
    assert!(has_recovery_slot(&hdr));
    assert_eq!(&*unlock_zeroizing(&hdr, b"initial-passkey").unwrap(), &*master);
    assert_eq!(&*unlock_with_recovery_zeroizing(&hdr, &*rec_key).unwrap(), &*master);
    assert_eq!(
        unlock_with_recovery_zeroizing(&hdr, &[0x99u8; 32]).unwrap_err(),
        Error::WrongPassword
    );

    // Normal passkey rotation preserves the recovery slot intact.
    let hdr_rotated =
        rewrap_with_entropy(&hdr, b"initial-passkey", b"changed-passkey", &mut rng).unwrap();
    assert!(has_recovery_slot(&hdr_rotated));
    assert_eq!(&*unlock_zeroizing(&hdr_rotated, b"changed-passkey").unwrap(), &*master);
    assert_eq!(&*unlock_with_recovery_zeroizing(&hdr_rotated, &*rec_key).unwrap(), &*master);

    // Forgotten passkey recovery rewraps with a new passkey while keeping master key & recovery slot.
    let hdr_recovered =
        rewrap_with_recovery_entropy(&hdr_rotated, &*rec_key, b"recovered-passkey", &mut rng).unwrap();
    assert!(has_recovery_slot(&hdr_recovered));
    assert_eq!(unlock(&hdr_recovered, b"changed-passkey").unwrap_err(), Error::WrongPassword);
    assert_eq!(&*unlock_zeroizing(&hdr_recovered, b"recovered-passkey").unwrap(), &*master);
    assert_eq!(&*unlock_with_recovery_zeroizing(&hdr_recovered, &*rec_key).unwrap(), &*master);
}
