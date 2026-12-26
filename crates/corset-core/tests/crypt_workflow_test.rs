// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for BDSM Encrypted Volume workflow (Argon2id + XTS-AES-256).

use corset_core::crypt_flow::{
    erase_encrypted_header, format_encrypted_volume, format_encrypted_volume_with_key,
    rewrap_passphrase, unlock_encrypted_volume, Cost, EncryptedBlockIo, MASTER_KEY_BYTES,
};
use corset_core::device::{BlockIo, MemBlockDevice};
use corset_core::error::CorsetError;

fn test_master_key(seed: u8) -> [u8; MASTER_KEY_BYTES] {
    core::array::from_fn(|i| ((i as u8).wrapping_mul(29) ^ seed).wrapping_add(0xA5))
}

#[test]
fn test_encrypted_volume_lifecycle() {
    // 8 MiB device = 16384 sectors @ 512B
    let mut dev = MemBlockDevice::new_512(16384).unwrap();
    let salt = [0x77u8; 32];
    let passphrase = b"KinkySubmissivePassphrase123!";
    let supplied_master = test_master_key(0x3C);
    let test_cost = Cost {
        memory_kib: 64, // Fast cost for unit test
        passes: 1,
        lanes: 1,
    };

    // 1. Format encrypted volume with explicit caller-supplied master key
    let master_key = format_encrypted_volume(
        &mut dev,
        passphrase,
        &salt,
        Some(&supplied_master),
        Some(test_cost),
    )
    .unwrap();
    assert_eq!(master_key, supplied_master);
    assert_ne!(master_key, [0u8; 64]);

    // Ensure returned master key is NOT the legacy weak XOR derivation from passphrase + salt
    let mut legacy_xor_key = [0u8; MASTER_KEY_BYTES];
    for (i, b) in legacy_xor_key.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37) ^ passphrase[i % passphrase.len()] ^ salt[i % 32];
    }
    assert_ne!(master_key, legacy_xor_key);

    // 2. Unlock with wrong passphrase should fail
    let wrong_pass = b"WrongPassword";
    let unlock_err = unlock_encrypted_volume(&mut dev, wrong_pass).unwrap_err();
    assert_eq!(unlock_err, CorsetError::CryptWrongPassword);

    // 3. Unlock with correct passphrase
    {
        let mut enc_io = unlock_encrypted_volume(&mut dev, passphrase).unwrap();
        assert_eq!(enc_io.sector_size(), 512);
        // Usable sectors = total (16384) - header sectors (4096 / 512 = 8) = 16376
        assert_eq!(enc_io.sector_count(), 16376);

        // Write a 4-sector plaintext pattern
        let mut plaintext = [0u8; 2048];
        for (i, b) in plaintext.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        enc_io.write_sectors(10, &plaintext).unwrap();
        enc_io.flush().unwrap();

        // Read back through enc_io: should match plaintext exactly!
        let mut read_buf = [0u8; 2048];
        enc_io.read_sectors(10, &mut read_buf).unwrap();
        assert_eq!(read_buf, plaintext);
    }

    // 4. Verify raw on-disk data at physical LBA (header 8 + 10 = 18) is ciphertext
    {
        let mut raw_buf = [0u8; 2048];
        dev.read_sectors(18, &mut raw_buf).unwrap();
        // Raw bytes should NOT equal plaintext
        let mut expected_plaintext = [0u8; 2048];
        for (i, b) in expected_plaintext.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        assert_ne!(raw_buf, expected_plaintext);
    }

    // 5. Change passphrase (rewrap)
    let new_salt = [0x88u8; 32];
    let new_passphrase = b"DominantNewSafePassword456!";
    rewrap_passphrase(&mut dev, passphrase, new_passphrase, &new_salt).unwrap();

    // 6. Old passphrase should now fail!
    let old_unlock_err = unlock_encrypted_volume(&mut dev, passphrase).unwrap_err();
    assert_eq!(old_unlock_err, CorsetError::CryptWrongPassword);

    // 7. New passphrase unlocks and plaintext is preserved!
    {
        let mut enc_io = unlock_encrypted_volume(&mut dev, new_passphrase).unwrap();
        let mut read_buf = [0u8; 2048];
        enc_io.read_sectors(10, &mut read_buf).unwrap();
        let mut expected_plaintext = [0u8; 2048];
        for (i, b) in expected_plaintext.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        assert_eq!(read_buf, expected_plaintext);
    }

    // 8. Cryptographic Header Erase
    erase_encrypted_header(&mut dev).unwrap();

    // After erase, unlocking fails with CryptNotEncrypted!
    let erased_err = unlock_encrypted_volume(&mut dev, new_passphrase).unwrap_err();
    assert_eq!(erased_err, CorsetError::CryptNotEncrypted);
}

#[test]
fn test_format_rejects_missing_or_weak_entropy_and_leaves_device_untouched() {
    let mut dev = MemBlockDevice::new_512(2048).unwrap();
    let salt = [0x55u8; 32];
    let good_key = test_master_key(0x91);
    let fast_cost = Cost {
        memory_kib: 64,
        passes: 1,
        lanes: 1,
    };

    // 1. None master_key MUST be rejected (no deterministic XOR fallback!)
    let err = format_encrypted_volume(&mut dev, b"StrongPass!", &salt, None, Some(fast_cost))
        .unwrap_err();
    assert!(matches!(err, CorsetError::InvalidParameter(_)));
    assert!(
        dev.data().iter().all(|&b| b == 0),
        "failed format must not write anything to disk"
    );

    // 2. Empty passphrase rejected without panicking (for both None and Some key)
    assert!(matches!(
        format_encrypted_volume(&mut dev, b"", &salt, None, Some(fast_cost)),
        Err(CorsetError::InvalidParameter(_))
    ));
    assert!(matches!(
        format_encrypted_volume(&mut dev, b"", &salt, Some(&good_key), Some(fast_cost)),
        Err(CorsetError::InvalidParameter(_))
    ));

    // 3. All-zero salt rejected
    assert!(matches!(
        format_encrypted_volume(&mut dev, b"StrongPass!", &[0u8; 32], Some(&good_key), Some(fast_cost)),
        Err(CorsetError::InvalidParameter(_))
    ));

    // 4. Degenerate XTS master keys rejected: all-zero, K1 == K2, zero K1, zero K2
    let zero_key = [0u8; MASTER_KEY_BYTES];
    let mut dup_halves = [0u8; MASTER_KEY_BYTES];
    dup_halves[..32].copy_from_slice(&good_key[..32]);
    dup_halves[32..].copy_from_slice(&good_key[..32]);
    let mut zero_k1 = good_key;
    zero_k1[..32].fill(0);
    let mut zero_k2 = good_key;
    zero_k2[32..].fill(0);

    for bad_key in [&zero_key, &dup_halves, &zero_k1, &zero_k2] {
        assert!(matches!(
            format_encrypted_volume(&mut dev, b"StrongPass!", &salt, Some(bad_key), Some(fast_cost)),
            Err(CorsetError::InvalidParameter(_))
        ));
        assert!(matches!(
            EncryptedBlockIo::new(&mut dev, bad_key),
            Err(CorsetError::InvalidParameter(_))
        ));
    }

    // 5. Out-of-bounds Argon2id cost rejected upfront (never writes un-unlockable header)
    let bad_cost = Cost {
        memory_kib: 64,
        passes: 99,
        lanes: 1,
    };
    assert!(matches!(
        format_encrypted_volume_with_key(&mut dev, b"StrongPass!", &salt, &good_key, Some(bad_cost)),
        Err(CorsetError::InvalidParameter(_))
    ));
    assert!(dev.data().iter().all(|&b| b == 0));

    // 6. Format with valid key via typed non-Option entry point, then verify rewrap guards
    format_encrypted_volume_with_key(&mut dev, b"InitialPass!", &salt, &good_key, Some(fast_cost))
        .unwrap();

    // Empty new passphrase on rewrap rejected
    assert!(matches!(
        rewrap_passphrase(&mut dev, b"InitialPass!", b"", &[0x66u8; 32]),
        Err(CorsetError::InvalidParameter(_))
    ));
    // All-zero salt on rewrap rejected
    assert!(matches!(
        rewrap_passphrase(&mut dev, b"InitialPass!", b"NewPass!", &[0u8; 32]),
        Err(CorsetError::InvalidParameter(_))
    ));
    // Reusing the exact existing header salt on rewrap rejected
    assert!(matches!(
        rewrap_passphrase(&mut dev, b"InitialPass!", b"NewPass!", &salt),
        Err(CorsetError::InvalidParameter(_))
    ));
    // Original passphrase still unlocks cleanly after rejected rewrap attempts
    assert!(unlock_encrypted_volume(&mut dev, b"InitialPass!").is_ok());
}
