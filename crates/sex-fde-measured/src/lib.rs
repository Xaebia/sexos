//! Full-Disk Encryption (Leeloo Unlock) & TPM2 Measured-Boot PCR Verifier.
//!
//! Pure-Rust, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external
//! dependencies, integer-only (`+soft-float` safe) implementation of:
//! - FIPS 180-4 SHA-256 and constant-time digest comparison
//! - TPM2 Measured-Boot PCR Bank (`PCR0..=PCR7`) with `SHA256(PCR_old || measurement)`
//!   extend semantics and an ordered, replay-verifiable event log
//! - Sealed-key unseal gate (`FdeVolumeManager`) enforcing constant-time PCR policy
//!   verification (evil-maid / bootloader / kernel tamper rejection)
//! - Leeloo keychain recovery passphrase fallback via salted iterated SHA-256 KDF
//! - Explicit master-key zeroization (`lock_and_zeroize`) and deterministic
//!   per-sector XTS tweak/IV derivation

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::hint::black_box;

/// Length of a SHA-256 digest in bytes.
pub const SHA256_LEN: usize = 32;

/// Length of a volume master key in bytes (256-bit).
pub const MASTER_KEY_LEN: usize = 32;

/// Length of a per-sector XTS tweak / IV in bytes (128-bit).
pub const XTS_TWEAK_LEN: usize = 16;

/// Number of measured-boot PCR registers (`PCR0..=PCR7`).
pub const PCR_COUNT: usize = 8;

/// A 32-byte SHA-256 digest.
pub type Digest = [u8; SHA256_LEN];

/// A 32-byte volume master key.
pub type MasterKey = [u8; MASTER_KEY_LEN];

/// A 16-byte deterministic per-sector XTS tweak / IV.
pub type SectorTweak = [u8; XTS_TWEAK_LEN];

// ============================================================================
// FIPS 180-4 SHA-256 & Constant-Time Comparison
// ============================================================================

/// Initial hash values H(0) per FIPS 180-4 §5.3.3.
const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Round constants K[0..64] per FIPS 180-4 §4.2.2.
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a new SHA-256 hasher initialized with FIPS 180-4 IVs.
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    /// Absorbs `data` into the running SHA-256 state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buffer[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buffer[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buffer;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }

        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalizes the hash, returning the 32-byte FIPS 180-4 digest.
    pub fn finalize(mut self) -> Digest {
        let bit_len = self.total_len.wrapping_mul(8);

        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            for b in &mut self.buffer[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer = [0u8; 64];
            self.buf_len = 0;
        } else {
            for b in &mut self.buffer[self.buf_len..56] {
                *b = 0;
            }
        }

        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; SHA256_LEN];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of a single byte slice.
pub fn sha256(data: &[u8]) -> Digest {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Computes the FIPS 180-4 SHA-256 digest over a sequence of byte slices.
pub fn sha256_concat(parts: &[&[u8]]) -> Digest {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize()
}

/// Constant-time equality comparison for 32-byte digests/keys.
///
/// Inspects all 32 bytes without short-circuiting so comparison latency does
/// not leak the position of the first differing byte.
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    black_box(diff) == 0
}

/// Overwrites a 32-byte secret buffer with zeroes, using `black_box` to inhibit
/// dead-store elimination.
fn zeroize_32(buf: &mut [u8; 32]) {
    for byte in buf.iter_mut() {
        *byte = 0;
    }
    black_box(buf);
}

// ============================================================================
// TPM2 Measured-Boot PCR Bank (PCR0..=PCR7)
// ============================================================================

/// TPM2 Platform Configuration Register index (`PCR0..=PCR7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PcrIndex {
    /// PCR0: Platform firmware / Core Root of Trust for Measurement (CRTM).
    Pcr0Firmware = 0,
    /// PCR1: UEFI / platform configuration and SMBIOS tables.
    Pcr1UefiConfig = 1,
    /// PCR2: Bootloader image and option ROMs.
    Pcr2Bootloader = 2,
    /// PCR3: Kernel ELF image.
    Pcr3KernelElf = 3,
    /// PCR4: Initial ramdisk (initrd / initramfs).
    Pcr4Initrd = 4,
    /// PCR5: Secure Boot keys (PK/KEK/db/dbx) and partition table.
    Pcr5SecureBootKeys = 5,
    /// PCR6: Kernel command line and boot parameters.
    Pcr6KernelCmdline = 6,
    /// PCR7: Secure Boot policy and hardware security state.
    Pcr7HardwarePolicy = 7,
}

impl PcrIndex {
    /// All 8 PCR indices in ascending order.
    pub const ALL: [PcrIndex; PCR_COUNT] = [
        PcrIndex::Pcr0Firmware,
        PcrIndex::Pcr1UefiConfig,
        PcrIndex::Pcr2Bootloader,
        PcrIndex::Pcr3KernelElf,
        PcrIndex::Pcr4Initrd,
        PcrIndex::Pcr5SecureBootKeys,
        PcrIndex::Pcr6KernelCmdline,
        PcrIndex::Pcr7HardwarePolicy,
    ];

    /// Numeric register index `0..8`.
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Bitmask bit corresponding to this PCR (`1 << index`).
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Converts a raw register index `0..8` to a `PcrIndex`.
    pub const fn from_usize(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Pcr0Firmware),
            1 => Some(Self::Pcr1UefiConfig),
            2 => Some(Self::Pcr2Bootloader),
            3 => Some(Self::Pcr3KernelElf),
            4 => Some(Self::Pcr4Initrd),
            5 => Some(Self::Pcr5SecureBootKeys),
            6 => Some(Self::Pcr6KernelCmdline),
            7 => Some(Self::Pcr7HardwarePolicy),
            _ => None,
        }
    }

    /// Human-readable name for audit logs.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pcr0Firmware => "PCR0:firmware",
            Self::Pcr1UefiConfig => "PCR1:uefi-config",
            Self::Pcr2Bootloader => "PCR2:bootloader",
            Self::Pcr3KernelElf => "PCR3:kernel-elf",
            Self::Pcr4Initrd => "PCR4:initrd",
            Self::Pcr5SecureBootKeys => "PCR5:secure-boot-keys",
            Self::Pcr6KernelCmdline => "PCR6:kernel-cmdline",
            Self::Pcr7HardwarePolicy => "PCR7:hardware-policy",
        }
    }
}

/// A single entry in the ordered TPM2 measured-boot event log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcrEvent {
    /// Target PCR register extended by this event.
    pub index: PcrIndex,
    /// Monotonic sequence number in the event log (0-based).
    pub sequence: u64,
    /// Human-readable label of the measured component.
    pub description: String,
    /// SHA-256 digest of the measured payload.
    pub measurement: Digest,
    /// Resulting PCR register value after `SHA256(PCR_old || measurement)`.
    pub pcr_after: Digest,
}

/// TPM2 SHA-256 PCR Bank holding `PCR0..=PCR7` and an ordered event log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcrBank {
    registers: [Digest; PCR_COUNT],
    event_log: Vec<PcrEvent>,
}

impl Default for PcrBank {
    fn default() -> Self {
        Self::new()
    }
}

impl PcrBank {
    /// Initializes a fresh PCR bank with all 8 registers zeroed (TPM2 reset state).
    pub fn new() -> Self {
        Self {
            registers: [[0u8; SHA256_LEN]; PCR_COUNT],
            event_log: Vec::new(),
        }
    }

    /// Reads the current 32-byte digest of a PCR register.
    pub fn read(&self, index: PcrIndex) -> Digest {
        self.registers[index.as_usize()]
    }

    /// Extends `index` with a pre-hashed 32-byte `measurement`:
    /// `PCR_new = SHA256(PCR_old || measurement)`.
    ///
    /// Appends an entry to the ordered event log and returns `PCR_new`.
    pub fn extend_digest(
        &mut self,
        index: PcrIndex,
        measurement: Digest,
        description: &str,
    ) -> Digest {
        let old = self.registers[index.as_usize()];
        let new_val = sha256_concat(&[&old, &measurement]);
        self.registers[index.as_usize()] = new_val;

        let sequence = self.event_log.len() as u64;
        self.event_log.push(PcrEvent {
            index,
            sequence,
            description: String::from(description),
            measurement,
            pcr_after: new_val,
        });
        new_val
    }

    /// Hashes `data` with SHA-256 and extends `index` with the resulting digest.
    pub fn extend_data(&mut self, index: PcrIndex, data: &[u8], description: &str) -> Digest {
        let digest = sha256(data);
        self.extend_digest(index, digest, description)
    }

    /// Returns the ordered measured-boot event log.
    pub fn event_log(&self) -> &[PcrEvent] {
        &self.event_log
    }

    /// Returns a copy of all 8 PCR registers.
    pub fn snapshot(&self) -> [Digest; PCR_COUNT] {
        self.registers
    }

    /// Replays the entire event log from zeroed registers and verifies in
    /// constant time that every PCR matches the live bank state.
    pub fn verify_event_log_replay(&self) -> bool {
        let mut replayed = [[0u8; SHA256_LEN]; PCR_COUNT];
        let mut ok = true;

        for (expected_seq, event) in self.event_log.iter().enumerate() {
            if event.sequence != expected_seq as u64 {
                ok = false;
            }
            let idx = event.index.as_usize();
            let next = sha256_concat(&[&replayed[idx], &event.measurement]);
            if !ct_eq_32(&next, &event.pcr_after) {
                ok = false;
            }
            replayed[idx] = next;
        }

        for idx in 0..PCR_COUNT {
            if !ct_eq_32(&replayed[idx], &self.registers[idx]) {
                ok = false;
            }
        }
        ok
    }
}

// ============================================================================
// Errors & PCR Sealing Policy
// ============================================================================

/// Error conditions for FDE measured-boot sealing, unsealing, and sector derivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdeError {
    /// PCR policy bitmask was zero (must bind to at least one PCR).
    EmptyPcrPolicy,
    /// One or more required PCRs did not match the sealed policy (evil-maid / tamper).
    /// `failed_mask` contains a bit for each mismatched PCR (`1 << pcr_index`).
    PcrMismatchTamperDetected {
        /// Bitmask of required PCRs that failed verification.
        failed_mask: u8,
    },
    /// Sealed blob MAC failed verification (corrupted or tampered sealed key).
    SealIntegrityFailure,
    /// No Leeloo recovery passphrase slot has been enrolled on this volume.
    RecoverySlotNotConfigured,
    /// Recovery passphrase was empty.
    EmptyPassphrase,
    /// KDF iteration count was zero.
    InvalidKdfIterations,
    /// Recovery passphrase, salt, or iteration count did not match the enrolled slot.
    InvalidRecoveryPassphrase,
    /// Operation requires an unlocked volume, but the volume is currently locked.
    VolumeLocked,
}

impl fmt::Display for FdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPcrPolicy => write!(f, "PCR policy mask must include at least one PCR"),
            Self::PcrMismatchTamperDetected { failed_mask } => {
                write!(
                    f,
                    "TPM2 PCR mismatch / tamper detected (failed_mask=0x{:02x})",
                    failed_mask
                )
            }
            Self::SealIntegrityFailure => write!(f, "sealed key integrity MAC check failed"),
            Self::RecoverySlotNotConfigured => {
                write!(f, "Leeloo recovery passphrase slot is not configured")
            }
            Self::EmptyPassphrase => write!(f, "recovery passphrase must not be empty"),
            Self::InvalidKdfIterations => write!(f, "KDF iteration count must be >= 1"),
            Self::InvalidRecoveryPassphrase => {
                write!(f, "invalid Leeloo recovery passphrase or parameters")
            }
            Self::VolumeLocked => write!(f, "FDE volume is locked"),
        }
    }
}

/// PCR sealing policy specifying which PCRs must match and their expected digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcrPolicy {
    mask: u8,
    expected: [Digest; PCR_COUNT],
}

impl PcrPolicy {
    /// Bitmask for PCR0 (firmware).
    pub const MASK_PCR0: u8 = PcrIndex::Pcr0Firmware.bit();
    /// Bitmask for PCR1 (UEFI config).
    pub const MASK_PCR1: u8 = PcrIndex::Pcr1UefiConfig.bit();
    /// Bitmask for PCR2 (bootloader).
    pub const MASK_PCR2: u8 = PcrIndex::Pcr2Bootloader.bit();
    /// Bitmask for PCR3 (kernel ELF).
    pub const MASK_PCR3: u8 = PcrIndex::Pcr3KernelElf.bit();
    /// Bitmask for PCR4 (initrd).
    pub const MASK_PCR4: u8 = PcrIndex::Pcr4Initrd.bit();
    /// Bitmask for PCR5 (Secure Boot keys).
    pub const MASK_PCR5: u8 = PcrIndex::Pcr5SecureBootKeys.bit();
    /// Bitmask for PCR6 (kernel cmdline).
    pub const MASK_PCR6: u8 = PcrIndex::Pcr6KernelCmdline.bit();
    /// Bitmask for PCR7 (hardware policy).
    pub const MASK_PCR7: u8 = PcrIndex::Pcr7HardwarePolicy.bit();

    /// Default SexOS FDE policy mask: `PCR0 | PCR2 | PCR3 | PCR4 | PCR7`.
    pub const DEFAULT_FDE_MASK: u8 =
        Self::MASK_PCR0 | Self::MASK_PCR2 | Self::MASK_PCR3 | Self::MASK_PCR4 | Self::MASK_PCR7;

    /// Constructs a `PcrPolicy` from an explicit bitmask and register snapshot.
    pub fn new(mask: u8, expected: [Digest; PCR_COUNT]) -> Result<Self, FdeError> {
        if mask == 0 {
            return Err(FdeError::EmptyPcrPolicy);
        }
        Ok(Self { mask, expected })
    }

    /// Captures a `PcrPolicy` from the current state of `bank` for the selected `mask`.
    pub fn from_bank(bank: &PcrBank, mask: u8) -> Result<Self, FdeError> {
        Self::new(mask, bank.snapshot())
    }

    /// Returns the active PCR bitmask.
    pub const fn mask(&self) -> u8 {
        self.mask
    }

    /// Returns true if `index` is enforced by this policy.
    pub const fn includes(&self, index: PcrIndex) -> bool {
        (self.mask & index.bit()) != 0
    }

    /// Returns the expected digest for `index`.
    pub const fn expected(&self, index: PcrIndex) -> Digest {
        self.expected[index.as_usize()]
    }

    /// Verifies every required PCR in `bank` against this policy in constant time.
    ///
    /// Scans all 8 registers without early exit so timing does not reveal which
    /// register diverged.
    pub fn verify(&self, bank: &PcrBank) -> Result<(), FdeError> {
        let mut failed_mask: u8 = 0;
        for pcr in PcrIndex::ALL {
            let live = bank.read(pcr);
            let exp = self.expected[pcr.as_usize()];
            let eq = ct_eq_32(&live, &exp);
            let required = (self.mask & pcr.bit()) != 0;
            if required && !eq {
                failed_mask |= pcr.bit();
            }
        }
        if failed_mask != 0 {
            return Err(FdeError::PcrMismatchTamperDetected { failed_mask });
        }
        Ok(())
    }

    /// Computes a domain-separated digest over the policy mask and the registers
    /// selected by `mask` from `registers`.
    fn digest_for_registers(mask: u8, registers: &[Digest; PCR_COUNT]) -> Digest {
        let mut hasher = Sha256::new();
        hasher.update(b"SEXOS-TPM2-PCR-POLICY-V1");
        hasher.update(&[mask]);
        for pcr in PcrIndex::ALL {
            if (mask & pcr.bit()) != 0 {
                hasher.update(&[pcr as u8]);
                hasher.update(&registers[pcr.as_usize()]);
            }
        }
        hasher.finalize()
    }

    /// Returns the canonical policy digest for this policy's expected registers.
    pub fn policy_digest(&self) -> Digest {
        Self::digest_for_registers(self.mask, &self.expected)
    }
}

// ============================================================================
// Sealed Key Blob & Leeloo Recovery Key Slot
// ============================================================================

/// TPM2-sealed volume master key bound to a `PcrPolicy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedKeyBlob {
    policy: PcrPolicy,
    nonce: [u8; 32],
    wrapped_key: [u8; MASTER_KEY_LEN],
    mac: Digest,
}

impl SealedKeyBlob {
    fn derive_seal_keys(nonce: &[u8; 32], pcr_digest: &Digest) -> (Digest, Digest) {
        let enc_key = sha256_concat(&[b"SEXOS-TPM2-SEAL-ENC-V1", nonce, pcr_digest]);
        let mac_key = sha256_concat(&[b"SEXOS-TPM2-SEAL-MAC-V1", nonce, pcr_digest]);
        (enc_key, mac_key)
    }

    fn compute_mac(
        mac_key: &Digest,
        mask: u8,
        nonce: &[u8; 32],
        wrapped_key: &[u8; MASTER_KEY_LEN],
    ) -> Digest {
        sha256_concat(&[b"SEXOS-TPM2-SEAL-TAG-V1", mac_key, &[mask], nonce, wrapped_key])
    }

    /// Seals `master_key` against `policy` and `nonce`.
    pub fn seal(master_key: &MasterKey, policy: PcrPolicy, nonce: [u8; 32]) -> Self {
        let pcr_digest = policy.policy_digest();
        let (mut enc_key, mut mac_key) = Self::derive_seal_keys(&nonce, &pcr_digest);

        let mut wrapped_key = [0u8; MASTER_KEY_LEN];
        for i in 0..MASTER_KEY_LEN {
            wrapped_key[i] = master_key[i] ^ enc_key[i];
        }
        let mac = Self::compute_mac(&mac_key, policy.mask(), &nonce, &wrapped_key);

        zeroize_32(&mut enc_key);
        zeroize_32(&mut mac_key);

        Self {
            policy,
            nonce,
            wrapped_key,
            mac,
        }
    }

    /// Unseals the master key if and only if `pcr_bank` satisfies `self.policy`
    /// in constant time and the live PCR values authenticate the sealed blob MAC.
    pub fn unseal(&self, pcr_bank: &PcrBank) -> Result<MasterKey, FdeError> {
        self.policy.verify(pcr_bank)?;

        let live_snapshot = pcr_bank.snapshot();
        let live_digest = PcrPolicy::digest_for_registers(self.policy.mask(), &live_snapshot);
        let (mut enc_key, mut mac_key) = Self::derive_seal_keys(&self.nonce, &live_digest);

        let expected_mac =
            Self::compute_mac(&mac_key, self.policy.mask(), &self.nonce, &self.wrapped_key);
        if !ct_eq_32(&expected_mac, &self.mac) {
            zeroize_32(&mut enc_key);
            zeroize_32(&mut mac_key);
            return Err(FdeError::SealIntegrityFailure);
        }

        let mut master_key = [0u8; MASTER_KEY_LEN];
        for i in 0..MASTER_KEY_LEN {
            master_key[i] = self.wrapped_key[i] ^ enc_key[i];
        }
        zeroize_32(&mut enc_key);
        zeroize_32(&mut mac_key);
        Ok(master_key)
    }

    /// Returns the PCR policy this blob is sealed against.
    pub const fn policy(&self) -> &PcrPolicy {
        &self.policy
    }
}

/// Derives a 32-byte key from a Leeloo recovery passphrase using salted iterated SHA-256.
pub fn derive_passphrase_key(
    passphrase: &[u8],
    salt: &[u8; 32],
    iterations: u32,
) -> Result<Digest, FdeError> {
    if passphrase.is_empty() {
        return Err(FdeError::EmptyPassphrase);
    }
    if iterations == 0 {
        return Err(FdeError::InvalidKdfIterations);
    }

    let mut state = sha256_concat(&[b"SEXOS-LEELOO-KDF-V1", salt, passphrase]);
    for round in 1..iterations {
        state = sha256_concat(&[&state, salt, passphrase, &round.to_le_bytes()]);
    }
    Ok(state)
}

/// Leeloo keychain recovery passphrase slot for fallback unlock when legitimate
/// firmware updates change `PCR0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryKeySlot {
    salt: [u8; 32],
    iterations: u32,
    wrapped_key: [u8; MASTER_KEY_LEN],
    mac: Digest,
}

impl RecoveryKeySlot {
    fn derive_slot_keys(kdf_key: &Digest) -> (Digest, Digest) {
        let enc_key = sha256_concat(&[b"SEXOS-LEELOO-SLOT-ENC-V1", kdf_key]);
        let mac_key = sha256_concat(&[b"SEXOS-LEELOO-SLOT-MAC-V1", kdf_key]);
        (enc_key, mac_key)
    }

    fn compute_mac(
        mac_key: &Digest,
        salt: &[u8; 32],
        iterations: u32,
        wrapped_key: &[u8; MASTER_KEY_LEN],
    ) -> Digest {
        sha256_concat(&[
            b"SEXOS-LEELOO-SLOT-TAG-V1",
            mac_key,
            salt,
            &iterations.to_le_bytes(),
            wrapped_key,
        ])
    }

    /// Wraps `master_key` into a new Leeloo recovery slot.
    pub fn enroll(
        master_key: &MasterKey,
        passphrase: &[u8],
        salt: [u8; 32],
        iterations: u32,
    ) -> Result<Self, FdeError> {
        let mut kdf_key = derive_passphrase_key(passphrase, &salt, iterations)?;
        let (mut enc_key, mut mac_key) = Self::derive_slot_keys(&kdf_key);

        let mut wrapped_key = [0u8; MASTER_KEY_LEN];
        for i in 0..MASTER_KEY_LEN {
            wrapped_key[i] = master_key[i] ^ enc_key[i];
        }
        let mac = Self::compute_mac(&mac_key, &salt, iterations, &wrapped_key);

        zeroize_32(&mut kdf_key);
        zeroize_32(&mut enc_key);
        zeroize_32(&mut mac_key);

        Ok(Self {
            salt,
            iterations,
            wrapped_key,
            mac,
        })
    }

    /// Attempts to unwrap the master key using `passphrase`, `salt`, and `iterations`.
    pub fn unwrap(
        &self,
        passphrase: &[u8],
        salt: &[u8; 32],
        iterations: u32,
    ) -> Result<MasterKey, FdeError> {
        let mut kdf_key = derive_passphrase_key(passphrase, salt, iterations)?;
        let (mut enc_key, mut mac_key) = Self::derive_slot_keys(&kdf_key);

        let expected_mac = Self::compute_mac(&mac_key, salt, iterations, &self.wrapped_key);
        let salt_ok = ct_eq_32(&self.salt, salt);
        let iter_ok = self.iterations == iterations;
        let mac_ok = ct_eq_32(&expected_mac, &self.mac);

        if !(salt_ok && iter_ok && mac_ok) {
            zeroize_32(&mut kdf_key);
            zeroize_32(&mut enc_key);
            zeroize_32(&mut mac_key);
            return Err(FdeError::InvalidRecoveryPassphrase);
        }

        let mut master_key = [0u8; MASTER_KEY_LEN];
        for i in 0..MASTER_KEY_LEN {
            master_key[i] = self.wrapped_key[i] ^ enc_key[i];
        }

        zeroize_32(&mut kdf_key);
        zeroize_32(&mut enc_key);
        zeroize_32(&mut mac_key);
        Ok(master_key)
    }

    /// Returns the enrolled 32-byte salt.
    pub const fn salt(&self) -> &[u8; 32] {
        &self.salt
    }

    /// Returns the enrolled KDF iteration count.
    pub const fn iterations(&self) -> u32 {
        self.iterations
    }
}

// ============================================================================
// Full-Disk Encryption Volume Manager (Leeloo Unlock)
// ============================================================================

/// Lock state of an FDE volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeState {
    /// Volume is locked; active master key memory is zeroized.
    Locked,
    /// Volume was unlocked via TPM2 measured-boot PCR unseal.
    UnlockedViaPcr,
    /// Volume was unlocked via Leeloo recovery passphrase fallback.
    UnlockedViaRecovery,
}

/// Manages a Full-Disk Encryption volume's TPM2 sealed key, Leeloo recovery
/// passphrase slot, active master key lifecycle, and per-sector XTS tweak derivation.
pub struct FdeVolumeManager {
    volume_id: [u8; 16],
    sealed_blob: SealedKeyBlob,
    recovery_slot: Option<RecoveryKeySlot>,
    active_master_key: MasterKey,
    state: VolumeState,
}

impl Drop for FdeVolumeManager {
    fn drop(&mut self) {
        self.lock_and_zeroize();
    }
}

impl FdeVolumeManager {
    /// Creates a new locked `FdeVolumeManager` with `master_key` sealed against
    /// `policy` and an optional Leeloo recovery passphrase slot.
    ///
    /// The volume starts in [`VolumeState::Locked`] with zeroized active key memory.
    pub fn new(
        volume_id: [u8; 16],
        master_key: &MasterKey,
        policy: PcrPolicy,
        seal_nonce: [u8; 32],
        recovery_slot: Option<RecoveryKeySlot>,
    ) -> Self {
        let sealed_blob = SealedKeyBlob::seal(master_key, policy, seal_nonce);
        Self {
            volume_id,
            sealed_blob,
            recovery_slot,
            active_master_key: [0u8; MASTER_KEY_LEN],
            state: VolumeState::Locked,
        }
    }

    /// Convenience constructor that seals `master_key` against `pcr_bank` using
    /// `policy_mask` and simultaneously enrolls a Leeloo recovery passphrase slot.
    pub fn provision_with_recovery(
        volume_id: [u8; 16],
        master_key: &MasterKey,
        pcr_bank: &PcrBank,
        policy_mask: u8,
        seal_nonce: [u8; 32],
        recovery_passphrase: &[u8],
        recovery_salt: [u8; 32],
        recovery_iterations: u32,
    ) -> Result<Self, FdeError> {
        let policy = PcrPolicy::from_bank(pcr_bank, policy_mask)?;
        let recovery_slot =
            RecoveryKeySlot::enroll(master_key, recovery_passphrase, recovery_salt, recovery_iterations)?;
        Ok(Self::new(
            volume_id,
            master_key,
            policy,
            seal_nonce,
            Some(recovery_slot),
        ))
    }

    /// Returns the 16-byte volume identifier.
    pub const fn volume_id(&self) -> &[u8; 16] {
        &self.volume_id
    }

    /// Returns the current [`VolumeState`].
    pub const fn state(&self) -> VolumeState {
        self.state
    }

    /// Returns true if the volume is currently unlocked.
    pub const fn is_unlocked(&self) -> bool {
        !matches!(self.state, VolumeState::Locked)
    }

    /// Returns the active [`PcrPolicy`] bound to this volume's sealed blob.
    pub const fn policy(&self) -> &PcrPolicy {
        self.sealed_blob.policy()
    }

    /// Unseals the volume master key using the live TPM2 `pcr_bank`.
    ///
    /// Verifies every required PCR in constant time. Refuses unseal with
    /// [`FdeError::PcrMismatchTamperDetected`] if any required PCR diverges
    /// (e.g. evil-maid bootloader or kernel tampering).
    pub fn unseal_with_pcr(&mut self, pcr_bank: &PcrBank) -> Result<(), FdeError> {
        let mut key = self.sealed_blob.unseal(pcr_bank)?;
        self.active_master_key = key;
        zeroize_32(&mut key);
        self.state = VolumeState::UnlockedViaPcr;
        Ok(())
    }

    /// Unlocks the volume via the Leeloo recovery passphrase fallback slot
    /// (e.g. after a legitimate UEFI/BIOS firmware update changes `PCR0`).
    pub fn unlock_with_recovery_passphrase(
        &mut self,
        passphrase: &[u8],
        salt: &[u8; 32],
        iterations: u32,
    ) -> Result<(), FdeError> {
        let slot = self
            .recovery_slot
            .as_ref()
            .ok_or(FdeError::RecoverySlotNotConfigured)?;
        let mut key = slot.unwrap(passphrase, salt, iterations)?;
        self.active_master_key = key;
        zeroize_32(&mut key);
        self.state = VolumeState::UnlockedViaRecovery;
        Ok(())
    }

    /// Re-seals the active master key to a new `PcrBank` state (for example,
    /// after unlocking via Leeloo recovery following a legitimate firmware update).
    ///
    /// Fails with [`FdeError::VolumeLocked`] if the volume is locked.
    pub fn reseal_to_pcr(
        &mut self,
        new_pcr_bank: &PcrBank,
        policy_mask: u8,
        new_seal_nonce: [u8; 32],
    ) -> Result<(), FdeError> {
        if !self.is_unlocked() {
            return Err(FdeError::VolumeLocked);
        }
        let new_policy = PcrPolicy::from_bank(new_pcr_bank, policy_mask)?;
        self.sealed_blob = SealedKeyBlob::seal(&self.active_master_key, new_policy, new_seal_nonce);
        Ok(())
    }

    /// Overwrites active master key memory with zeroes and transitions the
    /// volume to [`VolumeState::Locked`].
    pub fn lock_and_zeroize(&mut self) {
        zeroize_32(&mut self.active_master_key);
        self.state = VolumeState::Locked;
    }

    /// Returns true if all 32 bytes of the internal active master key buffer
    /// are currently zero.
    pub fn is_key_memory_zeroed(&self) -> bool {
        let mut acc: u8 = 0;
        for &b in &self.active_master_key {
            acc |= b;
        }
        black_box(acc) == 0
    }

    /// Returns a reference to the active master key if unlocked, or
    /// [`FdeError::VolumeLocked`] if locked.
    pub fn active_master_key(&self) -> Result<&MasterKey, FdeError> {
        if !self.is_unlocked() {
            return Err(FdeError::VolumeLocked);
        }
        Ok(&self.active_master_key)
    }

    /// Deterministically derives a 128-bit per-sector XTS tweak/IV for `sector_lba`.
    ///
    /// Refuses derivation with [`FdeError::VolumeLocked`] while the volume is locked.
    pub fn derive_sector_tweak(&self, sector_lba: u64) -> Result<SectorTweak, FdeError> {
        if !self.is_unlocked() {
            return Err(FdeError::VolumeLocked);
        }
        let digest = sha256_concat(&[
            b"SEXOS-FDE-XTS-TWEAK-V1",
            &self.volume_id,
            &self.active_master_key,
            &sector_lba.to_le_bytes(),
        ]);
        let mut tweak = [0u8; XTS_TWEAK_LEN];
        tweak.copy_from_slice(&digest[..XTS_TWEAK_LEN]);
        Ok(tweak)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_digest(hex: &str) -> Digest {
        assert_eq!(hex.len(), 64);
        let bytes = hex.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = hex_nibble(bytes[i * 2]);
            let lo = hex_nibble(bytes[i * 2 + 1]);
            out[i] = (hi << 4) | lo;
        }
        out
    }

    fn hex_nibble(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => panic!("invalid hex char"),
        }
    }

    fn build_clean_boot_pcr_bank() -> PcrBank {
        let mut bank = PcrBank::new();
        bank.extend_data(PcrIndex::Pcr0Firmware, b"UEFI-CRTM-v2.4.1", "crtm");
        bank.extend_data(PcrIndex::Pcr0Firmware, b"AMD-PSP-AGESA-1.0.0.9", "psp");
        bank.extend_data(PcrIndex::Pcr1UefiConfig, b"SMBIOS-CFG-01", "smbios");
        bank.extend_data(PcrIndex::Pcr2Bootloader, b"SEXOS-BOOT-EFI-v1.2", "bootloader");
        bank.extend_data(PcrIndex::Pcr3KernelElf, b"SEXOS-KERNEL-ELF-6.12", "kernel");
        bank.extend_data(PcrIndex::Pcr4Initrd, b"SEXOS-INITRD-CPIO-ZST", "initrd");
        bank.extend_data(PcrIndex::Pcr5SecureBootKeys, b"PK+KEK+DB-2026", "sb-keys");
        bank.extend_data(
            PcrIndex::Pcr6KernelCmdline,
            b"root=UUID=sexos-root ro quiet",
            "cmdline",
        );
        bank.extend_data(
            PcrIndex::Pcr7HardwarePolicy,
            b"SECURE_BOOT=ON;IOMMU=STRICT",
            "hw-policy",
        );
        bank
    }

    const TEST_VOLUME_ID: [u8; 16] = [
        0x53, 0x45, 0x58, 0x4f, 0x53, 0x2d, 0x46, 0x44, 0x45, 0x2d, 0x56, 0x4f, 0x4c, 0x30, 0x30,
        0x31,
    ];
    const TEST_MASTER_KEY: MasterKey = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10, 0x42,
    ];
    const TEST_SEAL_NONCE: [u8; 32] = [0xA5; 32];
    const TEST_RECOVERY_SALT: [u8; 32] = [0x5A; 32];

    #[test]
    fn test_sha256_fips_empty_vector() {
        let expected =
            hex_to_digest("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256(b""), expected);
    }

    #[test]
    fn test_sha256_fips_abc_vector() {
        let expected =
            hex_to_digest("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256(b"abc"), expected);
    }

    #[test]
    fn test_sha256_fips_448bit_and_896bit_vectors() {
        let msg_448 = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let exp_448 =
            hex_to_digest("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(sha256(msg_448), exp_448);

        let msg_896 =
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        let exp_896 =
            hex_to_digest("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
        assert_eq!(sha256(msg_896), exp_896);
    }

    #[test]
    fn test_sha256_streaming_chunked_matches_oneshot() {
        let msg = b"The quick brown fox jumps over the lazy dog and measures every boot stage into TPM2 PCRs.";
        let oneshot = sha256(msg);

        let mut streamed = Sha256::new();
        for chunk in msg.chunks(7) {
            streamed.update(chunk);
        }
        assert_eq!(streamed.finalize(), oneshot);
    }

    #[test]
    fn test_ct_eq_32_equal_and_single_bit_diff() {
        let a = sha256(b"leeloo-keychain");
        let b = a;
        assert!(ct_eq_32(&a, &b));

        for byte_idx in 0..32 {
            let mut mutated = a;
            mutated[byte_idx] ^= 0x01;
            assert!(!ct_eq_32(&a, &mutated));
        }
    }

    #[test]
    fn test_pcr_extend_formula_and_initial_zero_state() {
        let mut bank = PcrBank::new();
        for pcr in PcrIndex::ALL {
            assert_eq!(bank.read(pcr), [0u8; 32]);
        }

        let m1 = sha256(b"stage-1");
        let expected_after_m1 = sha256_concat(&[&[0u8; 32], &m1]);
        let actual_1 = bank.extend_data(PcrIndex::Pcr0Firmware, b"stage-1", "stage-1");
        assert_eq!(actual_1, expected_after_m1);
        assert_eq!(bank.read(PcrIndex::Pcr0Firmware), expected_after_m1);

        let m2 = sha256(b"stage-2");
        let expected_after_m2 = sha256_concat(&[&expected_after_m1, &m2]);
        let actual_2 = bank.extend_digest(PcrIndex::Pcr0Firmware, m2, "stage-2");
        assert_eq!(actual_2, expected_after_m2);
        assert_eq!(bank.event_log().len(), 2);
    }

    #[test]
    fn test_pcr_extend_order_sensitivity() {
        let mut bank_ab = PcrBank::new();
        bank_ab.extend_data(PcrIndex::Pcr3KernelElf, b"kernel-part-A", "A");
        bank_ab.extend_data(PcrIndex::Pcr3KernelElf, b"kernel-part-B", "B");

        let mut bank_ba = PcrBank::new();
        bank_ba.extend_data(PcrIndex::Pcr3KernelElf, b"kernel-part-B", "B");
        bank_ba.extend_data(PcrIndex::Pcr3KernelElf, b"kernel-part-A", "A");

        assert_ne!(
            bank_ab.read(PcrIndex::Pcr3KernelElf),
            bank_ba.read(PcrIndex::Pcr3KernelElf)
        );
    }

    #[test]
    fn test_pcr_event_log_ordered_replay_verification() {
        let bank = build_clean_boot_pcr_bank();
        assert_eq!(bank.event_log().len(), 9);
        assert_eq!(bank.event_log()[0].sequence, 0);
        assert_eq!(bank.event_log()[8].sequence, 8);
        assert!(bank.verify_event_log_replay());
    }

    #[test]
    fn test_clean_measured_boot_unseal_succeeds() {
        let bank = build_clean_boot_pcr_bank();
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"correct-horse-battery-staple",
            TEST_RECOVERY_SALT,
            128,
        )
        .expect("provision");

        assert_eq!(mgr.state(), VolumeState::Locked);
        assert!(mgr.is_key_memory_zeroed());

        mgr.unseal_with_pcr(&bank).expect("clean boot should unseal");
        assert_eq!(mgr.state(), VolumeState::UnlockedViaPcr);
        assert!(mgr.is_unlocked());
        assert_eq!(mgr.active_master_key().unwrap(), &TEST_MASTER_KEY);
    }

    #[test]
    fn test_evil_maid_kernel_tamper_pcr3_refused() {
        let clean_bank = build_clean_boot_pcr_bank();
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &clean_bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"leeloo-recovery-key",
            TEST_RECOVERY_SALT,
            64,
        )
        .unwrap();

        // Simulate evil-maid replacing the kernel ELF (PCR3)
        let mut tampered_bank = PcrBank::new();
        tampered_bank.extend_data(PcrIndex::Pcr0Firmware, b"UEFI-CRTM-v2.4.1", "crtm");
        tampered_bank.extend_data(PcrIndex::Pcr0Firmware, b"AMD-PSP-AGESA-1.0.0.9", "psp");
        tampered_bank.extend_data(PcrIndex::Pcr1UefiConfig, b"SMBIOS-CFG-01", "smbios");
        tampered_bank.extend_data(PcrIndex::Pcr2Bootloader, b"SEXOS-BOOT-EFI-v1.2", "bootloader");
        tampered_bank.extend_data(
            PcrIndex::Pcr3KernelElf,
            b"EVIL-MAID-ROOTKIT-KERNEL-6.12",
            "tampered-kernel",
        );
        tampered_bank.extend_data(PcrIndex::Pcr4Initrd, b"SEXOS-INITRD-CPIO-ZST", "initrd");
        tampered_bank.extend_data(PcrIndex::Pcr5SecureBootKeys, b"PK+KEK+DB-2026", "sb-keys");
        tampered_bank.extend_data(
            PcrIndex::Pcr6KernelCmdline,
            b"root=UUID=sexos-root ro quiet",
            "cmdline",
        );
        tampered_bank.extend_data(
            PcrIndex::Pcr7HardwarePolicy,
            b"SECURE_BOOT=ON;IOMMU=STRICT",
            "hw-policy",
        );

        let err = mgr.unseal_with_pcr(&tampered_bank).unwrap_err();
        assert_eq!(
            err,
            FdeError::PcrMismatchTamperDetected {
                failed_mask: PcrPolicy::MASK_PCR3
            }
        );
        assert_eq!(mgr.state(), VolumeState::Locked);
        assert!(mgr.is_key_memory_zeroed());
    }

    #[test]
    fn test_evil_maid_bootloader_tamper_pcr2_refused() {
        let clean_bank = build_clean_boot_pcr_bank();
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &clean_bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"leeloo-recovery-key",
            TEST_RECOVERY_SALT,
            64,
        )
        .unwrap();

        // Simulate evil-maid modifying the bootloader (PCR2)
        let mut tampered_bank = PcrBank::new();
        tampered_bank.extend_data(PcrIndex::Pcr0Firmware, b"UEFI-CRTM-v2.4.1", "crtm");
        tampered_bank.extend_data(PcrIndex::Pcr0Firmware, b"AMD-PSP-AGESA-1.0.0.9", "psp");
        tampered_bank.extend_data(PcrIndex::Pcr1UefiConfig, b"SMBIOS-CFG-01", "smbios");
        tampered_bank.extend_data(
            PcrIndex::Pcr2Bootloader,
            b"EVIL-BOOTLOADER-KEYLOGGER",
            "tampered-bootloader",
        );
        tampered_bank.extend_data(PcrIndex::Pcr3KernelElf, b"SEXOS-KERNEL-ELF-6.12", "kernel");
        tampered_bank.extend_data(PcrIndex::Pcr4Initrd, b"SEXOS-INITRD-CPIO-ZST", "initrd");
        tampered_bank.extend_data(PcrIndex::Pcr5SecureBootKeys, b"PK+KEK+DB-2026", "sb-keys");
        tampered_bank.extend_data(
            PcrIndex::Pcr6KernelCmdline,
            b"root=UUID=sexos-root ro quiet",
            "cmdline",
        );
        tampered_bank.extend_data(
            PcrIndex::Pcr7HardwarePolicy,
            b"SECURE_BOOT=ON;IOMMU=STRICT",
            "hw-policy",
        );

        let err = mgr.unseal_with_pcr(&tampered_bank).unwrap_err();
        assert_eq!(
            err,
            FdeError::PcrMismatchTamperDetected {
                failed_mask: PcrPolicy::MASK_PCR2
            }
        );
        assert_eq!(mgr.state(), VolumeState::Locked);
    }

    #[test]
    fn test_multi_pcr_tamper_reports_combined_failed_mask() {
        let clean_bank = build_clean_boot_pcr_bank();
        let policy = PcrPolicy::from_bank(&clean_bank, PcrPolicy::DEFAULT_FDE_MASK).unwrap();

        let mut tampered = clean_bank.clone();
        tampered.extend_data(PcrIndex::Pcr2Bootloader, b"extra-boot-hook", "hook");
        tampered.extend_data(PcrIndex::Pcr4Initrd, b"backdoored-initrd", "initrd-mod");

        let err = policy.verify(&tampered).unwrap_err();
        assert_eq!(
            err,
            FdeError::PcrMismatchTamperDetected {
                failed_mask: PcrPolicy::MASK_PCR2 | PcrPolicy::MASK_PCR4
            }
        );
    }

    #[test]
    fn test_unmasked_pcr_change_does_not_block_unseal() {
        let clean_bank = build_clean_boot_pcr_bank();
        // DEFAULT_FDE_MASK covers PCR0, PCR2, PCR3, PCR4, PCR7 (not PCR1 or PCR6)
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &clean_bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"recovery-pass",
            TEST_RECOVERY_SALT,
            32,
        )
        .unwrap();

        let mut updated_bank = clean_bank.clone();
        updated_bank.extend_data(PcrIndex::Pcr1UefiConfig, b"RAM-UPGRADE-64GB", "smbios-ram");
        updated_bank.extend_data(PcrIndex::Pcr6KernelCmdline, b"loglevel=7", "debug-flag");

        mgr.unseal_with_pcr(&updated_bank)
            .expect("unmasked PCR changes should still unseal");
        assert_eq!(mgr.state(), VolumeState::UnlockedViaPcr);
    }

    #[test]
    fn test_leeloo_recovery_passphrase_fallback_after_firmware_update() {
        let old_bank = build_clean_boot_pcr_bank();
        let passphrase = b"leeloo-multipass-recovery-2026!";
        let iterations = 256;

        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &old_bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            passphrase,
            TEST_RECOVERY_SALT,
            iterations,
        )
        .unwrap();

        // Legitimate UEFI firmware update changes PCR0
        let mut fw_updated_bank = old_bank.clone();
        fw_updated_bank.extend_data(PcrIndex::Pcr0Firmware, b"UEFI-CRTM-v2.5.0", "fw-update");

        assert_eq!(
            mgr.unseal_with_pcr(&fw_updated_bank),
            Err(FdeError::PcrMismatchTamperDetected {
                failed_mask: PcrPolicy::MASK_PCR0
            })
        );

        // Fallback to Leeloo recovery passphrase
        mgr.unlock_with_recovery_passphrase(passphrase, &TEST_RECOVERY_SALT, iterations)
            .expect("valid recovery passphrase must unlock");
        assert_eq!(mgr.state(), VolumeState::UnlockedViaRecovery);
        assert_eq!(mgr.active_master_key().unwrap(), &TEST_MASTER_KEY);

        // Re-seal to the new firmware PCR0 state, lock, and verify clean PCR unseal
        let new_nonce = [0x3C; 32];
        mgr.reseal_to_pcr(&fw_updated_bank, PcrPolicy::DEFAULT_FDE_MASK, new_nonce)
            .expect("reseal while unlocked");
        mgr.lock_and_zeroize();
        assert_eq!(mgr.state(), VolumeState::Locked);

        mgr.unseal_with_pcr(&fw_updated_bank)
            .expect("resealed volume should unseal with new firmware PCR0");
        assert_eq!(mgr.state(), VolumeState::UnlockedViaPcr);
        assert_eq!(mgr.active_master_key().unwrap(), &TEST_MASTER_KEY);
    }

    #[test]
    fn test_leeloo_wrong_recovery_passphrase_salt_and_iterations_refused() {
        let bank = build_clean_boot_pcr_bank();
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"real-passphrase",
            TEST_RECOVERY_SALT,
            100,
        )
        .unwrap();

        // Wrong passphrase
        assert_eq!(
            mgr.unlock_with_recovery_passphrase(b"wrong-passphrase", &TEST_RECOVERY_SALT, 100),
            Err(FdeError::InvalidRecoveryPassphrase)
        );
        // Wrong salt
        let wrong_salt = [0xFF; 32];
        assert_eq!(
            mgr.unlock_with_recovery_passphrase(b"real-passphrase", &wrong_salt, 100),
            Err(FdeError::InvalidRecoveryPassphrase)
        );
        // Wrong iteration count
        assert_eq!(
            mgr.unlock_with_recovery_passphrase(b"real-passphrase", &TEST_RECOVERY_SALT, 99),
            Err(FdeError::InvalidRecoveryPassphrase)
        );
        assert_eq!(mgr.state(), VolumeState::Locked);
        assert!(mgr.is_key_memory_zeroed());
    }

    #[test]
    fn test_lock_and_zeroize_wipes_key_memory_and_refuses_sector_tweak() {
        let bank = build_clean_boot_pcr_bank();
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"recovery-key",
            TEST_RECOVERY_SALT,
            32,
        )
        .unwrap();

        // Locked initially: tweak derivation must be refused
        assert_eq!(mgr.derive_sector_tweak(0), Err(FdeError::VolumeLocked));

        // Unlock via PCR
        mgr.unseal_with_pcr(&bank).unwrap();
        assert!(!mgr.is_key_memory_zeroed());
        let tweak_0 = mgr.derive_sector_tweak(0).expect("tweak while unlocked");
        assert_ne!(tweak_0, [0u8; XTS_TWEAK_LEN]);

        // Lock and zeroize
        mgr.lock_and_zeroize();
        assert_eq!(mgr.state(), VolumeState::Locked);
        assert!(!mgr.is_unlocked());
        assert!(mgr.is_key_memory_zeroed());
        assert_eq!(mgr.active_master_key(), Err(FdeError::VolumeLocked));
        assert_eq!(mgr.derive_sector_tweak(0), Err(FdeError::VolumeLocked));
        assert_eq!(mgr.derive_sector_tweak(4096), Err(FdeError::VolumeLocked));
    }

    #[test]
    fn test_deterministic_and_unique_per_sector_xts_tweak_derivation() {
        let bank = build_clean_boot_pcr_bank();
        let mut mgr = FdeVolumeManager::provision_with_recovery(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            &bank,
            PcrPolicy::DEFAULT_FDE_MASK,
            TEST_SEAL_NONCE,
            b"recovery-key",
            TEST_RECOVERY_SALT,
            32,
        )
        .unwrap();
        mgr.unseal_with_pcr(&bank).unwrap();

        let t0_a = mgr.derive_sector_tweak(0).unwrap();
        let t0_b = mgr.derive_sector_tweak(0).unwrap();
        assert_eq!(t0_a, t0_b, "tweak derivation must be deterministic");

        let t1 = mgr.derive_sector_tweak(1).unwrap();
        let t2 = mgr.derive_sector_tweak(2).unwrap();
        let tmax = mgr.derive_sector_tweak(u64::MAX).unwrap();

        assert_ne!(t0_a, t1);
        assert_ne!(t0_a, t2);
        assert_ne!(t1, t2);
        assert_ne!(t0_a, tmax);

        // Different volume ID with same master key must also yield distinct tweaks
        let mut other_vol_id = TEST_VOLUME_ID;
        other_vol_id[15] ^= 0x01;
        let policy = PcrPolicy::from_bank(&bank, PcrPolicy::DEFAULT_FDE_MASK).unwrap();
        let mut other_mgr = FdeVolumeManager::new(
            other_vol_id,
            &TEST_MASTER_KEY,
            policy,
            TEST_SEAL_NONCE,
            None,
        );
        other_mgr.unseal_with_pcr(&bank).unwrap();
        assert_ne!(t0_a, other_mgr.derive_sector_tweak(0).unwrap());
    }

    #[test]
    fn test_empty_pcr_policy_rejected() {
        let bank = build_clean_boot_pcr_bank();
        assert_eq!(PcrPolicy::from_bank(&bank, 0), Err(FdeError::EmptyPcrPolicy));
    }

    #[test]
    fn test_kdf_rejects_empty_passphrase_and_zero_iterations() {
        assert_eq!(
            derive_passphrase_key(b"", &TEST_RECOVERY_SALT, 100),
            Err(FdeError::EmptyPassphrase)
        );
        assert_eq!(
            derive_passphrase_key(b"valid-pass", &TEST_RECOVERY_SALT, 0),
            Err(FdeError::InvalidKdfIterations)
        );
    }

    #[test]
    fn test_recovery_slot_not_configured_error() {
        let bank = build_clean_boot_pcr_bank();
        let policy = PcrPolicy::from_bank(&bank, PcrPolicy::DEFAULT_FDE_MASK).unwrap();
        let mut mgr = FdeVolumeManager::new(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            policy,
            TEST_SEAL_NONCE,
            None,
        );

        assert_eq!(
            mgr.unlock_with_recovery_passphrase(b"anything", &TEST_RECOVERY_SALT, 10),
            Err(FdeError::RecoverySlotNotConfigured)
        );
    }

    #[test]
    fn test_reseal_refused_while_locked() {
        let bank = build_clean_boot_pcr_bank();
        let policy = PcrPolicy::from_bank(&bank, PcrPolicy::DEFAULT_FDE_MASK).unwrap();
        let mut mgr = FdeVolumeManager::new(
            TEST_VOLUME_ID,
            &TEST_MASTER_KEY,
            policy,
            TEST_SEAL_NONCE,
            None,
        );

        assert_eq!(
            mgr.reseal_to_pcr(&bank, PcrPolicy::DEFAULT_FDE_MASK, [0x11; 32]),
            Err(FdeError::VolumeLocked)
        );
    }

    #[test]
    fn test_pcr_index_metadata_and_roundtrip() {
        for (i, pcr) in PcrIndex::ALL.iter().enumerate() {
            assert_eq!(pcr.as_usize(), i);
            assert_eq!(pcr.bit(), 1u8 << i);
            assert_eq!(PcrIndex::from_usize(i), Some(*pcr));
            assert!(!pcr.name().is_empty());
        }
        assert_eq!(PcrIndex::from_usize(8), None);
    }
}
