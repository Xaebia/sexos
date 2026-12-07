// SPDX-License-Identifier: GPL-3.0-only
//! Zero-brick OTA `boot_ok` A/B slot watchdog and persistent `SXCB` crash-bundle exporter.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies,
//! and pure integer arithmetic (`+soft-float` safe).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod crash_bundle;
pub mod slot_watchdog;

pub use crash_bundle::{
    CpuRegisterSummary, CrashBundle, CrashBundleError, CrashBundleExporter, CRASH_BUNDLE_MAGIC,
    CRASH_BUNDLE_VERSION, LOG_TAIL_MAX_BYTES,
};
pub use slot_watchdog::{
    BootDecision, BootSlot, BootSlotWatchdog, CommitOutcome, RecoverySource, SectorSlot,
    WatchdogError, DEFAULT_HEARTBEAT_DEADLINE_SECS, DEFAULT_TRIAL_ATTEMPTS, SECTOR_SIZE,
    WATCHDOG_MAGIC, WATCHDOG_VERSION,
};

/// Pure-Rust, integer-only FIPS 180-4 SHA-256 and IEEE 802.3 CRC32 integrity primitives.
pub mod integrity {
    /// Output size of a SHA-256 digest in bytes.
    pub const SHA256_DIGEST_LEN: usize = 32;

    const SHA256_INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const SHA256_K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];

    /// Streaming FIPS 180-4 SHA-256 hasher (zero heap allocations).
    #[derive(Clone)]
    pub struct Sha256 {
        state: [u32; 8],
        buf: [u8; 64],
        buf_len: usize,
        total_bits: u64,
    }

    impl Sha256 {
        pub const fn new() -> Self {
            Self {
                state: SHA256_INIT,
                buf: [0u8; 64],
                buf_len: 0,
                total_bits: 0,
            }
        }

        pub fn update(&mut self, mut data: &[u8]) {
            self.total_bits = self.total_bits.wrapping_add((data.len() as u64).wrapping_mul(8));

            if self.buf_len > 0 {
                let take = (64 - self.buf_len).min(data.len());
                self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
                self.buf_len += take;
                data = &data[take..];
                if self.buf_len == 64 {
                    let block = self.buf;
                    self.compress(&block);
                    self.buf_len = 0;
                }
            }

            while data.len() >= 64 {
                let mut block = [0u8; 64];
                block.copy_from_slice(&data[..64]);
                self.compress(&block);
                data = &data[64..];
            }

            if !data.is_empty() {
                self.buf[..data.len()].copy_from_slice(data);
                self.buf_len = data.len();
            }
        }

        pub fn finalize(mut self) -> [u8; SHA256_DIGEST_LEN] {
            self.buf[self.buf_len] = 0x80;
            self.buf_len += 1;

            if self.buf_len > 56 {
                for b in &mut self.buf[self.buf_len..64] {
                    *b = 0;
                }
                let block = self.buf;
                self.compress(&block);
                self.buf = [0u8; 64];
                self.buf_len = 0;
            } else {
                for b in &mut self.buf[self.buf_len..56] {
                    *b = 0;
                }
            }

            self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
            let block = self.buf;
            self.compress(&block);

            let mut out = [0u8; SHA256_DIGEST_LEN];
            for (i, word) in self.state.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
            }
            out
        }

        fn compress(&mut self, block: &[u8; 64]) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    block[i * 4],
                    block[i * 4 + 1],
                    block[i * 4 + 2],
                    block[i * 4 + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }

            let mut a = self.state[0];
            let mut b = self.state[1];
            let mut c = self.state[2];
            let mut d = self.state[3];
            let mut e = self.state[4];
            let mut f = self.state[5];
            let mut g = self.state[6];
            let mut h = self.state[7];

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

    impl Default for Sha256 {
        fn default() -> Self {
            Self::new()
        }
    }

    /// One-shot FIPS 180-4 SHA-256 digest.
    pub fn sha256(data: &[u8]) -> [u8; SHA256_DIGEST_LEN] {
        let mut hasher = Sha256::new();
        hasher.update(data);
        hasher.finalize()
    }

    /// Constant-time equality comparison for 32-byte digests.
    pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
        let mut diff = 0u8;
        let mut i = 0;
        while i < 32 {
            diff |= a[i] ^ b[i];
            i += 1;
        }
        diff == 0
    }

    /// Standard IEEE 802.3 CRC32 (reflected polynomial `0xEDB88320`).
    pub fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &byte in data {
            crc ^= byte as u32;
            let mut bit = 0;
            while bit < 8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                bit += 1;
            }
        }
        !crc
    }
}
