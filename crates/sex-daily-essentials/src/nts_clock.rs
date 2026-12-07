//! Authenticated Network Time Security (NTS, RFC 8915) clock discipline.
//!
//! Manages a bounded one-shot NTS-KE cookie pool (at most 8 cookies), computes
//! NTPv4 round-trip delay and clock offset using pure integer arithmetic
//! (`+soft-float` safe), chooses step vs. clamped slew adjustments, and enforces
//! security guards against unauthenticated samples, replay attacks, and backward
//! clock jumps below [`TLS_VALIDITY_FLOOR_UNIX`].

use alloc::collections::VecDeque;
use alloc::vec::Vec;

/// Maximum number of NTS-KE cookies retained in the pool (RFC 8915 §4.1.6).
pub const MAX_NTS_COOKIES: usize = 8;

/// Maximum length of a single opaque NTS cookie in bytes.
pub const MAX_COOKIE_BYTES: usize = 512;

/// Maximum number of simultaneous in-flight NTS-NTPv4 requests tracked.
pub const MAX_PENDING_REQUESTS: usize = 16;

/// Step-vs-slew threshold in milliseconds (`|offset_ms| > 128 ms` => Step).
pub const STEP_THRESHOLD_MS: i64 = 128;

/// Maximum permitted slew rate in parts per million (`|rate_ppm| <= 500 ppm`).
pub const MAX_SLEW_PPM: i32 = 500;

/// Nominal integer slew convergence window in seconds.
const SLEW_WINDOW_SECS: i128 = 64;

/// Minimum allowed Unix timestamp (seconds) for backward clock adjustments:
/// `2025-01-01T00:00:00Z`. Prevents MITM clock-rollback attacks that would
/// make expired TLS certificates appear valid.
pub const TLS_VALIDITY_FLOOR_UNIX: i64 = 1_735_689_600;

/// Minimum allowed Unix timestamp in milliseconds.
pub const TLS_VALIDITY_FLOOR_MS: i64 = TLS_VALIDITY_FLOOR_UNIX * 1_000;

/// Opaque NTS-KE cookie consumed one-shot per NTPv4 request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NtsCookie {
    bytes: Vec<u8>,
}

impl NtsCookie {
    /// Validate and construct an NTS cookie (must be non-empty and `<= 512` bytes).
    pub fn new(bytes: Vec<u8>) -> Result<Self, NtsError> {
        if bytes.is_empty() || bytes.len() > MAX_COOKIE_BYTES {
            return Err(NtsError::InvalidCookie);
        }
        Ok(Self { bytes })
    }

    /// Borrow the raw cookie bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Outbound NTS-protected NTPv4 request metadata returned by [`NtsClockDiscipline::begin_request`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NtsPendingRequest {
    /// Monotonically increasing NTS Unique Identifier bound to this request.
    pub unique_id: u64,
    /// Client transmit timestamp (`t1`) in Unix milliseconds.
    pub client_tx_ms: i64,
    /// One-shot NTS cookie popped from the pool for this request.
    pub cookie: NtsCookie,
}

/// Incoming NTPv4 response sample presented to [`NtsClockDiscipline::process_sample`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NtsSample {
    /// Echoed NTS Unique Identifier from the server response.
    pub unique_id: u64,
    /// Whether the NTS AEAD authenticator verified cleanly over the NTPv4 packet.
    pub aead_authenticated: bool,
    /// Client transmit timestamp (`t1`) in Unix milliseconds.
    pub client_tx_ms: i64,
    /// Server receive timestamp (`t2`) in Unix milliseconds.
    pub server_rx_ms: i64,
    /// Server transmit timestamp (`t3`) in Unix milliseconds.
    pub server_tx_ms: i64,
    /// Client receive timestamp (`t4`) in Unix milliseconds.
    pub client_rx_ms: i64,
    /// Optional replacement cookies delivered inside the authenticated response.
    pub new_cookies: Vec<NtsCookie>,
}

/// Clock discipline action emitted after processing a verified NTS sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockAdjustment {
    /// `|offset_ms| > 128 ms` (e.g. wake from laptop sleep): step directly.
    Step { offset_ms: i64, target_unix_ms: i64 },
    /// `|offset_ms| <= 128 ms`: smoothly slew at `rate_ppm` (`-500..=500`).
    Slew { offset_ms: i64, rate_ppm: i32 },
}

/// Result of a successfully verified and disciplined NTS sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisciplineOutcome {
    pub rtt_ms: i64,
    pub offset_ms: i64,
    pub adjustment: ClockAdjustment,
    pub cookies_replenished: usize,
}

/// Errors produced by [`NtsClockDiscipline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NtsError {
    /// Cookie payload was empty or exceeded [`MAX_COOKIE_BYTES`].
    InvalidCookie,
    /// Cookie pool already holds [`MAX_NTS_COOKIES`] (8) entries.
    CookiePoolFull,
    /// No NTS cookies remain; caller must re-run NTS-KE before sending NTPv4.
    NoCookiesAvailable,
    /// Sample failed NTS AEAD authentication.
    UnauthenticatedSample,
    /// Sample carried a `unique_id` that was never issued.
    UnknownRequestId { unique_id: u64 },
    /// Sample reused an already-consumed `unique_id` (replay detected).
    ReplayedSample { unique_id: u64 },
    /// Timestamps were inconsistent (inverted `t4 < t1`, `t3 < t2`, negative RTT, or mismatch).
    InvalidTimestamps,
    /// Sample attempted a backward clock jump prior to [`TLS_VALIDITY_FLOOR_UNIX`].
    BackwardJumpBelowTlsFloor {
        proposed_unix_secs: i64,
        floor_unix_secs: i64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingRecord {
    unique_id: u64,
    client_tx_ms: i64,
}

/// Pure-integer authenticated NTS clock discipline engine.
#[derive(Debug, Clone)]
pub struct NtsClockDiscipline {
    cookies: VecDeque<NtsCookie>,
    pending: VecDeque<PendingRecord>,
    next_unique_id: u64,
    accepted_samples: u64,
    rejected_samples: u64,
}

impl Default for NtsClockDiscipline {
    fn default() -> Self {
        Self::new()
    }
}

impl NtsClockDiscipline {
    /// Create a new discipline engine with an empty cookie pool.
    pub const fn new() -> Self {
        Self {
            cookies: VecDeque::new(),
            pending: VecDeque::new(),
            next_unique_id: 1,
            accepted_samples: 0,
            rejected_samples: 0,
        }
    }

    /// Number of cookies currently available in the bounded pool (`0..=8`).
    pub fn cookie_count(&self) -> usize {
        self.cookies.len()
    }

    /// Number of accepted verified samples.
    pub const fn accepted_samples(&self) -> u64 {
        self.accepted_samples
    }

    /// Number of rejected samples.
    pub const fn rejected_samples(&self) -> u64 {
        self.rejected_samples
    }

    /// Push a single NTS-KE cookie into the pool; fails if already at [`MAX_NTS_COOKIES`].
    pub fn push_cookie(&mut self, cookie: NtsCookie) -> Result<(), NtsError> {
        if self.cookies.len() >= MAX_NTS_COOKIES {
            return Err(NtsError::CookiePoolFull);
        }
        self.cookies.push_back(cookie);
        Ok(())
    }

    /// Bulk-load cookies up to [`MAX_NTS_COOKIES`], returning how many were stored.
    pub fn refill_cookies(&mut self, incoming: impl IntoIterator<Item = NtsCookie>) -> usize {
        let mut added = 0usize;
        for cookie in incoming {
            if self.cookies.len() >= MAX_NTS_COOKIES {
                break;
            }
            self.cookies.push_back(cookie);
            added += 1;
        }
        added
    }

    /// Pop one NTS cookie (one-shot) and mint a unique request ID for an outbound NTPv4 packet.
    pub fn begin_request(&mut self, client_tx_ms: i64) -> Result<NtsPendingRequest, NtsError> {
        let cookie = self
            .cookies
            .pop_front()
            .ok_or(NtsError::NoCookiesAvailable)?;

        let unique_id = self.next_unique_id;
        self.next_unique_id = self.next_unique_id.wrapping_add(1).max(1);

        if self.pending.len() >= MAX_PENDING_REQUESTS {
            self.pending.pop_front();
        }
        self.pending.push_back(PendingRecord {
            unique_id,
            client_tx_ms,
        });

        Ok(NtsPendingRequest {
            unique_id,
            client_tx_ms,
            cookie,
        })
    }

    /// Verify an incoming NTS-protected NTPv4 sample and compute the clock adjustment.
    pub fn process_sample(&mut self, sample: NtsSample) -> Result<DisciplineOutcome, NtsError> {
        // 1. Reject unauthenticated samples BEFORE touching pending state so
        //    an off-path spoofing attacker cannot burn a legitimate in-flight ID.
        if !sample.aead_authenticated {
            self.rejected_samples = self.rejected_samples.saturating_add(1);
            return Err(NtsError::UnauthenticatedSample);
        }

        // 2. Verify unique_id against in-flight requests (anti-replay).
        if sample.unique_id == 0 || sample.unique_id >= self.next_unique_id {
            self.rejected_samples = self.rejected_samples.saturating_add(1);
            return Err(NtsError::UnknownRequestId {
                unique_id: sample.unique_id,
            });
        }

        let pos = match self
            .pending
            .iter()
            .position(|rec| rec.unique_id == sample.unique_id)
        {
            Some(idx) => idx,
            None => {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                return Err(NtsError::ReplayedSample {
                    unique_id: sample.unique_id,
                });
            }
        };

        let pending = self.pending.remove(pos).unwrap();

        // 3. Validate timestamps and compute pure-integer RTT & offset.
        if sample.client_tx_ms != pending.client_tx_ms
            || sample.client_rx_ms < sample.client_tx_ms
            || sample.server_tx_ms < sample.server_rx_ms
        {
            self.rejected_samples = self.rejected_samples.saturating_add(1);
            return Err(NtsError::InvalidTimestamps);
        }

        let t1 = sample.client_tx_ms as i128;
        let t2 = sample.server_rx_ms as i128;
        let t3 = sample.server_tx_ms as i128;
        let t4 = sample.client_rx_ms as i128;

        let rtt_i128 = (t4 - t1) - (t3 - t2);
        if rtt_i128 < 0 {
            self.rejected_samples = self.rejected_samples.saturating_add(1);
            return Err(NtsError::InvalidTimestamps);
        }

        let offset_i128 = ((t2 - t1) + (t3 - t4)) / 2;

        let rtt_ms = match i64::try_from(rtt_i128) {
            Ok(v) => v,
            Err(_) => {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                return Err(NtsError::InvalidTimestamps);
            }
        };
        let offset_ms = match i64::try_from(offset_i128) {
            Ok(v) => v,
            Err(_) => {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                return Err(NtsError::InvalidTimestamps);
            }
        };

        let target_unix_ms = match sample.client_rx_ms.checked_add(offset_ms) {
            Some(v) => v,
            None => {
                self.rejected_samples = self.rejected_samples.saturating_add(1);
                return Err(NtsError::InvalidTimestamps);
            }
        };

        // 4. Security guard: refuse backward clock jumps before TLS_VALIDITY_FLOOR_UNIX.
        if offset_ms < 0 && target_unix_ms < TLS_VALIDITY_FLOOR_MS {
            self.rejected_samples = self.rejected_samples.saturating_add(1);
            return Err(NtsError::BackwardJumpBelowTlsFloor {
                proposed_unix_secs: target_unix_ms.div_euclid(1_000),
                floor_unix_secs: TLS_VALIDITY_FLOOR_UNIX,
            });
        }

        // 5. Step vs. slew discipline.
        let adjustment = compute_adjustment(offset_ms, target_unix_ms);

        // 6. Replenish cookies from the authenticated response (bounded to 8).
        let cookies_replenished = self.refill_cookies(sample.new_cookies);
        self.accepted_samples = self.accepted_samples.saturating_add(1);

        Ok(DisciplineOutcome {
            rtt_ms,
            offset_ms,
            adjustment,
            cookies_replenished,
        })
    }
}

/// Pure-integer step-vs-slew decision helper.
pub fn compute_adjustment(offset_ms: i64, target_unix_ms: i64) -> ClockAdjustment {
    if offset_ms.unsigned_abs() > STEP_THRESHOLD_MS as u64 {
        ClockAdjustment::Step {
            offset_ms,
            target_unix_ms,
        }
    } else if offset_ms == 0 {
        ClockAdjustment::Slew {
            offset_ms: 0,
            rate_ppm: 0,
        }
    } else {
        // Pure-integer ppm calculation over SLEW_WINDOW_SECS:
        // rate_ppm = (offset_ms * 1000) / SLEW_WINDOW_SECS, clamped to [-500, 500].
        let mut raw_ppm = ((offset_ms as i128) * 1_000) / SLEW_WINDOW_SECS;
        if raw_ppm == 0 {
            raw_ppm = if offset_ms > 0 { 1 } else { -1 };
        }
        let max_ppm = MAX_SLEW_PPM as i128;
        let clamped = raw_ppm.clamp(-max_ppm, max_ppm) as i32;
        ClockAdjustment::Slew {
            offset_ms,
            rate_ppm: clamped,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn make_cookie(tag: u8) -> NtsCookie {
        NtsCookie::new(vec![0xA5, tag, 0x5A, tag.wrapping_add(1)]).unwrap()
    }

    const BASE_TIME_MS: i64 = 1_780_000_000_000; // Well above TLS_VALIDITY_FLOOR_MS

    #[test]
    fn cookie_pool_is_bounded_to_8_and_consumed_one_shot() {
        let mut nts = NtsClockDiscipline::new();
        assert_eq!(nts.begin_request(BASE_TIME_MS), Err(NtsError::NoCookiesAvailable));

        for i in 0..8u8 {
            assert!(nts.push_cookie(make_cookie(i)).is_ok());
        }
        assert_eq!(nts.cookie_count(), MAX_NTS_COOKIES);
        assert_eq!(nts.push_cookie(make_cookie(99)), Err(NtsError::CookiePoolFull));

        // Consuming one-shot pops distinct cookies in FIFO order.
        let req1 = nts.begin_request(BASE_TIME_MS).unwrap();
        let req2 = nts.begin_request(BASE_TIME_MS + 1000).unwrap();
        assert_ne!(req1.cookie, req2.cookie);
        assert_ne!(req1.unique_id, req2.unique_id);
        assert_eq!(nts.cookie_count(), 6);
    }

    #[test]
    fn small_offset_emits_slew_clamped_to_500_ppm() {
        let mut nts = NtsClockDiscipline::new();
        nts.push_cookie(make_cookie(1)).unwrap();

        let req = nts.begin_request(BASE_TIME_MS).unwrap();
        // Symmetric 20 ms RTT, server is +16 ms ahead of client:
        // t1 = BASE, t2 = BASE + 26, t3 = BASE + 26, t4 = BASE + 20
        // rtt = (20 - 0) - 0 = 20 ms; offset = ((26) + (6)) / 2 = +16 ms
        let outcome = nts
            .process_sample(NtsSample {
                unique_id: req.unique_id,
                aead_authenticated: true,
                client_tx_ms: BASE_TIME_MS,
                server_rx_ms: BASE_TIME_MS + 26,
                server_tx_ms: BASE_TIME_MS + 26,
                client_rx_ms: BASE_TIME_MS + 20,
                new_cookies: vec![make_cookie(2)],
            })
            .unwrap();

        assert_eq!(outcome.rtt_ms, 20);
        assert_eq!(outcome.offset_ms, 16);
        assert_eq!(
            outcome.adjustment,
            ClockAdjustment::Slew {
                offset_ms: 16,
                rate_ppm: 250, // 16 * 1000 / 64 = 250 ppm
            }
        );
        assert_eq!(outcome.cookies_replenished, 1);
        assert_eq!(nts.cookie_count(), 1);

        // At boundary offset = +128 ms, still Slew and clamped to <= 500 ppm.
        let boundary = compute_adjustment(128, BASE_TIME_MS + 128);
        assert_eq!(
            boundary,
            ClockAdjustment::Slew {
                offset_ms: 128,
                rate_ppm: MAX_SLEW_PPM,
            }
        );
        let neg_boundary = compute_adjustment(-128, BASE_TIME_MS - 128);
        assert_eq!(
            neg_boundary,
            ClockAdjustment::Slew {
                offset_ms: -128,
                rate_ppm: -MAX_SLEW_PPM,
            }
        );
    }

    #[test]
    fn large_offset_over_128ms_emits_step() {
        let mut nts = NtsClockDiscipline::new();
        nts.push_cookie(make_cookie(1)).unwrap();

        let req = nts.begin_request(BASE_TIME_MS).unwrap();
        // Laptop woke from sleep: server is +5_000 ms ahead, RTT = 40 ms.
        let outcome = nts
            .process_sample(NtsSample {
                unique_id: req.unique_id,
                aead_authenticated: true,
                client_tx_ms: BASE_TIME_MS,
                server_rx_ms: BASE_TIME_MS + 5_020,
                server_tx_ms: BASE_TIME_MS + 5_020,
                client_rx_ms: BASE_TIME_MS + 40,
                new_cookies: Vec::new(),
            })
            .unwrap();

        assert_eq!(outcome.rtt_ms, 40);
        assert_eq!(outcome.offset_ms, 5_000);
        assert_eq!(
            outcome.adjustment,
            ClockAdjustment::Step {
                offset_ms: 5_000,
                target_unix_ms: BASE_TIME_MS + 5_040,
            }
        );
    }

    #[test]
    fn refuses_backward_jump_below_tls_validity_floor() {
        let mut nts = NtsClockDiscipline::new();
        nts.push_cookie(make_cookie(1)).unwrap();

        let req = nts.begin_request(BASE_TIME_MS).unwrap();
        // Attacker tries to roll clock back to year 2020 (before TLS_VALIDITY_FLOOR_UNIX).
        let year_2020_ms: i64 = 1_577_836_800_000;
        let err = nts
            .process_sample(NtsSample {
                unique_id: req.unique_id,
                aead_authenticated: true,
                client_tx_ms: BASE_TIME_MS,
                server_rx_ms: year_2020_ms,
                server_tx_ms: year_2020_ms + 2,
                client_rx_ms: BASE_TIME_MS + 10,
                new_cookies: vec![make_cookie(9)],
            })
            .unwrap_err();

        assert_eq!(
            err,
            NtsError::BackwardJumpBelowTlsFloor {
                proposed_unix_secs: year_2020_ms / 1_000,
                floor_unix_secs: TLS_VALIDITY_FLOOR_UNIX,
            }
        );
        // Rejected sample must NOT replenish cookies.
        assert_eq!(nts.cookie_count(), 0);
        assert_eq!(nts.rejected_samples(), 1);
    }

    #[test]
    fn rejects_unauthenticated_sample_without_burning_pending_request() {
        let mut nts = NtsClockDiscipline::new();
        nts.push_cookie(make_cookie(1)).unwrap();
        let req = nts.begin_request(BASE_TIME_MS).unwrap();

        // Off-path spoofed unauthenticated packet arrives first.
        let spoof_err = nts
            .process_sample(NtsSample {
                unique_id: req.unique_id,
                aead_authenticated: false,
                client_tx_ms: BASE_TIME_MS,
                server_rx_ms: BASE_TIME_MS + 5,
                server_tx_ms: BASE_TIME_MS + 5,
                client_rx_ms: BASE_TIME_MS + 10,
                new_cookies: vec![make_cookie(99)],
            })
            .unwrap_err();
        assert_eq!(spoof_err, NtsError::UnauthenticatedSample);
        assert_eq!(nts.cookie_count(), 0);

        // Legitimate authenticated response for the same unique_id still succeeds.
        let ok = nts.process_sample(NtsSample {
            unique_id: req.unique_id,
            aead_authenticated: true,
            client_tx_ms: BASE_TIME_MS,
            server_rx_ms: BASE_TIME_MS + 5,
            server_tx_ms: BASE_TIME_MS + 5,
            client_rx_ms: BASE_TIME_MS + 10,
            new_cookies: vec![make_cookie(2)],
        });
        assert!(ok.is_ok());
    }

    #[test]
    fn rejects_replayed_and_unknown_samples() {
        let mut nts = NtsClockDiscipline::new();
        nts.push_cookie(make_cookie(1)).unwrap();
        let req = nts.begin_request(BASE_TIME_MS).unwrap();

        let sample = NtsSample {
            unique_id: req.unique_id,
            aead_authenticated: true,
            client_tx_ms: BASE_TIME_MS,
            server_rx_ms: BASE_TIME_MS + 10,
            server_tx_ms: BASE_TIME_MS + 10,
            client_rx_ms: BASE_TIME_MS + 20,
            new_cookies: Vec::new(),
        };

        assert!(nts.process_sample(sample.clone()).is_ok());
        // Exact replay of the same authenticated packet must be rejected.
        assert_eq!(
            nts.process_sample(sample),
            Err(NtsError::ReplayedSample {
                unique_id: req.unique_id,
            })
        );

        // Unknown future unique_id must be rejected.
        assert_eq!(
            nts.process_sample(NtsSample {
                unique_id: 999,
                aead_authenticated: true,
                client_tx_ms: BASE_TIME_MS,
                server_rx_ms: BASE_TIME_MS + 10,
                server_tx_ms: BASE_TIME_MS + 10,
                client_rx_ms: BASE_TIME_MS + 20,
                new_cookies: Vec::new(),
            }),
            Err(NtsError::UnknownRequestId { unique_id: 999 })
        );
    }

    #[test]
    fn rejects_inverted_timestamps_and_negative_rtt() {
        let mut nts = NtsClockDiscipline::new();
        nts.push_cookie(make_cookie(1)).unwrap();
        let req = nts.begin_request(BASE_TIME_MS).unwrap();

        // Server processing time (t3 - t2 = 50 ms) exceeds total elapsed (t4 - t1 = 10 ms) => negative RTT.
        let err = nts
            .process_sample(NtsSample {
                unique_id: req.unique_id,
                aead_authenticated: true,
                client_tx_ms: BASE_TIME_MS,
                server_rx_ms: BASE_TIME_MS,
                server_tx_ms: BASE_TIME_MS + 50,
                client_rx_ms: BASE_TIME_MS + 10,
                new_cookies: Vec::new(),
            })
            .unwrap_err();
        assert_eq!(err, NtsError::InvalidTimestamps);
    }
}
