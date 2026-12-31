/* SPDX-License-Identifier: Apache-2.0 OR MIT */
/* C11 ABI mirror of crates/sex-soma-abi (data-only boundary for Ursula, PMS, Mesa/NVK). */
#ifndef SEX_SOMA_ABI_H
#define SEX_SOMA_ABI_H

#include <stdint.h>
#include <stddef.h>

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SOMA_ALIGN64 _Alignas(64)
#define SOMA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define SOMA_STATIC_ASSERT_ALIGN64(T, msg) _Static_assert(_Alignof(T) == 64, msg)
#else
#define SOMA_ALIGN64
#define SOMA_STATIC_ASSERT(cond, msg)
#define SOMA_STATIC_ASSERT_ALIGN64(T, msg)
#endif

enum sex_soma_domain {
    SOMA_DOMAIN_UNKNOWN      = 0,
    SOMA_DOMAIN_OS_KERNEL    = 1,
    SOMA_DOMAIN_CODE_AST     = 2,
    SOMA_DOMAIN_AUDIO_PMS    = 3,
    SOMA_DOMAIN_VOICE_URSULA = 4, /* Strictly IP-isolated from AUDIO_PMS */
    SOMA_DOMAIN_FACE_GENNY   = 5,
    SOMA_DOMAIN_RAY_HOUSE    = 6,
    SOMA_DOMAIN_THERMAL_DVFS = 7
};

#define SOMA_VERIFY_NONE                0u
#define SOMA_VERIFY_COMPILER_OR_KANI    (1u << 0)
#define SOMA_VERIFY_AUDIO_ECHOGRAM      (1u << 1)
#define SOMA_VERIFY_AUDIO_PHASE_PLV     (1u << 2)
#define SOMA_VERIFY_RAY_ENERGY_CONSERVED (1u << 3)
#define SOMA_VERIFY_SCHED_DEADLINE      (1u << 4)
#define SOMA_VERIFY_PKU_BOUNDS          (1u << 5)

/* DekkerDoorbell 3-state awake handshake constants (#2005). */
#define SEX_SOMA_AWAKE_SLEEPING         (0u)
#define SEX_SOMA_AWAKE_ACTIVE           (1u)
#define SEX_SOMA_AWAKE_NOTIFIED         (2u)

/* AdvisoryMode tri-state runtime kill-switch constants (#2035). */
#define SEX_SOMA_ADVISORY_OFF           (0u)
#define SEX_SOMA_ADVISORY_SHADOW        (1u)
#define SEX_SOMA_ADVISORY_ON            (2u)

typedef struct sex_soma_telepathy_packet {
    uint8_t bytes[16];
} sex_soma_telepathy_packet_t;

typedef struct sex_soma_surprise_event {
    SOMA_ALIGN64 uint64_t epoch;
    uint16_t domain;
    uint16_t tile_or_id;
    uint32_t surprise_q16;
    uint32_t energy_budget;
    uint16_t confidence_q16;
    uint16_t verifier_flags;
    uint16_t hyp_fp16;
    uint16_t pad;
    uint8_t  reserved[4];
    uint8_t  latent_hash[8];
    uint8_t  telepathy[16];
    uint8_t  tail_reserved[8];
} sex_soma_surprise_event_t;

typedef struct sex_soma_advisory_policy_slot {
    SOMA_ALIGN64 uint64_t epoch;
    uint64_t prefetch_lba;
    uint16_t core_hint;
    uint16_t max_staleness;
    uint16_t prefetch_pages;
    uint16_t ray_spp_budget;
    uint8_t  burst_class;
    uint8_t  dvfs_phase;
    uint16_t confidence_q16;
    uint32_t flags;
    uint32_t checksum;
    uint8_t  reserved[28];
} sex_soma_advisory_policy_slot_t;

/* 3x64B cache-line-isolated SPSC Dekker doorbell (#2005), mirror of ring::DekkerDoorbell. */
typedef struct sex_soma_dekker_doorbell {
    SOMA_ALIGN64 uint32_t awake;
    uint8_t  awake_pad[60];
    SOMA_ALIGN64 uint64_t wakes_needed;
    uint64_t wakes_suppressed;
    uint64_t wakes_coalesced;
    uint8_t  producer_pad[40];
    SOMA_ALIGN64 uint64_t sleep_aborts;
    uint8_t  consumer_pad[56];
} sex_soma_dekker_doorbell_t;

/* Fail-closed shadow promotion gate config (#2035), mirror of shadow_gate::ShadowGateConfig. */
typedef struct sex_soma_shadow_gate_config {
    uint64_t min_pairs;
    uint64_t required_margin;
    uint32_t max_consecutive_regressions;
    uint32_t reserved;
} sex_soma_shadow_gate_config_t;

/* Zero-heap paired counterfactual regret tracker (#2035), mirror of shadow_gate::ShadowRegretTracker. */
typedef struct sex_soma_shadow_regret_tracker {
    sex_soma_shadow_gate_config_t config;
    uint64_t pairs;
    uint64_t wins;
    uint64_t regressions;
    uint64_t soma_violations;
    uint64_t regret_sum_lo;
    int64_t  regret_sum_hi;
    uint32_t consecutive_regressions;
    uint8_t  kill_tripped;
    uint8_t  reserved[3];
} sex_soma_shadow_regret_tracker_t;

SOMA_STATIC_ASSERT(sizeof(sex_soma_telepathy_packet_t) == 16, "telepathy packet must be 16B");
SOMA_STATIC_ASSERT(sizeof(sex_soma_surprise_event_t) == 64, "surprise event must be 64B");
SOMA_STATIC_ASSERT_ALIGN64(sex_soma_surprise_event_t, "surprise event must be 64B aligned");
SOMA_STATIC_ASSERT(sizeof(sex_soma_advisory_policy_slot_t) == 64, "advisory slot must be 64B");
SOMA_STATIC_ASSERT_ALIGN64(sex_soma_advisory_policy_slot_t, "advisory slot must be 64B aligned");

/* Rust S0 field-offset parity checks for sex_soma_surprise_event_t. */
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, epoch) == 0, "surprise.epoch offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, domain) == 8, "surprise.domain offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, tile_or_id) == 10, "surprise.tile_or_id offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, surprise_q16) == 12, "surprise.surprise_q16 offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, energy_budget) == 16, "surprise.energy_budget offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, confidence_q16) == 20, "surprise.confidence_q16 offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, verifier_flags) == 22, "surprise.verifier_flags offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, hyp_fp16) == 24, "surprise.hyp_fp16 offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, pad) == 26, "surprise.pad offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, reserved) == 28, "surprise.reserved offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, latent_hash) == 32, "surprise.latent_hash offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, telepathy) == 40, "surprise.telepathy offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_surprise_event_t, tail_reserved) == 56, "surprise.tail_reserved offset");

/* Rust S0 field-offset parity checks for sex_soma_advisory_policy_slot_t. */
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, epoch) == 0, "advisory.epoch offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, prefetch_lba) == 8, "advisory.prefetch_lba offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, core_hint) == 16, "advisory.core_hint offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, max_staleness) == 18, "advisory.max_staleness offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, prefetch_pages) == 20, "advisory.prefetch_pages offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, ray_spp_budget) == 22, "advisory.ray_spp_budget offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, burst_class) == 24, "advisory.burst_class offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, dvfs_phase) == 25, "advisory.dvfs_phase offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, confidence_q16) == 26, "advisory.confidence_q16 offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, flags) == 28, "advisory.flags offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, checksum) == 32, "advisory.checksum offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_advisory_policy_slot_t, reserved) == 36, "advisory.reserved offset");

/* Rust #2005 layout parity checks for sex_soma_dekker_doorbell_t. */
SOMA_STATIC_ASSERT(sizeof(sex_soma_dekker_doorbell_t) == 192, "dekker doorbell must be 192B");
SOMA_STATIC_ASSERT_ALIGN64(sex_soma_dekker_doorbell_t, "dekker doorbell must be 64B aligned");
SOMA_STATIC_ASSERT(offsetof(sex_soma_dekker_doorbell_t, awake) == 0, "dekker.awake offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_dekker_doorbell_t, wakes_needed) == 64, "dekker.wakes_needed offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_dekker_doorbell_t, wakes_suppressed) == 72, "dekker.wakes_suppressed offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_dekker_doorbell_t, wakes_coalesced) == 80, "dekker.wakes_coalesced offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_dekker_doorbell_t, sleep_aborts) == 128, "dekker.sleep_aborts offset");

/* Rust #2035 layout parity checks for sex_soma_shadow_gate_config_t. */
SOMA_STATIC_ASSERT(sizeof(sex_soma_shadow_gate_config_t) == 24, "shadow gate config must be 24B");
SOMA_STATIC_ASSERT(_Alignof(sex_soma_shadow_gate_config_t) == 8, "shadow gate config must be 8B aligned");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_gate_config_t, min_pairs) == 0, "shadow_cfg.min_pairs offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_gate_config_t, required_margin) == 8, "shadow_cfg.required_margin offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_gate_config_t, max_consecutive_regressions) == 16, "shadow_cfg.max_consecutive_regressions offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_gate_config_t, reserved) == 20, "shadow_cfg.reserved offset");

/* Rust #2035 layout parity checks for sex_soma_shadow_regret_tracker_t. */
SOMA_STATIC_ASSERT(sizeof(sex_soma_shadow_regret_tracker_t) == 80, "shadow regret tracker must be 80B");
SOMA_STATIC_ASSERT(_Alignof(sex_soma_shadow_regret_tracker_t) == 8, "shadow regret tracker must be 8B aligned");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, config) == 0, "shadow_tracker.config offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, pairs) == 24, "shadow_tracker.pairs offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, wins) == 32, "shadow_tracker.wins offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, regressions) == 40, "shadow_tracker.regressions offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, soma_violations) == 48, "shadow_tracker.soma_violations offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, regret_sum_lo) == 56, "shadow_tracker.regret_sum_lo offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, regret_sum_hi) == 64, "shadow_tracker.regret_sum_hi offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, consecutive_regressions) == 72, "shadow_tracker.consecutive_regressions offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, kill_tripped) == 76, "shadow_tracker.kill_tripped offset");
SOMA_STATIC_ASSERT(offsetof(sex_soma_shadow_regret_tracker_t, reserved) == 77, "shadow_tracker.reserved offset");

#endif /* SEX_SOMA_ABI_H */
