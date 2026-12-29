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

#endif /* SEX_SOMA_ABI_H */
