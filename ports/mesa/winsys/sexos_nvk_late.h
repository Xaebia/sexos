/* SPDX-License-Identifier: MIT */
/* Late steering: the newest mouse state in GPU-visible memory, so a frame that
 * is already queued takes it when the GPU starts on it.
 *
 * Silk Shell writes the late-input page of the program under the pointer
 * (crates/sex-pdx/src/late_input.rs; the layout here is its C twin, kept equal by
 * check_wire.py and the asserts below). The program allocates a host-visible,
 * coherent buffer of SEXOS_NVK_LATE_BYTES, the mirror, and attaches it. While the
 * program waits for the GPU, the wait loop copies each new sample into the mirror;
 * a compute shader at the start of the frame reads it there
 * (sexos_nvk_late_check.comp is the pattern to follow). */
#ifndef SEXOS_NVK_LATE_H
#define SEXOS_NVK_LATE_H 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SEXOS_NVK_LATE_MAGIC 0x4554414Cu /* "LATE" */
#define SEXOS_NVK_LATE_VERSION 1u
#define SEXOS_NVK_LATE_SAMPLES 64u
#define SEXOS_NVK_LATE_SAMPLES_AT 64u
#define SEXOS_NVK_LATE_BYTES 4096u

struct sexos_nvk_late_sample {
   uint32_t seq;     /* the page's head once this sample is the newest */
   uint32_t buttons; /* held, as in Shell's pointer messages */
   int32_t dx, dy;   /* mouse counts, running sums that wrap */
   int32_t wheel;    /* wheel steps, running sum */
   uint32_t at;      /* pointer in the window: x low half, y high half */
   uint64_t tsc;     /* time stamp counter when Shell took the event */
};

struct sexos_nvk_late_page {
   uint32_t magic, version;
   uint32_t head; /* samples ever written; the newest is seq == head */
   uint32_t reserved;
   uint64_t run;
   uint64_t reserved2[5];
   struct sexos_nvk_late_sample samples[SEXOS_NVK_LATE_SAMPLES];
};
_Static_assert(sizeof(struct sexos_nvk_late_sample) == 32, "sample size");
_Static_assert(offsetof(struct sexos_nvk_late_sample, tsc) == 24, "sample layout");
_Static_assert(offsetof(struct sexos_nvk_late_page, head) == 8, "head offset");
_Static_assert(offsetof(struct sexos_nvk_late_page, samples) == SEXOS_NVK_LATE_SAMPLES_AT, "samples offset");
_Static_assert(sizeof(struct sexos_nvk_late_page) <= SEXOS_NVK_LATE_BYTES, "page size");

/* The newest whole sample; false when there is none yet. */
bool sexos_nvk_late_newest(const struct sexos_nvk_late_page *page, struct sexos_nvk_late_sample *out);

/* Puts `sample` in the page as its own seq says, then makes it the newest. */
void sexos_nvk_late_put(struct sexos_nvk_late_page *page, const struct sexos_nvk_late_sample *sample);

/* Starts copying from this program's page into `mirror` (NULL stops). False:
 * the system has no late-input page, and the mirror stays as it is. */
bool sexos_nvk_late_attach(struct sexos_nvk_late_page *mirror);

/* The same with another source: a test's, or a game's own steering state. */
void sexos_nvk_late_attach_from(const struct sexos_nvk_late_page *source,
                                struct sexos_nvk_late_page *mirror);

/* Copies the newest sample if the mirror lacks it. Cheap; the GPU wait loop calls
 * it all the time, a program may too. */
void sexos_nvk_late_pump(void);

/* Whether a mirror is attached, so that somebody needs the copies. */
bool sexos_nvk_late_attached(void);

#endif
