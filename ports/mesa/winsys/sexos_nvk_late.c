/* SPDX-License-Identifier: MIT */
/* See sexos_nvk_late.h. */
#include "sexos_nvk_late.h"
#include "sexos_nvk_platform.h"

#include <stdatomic.h>

static const struct sexos_nvk_late_page *_Atomic from;
static struct sexos_nvk_late_page *_Atomic to;
/* One copier at a time; the others skip, the sample arrives anyway. */
static atomic_flag copying = ATOMIC_FLAG_INIT;

static const volatile struct sexos_nvk_late_sample *
slot(const struct sexos_nvk_late_page *page, uint32_t seq)
{
   return &page->samples[(seq - 1u) % SEXOS_NVK_LATE_SAMPLES];
}

bool
sexos_nvk_late_newest(const struct sexos_nvk_late_page *page, struct sexos_nvk_late_sample *out)
{
   for (unsigned i = 0; i < 4; i++) {
      uint32_t head = __atomic_load_n(&page->head, __ATOMIC_ACQUIRE);
      if (!head)
         return false;
      *out = *slot(page, head);
      atomic_thread_fence(memory_order_acquire);
      /* Whole unless the writer went nearly round the ring meanwhile. */
      uint32_t passed = __atomic_load_n(&page->head, __ATOMIC_RELAXED) - head;
      if (out->seq == head && passed < SEXOS_NVK_LATE_SAMPLES - 1u)
         return true;
   }
   return false;
}

void
sexos_nvk_late_put(struct sexos_nvk_late_page *page, const struct sexos_nvk_late_sample *sample)
{
   *(volatile struct sexos_nvk_late_sample *)slot(page, sample->seq) = *sample;
   __atomic_store_n(&page->head, sample->seq, __ATOMIC_RELEASE);
}

void
sexos_nvk_late_attach_from(const struct sexos_nvk_late_page *source, struct sexos_nvk_late_page *mirror)
{
   /* No copy may still be writing the old mirror when this returns. */
   while (atomic_flag_test_and_set_explicit(&copying, memory_order_acquire))
      sexos_nvk_platform_yield();
   atomic_store(&from, source);
   atomic_store(&to, source ? mirror : NULL);
   atomic_flag_clear_explicit(&copying, memory_order_release);
   sexos_nvk_late_pump();
}

bool
sexos_nvk_late_attach(struct sexos_nvk_late_page *mirror)
{
   const struct sexos_nvk_late_page *page = mirror ? sexos_nvk_platform_late_page() : NULL;
   sexos_nvk_late_attach_from(page, mirror);
   return page != NULL;
}

bool
sexos_nvk_late_attached(void)
{
   return atomic_load_explicit(&to, memory_order_relaxed) != NULL;
}

void
sexos_nvk_late_pump(void)
{
   if (!atomic_load_explicit(&to, memory_order_relaxed) ||
       atomic_flag_test_and_set_explicit(&copying, memory_order_acquire))
      return;
   const struct sexos_nvk_late_page *source = atomic_load(&from);
   struct sexos_nvk_late_page *mirror = atomic_load(&to);
   struct sexos_nvk_late_sample sample;
   if (source && mirror && __atomic_load_n(&source->head, __ATOMIC_RELAXED) != mirror->head &&
       sexos_nvk_late_newest(source, &sample))
      sexos_nvk_late_put(mirror, &sample);
   atomic_flag_clear_explicit(&copying, memory_order_release);
}
