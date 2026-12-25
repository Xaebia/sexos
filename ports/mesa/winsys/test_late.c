/* SPDX-License-Identifier: MIT */
#include "sexos_nvk_late.h"
#include "sexos_nvk_platform.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static struct sexos_nvk_late_page shell, mirror;
static const struct sexos_nvk_late_page *offered;
const void *sexos_nvk_platform_late_page(void) { return offered; }
void sexos_nvk_platform_yield(void) { }

static void
event(uint32_t seq)
{
   struct sexos_nvk_late_sample s = {
      .seq = seq, .dx = (int32_t)(seq * 3u), .dy = -(int32_t)seq, .at = seq, .tsc = UINT64_C(1000) + seq,
   };
   sexos_nvk_late_put(&shell, &s);
}

#define EVENTS 400000u
static void *
writer(void *arg)
{
   for (uint32_t i = 1; i <= EVENTS; i++)
      event(i);
   return arg;
}

int
main(void)
{
   struct sexos_nvk_late_sample s;
   /* No page: nothing attached, nothing written. */
   assert(!sexos_nvk_late_attach(&mirror));
   sexos_nvk_late_pump();
   assert(!mirror.head && !sexos_nvk_late_newest(&mirror, &s));

   offered = &shell;
   assert(sexos_nvk_late_attach(&mirror) && !mirror.head);
   event(1);
   sexos_nvk_late_pump();
   assert(sexos_nvk_late_newest(&mirror, &s) && s.seq == 1 && s.dx == 3 && s.tsc == 1001);
   /* Only the newest of a burst longer than the ring. */
   for (uint32_t i = 2; i <= 200; i++)
      event(i);
   sexos_nvk_late_pump();
   assert(sexos_nvk_late_newest(&mirror, &s) && s.seq == 200 && s.dx == 600);
   /* A sample being replaced is not taken. */
   shell.samples[(200u - 1u) % SEXOS_NVK_LATE_SAMPLES].seq = 264;
   assert(!sexos_nvk_late_newest(&shell, &s));
   /* Detached: the mirror is the program's to free. */
   sexos_nvk_late_attach(NULL);
   event(201);
   sexos_nvk_late_pump();
   assert(mirror.head == 200);

   /* A writer at full speed against the copier: every sample taken is whole. */
   memset(&shell, 0, sizeof shell);
   memset(&mirror, 0, sizeof mirror);
   sexos_nvk_late_attach(&mirror);
   pthread_t t;
   assert(!pthread_create(&t, NULL, writer, NULL));
   uint32_t last = 0;
   while (last != EVENTS) {
      sexos_nvk_late_pump();
      if (!sexos_nvk_late_newest(&mirror, &s))
         continue;
      assert(s.dx == (int32_t)(s.seq * 3u) && s.dy == -(int32_t)s.seq && s.tsc == UINT64_C(1000) + s.seq);
      assert(s.seq >= last);
      last = s.seq;
   }
   pthread_join(t, NULL);
   printf("late input: ok\n");
   return 0;
}
