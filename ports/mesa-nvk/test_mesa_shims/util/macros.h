// SPDX-License-Identifier: MIT
#ifndef TEST_MESA_SHIM_UTIL_MACROS_H
#define TEST_MESA_SHIM_UTIL_MACROS_H

#include <stddef.h>

#define ENUM_PACKED
#define MUST_CHECK

#define container_of(ptr, sample, member) \
   ((sample *)((char *)(ptr) - offsetof(sample, member)))

struct list_head {
   struct list_head *prev;
   struct list_head *next;
};

typedef int simple_mtx_t;

#endif
