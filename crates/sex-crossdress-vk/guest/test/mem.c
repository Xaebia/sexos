// SPDX-License-Identifier: GPL-3.0-only
// memset and memcpy for vk_triangle_dll.exe, which has no C runtime (the compiler emits
// calls to them). vk_triangle.exe gets them from the guest Vulkan objects it links.
#include <stddef.h>
void *memset(void *d, int c, size_t n) { unsigned char *p = d; while (n--) *p++ = (unsigned char)c; return d; }
void *memcpy(void *d, const void *s, size_t n) { unsigned char *p = d; const unsigned char *q = s; while (n--) *p++ = *q++; return d; }
