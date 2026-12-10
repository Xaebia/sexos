// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#include <stdio.h>
#include <string.h>

int smoke_c(char *out, int size) {
#ifndef __sexos__
#error "not compiled for SexOS"
#endif
  return snprintf(out, (size_t)size, "c %zu", strlen("sexos"));
}
