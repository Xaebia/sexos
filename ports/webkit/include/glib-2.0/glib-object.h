/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef SEXOS_GLIB_OBJECT_H
#define SEXOS_GLIB_OBJECT_H

#include <glib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _GObject {
    uint32_t ref_count;
} GObject;

gpointer g_object_ref(gpointer object);
void g_object_unref(gpointer object);

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_GLIB_OBJECT_H */
