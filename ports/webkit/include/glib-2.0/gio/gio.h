/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef SEXOS_GIO_H
#define SEXOS_GIO_H

#include "../glib-object.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _GCancellable {
    GObject parent;
    int cancelled;
} GCancellable;

GCancellable *g_cancellable_new(void);
void g_cancellable_cancel(GCancellable *cancellable);
gboolean g_cancellable_is_cancelled(GCancellable *cancellable);

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_GIO_H */
