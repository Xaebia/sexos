/* SPDX-License-Identifier: GPL-3.0-only */
/* Minimal GLib-2.0 / GObject / GIO shim over SexOS sex-libc for WTF and WPE. */
#include <glib-2.0/gio/gio.h>

#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(__APPLE__)
#include <sys/eventfd.h>
#endif
#include <time.h>
#include <unistd.h>

struct _GBytes {
    atomic_uint ref_count;
    gsize size;
    uint8_t *data;
};

struct _GMainContext {
    atomic_uint ref_count;
    int wake_fd;
    int wake_write_fd;
};

struct _GMainLoop {
    atomic_uint ref_count;
    GMainContext *ctx;
    atomic_int running;
};

gpointer g_malloc(gsize n_bytes) {
    return n_bytes == 0 ? NULL : malloc(n_bytes);
}

gpointer g_malloc0(gsize n_bytes) {
    return n_bytes == 0 ? NULL : calloc(1, n_bytes);
}

gpointer g_realloc(gpointer mem, gsize n_bytes) {
    return realloc(mem, n_bytes);
}

void g_free(gpointer mem) {
    free(mem);
}

gchar *g_strdup(const gchar *str) {
    if (!str)
        return NULL;
    size_t n = strlen(str);
    gchar *out = (gchar *)malloc(n + 1);
    if (out)
        memcpy(out, str, n + 1);
    return out;
}

gchar *g_strndup(const gchar *str, gsize n) {
    if (!str)
        return NULL;
    size_t len = strnlen(str, n);
    gchar *out = (gchar *)malloc(len + 1);
    if (out) {
        memcpy(out, str, len);
        out[len] = '\0';
    }
    return out;
}

gint g_snprintf(gchar *string, gulong n, const gchar *format, ...) {
    va_list ap;
    va_start(ap, format);
    int r = vsnprintf(string, (size_t)n, format, ap);
    va_end(ap);
    return r;
}

const gchar *g_getenv(const gchar *variable) {
    return getenv(variable);
}

gboolean g_setenv(const gchar *variable, const gchar *value, gboolean overwrite) {
    return setenv(variable, value, overwrite) == 0 ? TRUE : FALSE;
}

gint64 g_get_monotonic_time(void) {
    struct timespec ts;
    clock_gettime(1 /* CLOCK_MONOTONIC */, &ts);
    return (gint64)ts.tv_sec * 1000000 + (gint64)(ts.tv_nsec / 1000);
}

gint64 g_get_real_time(void) {
    struct timespec ts;
    clock_gettime(0 /* CLOCK_REALTIME */, &ts);
    return (gint64)ts.tv_sec * 1000000 + (gint64)(ts.tv_nsec / 1000);
}

void g_usleep(gulong microseconds) {
    struct timespec req;
    req.tv_sec = (time_t)(microseconds / 1000000UL);
    req.tv_nsec = (long)((microseconds % 1000000UL) * 1000UL);
    nanosleep(&req, NULL);
}

GBytes *g_bytes_new(gconstpointer data, gsize size) {
    GBytes *b = (GBytes *)calloc(1, sizeof(GBytes));
    if (!b)
        return NULL;
    atomic_init(&b->ref_count, 1);
    b->size = size;
    if (size > 0) {
        b->data = (uint8_t *)malloc(size);
        if (!b->data) {
            free(b);
            return NULL;
        }
        if (data)
            memcpy(b->data, data, size);
        else
            memset(b->data, 0, size);
    }
    return b;
}

GBytes *g_bytes_ref(GBytes *bytes) {
    if (bytes)
        atomic_fetch_add_explicit(&bytes->ref_count, 1, memory_order_relaxed);
    return bytes;
}

void g_bytes_unref(GBytes *bytes) {
    if (!bytes)
        return;
    if (atomic_fetch_sub_explicit(&bytes->ref_count, 1, memory_order_acq_rel) == 1) {
        free(bytes->data);
        free(bytes);
    }
}

gconstpointer g_bytes_get_data(GBytes *bytes, gsize *size) {
    if (!bytes) {
        if (size)
            *size = 0;
        return NULL;
    }
    if (size)
        *size = bytes->size;
    return bytes->data;
}

void g_error_free(GError *error) {
    if (!error)
        return;
    free(error->message);
    free(error);
}

void g_clear_error(GError **err) {
    if (err && *err) {
        g_error_free(*err);
        *err = NULL;
    }
}

static GMainContext *g_default_ctx = NULL;

GMainContext *g_main_context_new(void) {
    GMainContext *ctx = (GMainContext *)calloc(1, sizeof(GMainContext));
    if (!ctx)
        return NULL;
    atomic_init(&ctx->ref_count, 1);
#if defined(__APPLE__)
    int fds[2] = {-1, -1};
    if (pipe(fds) == 0) {
        ctx->wake_fd = fds[0];
        ctx->wake_write_fd = fds[1];
    } else {
        ctx->wake_fd = -1;
        ctx->wake_write_fd = -1;
    }
#else
    ctx->wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    ctx->wake_write_fd = ctx->wake_fd;
#endif
    return ctx;
}

GMainContext *g_main_context_default(void) {
    if (!g_default_ctx)
        g_default_ctx = g_main_context_new();
    return g_default_ctx;
}

void g_main_context_unref(GMainContext *context) {
    if (!context || context == g_default_ctx)
        return;
    if (atomic_fetch_sub_explicit(&context->ref_count, 1, memory_order_acq_rel) == 1) {
        if (context->wake_fd >= 0)
            close(context->wake_fd);
        if (context->wake_write_fd >= 0 && context->wake_write_fd != context->wake_fd)
            close(context->wake_write_fd);
        free(context);
    }
}

void g_main_context_wakeup(GMainContext *context) {
    if (!context)
        context = g_main_context_default();
    if (context && context->wake_write_fd >= 0) {
        uint64_t one = 1;
#if defined(__APPLE__)
        (void)write(context->wake_write_fd, &one, sizeof(one));
#else
        (void)eventfd_write(context->wake_write_fd, one);
#endif
    }
}

gboolean g_main_context_iteration(GMainContext *context, gboolean may_block) {
    if (!context)
        context = g_main_context_default();
    if (!context || context->wake_fd < 0)
        return FALSE;
    struct pollfd pfd;
    pfd.fd = context->wake_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int r = poll(&pfd, 1, may_block ? 10 : 0);
    if (r > 0 && (pfd.revents & POLLIN)) {
        uint64_t drained = 0;
#if defined(__APPLE__)
        (void)read(context->wake_fd, &drained, sizeof(drained));
#else
        (void)eventfd_read(context->wake_fd, &drained);
#endif
        return TRUE;
    }
    return FALSE;
}

GMainLoop *g_main_loop_new(GMainContext *context, gboolean is_running) {
    GMainLoop *loop = (GMainLoop *)calloc(1, sizeof(GMainLoop));
    if (!loop)
        return NULL;
    atomic_init(&loop->ref_count, 1);
    loop->ctx = context ? context : g_main_context_default();
    atomic_init(&loop->running, is_running ? 1 : 0);
    return loop;
}

void g_main_loop_run(GMainLoop *loop) {
    if (!loop)
        return;
    atomic_store_explicit(&loop->running, 1, memory_order_release);
    while (atomic_load_explicit(&loop->running, memory_order_acquire))
        (void)g_main_context_iteration(loop->ctx, TRUE);
}

void g_main_loop_quit(GMainLoop *loop) {
    if (!loop)
        return;
    atomic_store_explicit(&loop->running, 0, memory_order_release);
    g_main_context_wakeup(loop->ctx);
}

void g_main_loop_unref(GMainLoop *loop) {
    if (!loop)
        return;
    if (atomic_fetch_sub_explicit(&loop->ref_count, 1, memory_order_acq_rel) == 1)
        free(loop);
}

gpointer g_object_ref(gpointer object) {
    GObject *obj = (GObject *)object;
    if (obj)
        obj->ref_count += 1;
    return object;
}

void g_object_unref(gpointer object) {
    GObject *obj = (GObject *)object;
    if (!obj)
        return;
    if (obj->ref_count > 0)
        obj->ref_count -= 1;
    if (obj->ref_count == 0)
        free(obj);
}

GCancellable *g_cancellable_new(void) {
    GCancellable *c = (GCancellable *)calloc(1, sizeof(GCancellable));
    if (c)
        c->parent.ref_count = 1;
    return c;
}

void g_cancellable_cancel(GCancellable *cancellable) {
    if (cancellable)
        cancellable->cancelled = 1;
}

gboolean g_cancellable_is_cancelled(GCancellable *cancellable) {
    return cancellable ? (cancellable->cancelled != 0) : FALSE;
}
