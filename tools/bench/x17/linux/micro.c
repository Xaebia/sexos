// SPDX-License-Identifier: GPL-3.0-only
// The Linux side of Spindle's `sweep sched`, `sweep ipc`, `sweep disk` and `sweep save` on
// the same x17, measured the same way: the median (p50) of per-operation TSC deltas after
// 8 warm-up rounds. Safe on a real machine: it writes only into the folder given with
// --save (a tmpfs or the live system's own disk), never to a raw device, and it never
// reboots. Prints `[micro] key=value` lines; x17_linux_bench.sh turns them into JSON.
//
//   gcc -O2 -static -pthread -o micro micro.c
//   ./micro [--read FILE] [--save DIR]      (--only-clock: TSC and uptime, then stop;
//   --read-bytes N: read only the first N bytes, for a raw device opened read-only)
#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#define N 4096
#define WARMUP 8

static uint64_t samples[N];
static int cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}
static uint64_t p(uint64_t *s, int n, int pct) { qsort(s, n, sizeof *s, cmp); return s[(n - 1) * pct / 100]; }
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }

// TSC kHz, as Spindle's calibrate_khz: TSC cycles over 20 ms of wall time.
static uint64_t tsc_khz(void) {
    uint64_t t0 = now_ns(), c0 = __rdtsc();
    while (now_ns() - t0 < 20000000ull) {}
    return (__rdtsc() - c0) * 1000000ull / (now_ns() - t0);
}
static uint64_t khz;
static void show(const char *name, uint64_t *s, int n) {
    uint64_t p50 = p(s, n, 50), p99 = p(s, n, 99);
    printf("[micro] name=%s p50_cyc=%llu p50_ns=%llu p99_cyc=%llu p99_ns=%llu\n", name,
           (unsigned long long)p50, (unsigned long long)(p50 * 1000000ull / khz),
           (unsigned long long)p99, (unsigned long long)(p99 * 1000000ull / khz));
}
#define MEASURE(name, body) do { \
    for (int i = 0; i < WARMUP; i++) { body; } \
    for (int i = 0; i < N; i++) { uint64_t t0 = __rdtsc(); body; samples[i] = __rdtsc() - t0; } \
    show(name, samples, N); } while (0)

static atomic_int turn;
static void *futex_partner(void *arg) {
    long n = (long)arg;
    for (long i = 0; i < n; i++) {
        while (atomic_load(&turn) != 1) syscall(SYS_futex, &turn, FUTEX_WAIT_PRIVATE, 0, 0, 0, 0);
        atomic_store(&turn, 0); syscall(SYS_futex, &turn, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
    }
    return 0;
}

static unsigned long long read_cap;  /* --read-bytes: stop after this many (a raw device) */
static void read_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { printf("[micro.note] cannot open %s\n", path); return; }
    struct stat st; fstat(fd, &st);
    // Cold: ask the kernel to drop this file's cached pages first (run as root after
    // `echo 3 > /proc/sys/vm/drop_caches` too, which the script does).
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    size_t chunk = 4 << 20; char *buf = malloc(chunk); uint64_t got = 0, t0 = now_ns();
    for (;;) {
        size_t want = chunk;
        if (read_cap && got + want > read_cap) want = read_cap - got;
        if (!want) break;
        ssize_t n = read(fd, buf, want); if (n <= 0) break; got += n;
    }
    uint64_t ns = now_ns() - t0;
    printf("[micro] name=disk_read bytes=%llu ms=%llu mib_s_x10=%llu\n", (unsigned long long)got,
           (unsigned long long)(ns / 1000000ull), (unsigned long long)(ns ? got * 10ull * 1000000000ull / ns / (1 << 20) : 0));
    free(buf); close(fd);
}

// `sweep save`: drop a stale saving name, create, write 4 KiB, rename over the file, sync.
static void small_save(const char *dir) {
    char file[512], temp[512]; static char page[4096];
    snprintf(file, sizeof file, "%s/sweep-save.tmp", dir);
    snprintf(temp, sizeof temp, "%s/.sweep-save.tmp.saving", dir);
    enum { R = 16 }; uint64_t save[R];
    for (int r = 0; r < R; r++) {
        uint64_t t0 = now_ns();
        unlink(temp);
        int fd = open(temp, O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0) { printf("[micro.note] cannot write in %s\n", dir); return; }
        write(fd, page, sizeof page); fsync(fd); close(fd);
        rename(temp, file);
        int d = open(dir, O_RDONLY | O_DIRECTORY); if (d >= 0) { fsync(d); close(d); }
        save[r] = (now_ns() - t0) / 1000;
    }
    unlink(file);
    uint64_t sorted[R]; memcpy(sorted, save, sizeof save);
    printf("[micro] name=small_save p50_us=%llu max_us=%llu\n", (unsigned long long)p(sorted, R, 50), (unsigned long long)sorted[R - 1]);
}

int main(int argc, char **argv) {
    const char *readp = 0, *saved = 0;
    int only_clock = argc > 1 && !strcmp(argv[1], "--only-clock");
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--read")) readp = argv[++i];
        else if (!strcmp(argv[i], "--save")) saved = argv[++i];
        else if (!strcmp(argv[i], "--read-bytes")) read_cap = strtoull(argv[++i], 0, 10);
    }
    khz = tsc_khz();
    printf("[micro] name=tsc khz=%llu\n", (unsigned long long)khz);
    // The TSC counts from reset: with /proc/uptime read at the same moment this gives how
    // long firmware and the boot loader took (as `score boot` does on SexOS).
    {
        unsigned long long now_ms = __rdtsc() / khz;
        double up = 0; FILE *f = fopen("/proc/uptime", "r");
        if (f) { if (fscanf(f, "%lf", &up) != 1) up = 0; fclose(f); }
        printf("[micro] name=since_reset tsc_ms=%llu uptime_ms=%llu\n", now_ms, (unsigned long long)(up * 1000));
    }
    if (only_clock) return 0;
    MEASURE("null_syscall", syscall(SYS_getppid));
    MEASURE("yield", sched_yield());

    // One byte to another process and back: the round trip a SexOS call + reply replaces.
    int there[2], back[2];
    if (pipe(there) == 0 && pipe(back) == 0) {
        pid_t child = fork();
        if (child == 0) { char c; close(there[1]); close(back[0]); while (read(there[0], &c, 1) == 1) write(back[1], &c, 1); _exit(0); }
        close(there[0]); close(back[1]); char c = 'x';
        MEASURE("ipc_pipe", (write(there[1], &c, 1), read(back[0], &c, 1)));
        close(there[1]); waitpid(child, 0, 0);
    }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
        pid_t child = fork();
        if (child == 0) { char c; close(sv[0]); while (read(sv[1], &c, 1) == 1) write(sv[1], &c, 1); _exit(0); }
        close(sv[1]); char c = 'x';
        MEASURE("ipc_unix", (write(sv[0], &c, 1), read(sv[0], &c, 1)));
        close(sv[0]); waitpid(child, 0, 0);
    }
    {
        pthread_t th; atomic_store(&turn, 0);
        pthread_create(&th, 0, futex_partner, (void *)(long)(N + WARMUP));
        MEASURE("ipc_futex", ({ atomic_store(&turn, 1); syscall(SYS_futex, &turn, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
            while (atomic_load(&turn) != 0) syscall(SYS_futex, &turn, FUTEX_WAIT_PRIVATE, 1, 0, 0, 0); }));
        pthread_join(th, 0);
    }
    if (readp) read_file(readp);
    if (saved) small_save(saved);
    printf("[micro] name=done\n");
    return 0;
}
