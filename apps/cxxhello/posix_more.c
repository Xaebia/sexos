// SPDX-License-Identifier: GPL-3.0-only
// The C library calls ported engines make (WebKit's WTF and libpas, Mesa's util,
// ICU, CPython) beyond plain stdio: checked here so the shared sysroot keeps them.
// Each check reports through the C++ side's counter.
#include <dirent.h>
#include <fcntl.h>
#include <fenv.h>
#include <getopt.h>
#include <libgen.h>
#include <math.h>
#include <pthread.h>
#include <pwd.h>
#include <regex.h>
#include <sched.h>
#include <semaphore.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sendfile.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/utsname.h>
#include <threads.h>
#include <time.h>
#include <unistd.h>
#include <wctype.h>

typedef void (*check_fn)(const char *name, int ok);

static void *tid_of_thread(void *out) { *(long *)out = syscall(SYS_gettid); return NULL; }

static sem_t ready;
static pthread_barrier_t meet;
static void *worker(void *arg) {
  (void)arg;
  sem_post(&ready);
  pthread_barrier_wait(&meet);
  return 0;
}
static int c11_worker(void *arg) { return *(int *)arg * 2; }

void sysroot_more_checks(check_fn check) {
  char buf[32] = "ab";
  strncat(buf, "cdef", 2);
  char path[] = "/usr/lib/";
  check("strings: strncat, strlcpy, basename, strverscmp",
        strcmp(buf, "abcd") == 0 && strlcpy(buf, "hello world", 6) == 11 && strcmp(buf, "hello") == 0 &&
            strcmp(basename(path), "lib") == 0 && strverscmp("file9", "file10") < 0 && memmem("abcabcd", 7, "cd", 2));

  // Semaphores, barriers, a timed lock, a stack the GC can scan (pthread_getattr_np).
  sem_init(&ready, 0, 0);
  pthread_barrier_init(&meet, 0, 2);
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  sem_wait(&ready);
  pthread_attr_t attr;
  void *stack = 0;
  size_t stack_size = 0;
  int got_attr = pthread_getattr_np(t, &attr) == 0 && pthread_attr_getstack(&attr, &stack, &stack_size) == 0;
  pthread_barrier_wait(&meet);
  pthread_join(t, 0);
  pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  struct timespec soon;
  clock_gettime(CLOCK_REALTIME, &soon);
  soon.tv_nsec += 20 * 1000 * 1000;
  if (soon.tv_nsec >= 1000000000) { soon.tv_sec++; soon.tv_nsec -= 1000000000; }
  pthread_mutex_lock(&m);
  int timed = pthread_mutex_timedlock(&m, &soon);
  pthread_mutex_unlock(&m);
  // The main task's stack holds this frame's locals.
  pthread_attr_t main_attr;
  void *main_stack = 0;
  size_t main_size = 0;
  int got_main = pthread_getattr_np(pthread_self(), &main_attr) == 0 &&
                 pthread_attr_getstack(&main_attr, &main_stack, &main_size) == 0 &&
                 (char *)&main_attr > (char *)main_stack && (char *)&main_attr < (char *)main_stack + main_size &&
                 main_size >= 1024 * 1024;
  check("threads: semaphore, barrier, timedlock, getattr_np stacks (worker and main)",
        got_attr && stack && stack_size >= 16 * 1024 && timed != 0 && got_main);

  int in = 21, out = 0;
  thrd_t ct;
  check("C11 threads", thrd_create(&ct, c11_worker, &in) == thrd_success && thrd_join(ct, &out) == thrd_success && out == 42);

  struct sigaction act = {0}, old = {0};
  act.sa_handler = SIG_IGN;
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGUSR1);
  check("signals recorded", sigaction(SIGTERM, &act, 0) == 0 && sigaction(SIGTERM, 0, &old) == 0 &&
                                old.sa_handler == SIG_IGN && pthread_sigmask(SIG_BLOCK, &set, 0) == 0);

  feclearexcept(FE_ALL_EXCEPT);
  volatile double zero = 0.0;
  volatile double inf = 1.0 / zero;
  (void)inf;
  int flagged = fetestexcept(FE_DIVBYZERO) != 0;
  fesetround(FE_DOWNWARD);
  volatile double x = 2.5;
  int down = nearbyint(x) == 2.0 && fegetround() == FE_DOWNWARD;
  fesetround(FE_TONEAREST);
  check("fenv and math", flagged && down && ilogb(8.0) == 3 && exp10(2.0) == 100.0);

  unsigned char resident[2] = {0, 0};
  struct rusage ru;
  struct rlimit rl;
  check("mincore, getrusage, getrlimit",
        mincore((void *)((uintptr_t)buf & ~(uintptr_t)4095), 4096, resident) == 0 && resident[0] == 1 &&
            getrusage(RUSAGE_SELF, &ru) == 0 && getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur >= 256);

  struct passwd *pw = getpwuid(getuid());
  struct utsname u;
  check("user record and uname", pw && pw->pw_dir && getuid() != 0 && uname(&u) == 0 && strcmp(u.sysname, "SexOS") == 0);

  cpu_set_t cpus;
  check("CPU set", sched_getaffinity(0, sizeof cpus, &cpus) == 0 && CPU_COUNT(&cpus) == sysconf(_SC_NPROCESSORS_ONLN));

  char *argv[] = {"prog", "-v", "--level=3", "rest", 0};
  struct option longs[] = {{"level", required_argument, 0, 'l'}, {0, 0, 0, 0}};
  optind = 0;
  int v = getopt_long(4, argv, "v", longs, 0), l = getopt_long(4, argv, "v", longs, 0);
  check("getopt_long", v == 'v' && l == 'l' && strcmp(optarg, "3") == 0 && getopt_long(4, argv, "v", longs, 0) == -1 && optind == 3);

  FILE *f = fopen("cxxhello-lines.txt", "w");
  fputs("first\nsecond\n", f);
  fclose(f);
  f = fopen("cxxhello-lines.txt", "r");
  char *line = 0;
  size_t cap = 0;
  ssize_t n1 = getline(&line, &cap, f), n2 = getline(&line, &cap, f), n3 = getline(&line, &cap, f);
  fclose(f);
  int lines_ok = n1 == 6 && n2 == 7 && n3 == -1 && strcmp(line, "second\n") == 0;
  free(line);
  struct dirent **list = 0;
  int count = scandir(".", &list, 0, alphasort);
  int found = 0;
  for (int i = 0; i < count; i++) {
    found |= strcmp(list[i]->d_name, "cxxhello-lines.txt") == 0;
    free(list[i]);
  }
  free(list);
  remove("cxxhello-lines.txt");
  check("getline and scandir", lines_ok && found);

  struct iovec parts[2] = {{"", 0}, {"", 0}};
  char *text = 0;
  check("writev, asprintf, wctype", writev(1, parts, 2) == 0 && asprintf(&text, "%d-%s", 7, "x") == 3 && strcmp(text, "7-x") == 0 &&
                                         towupper(0xe4) == 0xc4 && iswblank(' '));
  free(text);

  // Mesa's driconf matches application names with regcomp; its shader logs print to
  // open_memstream.
  regex_t re;
  regmatch_t rm[3];
  int rx = regcomp(&re, "^(nv|ra)([a-z]+)_[0-9]{2,}$", REG_EXTENDED) == 0 && re.re_nsub == 2 &&
           regexec(&re, "nvk_25", 3, rm, 0) == 0 && rm[0].rm_eo == 6 && rm[2].rm_so == 2 && rm[2].rm_eo == 3 &&
           regexec(&re, "nvk_2", 0, 0, 0) == REG_NOMATCH;
  regfree(&re);
  rx = rx && regcomp(&re, "a\\(b*\\)c\\1", REG_ICASE) == 0 && regexec(&re, "xAbbCbb", 0, 0, 0) == 0;
  regfree(&re);
  check("regcomp and regexec", rx);

  char *mem = 0;
  size_t mem_size = 0;
  FILE *ms = open_memstream(&mem, &mem_size);
  fprintf(ms, "shader %d", 42);
  fflush(ms);
  int ms_ok = mem_size == 9 && strcmp(mem, "shader 42") == 0;
  fputs(" ok", ms);
  fclose(ms);
  ms_ok = ms_ok && mem_size == 12 && strcmp(mem, "shader 42 ok") == 0;
  free(mem);
  char fixed[8] = "abc";
  FILE *fm = fmemopen(fixed, sizeof fixed, "r");
  ms_ok = ms_ok && fm && fgetc(fm) == 'a' && fgetc(fm) == 'b';
  if (fm) fclose(fm);
  check("open_memstream and fmemopen", ms_ok);

  // WebKit's FileSystemPOSIX asks how much room the volume has.
  struct statvfs vfs;
  tzset();
  check("statvfs and the time zone", statvfs(".", &vfs) == 0 && vfs.f_frsize == 4096 && vfs.f_blocks > 0 &&
                                         vfs.f_bavail <= vfs.f_blocks && strcmp(tzname[0], "UTC") == 0 && timezone == 0 && daylight == 0);

  // JavaScriptCore and libpas reserve gigabytes and touch little: anonymous mmap is
  // first-touch space, parts can be unmapped or remapped (MAP_FIXED), and
  // MADV_DONTNEED gives pages back so they read zero.
  size_t big = (size_t)1 << 30, pg = 4096;
  unsigned char *r = mmap(NULL, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  int lazy = r != MAP_FAILED && ((uintptr_t)r & (pg - 1)) == 0;
  if (lazy) {
    r[0] = 1; r[big / 2] = 2; r[big - 1] = 3;
    lazy = r[1] == 0 && r[big / 2] == 2 && r[big - 1] == 3;
    lazy = lazy && madvise(r + big / 2, pg, MADV_DONTNEED) == 0 && r[big / 2] == 0;
    lazy = lazy && munmap(r + pg, 4 * pg) == 0;
    unsigned char *f = mmap(r + 2 * pg, pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    lazy = lazy && f == r + 2 * pg && f[0] == 0 && (f[0] = 9, f[0] == 9) && r[0] == 1;
    lazy = lazy && munmap(r, big) == 0;
  }
  check("first-touch mmap (1 GiB, partial munmap, MAP_FIXED, DONTNEED)", lazy);

  // WebKit's SharedMemoryUnix: a shm object, sized with ftruncate, mapped twice.
  int shm = shm_open("/cxxhello-shm", O_RDWR | O_CREAT | O_EXCL, 0600);
  int shared = shm >= 0 && ftruncate(shm, 3 * pg) == 0;
  if (shared) {
    unsigned char *m1 = mmap(NULL, 3 * pg, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
    int again = shm_open("/cxxhello-shm", O_RDWR, 0);
    unsigned char *m2 = mmap(NULL, pg, PROT_READ | PROT_WRITE, MAP_SHARED, again, pg);
    struct stat st;
    shared = m1 != MAP_FAILED && m2 != MAP_FAILED && fstat(shm, &st) == 0 && st.st_size == (off_t)(3 * pg);
    if (shared) { m1[pg + 5] = 77; m2[6] = 88; }
    unsigned char b = 0;
    shared = shared && m2[5] == 77 && m1[pg + 6] == 88 && pread(again, &b, 1, pg + 5) == 1 && b == 77;
    int mfd = memfd_create("cxxhello", 0);
    shared = shared && mfd >= 0 && write(mfd, "abc", 3) == 3 && lseek(mfd, 0, SEEK_END) == 3;
    shared = shared && shm_unlink("/cxxhello-shm") == 0 && shm_open("/cxxhello-shm", O_RDWR, 0) < 0;
    if (m1 != MAP_FAILED) munmap(m1, 3 * pg);
    if (m2 != MAP_FAILED) munmap(m2, pg);
    close(again); close(mfd);
  }
  if (shm >= 0) close(shm);
  check("shm_open + memfd_create (two MAP_SHARED views)", shared);

  // libc++'s std::filesystem::copy_file copies with sendfile.
  int src = memfd_create("sf-in", 0), dst = memfd_create("sf-out", 0);
  off_t at = 2;
  char got[4] = {0};
  int sent = src >= 0 && dst >= 0 && write(src, "xxabcd", 6) == 6 && sendfile(dst, src, &at, 4) == 4 && at == 6 &&
             pread(dst, got, 4, 0) == 4 && memcmp(got, "abcd", 4) == 0;
  if (src >= 0) close(src);
  if (dst >= 0) close(dst);
  check("sendfile", sent);

  // libc++abi's static-init guards tell threads apart with syscall(SYS_gettid).
  pthread_t tt;
  long other = 0;
  int tids = pthread_create(&tt, NULL, tid_of_thread, &other) == 0 && pthread_join(tt, NULL) == 0;
  long mine = syscall(SYS_gettid);
  tids = tids && mine > 0 && other > 0 && mine != other && mine == gettid();
  check("gettid differs per thread", tids);
}
