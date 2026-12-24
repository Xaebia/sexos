// SPDX-License-Identifier: GPL-3.0-only
// Threads test program: a 64-bit Windows console program on Wine's KERNEL32 in a
// Crossdress cell that starts threads and uses what Direct3D layers and games use to
// coordinate them: critical sections, events, semaphores, mutexes, SRW locks with
// condition variables, thread-local storage, Sleep, and waits with timeouts. No C
// runtime; documented KERNEL32 only, so it runs on Windows.
typedef void *HANDLE;
typedef int BOOL;
typedef unsigned long DWORD;
typedef unsigned long long SIZE_T;
typedef struct { void *a, *b, *c, *d, *e, *f; } CRITICAL_SECTION;
typedef struct { void *p; } SRWLOCK, CONDITION_VARIABLE;
typedef DWORD (__stdcall *THREAD_START)(void *);
__declspec(dllimport) HANDLE __stdcall GetStdHandle(DWORD);
__declspec(dllimport) BOOL __stdcall WriteFile(HANDLE, const void *, DWORD, DWORD *, void *);
__declspec(dllimport) void __stdcall ExitProcess(unsigned);
__declspec(dllimport) int __stdcall lstrlenA(const char *);
__declspec(dllimport) HANDLE __stdcall CreateThread(void *, SIZE_T, THREAD_START, void *, DWORD, DWORD *);
__declspec(dllimport) DWORD __stdcall WaitForSingleObject(HANDLE, DWORD);
__declspec(dllimport) DWORD __stdcall WaitForMultipleObjects(DWORD, const HANDLE *, BOOL, DWORD);
__declspec(dllimport) BOOL __stdcall GetExitCodeThread(HANDLE, DWORD *);
__declspec(dllimport) BOOL __stdcall CloseHandle(HANDLE);
__declspec(dllimport) DWORD __stdcall GetCurrentThreadId(void);
__declspec(dllimport) void __stdcall Sleep(DWORD);
__declspec(dllimport) DWORD __stdcall GetTickCount(void);
__declspec(dllimport) void __stdcall InitializeCriticalSection(CRITICAL_SECTION *);
__declspec(dllimport) void __stdcall EnterCriticalSection(CRITICAL_SECTION *);
__declspec(dllimport) void __stdcall LeaveCriticalSection(CRITICAL_SECTION *);
__declspec(dllimport) HANDLE __stdcall CreateEventA(void *, BOOL, BOOL, const char *);
__declspec(dllimport) BOOL __stdcall SetEvent(HANDLE);
__declspec(dllimport) BOOL __stdcall ResetEvent(HANDLE);
__declspec(dllimport) HANDLE __stdcall CreateSemaphoreA(void *, long, long, const char *);
__declspec(dllimport) BOOL __stdcall ReleaseSemaphore(HANDLE, long, long *);
__declspec(dllimport) HANDLE __stdcall CreateMutexA(void *, BOOL, const char *);
__declspec(dllimport) BOOL __stdcall ReleaseMutex(HANDLE);
__declspec(dllimport) void __stdcall AcquireSRWLockExclusive(SRWLOCK *);
__declspec(dllimport) void __stdcall ReleaseSRWLockExclusive(SRWLOCK *);
__declspec(dllimport) BOOL __stdcall SleepConditionVariableSRW(CONDITION_VARIABLE *, SRWLOCK *, DWORD, DWORD);
__declspec(dllimport) void __stdcall WakeConditionVariable(CONDITION_VARIABLE *);
__declspec(dllimport) void __stdcall WakeAllConditionVariable(CONDITION_VARIABLE *);
__declspec(dllimport) DWORD __stdcall TlsAlloc(void);
__declspec(dllimport) BOOL __stdcall TlsSetValue(DWORD, void *);
__declspec(dllimport) void *__stdcall TlsGetValue(DWORD);
__declspec(dllimport) DWORD __stdcall ResumeThread(HANDLE);

#define INFINITE 0xFFFFFFFFu
#define WAIT_TIMEOUT 258u
#define CREATE_SUSPENDED 4u
#define WORKERS 6
#define ROUNDS 150

int _fltused = 1;
static HANDLE out;
static int failures;
static CRITICAL_SECTION print_lock;
static void put(const char *s) { DWORD n; WriteFile(out, s, (DWORD)lstrlenA(s), &n, 0); }
static void check(int ok, const char *what)
{
    EnterCriticalSection(&print_lock);
    put(ok ? "ok   " : "FAIL "); put(what); put("\n");
    if (!ok) failures++;
    LeaveCriticalSection(&print_lock);
}

static CRITICAL_SECTION lock;
static volatile long long counter;
static DWORD tls;
static HANDLE go, sem, mutex;
static volatile long in_mutex, mutex_clash, ids_differ = 1;
static volatile DWORD ids[WORKERS];

// Each worker: waits for the start event, counts under the critical section (yielding
// in the middle so another thread meets the lock), keeps a float in a register the
// calling convention preserves, and checks its thread-local slot is its own.
static DWORD __stdcall worker(void *arg)
{
    SIZE_T n = (SIZE_T)arg;
    ids[n] = GetCurrentThreadId();
    TlsSetValue(tls, (void *)(n + 100));
    WaitForSingleObject(go, INFINITE);
    volatile double mine = 1.5 * (double)(n + 1), sum = 0;
    for (int i = 0; i < ROUNDS; i++) {
        EnterCriticalSection(&lock);
        long long c = counter;
        if (i % 97 == 0) Sleep(0);
        counter = c + 1;
        LeaveCriticalSection(&lock);
        sum += mine;
        if (i % 251 == 0) Sleep(1);
        WaitForSingleObject(mutex, INFINITE);
        if (in_mutex++) mutex_clash = 1;
        if (i % 199 == 0) Sleep(0);
        in_mutex--;
        ReleaseMutex(mutex);
    }
    int ok = sum == mine * ROUNDS && TlsGetValue(tls) == (void *)(n + 100);
    ReleaseSemaphore(sem, 1, 0);
    return ok ? 0x1000 + (DWORD)n : 0xBAD;
}

static SRWLOCK q_lock;
static CONDITION_VARIABLE q_ready, q_space;
static int queue[4], q_len;
static volatile long long consumed_sum;
static volatile int produced_done;

static DWORD __stdcall consumer(void *arg)
{
    (void)arg;
    for (;;) {
        AcquireSRWLockExclusive(&q_lock);
        while (q_len == 0 && !produced_done) SleepConditionVariableSRW(&q_ready, &q_lock, INFINITE, 0);
        if (q_len == 0) { ReleaseSRWLockExclusive(&q_lock); return 7; }
        int v = queue[--q_len];
        WakeConditionVariable(&q_space);
        ReleaseSRWLockExclusive(&q_lock);
        consumed_sum += v;
    }
}

static DWORD __stdcall sleeper(void *arg) { Sleep((DWORD)(SIZE_T)arg); return 42; }

void start(void)
{
    out = GetStdHandle((DWORD)-11);
    InitializeCriticalSection(&print_lock);
    InitializeCriticalSection(&lock);
    put("crossdress: hello from a program with threads\n");
    tls = TlsAlloc();
    TlsSetValue(tls, (void *)1);
    go = CreateEventA(0, 1, 0, 0);
    sem = CreateSemaphoreA(0, 0, WORKERS, 0);
    mutex = CreateMutexA(0, 0, 0);
    check(go && sem && mutex, "event, semaphore and mutex are created");

    HANDLE t[WORKERS];
    DWORD tid[WORKERS];
    int made = 1;
    for (SIZE_T i = 0; i < WORKERS; i++) { t[i] = CreateThread(0, 0, worker, (void *)i, 0, &tid[i]); made &= t[i] != 0; }
    check(made, "CreateThread starts six threads");
    check(WaitForSingleObject(sem, 20) == WAIT_TIMEOUT, "a wait times out while the workers wait for the start event");
    SetEvent(go);
    check(WaitForMultipleObjects(WORKERS, t, 1, 60000) == 0, "WaitForMultipleObjects(all) sees every thread end");
    check(counter == (long long)WORKERS * ROUNDS, "the critical section kept the shared counter exact");
    check(!mutex_clash, "the mutex let one thread in at a time");
    int codes = 1;
    for (int i = 0; i < WORKERS; i++) {
        DWORD code = 0;
        codes &= GetExitCodeThread(t[i], &code) && code == 0x1000 + (DWORD)i;
        codes &= ids[i] == tid[i] && ids[i] != GetCurrentThreadId();
        for (int j = 0; j < i; j++) if (ids[i] == ids[j]) ids_differ = 0;
        CloseHandle(t[i]);
    }
    check(codes, "exit codes, thread ids, floating-point registers and thread-local slots are each thread's own");
    check(ids_differ, "every thread has its own id");
    check(TlsGetValue(tls) == (void *)1, "the first thread's thread-local slot is untouched");
    int sems = 1;
    for (int i = 0; i < WORKERS; i++) sems &= WaitForSingleObject(sem, 0) == 0;
    check(sems && WaitForSingleObject(sem, 0) == WAIT_TIMEOUT, "the semaphore counted six releases");

    // A queue with a lock and two condition variables: two consumers, this thread produces.
    HANDLE c[2] = { CreateThread(0, 0, consumer, 0, 0, 0), CreateThread(0, 0, consumer, 0, 0, 0) };
    long long want = 0;
    for (int v = 1; v <= 500; v++) {
        AcquireSRWLockExclusive(&q_lock);
        while (q_len == 4) SleepConditionVariableSRW(&q_space, &q_lock, INFINITE, 0);
        queue[q_len++] = v;
        want += v;
        WakeConditionVariable(&q_ready);
        ReleaseSRWLockExclusive(&q_lock);
    }
    AcquireSRWLockExclusive(&q_lock);
    produced_done = 1;
    WakeAllConditionVariable(&q_ready);
    ReleaseSRWLockExclusive(&q_lock);
    check(WaitForMultipleObjects(2, c, 1, 60000) == 0 && consumed_sum == want, "condition variables carried 500 items to two consumers");

    // Any-of wait: the short sleeper ends first; a suspended thread runs only once resumed.
    HANDLE s[2] = { CreateThread(0, 0, sleeper, (void *)400, 0, 0), CreateThread(0, 0, sleeper, (void *)30, 0, 0) };
    DWORD t0 = GetTickCount();
    DWORD first = WaitForMultipleObjects(2, s, 0, 60000);
    check(first == 1 && GetTickCount() - t0 < 350, "WaitForMultipleObjects(any) returns the thread that ended first");
    check(WaitForSingleObject(s[0], 60000) == 0, "the longer sleep ends too");
    HANDLE held = CreateThread(0, 0, sleeper, (void *)1, CREATE_SUSPENDED, 0);
    check(WaitForSingleObject(held, 50) == WAIT_TIMEOUT, "a thread created suspended does not run");
    ResumeThread(held);
    DWORD code = 0;
    check(WaitForSingleObject(held, 60000) == 0 && GetExitCodeThread(held, &code) && code == 42, "and runs when resumed");

    put(failures ? "crossdress: thread checks FAILED\n" : "crossdress: thread checks passed\n");
    ExitProcess(failures ? 1 : 0);
}
