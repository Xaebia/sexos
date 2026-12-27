// SPDX-License-Identifier: GPL-3.0-only
// ADVAPI32.dll for a Crossdress cell: the few registry calls DXVK and VKD3D make (they
// look for HDR and driver settings and carry on without them), answered as an empty
// registry, and AllocateLocallyUniqueId.
#define _ADVAPI32_
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static volatile LONG64 next_luid = 0x1000;

BOOL WINAPI AllocateLocallyUniqueId(PLUID luid)
{
    if (!luid) { SetLastError(ERROR_INVALID_PARAMETER); return 0; }
    LONG64 v = InterlockedIncrement64(&next_luid);
    luid->LowPart = (DWORD)v;
    luid->HighPart = (LONG)(v >> 32);
    return 1;
}
LSTATUS WINAPI RegOpenKeyExA(HKEY key, LPCSTR sub, DWORD options, REGSAM access, PHKEY out) { (void)key; (void)sub; (void)options; (void)access; if (out) *out = 0; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegOpenKeyExW(HKEY key, LPCWSTR sub, DWORD options, REGSAM access, PHKEY out) { (void)key; (void)sub; (void)options; (void)access; if (out) *out = 0; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegQueryValueExA(HKEY key, LPCSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD size) { (void)key; (void)name; (void)reserved; (void)type; (void)data; (void)size; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegQueryValueExW(HKEY key, LPCWSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD size) { (void)key; (void)name; (void)reserved; (void)type; (void)data; (void)size; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegNotifyChangeKeyValue(HKEY key, BOOL subtree, DWORD filter, HANDLE event, BOOL async) { (void)key; (void)subtree; (void)filter; (void)event; (void)async; return ERROR_INVALID_HANDLE; }
LSTATUS WINAPI RegCloseKey(HKEY key) { (void)key; return ERROR_SUCCESS; }

// Random bytes (RtlGenRandom; libsodium and C runtimes seed from it). The processor's
// own generator where it has one (RDRAND), each word mixed with the time stamp counter.
// Without RDRAND the bytes come from the time stamp counter alone, through a mixer:
// good enough to seed a game, not a key. Named weakness until the cell gets host entropy.
static unsigned long long mix(unsigned long long x)
{
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
    return x;
}
BOOLEAN WINAPI SystemFunction036(PVOID out, ULONG n)
{
    static volatile LONG64 state;
    unsigned a, b, c, d;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1), "c"(0));
    int has_rdrand = (c >> 30) & 1;
    unsigned char *p = out;
    while (n) {
        unsigned long long v = 0, lo, hi;
        if (has_rdrand) {
            unsigned char ok = 0;
            for (int tries = 0; tries < 16 && !ok; tries++) __asm__ volatile("rdrand %0; setc %1" : "=r"(v), "=qm"(ok));
        }
        __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
        v ^= mix((hi << 32 | lo) + (unsigned long long)InterlockedAdd64(&state, 0x9E3779B97F4A7C15ll));
        for (int i = 0; i < 8 && n; i++, n--) *p++ = (unsigned char)(v >> (8 * i));
    }
    return 1;
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
