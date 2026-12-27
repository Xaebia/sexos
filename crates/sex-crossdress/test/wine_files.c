// SPDX-License-Identifier: GPL-3.0-only
// wine_files.exe: file access as a game uses it, on Wine's kernel32 in a cell. Reads a
// file whole and in pieces, seeks, asks sizes and attributes, lists a folder with and
// without a pattern, makes a folder and a save file, writes, reads back, deletes, and
// maps a data file into memory. The host test put the files there. No C runtime.
typedef void *HANDLE;
typedef unsigned DWORD;
typedef int BOOL;
typedef unsigned short WCHAR;
typedef unsigned long long SIZE_T;
typedef long long LONGLONG;
typedef struct { DWORD attr; DWORD t[6]; DWORD size_high, size_low, r0, r1; WCHAR name[260]; WCHAR alt[14]; } FIND_DATA;
#define INVALID_HANDLE ((HANDLE)(long long)-1)
#define GENERIC_READ 0x80000000u
#define GENERIC_WRITE 0x40000000u
#define OPEN_EXISTING 3
#define CREATE_ALWAYS 2
#define CREATE_NEW 1
__declspec(dllimport) HANDLE __stdcall GetStdHandle(DWORD);
__declspec(dllimport) BOOL __stdcall WriteFile(HANDLE, const void *, DWORD, DWORD *, void *);
__declspec(dllimport) BOOL __stdcall ReadFile(HANDLE, void *, DWORD, DWORD *, void *);
__declspec(dllimport) __declspec(noreturn) void __stdcall ExitProcess(unsigned);
__declspec(dllimport) HANDLE __stdcall CreateFileW(const WCHAR *, DWORD, DWORD, void *, DWORD, DWORD, HANDLE);
__declspec(dllimport) BOOL __stdcall CloseHandle(HANDLE);
__declspec(dllimport) BOOL __stdcall GetFileSizeEx(HANDLE, LONGLONG *);
__declspec(dllimport) BOOL __stdcall SetFilePointerEx(HANDLE, LONGLONG, LONGLONG *, DWORD);
__declspec(dllimport) DWORD __stdcall GetFileAttributesW(const WCHAR *);
__declspec(dllimport) HANDLE __stdcall FindFirstFileW(const WCHAR *, FIND_DATA *);
__declspec(dllimport) BOOL __stdcall FindNextFileW(HANDLE, FIND_DATA *);
__declspec(dllimport) BOOL __stdcall FindClose(HANDLE);
__declspec(dllimport) BOOL __stdcall CreateDirectoryW(const WCHAR *, void *);
__declspec(dllimport) BOOL __stdcall DeleteFileW(const WCHAR *);
__declspec(dllimport) HANDLE __stdcall CreateFileMappingW(HANDLE, void *, DWORD, DWORD, DWORD, const WCHAR *);
__declspec(dllimport) void *__stdcall MapViewOfFile(HANDLE, DWORD, DWORD, DWORD, SIZE_T);
__declspec(dllimport) BOOL __stdcall UnmapViewOfFile(const void *);
__declspec(dllimport) DWORD __stdcall GetLastError(void);

static HANDLE out;
static int failed;
static void say(const char *s) { DWORD n = 0, w; while (s[n]) n++; WriteFile(out, s, n, &w, 0); }
static void check(int ok, const char *what) { say(ok ? "ok   " : "FAIL "); say(what); say("\n"); if (!ok) failed = 1; }
static int same(const char *a, const char *b, unsigned n) { for (unsigned i = 0; i < n; i++) if (a[i] != b[i]) return 0; return 1; }
static int name_is(const WCHAR *w, const char *s) { unsigned i = 0; for (; s[i]; i++) if (w[i] != (WCHAR)s[i]) return 0; return w[i] == 0; }

// Counts the entries of a listing; `seen` gets one bit per name looked for.
static int list(const WCHAR *pattern, const char *const *names, unsigned *seen, unsigned *dirs)
{
    FIND_DATA fd;
    int n = 0;
    *seen = 0; *dirs = 0;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h == INVALID_HANDLE) return -1;
    do {
        if (name_is(fd.name, ".") || name_is(fd.name, "..")) continue;
        n++;
        if (fd.attr & 0x10) (*dirs)++;
        for (unsigned i = 0; names[i]; i++) if (name_is(fd.name, names[i])) *seen |= 1u << i;
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return n;
}

void start(void)
{
    out = GetStdHandle((DWORD)-11);
    say("crossdress: hello from a program that reads files\n");
    static char buf[70000];
    DWORD got = 0;
    LONGLONG size = 0, at = 0;

    HANDLE h = CreateFileW(L"C:\\game\\data\\hello.txt", GENERIC_READ, 1, 0, OPEN_EXISTING, 0, 0);
    check(h != INVALID_HANDLE, "a file opens for reading");
    check(GetFileSizeEx(h, &size) && size == 12, "its size is right");
    check(ReadFile(h, buf, 100, &got, 0) && got == 12 && same(buf, "hello, cell\n", 12), "a read returns the whole short file");
    check(ReadFile(h, buf, 100, &got, 0) && got == 0, "a read at the end returns nothing");
    check(SetFilePointerEx(h, 7, &at, 0) && at == 7 && ReadFile(h, buf, 4, &got, 0) && got == 4 && same(buf, "cell", 4), "a seek moves the next read");
    CloseHandle(h);

    h = CreateFileW(L"c:/GAME/Data/B.BIN", GENERIC_READ, 1, 0, OPEN_EXISTING, 0, 0);
    int pieces = h != INVALID_HANDLE, total = 0;
    while (pieces && ReadFile(h, buf + total, 4096, &got, 0) && got) total += (int)got;
    for (int i = 0; i < 65536 && pieces; i++) pieces &= (unsigned char)buf[i] == (unsigned char)(i * 7 + (i >> 8));
    check(pieces && total == 65536, "a larger file reads in pieces, whatever the case of its path");
    check(SetFilePointerEx(h, -16, &at, 2) && at == 65520, "a seek from the end lands where it should");
    CloseHandle(h);

    check(GetFileAttributesW(L"C:\\game\\data") == 0x10, "a folder has the folder attribute");
    check(GetFileAttributesW(L"C:\\game\\data\\hello.txt") != 0xFFFFFFFFu && !(GetFileAttributesW(L"C:\\game\\data\\hello.txt") & 0x10), "a file does not");
    check(GetFileAttributesW(L"C:\\game\\data\\nothing.txt") == 0xFFFFFFFFu && GetLastError() == 2, "a missing file is reported missing");
    check(CreateFileW(L"C:\\game\\nowhere\\x.txt", GENERIC_READ, 1, 0, OPEN_EXISTING, 0, 0) == INVALID_HANDLE && GetLastError() == 3, "a missing folder is reported as a missing path");

    static const char *const names[] = { "hello.txt", "b.bin", "maps", 0 };
    unsigned seen, dirs;
    check(list(L"C:\\game\\data\\*", names, &seen, &dirs) == 3 && seen == 7 && dirs == 1, "a folder lists its two files and one folder");
    check(list(L"C:\\game\\data\\*.txt", names, &seen, &dirs) == 1 && seen == 1, "a pattern picks the matching file");
    check(list(L"C:\\game\\data\\*.sav", names, &seen, &dirs) == -1 && GetLastError() == 2, "a pattern that matches nothing finds no file");
    static const char *const maps[] = { "one.map", "two.map", 0 };
    check(list(L"C:\\game\\data\\maps\\*.map", maps, &seen, &dirs) == 2 && seen == 3, "a folder inside lists its files");

    check(CreateDirectoryW(L"C:\\game\\saves", 0), "a folder is made");
    check(!CreateDirectoryW(L"C:\\game\\saves", 0) && GetLastError() == 183, "making it again says it exists");
    h = CreateFileW(L"C:\\game\\saves\\slot1.sav", GENERIC_READ | GENERIC_WRITE, 0, 0, CREATE_NEW, 0x80, 0);
    check(h != INVALID_HANDLE, "a save file is created");
    check(WriteFile(h, "level=3\n", 8, &got, 0) && got == 8 && WriteFile(h, "lives=2\n", 8, &got, 0) && got == 8, "it takes two writes");
    check(SetFilePointerEx(h, 6, 0, 0) && WriteFile(h, "7", 1, &got, 0) && SetFilePointerEx(h, 0, 0, 0)
        && ReadFile(h, buf, 64, &got, 0) && got == 16 && same(buf, "level=7\nlives=2\n", 16), "a write in the middle and a read back agree");
    CloseHandle(h);
    check(CreateFileW(L"C:\\game\\saves\\slot1.sav", GENERIC_WRITE, 0, 0, CREATE_NEW, 0x80, 0) == INVALID_HANDLE && GetLastError() == 80, "creating it anew says it exists");
    h = CreateFileW(L"C:\\game\\saves\\temp.tmp", GENERIC_WRITE, 0, 0, CREATE_ALWAYS, 0x80, 0);
    WriteFile(h, "x", 1, &got, 0);
    CloseHandle(h);
    check(DeleteFileW(L"C:\\game\\saves\\temp.tmp") && GetFileAttributesW(L"C:\\game\\saves\\temp.tmp") == 0xFFFFFFFFu, "a file is deleted");
    static const char *const saves[] = { "slot1.sav", 0 };
    check(list(L"C:\\game\\saves\\*", saves, &seen, &dirs) == 1 && seen == 1, "the save folder lists the one save");

    h = CreateFileW(L"C:\\game\\data\\b.bin", GENERIC_READ, 1, 0, OPEN_EXISTING, 0, 0);
    HANDLE m = CreateFileMappingW(h, 0, 2 /* PAGE_READONLY */, 0, 0, 0);
    const unsigned char *view = m ? MapViewOfFile(m, 4 /* FILE_MAP_READ */, 0, 0, 0) : 0;
    int mapped = view != 0;
    for (int i = 0; i < 65536 && mapped; i += 257) mapped &= view[i] == (unsigned char)(i * 7 + (i >> 8));
    check(mapped, "a data file maps into memory with its content");
    if (view) UnmapViewOfFile(view);
    CloseHandle(m); CloseHandle(h);

    say(failed ? "crossdress: file checks FAILED\n" : "crossdress: file checks passed\n");
    ExitProcess((unsigned)failed);
}
