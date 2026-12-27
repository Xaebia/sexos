// SPDX-License-Identifier: GPL-3.0-only
// WINMM.dll for a Crossdress cell: the multimedia timer and one wave output device.
// What a program writes to the device goes to the host as 16-bit stereo frames (host
// call 30, op 5); the host's sound ring sets the pace. No recording, no MIDI.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
// The cell's clock already has millisecond steps.
unsigned WINAPI timeBeginPeriod(unsigned ms) { (void)ms; return 0; }
unsigned WINAPI timeEndPeriod(unsigned ms) { (void)ms; return 0; }
DWORD WINAPI timeGetTime(void) { return GetTickCount(); }
unsigned WINAPI waveInGetNumDevs(void) { return 0; }
unsigned WINAPI joyGetNumDevs(void) { return 0; }

// ---- Wave output ----
// The structures as mmsystem.h has them (not included: it declares these functions as imports).
typedef struct wave_hdr { char *data; DWORD length, recorded; DWORD_PTR user; DWORD flags, loops; struct wave_hdr *next; DWORD_PTR reserved; } wave_hdr;
#pragma pack(push, 1)
typedef struct { WORD tag, channels; DWORD rate, bytes_per_sec; WORD block, bits, extra; } wave_format;
typedef struct { WORD mid, pid; DWORD version; WCHAR name[32]; DWORD formats; WORD channels, reserved; DWORD support; } wave_caps;
#pragma pack(pop)
typedef void (CALLBACK *wave_proc)(HANDLE dev, UINT msg, DWORD_PTR instance, DWORD_PTR p1, DWORD_PTR p2);
#define HDR_DONE 1
#define HDR_PREPARED 2
#define HDR_INQUEUE 0x10
#define WOM_OPEN 0x3BB
#define WOM_CLOSE 0x3BC
#define WOM_DONE 0x3BD
#define CALLBACK_KINDS 0x70000
#define CALLBACK_FUNC 0x30000
#define CALLBACK_EVT 0x50000
#define ERR_BADDEVICEID 2
#define ERR_ALLOCATED 4
#define ERR_INVALHANDLE 5
#define ERR_INVALPARAM 11
#define ERR_BADFORMAT 32
#define ERR_STILLPLAYING 33
#define ERR_UNPREPARED 34
typedef unsigned long long (*host_call_t)(unsigned long long, unsigned long long, unsigned long long, unsigned long long);
#define HOST ((host_call_t)0x7FF7FFF00250ULL)
#define HOST_SOUND 5

// The one device. `dev.open` is also the handle a program gets (its address).
static struct {
    volatile LONG lock;
    int open, closing, paused;
    wave_format format;
    DWORD_PTR callback, instance;
    DWORD kind;
    wave_hdr *head, *tail;
    // Counts resets: the player drops the buffer it plays when this changes.
    volatile LONG generation;
    // The player is reading a program's buffer.
    volatile LONG busy;
    HANDLE wake, thread;
    unsigned long long frames;
} dev;
static void wlock(void) { while (InterlockedCompareExchange(&dev.lock, 1, 0)) YieldProcessor(); }
static void wunlock(void) { InterlockedExchange(&dev.lock, 0); }
static void notify(UINT msg, wave_hdr *h)
{
    if (dev.kind == CALLBACK_FUNC && dev.callback) ((wave_proc)dev.callback)((HANDLE)&dev.open, msg, dev.instance, (DWORD_PTR)h, 0);
    else if (dev.kind == CALLBACK_EVT && dev.callback) SetEvent((HANDLE)dev.callback);
}
static int format_ok(const wave_format *f)
{
    if (!f || f->channels < 1 || f->channels > 2 || f->rate < 4000 || f->rate > 192000) return 0;
    if (f->tag == 1) return f->bits == 8 || f->bits == 16 || f->bits == 32; // PCM
    return f->tag == 3 && f->bits == 32;                                     // IEEE float
}
// One sample of the program's format as a signed 16-bit value.
static short sample(const unsigned char *p, const wave_format *f)
{
    if (f->tag == 3) { float v = *(const float *)p; return v >= 1.0f ? 32767 : v <= -1.0f ? -32768 : (short)(v * 32767.0f); }
    if (f->bits == 8) return (short)((p[0] - 128) << 8);
    if (f->bits == 16) return *(const short *)p;
    return (short)(*(const int *)p >> 16);
}
#define CHUNK 1024
static short chunk[CHUNK * 2];
// Plays the queue's first buffer, then says it is done; sleeps while there is none.
static DWORD WINAPI player(void *unused)
{
    (void)unused;
    while (!dev.closing) {
        wlock();
        wave_hdr *h = dev.paused ? 0 : dev.head;
        LONG generation = dev.generation;
        wunlock();
        if (!h) { WaitForSingleObject(dev.wake, 20); continue; }
        unsigned bytes = dev.format.bits / 8, frame = bytes * dev.format.channels;
        unsigned total = frame ? h->length / frame : 0, at = 0;
        while (at < total && !dev.closing && generation == dev.generation) {
            unsigned n = total - at < CHUNK ? total - at : CHUNK;
            InterlockedExchange(&dev.busy, 1);
            if (generation == dev.generation) {
                const unsigned char *p = (const unsigned char *)h->data + (unsigned long long)at * frame;
                for (unsigned i = 0; i < n; i++, p += frame) {
                    chunk[2 * i] = sample(p, &dev.format);
                    chunk[2 * i + 1] = dev.format.channels == 2 ? sample(p + bytes, &dev.format) : chunk[2 * i];
                }
            } else n = 0;
            InterlockedExchange(&dev.busy, 0);
            // The host takes what its ring has room for.
            for (unsigned sent = 0; sent < n && !dev.closing && generation == dev.generation; ) {
                unsigned took = (unsigned)HOST(HOST_SOUND, (unsigned long long)(chunk + 2 * sent), n - sent, dev.format.rate);
                if (!took) Sleep(2);
                sent += took;
                dev.frames += took;
            }
            at += n;
        }
        int done = 0;
        wlock();
        if (generation == dev.generation && dev.head == h) {
            dev.head = h->next;
            if (!dev.head) dev.tail = 0;
            h->flags = (h->flags & ~HDR_INQUEUE) | HDR_DONE;
            done = 1;
        }
        wunlock();
        if (done) notify(WOM_DONE, h);
    }
    return 0;
}
unsigned WINAPI waveOutGetNumDevs(void) { return 1; }
unsigned WINAPI waveOutGetDevCapsW(UINT_PTR id, wave_caps *caps, UINT size)
{
    if (id != 0 && id != (UINT)-1 && id != (UINT_PTR)-1) return ERR_BADDEVICEID;
    if (!caps || size < sizeof *caps) return ERR_INVALPARAM;
    wave_caps c = { 1, 1, 0x0100, L"Crossdress sound", 0xFFF, 2, 0, 0 }; // every classic rate and width
    *caps = c;
    return 0;
}
unsigned WINAPI waveOutOpen(HANDLE *out, UINT id, const wave_format *format, DWORD_PTR callback, DWORD_PTR instance, DWORD flags)
{
    if (id != 0 && id != (UINT)-1) return ERR_BADDEVICEID;
    if (!format_ok(format)) return ERR_BADFORMAT;
    if (flags & 1) return 0; // WAVE_FORMAT_QUERY
    if (!out) return ERR_INVALPARAM;
    wlock();
    int taken = dev.open;
    if (!taken) dev.open = 1;
    wunlock();
    if (taken) return ERR_ALLOCATED;
    dev.format = *format;
    dev.callback = callback; dev.instance = instance; dev.kind = flags & CALLBACK_KINDS;
    dev.head = dev.tail = 0; dev.closing = dev.paused = 0; dev.frames = 0;
    dev.wake = CreateEventW(0, 0, 0, 0);
    dev.thread = CreateThread(0, 0, player, 0, 0, 0);
    if (!dev.wake || !dev.thread) { dev.open = 0; return 7; } // MMSYSERR_NOMEM
    *out = (HANDLE)&dev.open;
    notify(WOM_OPEN, 0);
    return 0;
}
static int is_dev(HANDLE h) { return h == (HANDLE)&dev.open && dev.open; }
unsigned WINAPI waveOutPrepareHeader(HANDLE h, wave_hdr *hdr, UINT size)
{
    if (!is_dev(h)) return ERR_INVALHANDLE;
    if (!hdr || size < sizeof *hdr) return ERR_INVALPARAM;
    hdr->flags = (hdr->flags | HDR_PREPARED) & ~(HDR_DONE | HDR_INQUEUE);
    return 0;
}
unsigned WINAPI waveOutUnprepareHeader(HANDLE h, wave_hdr *hdr, UINT size)
{
    if (!is_dev(h)) return ERR_INVALHANDLE;
    if (!hdr || size < sizeof *hdr) return ERR_INVALPARAM;
    if (hdr->flags & HDR_INQUEUE) return ERR_STILLPLAYING;
    hdr->flags &= ~HDR_PREPARED;
    return 0;
}
unsigned WINAPI waveOutWrite(HANDLE h, wave_hdr *hdr, UINT size)
{
    if (!is_dev(h)) return ERR_INVALHANDLE;
    if (!hdr || size < sizeof *hdr) return ERR_INVALPARAM;
    if (!(hdr->flags & HDR_PREPARED)) return ERR_UNPREPARED;
    if (hdr->flags & HDR_INQUEUE) return ERR_STILLPLAYING;
    hdr->flags = (hdr->flags | HDR_INQUEUE) & ~HDR_DONE;
    hdr->next = 0;
    wlock();
    if (dev.tail) dev.tail->next = hdr; else dev.head = hdr;
    dev.tail = hdr;
    wunlock();
    SetEvent(dev.wake);
    return 0;
}
// Every queued buffer comes back as done, the one being played too.
unsigned WINAPI waveOutReset(HANDLE h)
{
    if (!is_dev(h)) return ERR_INVALHANDLE;
    wlock();
    InterlockedIncrement(&dev.generation);
    wave_hdr *list = dev.head;
    dev.head = dev.tail = 0;
    dev.paused = 0;
    wunlock();
    while (dev.busy) Sleep(0);
    while (list) {
        wave_hdr *next = list->next;
        list->flags = (list->flags & ~HDR_INQUEUE) | HDR_DONE;
        notify(WOM_DONE, list);
        list = next;
    }
    return 0;
}
unsigned WINAPI waveOutPause(HANDLE h) { if (!is_dev(h)) return ERR_INVALHANDLE; dev.paused = 1; return 0; }
unsigned WINAPI waveOutRestart(HANDLE h) { if (!is_dev(h)) return ERR_INVALHANDLE; dev.paused = 0; SetEvent(dev.wake); return 0; }
unsigned WINAPI waveOutClose(HANDLE h)
{
    if (!is_dev(h)) return ERR_INVALHANDLE;
    if (dev.head) return ERR_STILLPLAYING;
    dev.closing = 1;
    SetEvent(dev.wake);
    WaitForSingleObject(dev.thread, 2000);
    CloseHandle(dev.thread);
    CloseHandle(dev.wake);
    notify(WOM_CLOSE, 0);
    dev.open = 0;
    return 0;
}
unsigned WINAPI waveOutGetID(HANDLE h, UINT *id) { if (!is_dev(h)) return ERR_INVALHANDLE; if (id) *id = 0; return 0; }
unsigned WINAPI waveOutSetVolume(HANDLE h, DWORD volume) { (void)h; (void)volume; return 0; }
unsigned WINAPI waveOutGetVolume(HANDLE h, DWORD *volume) { (void)h; if (volume) *volume = 0xFFFFFFFF; return 0; }
