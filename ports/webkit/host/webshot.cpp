// SPDX-License-Identifier: GPL-3.0-only
// webshot: the first WebKit page on SexOS. Lays out and paints one small document with
// the real engine and says what came out, so a gate can check it without a screen:
//
//   [webshot] title=<document.title after the page's script ran>
//   [webshot] painted WxH ink=<pixels that are not white> red=<pure red pixels> sum=<checksum>
//   [webshot] click title=<title after a click on the page's button>
//   [webshot] typed title=<title after two keys typed into the page's text field>
//   [webshot] storage title=stored b 2 1 seeded=v writes=N   (local and session storage, kept through the host)
//   [webshot] database title=db 42                             (IndexedDB, the server on its own queue)
//   [webshot] video title=video 64x48 2 playing green=3072 opened=1   (a stream the host decodes: size, length, play, picture)
//   [webshot] list title=chose two ink=N                      (a drop-down list drawn by the view, picked by keyboard)
//   [webshot] told titles=N addresses=N paints=N    (what the view told its host)
//
//   webshot [WIDTH HEIGHT]
#include "sexos_web.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// A red square from CSS, text through the font stack, and a title only script can make.
static const char page[] =
    "<!doctype html><html><head><title>before</title><style>"
    "body{margin:0;background:white;font:20px sans-serif}"
    "#box{position:absolute;left:10px;top:10px;width:40px;height:30px;background:rgb(255,0,0)}"
    "p{position:absolute;left:10px;top:60px;margin:0;color:black}"
    "button{position:absolute;left:200px;top:8px;width:100px;height:30px}"
    "input{position:absolute;left:200px;top:48px;width:100px;height:24px;box-sizing:border-box}"
    "</style></head><body><div id=box></div><p id=t>Hello from WebKit on SexOS</p>"
    "<button onclick=\"document.title='clicked'\">go</button>"
    "<input oninput=\"document.title='typed '+this.value\">"
    "<script>document.title='script ' + [6,7].reduce(function(a,b){return a*b}) + ' ' + document.querySelectorAll('div').length</script>"
    "</body></html>";

extern "C" const uint8_t webshot_font[];
extern "C" const uint8_t webshot_font_end[];

static int titles, addresses, paints;

// Web Storage through the host: one origin has a value kept from "last time", and what a
// page stores must come back out through `write`.
static const char storagePage[] =
    "<!doctype html><script>localStorage.setItem('a','b');sessionStorage.setItem('s','1');"
    "document.title='stored '+localStorage.getItem('a')+' '+localStorage.length+' '+sessionStorage.length+' seeded='+localStorage.getItem('k')</script>";
// IndexedDB: a database made, a record put and read back, all through the server's queue.
static const char databasePage[] =
    "<!doctype html><title>waiting</title><script>var q=indexedDB.open('shots',1);"
    "q.onupgradeneeded=function(){q.result.createObjectStore('s')};"
    "q.onerror=function(){document.title='db failed '+q.error};"
    "q.onsuccess=function(){var t=q.result.transaction('s','readwrite');t.objectStore('s').put({n:42},'k');"
    "t.oncomplete=function(){var g=q.result.transaction('s').objectStore('s').get('k');"
    "g.onsuccess=function(){document.title='db '+g.result.n}}}</script>";
// A drop-down list: the view draws it, the keyboard picks from it.
static const char listPage[] =
    "<!doctype html><title>list</title><body style='margin:0'>"
    "<select style='position:absolute;left:10px;top:10px;width:120px;height:24px' onchange=\"document.title='chose '+this.value\">"
    "<option>one<option>two<option>three</select>";
// A stream the host "decodes": 64x48 of pure green, two seconds long. The engine must ask
// for it, tell the page its size and length, play it and paint its picture.
static const char videoPage[] =
    "<!doctype html><title>video</title><body style='margin:0'>"
    "<video id=v muted width=64 height=48 src='https://seeded.test/clip.mp4' style='display:block'></video>"
    "<script>var v=document.getElementById('v');"
    "v.onerror=function(){document.title='video failed '+(v.error&&v.error.code)};"
    "v.onloadedmetadata=function(){document.title='video '+v.videoWidth+'x'+v.videoHeight+' '+v.duration};"
    "v.onplaying=function(){document.title+=' playing'};"
    "v.onplay=function(){console.log('video play event')};"
    "setTimeout(function(){console.log('video state paused='+v.paused+' ready='+v.readyState+' net='+v.networkState+' time='+v.currentTime+' ended='+v.ended)},1500);"
    "v.play().catch(function(e){document.title+=' refused '+e.name})</script>";
static int mediaOpened, mediaPlaying, mediaClosed;
static uint64_t mediaOpen(void*, const char* url, const char*)
{
    return strstr(url, "/clip.mp4") ? ++mediaOpened : 0;
}
static void mediaClose(void*, uint64_t) { ++mediaClosed; }
static void mediaPlay(void*, uint64_t, int playing) { mediaPlaying = playing; }
static void mediaSeek(void*, uint64_t, double) { }
static void mediaVolume(void*, uint64_t, float, int) { }
static void mediaRate(void*, uint64_t, double) { }
static void mediaState(void*, uint64_t, sexos_web_media_state* out)
{
    static double played;
    if (mediaPlaying)
        played += 0.016;
    *out = { 3, 0, 0, 1, 0, 64, 48, 2.0, played < 2 ? played : 2.0, 2.0, 1 };
}
static int mediaFrame(void*, uint64_t, uint8_t* pixels, int width, int height, int stride)
{
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t* p = pixels + y * stride + x * 4;
            p[0] = 0, p[1] = 255, p[2] = 0, p[3] = 255;
        }
    }
    return 1;
}
static const uint8_t seeded[] = { 1, 0, 0, 0, 'k', 1, 0, 0, 0, 'v' };
static int storageWrites;
static size_t storageRead(void*, const char* origin, uint8_t* out, size_t capacity)
{
    if (strcmp(origin, "https://seeded.test"))
        return 0;
    if (out && capacity >= sizeof seeded)
        memcpy(out, seeded, sizeof seeded);
    return sizeof seeded;
}
static void storageWrite(void*, const char* origin, const uint8_t*, size_t length)
{
    if (!strcmp(origin, "https://seeded.test") && length > sizeof seeded)
        ++storageWrites;
}

int main(int argc, char** argv)
{
    int width = argc > 2 ? atoi(argv[1]) : 320;
    int height = argc > 2 ? atoi(argv[2]) : 120;
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096)
        return 2;

    sexos_web_initialize();
    static const sexos_web_storage_host storage = { nullptr, storageRead, storageWrite };
    sexos_web_set_storage(&storage);
    static const sexos_web_media_host media = { nullptr, mediaOpen, mediaClose, mediaPlay, mediaSeek, mediaVolume, mediaRate, mediaState, mediaFrame };
    sexos_web_set_media(&media);
    int faces = sexos_web_add_font(webshot_font, static_cast<size_t>(webshot_font_end - webshot_font));
    printf("[webshot] font faces=%d\n", faces);
    sexos_web_view* view = sexos_web_view_create(width, height);
    sexos_web_view_host host = { };
    host.title = [](void*, const char*) { ++titles; };
    host.address = [](void*, const char*) { ++addresses; };
    host.needs_paint = [](void*, int, int, int, int) { ++paints; };
    host.console = [](void*, int level, const char* message, const char*, int line) { printf("[webshot] console %d line %d: %s\n", level, line, message); };
    sexos_web_view_set_host(view, &host);
    sexos_web_view_set_focused(view, 1);
    sexos_web_view_load_html(view, page, strlen(page), "about:blank");
    for (int turn = 0; turn < 1000 && sexos_web_view_is_loading(view); ++turn)
        sexos_web_pump();
    sexos_web_pump();

    char title[128];
    sexos_web_view_title(view, title, sizeof title);
    printf("[webshot] title=%s\n", title);

    int stride = width * 4;
    uint8_t* pixels = static_cast<uint8_t*>(calloc(static_cast<size_t>(stride) * height, 1));
    if (!pixels || !sexos_web_view_paint(view, pixels, width, height, stride)) {
        printf("[webshot] paint failed\n");
        return 1;
    }
    unsigned ink = 0, red = 0;
    uint32_t sum = 2166136261u;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const uint8_t* p = pixels + static_cast<size_t>(y) * stride + x * 4;
            if (p[0] != 255 || p[1] != 255 || p[2] != 255)
                ++ink;
            if (p[0] == 0 && p[1] == 0 && p[2] == 255)
                ++red;
            for (int c = 0; c < 3; ++c)
                sum = (sum ^ p[c]) * 16777619u;
        }
    }
    printf("[webshot] painted %dx%d ink=%u red=%u sum=%08x\n", width, height, ink, red, sum);

    // The pointer and the keyboard, as the host will send them.
    sexos_web_view_mouse_move(view, 250, 22, SEXOS_WEB_BUTTON_NONE, 0);
    sexos_web_view_mouse_button(view, 250, 22, SEXOS_WEB_BUTTON_LEFT, 1, 1, 0);
    sexos_web_view_mouse_button(view, 250, 22, SEXOS_WEB_BUTTON_LEFT, 0, 1, 0);
    sexos_web_pump();
    sexos_web_view_title(view, title, sizeof title);
    printf("[webshot] click title=%s\n", title);
    bool clicked = !strcmp(title, "clicked");

    sexos_web_view_mouse_move(view, 250, 60, SEXOS_WEB_BUTTON_NONE, 0);
    sexos_web_view_mouse_button(view, 250, 60, SEXOS_WEB_BUTTON_LEFT, 1, 1, 0);
    sexos_web_view_mouse_button(view, 250, 60, SEXOS_WEB_BUTTON_LEFT, 0, 1, 0);
    sexos_web_view_key(view, 1, 'H', "h", "KeyH", "h", 0, 0);
    sexos_web_view_key(view, 0, 'H', "h", "KeyH", "", 0, 0);
    sexos_web_view_key(view, 1, 'I', "i", "KeyI", "i", 0, 0);
    sexos_web_view_key(view, 0, 'I', "i", "KeyI", "", 0, 0);
    sexos_web_pump();
    sexos_web_view_title(view, title, sizeof title);
    printf("[webshot] typed title=%s\n", title);
    bool typed = !strcmp(title, "typed hi");

    sexos_web_view_load_html(view, storagePage, strlen(storagePage), "https://seeded.test/");
    for (int turn = 0; turn < 1000 && sexos_web_view_is_loading(view); ++turn)
        sexos_web_pump();
    sexos_web_pump();
    sexos_web_view_title(view, title, sizeof title);
    printf("[webshot] storage title=%s writes=%d\n", title, storageWrites);
    bool stored = !strcmp(title, "stored b 2 1 seeded=v") && storageWrites > 0;

#if defined(SEXOS_WEB_INDEXED_DATABASE)
    sexos_web_view_load_html(view, databasePage, strlen(databasePage), "https://seeded.test/db");
    for (int turn = 0; turn < 5000; ++turn) {
        sexos_web_pump();
        sexos_web_view_title(view, title, sizeof title);
        if (!strncmp(title, "db ", 3))
            break;
        usleep(2000);
    }
    printf("[webshot] database title=%s\n", title);
    bool kept = !strcmp(title, "db 42");
#else
    (void)databasePage;
    printf("[webshot] database title=off\n");
    bool kept = true;
#endif

    sexos_web_view_load_html(view, listPage, strlen(listPage), "https://seeded.test/list");
    for (int turn = 0; turn < 1000 && sexos_web_view_is_loading(view); ++turn)
        sexos_web_pump();
    sexos_web_pump();
    sexos_web_view_paint(view, pixels, width, height, stride);
    sexos_web_view_mouse_move(view, 60, 22, SEXOS_WEB_BUTTON_NONE, 0);
    sexos_web_view_mouse_button(view, 60, 22, SEXOS_WEB_BUTTON_LEFT, 1, 1, 0);
    sexos_web_view_mouse_button(view, 60, 22, SEXOS_WEB_BUTTON_LEFT, 0, 1, 0);
    sexos_web_pump();
    // The open list is ink under the control, where the page itself is blank.
    sexos_web_view_paint(view, pixels, width, height, stride);
    unsigned listInk = 0;
    for (int y = 40; y < height; ++y) {
        for (int x = 0; x < 140; ++x) {
            const uint8_t* p = pixels + (y * width + x) * 4;
            if (p[0] != 255 || p[1] != 255 || p[2] != 255)
                ++listInk;
        }
    }
    sexos_web_view_key(view, 1, 0x28, "ArrowDown", "ArrowDown", "", 0, 0);
    sexos_web_view_key(view, 0, 0x28, "ArrowDown", "ArrowDown", "", 0, 0);
    sexos_web_view_key(view, 1, 0x0D, "Enter", "Enter", "", 0, 0);
    sexos_web_view_key(view, 0, 0x0D, "Enter", "Enter", "", 0, 0);
    sexos_web_pump();
    sexos_web_view_title(view, title, sizeof title);
    printf("[webshot] list title=%s ink=%u\n", title, listInk);
    bool chose = !strcmp(title, "chose two") && listInk > 100;

    sexos_web_view_load_html(view, videoPage, strlen(videoPage), "https://seeded.test/video");
    for (int turn = 0; turn < 3000; ++turn) {
        sexos_web_pump();
        sexos_web_view_title(view, title, sizeof title);
        if (strstr(title, "playing") || strstr(title, "failed") || strstr(title, "refused"))
            break;
        usleep(2000);
    }
    printf("[webshot] video host asked to play=%d opened=%d closed=%d\n", mediaPlaying, mediaOpened, mediaClosed);
    sexos_web_view_paint(view, pixels, width, height, stride);
    unsigned green = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const uint8_t* p = pixels + y * stride + x * 4;
            if (p[0] == 0 && p[1] == 255 && p[2] == 0)
                ++green;
        }
    }
#if defined(SEXOS_WEB_VIDEO)
    printf("[webshot] video title=%s green=%u opened=%d\n", title, green, mediaOpened);
    bool played = !strcmp(title, "video 64x48 2 playing") && green == 64 * 48 && mediaOpened == 1;
#else
    printf("[webshot] video title=off\n");
    bool played = true;
#endif
    bool controlled = true;
#if defined(SEXOS_WEB_VIDEO)
    // The engine's own controls on a paused video: their pictures are in the engine, and a
    // click on the play button (bottom left) must start the video.
    static const char controlsPage[] =
        "<!doctype html><title>controls</title><body style='margin:0'>"
        "<video id=v controls muted width=320 height=120 src='https://seeded.test/clip.mp4' style='display:block'></video>"
        "<script>var v=document.getElementById('v');v.onloadedmetadata=function(){document.title='controls ready'};"
        "v.onplay=function(){document.title='controls played'}</script>";
    sexos_web_view_load_html(view, controlsPage, strlen(controlsPage), "https://seeded.test/controls");
    for (int turn = 0; turn < 1500; ++turn) {
        sexos_web_pump();
        sexos_web_view_title(view, title, sizeof title);
        if (!strcmp(title, "controls ready"))
            break;
        usleep(2000);
    }
    sexos_web_view_mouse_move(view, 160, 60, SEXOS_WEB_BUTTON_NONE, 0);
    for (int turn = 0; turn < 200; ++turn) {
        sexos_web_pump();
        usleep(2000);
    }
    sexos_web_view_paint(view, pixels, width, height, stride);
    unsigned light = 0;
    for (int y = height - 44; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const uint8_t* p = pixels + y * stride + x * 4;
            if (p[0] > 200 && p[1] > 200 && p[2] > 200)
                ++light;
        }
    }
    int at = 0;
    for (int x = 12; x <= 72 && strcmp(title, "controls played"); x += 12) {
        sexos_web_view_mouse_move(view, x, height - 18, SEXOS_WEB_BUTTON_NONE, 0);
        sexos_web_view_mouse_button(view, x, height - 18, SEXOS_WEB_BUTTON_LEFT, 1, 1, 0);
        sexos_web_view_mouse_button(view, x, height - 18, SEXOS_WEB_BUTTON_LEFT, 0, 1, 0);
        for (int turn = 0; turn < 100; ++turn) {
            sexos_web_pump();
            usleep(2000);
        }
        sexos_web_view_title(view, title, sizeof title);
        at = x;
    }
    printf("[webshot] controls title=%s light=%u clicked_at=%d\n", title, light, at);
    controlled = !strcmp(title, "controls played");
#endif
    printf("[webshot] told titles=%d addresses=%d paints=%d\n", titles, addresses, paints);

    // The red square is 40x30 = 1200 pixels; text adds ink beyond it.
    return red == 1200 && ink > 1200 && clicked && typed && stored && kept && chose && played && controlled ? 0 : 1;
}
