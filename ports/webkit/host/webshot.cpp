// SPDX-License-Identifier: GPL-3.0-only
// webshot: the first WebKit page on SexOS. Lays out and paints one small document with
// the real engine and says what came out, so a gate can check it without a screen:
//
//   [webshot] title=<document.title after the page's script ran>
//   [webshot] painted WxH ink=<pixels that are not white> red=<pure red pixels> sum=<checksum>
//
//   webshot [WIDTH HEIGHT]
#include "sexos_web.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// A red square from CSS, text through the font stack, and a title only script can make.
static const char page[] =
    "<!doctype html><html><head><title>before</title><style>"
    "body{margin:0;background:white;font:20px sans-serif}"
    "#box{position:absolute;left:10px;top:10px;width:40px;height:30px;background:rgb(255,0,0)}"
    "p{position:absolute;left:10px;top:60px;margin:0;color:black}"
    "</style></head><body><div id=box></div><p id=t>Hello from WebKit on SexOS</p>"
    "<script>document.title='script ' + [6,7].reduce(function(a,b){return a*b}) + ' ' + document.querySelectorAll('div').length</script>"
    "</body></html>";

extern "C" const uint8_t webshot_font[];
extern "C" const uint8_t webshot_font_end[];

int main(int argc, char** argv)
{
    int width = argc > 2 ? atoi(argv[1]) : 320;
    int height = argc > 2 ? atoi(argv[2]) : 120;
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096)
        return 2;

    sexos_web_initialize();
    int faces = sexos_web_add_font(webshot_font, static_cast<size_t>(webshot_font_end - webshot_font));
    printf("[webshot] font faces=%d\n", faces);
    sexos_web_view* view = sexos_web_view_create(width, height);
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
    // The red square is 40x30 = 1200 pixels; text adds ink beyond it.
    return red == 1200 && ink > 1200 ? 0 : 1;
}
