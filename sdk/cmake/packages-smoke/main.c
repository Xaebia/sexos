// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Touches each WebCore sysroot package once, so every library links. Prints one line
// per library and draws a small cairo image (image surface, no fonts needed).
#include <cairo.h>
#include <expat.h>
#include <fontconfig/fontconfig.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <harfbuzz/hb-icu.h>
#include <harfbuzz/hb.h>
#include <jpeglib.h>
#include <libxml/parser.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <pixman.h>
#include <png.h>
#include <sqlite3.h>
#include <stdio.h>
#include <string.h>
#include <webp/decode.h>
#include <webp/demux.h>
#include <zlib.h>

int main(void) {
  int ok = 1;
  printf("zlib %s, libpng %s, webp %x, sqlite %s, expat %s\n", zlibVersion(), png_get_libpng_ver(NULL),
         WebPGetDecoderVersion(), sqlite3_libversion(), XML_ExpatVersion());
  struct jpeg_decompress_struct jd; struct jpeg_error_mgr je;
  jd.err = jpeg_std_error(&je); jpeg_create_decompress(&jd); jpeg_destroy_decompress(&jd);
  FT_Library ft; ok &= FT_Init_FreeType(&ft) == 0; FT_Done_FreeType(ft);
  hb_buffer_t *hb = hb_buffer_create(); hb_buffer_set_unicode_funcs(hb, hb_icu_get_unicode_funcs());
  hb_buffer_add_utf8(hb, "SexOS", -1, 0, -1); ok &= hb_buffer_get_length(hb) == 5; hb_buffer_destroy(hb);
  printf("harfbuzz %s, fontconfig %d, libxml2 %s, pixman %s, cairo %s\n", hb_version_string(),
         FcGetVersion(), xmlParserVersion, pixman_version_string(), cairo_version_string());
  xmlDocPtr doc = xmlReadMemory("<a>b</a>", 8, "x.xml", NULL, 0); ok &= doc != NULL; xmlFreeDoc(doc);
  sqlite3 *db; ok &= sqlite3_open(":memory:", &db) == SQLITE_OK; sqlite3_close(db);
  unsigned char md[32]; unsigned int n = 0;
  ok &= EVP_Digest("abc", 3, md, &n, EVP_sha256(), NULL) == 1 && n == 32 && md[0] == 0xba && md[31] == 0xad;
  WebPData none = {0}; ok &= WebPDemux(&none) == NULL; // libwebpdemux links
  cairo_surface_t *s = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 16, 16);
  cairo_t *cr = cairo_create(s); cairo_set_source_rgb(cr, 1, 0, 0); cairo_paint(cr);
  ok &= ((unsigned *)cairo_image_surface_get_data(s))[0] == 0xffff0000u;
  cairo_destroy(cr); cairo_surface_destroy(s);
  printf("[packages-smoke.%s]\n", ok ? "ok" : "fail");
  return ok ? 0 : 1;
}
