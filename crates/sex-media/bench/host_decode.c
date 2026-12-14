// SPDX-License-Identifier: GPL-3.0-only
// Host bench of the bridge's video path: decode a file through sx_open/sx_next and print
// frames per second. CPUS=n stands in for the core count, so one machine can compare
// one worker with several. Run by scripts/video_decode_host_bench.sh.
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <stdint.h>
static int bench_cpus(void) { return atoi(getenv("CPUS")); }
#define av_cpu_count bench_cpus
#include "../src/bridge.c"
static int rd(void *o, uint8_t *b, int n) { size_t r = fread(b, 1, n, o); return r ? (int)r : AVERROR_EOF; }
static int64_t sk(void *o, int64_t off, int wh) {
  if (wh == AVSEEK_SIZE) { long p = ftell(o); fseek(o, 0, SEEK_END); long e = ftell(o); fseek(o, p, SEEK_SET); return e; }
  return fseek(o, off, wh & 3) ? -1 : ftell(o); }
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); struct sx_info info; int err;
  struct sx *s = sx_open(f, rd, sk, &info, &err, 0);
  if (!s) { fprintf(stderr, "open %d\n", err); return 1; }
  int w = atoi(v[2]), h = atoi(v[3]);
  uint32_t *out = malloc((size_t)w * h * 4); int16_t pcm[8192]; int frames; int64_t at; int n = 0, r;
  struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
  uint64_t sum = 0;
  while ((r = sx_next(s, out, w, h, pcm, 4096, &frames, &at)) > 0) if (r == 1) { n++; sum += out[(size_t)w*h/2+77]; }
  clock_gettime(CLOCK_MONOTONIC, &b);
  double t = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
  printf("%s %s threads=%d out=%dx%d frames=%d %.1f fps (r=%d sum=%llu)\n", v[1], info.codec, s->video.codec->thread_count, w, h, n, n / t, r, (unsigned long long)sum);
  return 0; }
