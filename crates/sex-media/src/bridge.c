// SPDX-License-Identifier: GPL-3.0-only
// sex-media's bridge to FFmpeg: open a stream through callbacks, decode its video and its
// sound, scale each picture into the caller's 0x00RRGGBB pixels and turn sound into
// 48 kHz stereo i16 frames. Rust sees only these calls and plain structs, never
// FFmpeg's own structures.
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
#include <libswresample/swresample.h>
#include <libavutil/imgutils.h>
#include <libavutil/channel_layout.h>
#include <libavutil/cpu.h>
#include <libavutil/opt.h>
#include <string.h>

typedef int (*sx_read_fn)(void *opaque, uint8_t *buf, int size);
typedef int64_t (*sx_seek_fn)(void *opaque, int64_t offset, int whence);
// Whether `len` bytes from `pos` have arrived (a download still coming in).
typedef int (*sx_have_fn)(void *opaque, int64_t pos, int64_t len);

// Streams whose next sample is checked before a read (`sample_here`).
#define SX_TRACKED 8
// Bytes past the last indexed sample that must be here before the demuxer reads on
// into the next MP4 fragment (its moof and the start of its mdat).
#define SX_FRAGMENT_GUARD (256 * 1024)

struct sx_info {
    int width, height;          // 0 when there is no picture
    int fps_num, fps_den;
    int64_t duration_ms;
    char codec[16];
    int sample_rate, channels;  // 0 when there is no sound
    char audio_codec[16];
    char format[16];
};

struct decoder {
    AVCodecContext *codec;
    int stream;
    int done;                   // the decoder has given its last frame
};

struct sx {
    AVFormatContext *format;
    AVIOContext *io;
    struct decoder video, audio;
    AVPacket *packet;
    AVFrame *frame;
    AVFrame *scale_dst;         // reusable wrapper for threaded sws_scale_frame (zero per-frame alloc)
    struct SwsContext *scale;
    SwrContext *resample;
    int draining;
    // The resampler's tail has been given out at the end.
    int flushed;
    int absolute;               // times are the stream's own (Media Source), not from its start
    // A download (not Media Source) may still be arriving. FFmpeg's MP4 reader takes a
    // sample off its list before reading it, and a read that runs into missing bytes
    // drops that sample for good (or hands on a cut-short packet): a lost reference
    // frame smears the picture until the next key frame. So before each read the
    // next sample of every stream must be here whole (`have`).
    sx_have_fn have;
    void *opaque;
    sx_read_fn rd;
    sx_seek_fn sk;
    int read_failed;                // reads that found their bytes missing
    // Where each stream's last packet started: -1 unknown, -2 the next is its first.
    int64_t last_pos[SX_TRACKED];
    int lost;                       // packets cut short or lost anyway (logged by the caller)
    int scale_w, scale_h, scale_from_w, scale_from_h, scale_fmt;
};

void sx_close(struct sx *s);

// The caller's read, counting the reads that found their bytes not here yet.
static int counted_read(void *opaque, uint8_t *buf, int size) {
    struct sx *s = opaque;
    int r = s->rd(s->opaque, buf, size);
    if (r < 0 && r != AVERROR_EOF) s->read_failed++;
    return r;
}

static int64_t passed_seek(void *opaque, int64_t offset, int whence) {
    struct sx *s = opaque;
    return s->sk(s->opaque, offset, whence);
}

// How many cores a video decoder gets. Sound always decodes on the caller's core.
// Small pictures keep one thread too: every hand-off between workers is a sleep and a
// wake in the kernel, and played in the browser a pool sized to the cores starved the
// sound (the YouTube-shaped MSE gate heard gaps). Up to 1080p30, AV1, VP9 and HEVC
// decode faster than real time on one core. Above that the work per frame is large
// enough that the hand-offs cost little, and one core cannot keep up: 4K60 is eight
// times the pixels per second of 1080p30. The decoder then gets about one and a half
// workers per 1080p30 of work, never every core: one stays for sound and the window.
static int video_threads(const AVStream *st) {
    int64_t w = st->codecpar->width, h = st->codecpar->height;
    AVRational rate = st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
    // A Media Source stream is not probed, so its rate is often unknown: assume 60
    // from 1440p up (YouTube's high rates), 30 below.
    int64_t fps = rate.num > 0 && rate.den > 0 ? (rate.num + rate.den - 1) / rate.den : (h >= 1440 ? 60 : 30);
    if (fps > 240) fps = 240;
    int64_t work = w * h * fps, unit = 1920LL * 1088 * 30;
    if (work <= unit) return 1;
    int64_t want = (work * 3 + unit * 2 - 1) / (unit * 2) + 1;
    int cores = av_cpu_count();
    int most = cores > 2 ? cores - 1 : cores;
    if (most > 16) most = 16;  // dav1d and FFmpeg gain little past this at 4K
    return want < most ? (int)want : most;
}

static int open_decoder(struct sx *s, enum AVMediaType type, struct decoder *d, const char **name, int wanted) {
    const AVCodec *codec = NULL;
    d->stream = av_find_best_stream(s->format, type, wanted, -1, &codec, 0);
    d->done = 1;
    if (d->stream < 0 || !codec) { d->stream = -1; return 0; }
    AVStream *st = s->format->streams[d->stream];
    d->codec = avcodec_alloc_context3(codec);
    if (!d->codec) return AVERROR(ENOMEM);
    int r = avcodec_parameters_to_context(d->codec, st->codecpar);
    if (r >= 0) {
        d->codec->pkt_timebase = st->time_base;
        d->codec->thread_count = type == AVMEDIA_TYPE_VIDEO ? video_threads(st) : 1;
        if (type == AVMEDIA_TYPE_VIDEO && d->codec->thread_count > 1) {
            d->codec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
        }
        r = avcodec_open2(d->codec, codec, NULL);
    }
    if (r < 0) { avcodec_free_context(&d->codec); d->stream = -1; return r; }
    d->done = 0;
    *name = codec->name;
    return 0;
}

static void copy_name(char *to, const char *from) {
    strncpy(to, from ? from : "", 15);
    to[15] = 0;
}

struct sx *sx_open(void *opaque, sx_read_fn rd, sx_seek_fn sk, struct sx_info *info, int *err, int growing) {
    av_log_set_level(AV_LOG_ERROR);
    memset(info, 0, sizeof *info);
    struct sx *s = av_mallocz(sizeof *s);
    if (!s) { *err = AVERROR(ENOMEM); return NULL; }
    s->video.stream = s->audio.stream = -1;
    // A growing stream reads in small steps, so the read position (which the player
    // checks against what has arrived) stays close to what the demuxer has taken.
    // Non-growing streams (MP4/4K downloads & files) use 256 KiB to cut FFI read overhead.
    int io_size = growing ? 16384 : 262144;
    unsigned char *buf = av_malloc(io_size);
    s->opaque = opaque;
    s->rd = rd;
    s->sk = sk;
    s->io = buf ? avio_alloc_context(buf, io_size, 0, s, counted_read, NULL, passed_seek) : NULL;
    s->format = avformat_alloc_context();
    if (!s->io || !s->format) { *err = AVERROR(ENOMEM); sx_close(s); return NULL; }
    s->format->pb = s->io;
    s->format->flags |= AVFMT_FLAG_CUSTOM_IO;
    // Read a growing stream in order, as from a pipe: then the MP4 parser takes one
    // fragment at a time instead of indexing every fragment up to the last byte.
    if (growing) s->io->seekable = 0;
    // A Media Source stream may start anywhere (a seek, a live edge): its times are
    // presentation times as they stand, not counted from its first packet.
    s->absolute = growing;
    for (int i = 0; i < SX_TRACKED; i++) s->last_pos[i] = -1;
    if ((*err = avformat_open_input(&s->format, NULL, NULL, NULL)) < 0) { s->format = NULL; sx_close(s); return NULL; }
    // A stream still arriving (Media Source, a download: Source::growing) is not probed further: probing
    // reads ahead until it runs into bytes that have not come yet, and the container
    // parser loses its place there. Its header (an fMP4 moov) names the codecs.
    s->read_failed = 0;
    if (!growing && (*err = avformat_find_stream_info(s->format, NULL)) < 0) { sx_close(s); return NULL; }
    // Probing a download ran into bytes not here yet: the packets it read ahead and
    // keeps may include one cut short there. Start over from the first sample, now
    // read one whole sample at a time (`sample_here`).
    if (!growing && s->read_failed) {
        int64_t start = s->format->start_time != AV_NOPTS_VALUE ? s->format->start_time : 0;
        if (avformat_seek_file(s->format, -1, INT64_MIN, start, start, 0) >= 0)
            for (int i = 0; i < SX_TRACKED; i++) s->last_pos[i] = -2;
    }
    const char *vname = NULL, *aname = NULL;
    if ((*err = open_decoder(s, AVMEDIA_TYPE_VIDEO, &s->video, &vname, -1)) < 0) { sx_close(s); return NULL; }
    if ((*err = open_decoder(s, AVMEDIA_TYPE_AUDIO, &s->audio, &aname, -1)) < 0) { sx_close(s); return NULL; }
    if (s->video.stream < 0 && s->audio.stream < 0) { *err = AVERROR_DECODER_NOT_FOUND; sx_close(s); return NULL; }
    s->packet = av_packet_alloc();
    s->frame = av_frame_alloc();
    s->scale_dst = av_frame_alloc();
    if (!s->packet || !s->frame || !s->scale_dst) { *err = AVERROR(ENOMEM); sx_close(s); return NULL; }
    if (s->video.stream >= 0) {
        AVStream *st = s->format->streams[s->video.stream];
        AVRational rate = st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
        info->width = s->video.codec->width;
        info->height = s->video.codec->height;
        info->fps_num = rate.num;
        info->fps_den = rate.den;
        copy_name(info->codec, vname);
    }
    if (s->audio.stream >= 0) {
        info->sample_rate = s->audio.codec->sample_rate;
        info->channels = s->audio.codec->ch_layout.nb_channels;
        copy_name(info->audio_codec, aname);
    }
    copy_name(info->format, s->format->iformat->name);
    info->duration_ms = s->format->duration > 0 ? s->format->duration / 1000 : 0;
    *err = 0;
    return s;
}

// Times are measured from the file's start in microseconds, shared by every stream,
// so 60 fps (16,667 us/frame) avoids integer-ms aliasing jitter. A growing stream
// keeps its own times.
static int64_t pts_us(struct sx *s, int stream, AVFrame *f) {
    int64_t t = f->best_effort_timestamp;
    if (t == AV_NOPTS_VALUE) return -1;
    AVStream *st = s->format->streams[stream];
    int64_t us = av_rescale_q(t, st->time_base, (AVRational){1, 1000000});
    if (!s->absolute && s->format->start_time != AV_NOPTS_VALUE) us -= s->format->start_time;
    return us;
}

// The caller owns the pixels a frame is scaled into.
static void keep_buffer(void *opaque, uint8_t *data) { (void)opaque; (void)data; }

static int picture(struct sx *s, uint32_t *out, int out_w, int out_h) {
    AVFrame *f = s->frame;
    if (!s->scale || s->scale_w != out_w || s->scale_h != out_h || s->scale_from_w != f->width ||
        s->scale_from_h != f->height || s->scale_fmt != f->format) {
        sws_freeContext(s->scale);
        // Turning a 4K picture into pixels is as much work as a fair part of decoding it:
        // the scaler gets the decoder's workers too, each taking a band of rows.
        // BGR0 writes 0x00RRGGBB directly in SIMD, eliminating per-pixel alpha masking in Rust.
        s->scale = sws_alloc_context();
        if (!s->scale) return AVERROR(ENOMEM);
        av_opt_set_int(s->scale, "srcw", f->width, 0);
        av_opt_set_int(s->scale, "srch", f->height, 0);
        av_opt_set_int(s->scale, "src_format", f->format, 0);
        av_opt_set_int(s->scale, "dstw", out_w, 0);
        av_opt_set_int(s->scale, "dsth", out_h, 0);
        av_opt_set_int(s->scale, "dst_format", AV_PIX_FMT_BGR0, 0);
        // SWS_BILINEAR uses static SIMD scalers in .text; SWS_FAST_BILINEAR JIT-compiles
        // x86 filter code into heap memory (lumMmxextFilterCode), which traps under W^X
        // whenever srcw != dstw (e.g. MSE quality switches).
        av_opt_set_int(s->scale, "sws_flags", SWS_BILINEAR, 0);
        av_opt_set_int(s->scale, "threads", s->video.codec ? s->video.codec->thread_count : 1, 0);
        if (sws_init_context(s->scale, NULL, NULL) < 0) { sws_freeContext(s->scale); s->scale = NULL; return AVERROR(EINVAL); }
        s->scale_w = out_w; s->scale_h = out_h;
        s->scale_from_w = f->width; s->scale_from_h = f->height; s->scale_fmt = f->format;
    }
    if (s->video.codec && s->video.codec->thread_count > 1) {
        // Only the frame calls split the rows between the scaler's workers; reuse the
        // pre-allocated `scale_dst` wrapper to avoid per-frame AVFrame allocation.
        AVFrame *to = s->scale_dst;
        av_frame_unref(to);
        to->buf[0] = av_buffer_create((uint8_t *)out, (size_t)out_w * out_h * 4, keep_buffer, NULL, 0);
        if (!to->buf[0]) return AVERROR(ENOMEM);
        to->data[0] = (uint8_t *)out;
        to->linesize[0] = out_w * 4;
        to->width = out_w; to->height = out_h; to->format = AV_PIX_FMT_BGR0;
        int r = sws_scale_frame(s->scale, to, f);
        av_frame_unref(to);
        return r < 0 ? r : 1;
    }
    uint8_t *dst[4] = { (uint8_t *)out, NULL, NULL, NULL };
    int stride[4] = { out_w * 4, 0, 0, 0 };
    sws_scale(s->scale, (const uint8_t *const *)f->data, f->linesize, 0, f->height, dst, stride);
    return 1;
}

static int sound(struct sx *s, int16_t *pcm, int cap, int *frames) {
    AVFrame *f = s->frame;
    if (!s->resample) {
        AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
        int r = swr_alloc_set_opts2(&s->resample, &stereo, AV_SAMPLE_FMT_S16, 48000,
                                    &f->ch_layout, f->format, f->sample_rate, 0, NULL);
        if (r < 0 || (r = swr_init(s->resample)) < 0) return r < 0 ? r : AVERROR(EINVAL);
    }
    uint8_t *dst[1] = { (uint8_t *)pcm };
    int n = swr_convert(s->resample, dst, cap, (const uint8_t **)f->extended_data, f->nb_samples);
    if (n < 0) return n;
    *frames = n;
    return 2;
}

// The index entry of `st` that starts at byte `pos`, or -1. Entries are in time order,
// and in an MP4 the samples of one stream also lie in file order.
static int entry_at(AVStream *st, int64_t pos) {
    int lo = 0, hi = avformat_index_get_entries_count(st) - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        const AVIndexEntry *e = avformat_index_get_entry(st, mid);
        if (!e) return -1;
        if (e->pos == pos) return mid;
        if (e->pos < pos) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

// Whether the MP4 reader can take its next sample without running into bytes that have
// not arrived. Each stream's next sample (the entry after its last packet) must be here
// whole; when every known stream is at the end of its list, the reader goes on into
// the next fragment, so SX_FRAGMENT_GUARD bytes past the furthest end must be here.
static int sample_here(struct sx *s) {
    if (!s->have || s->absolute || strncmp(s->format->iformat->name, "mov", 3)) return 1;
    int known = 0, exhausted = 0;
    int64_t end = 0;
    for (unsigned i = 0; i < s->format->nb_streams && i < SX_TRACKED; i++) {
        AVStream *st = s->format->streams[i];
        if (st->discard == AVDISCARD_ALL || s->last_pos[i] == -1) continue;
        const AVIndexEntry *next;
        if (s->last_pos[i] == -2) {
            next = avformat_index_get_entry(st, 0);
            if (!next) continue;
            known++;
        } else {
            int k = entry_at(st, s->last_pos[i]);
            if (k < 0) continue;
            known++;
            const AVIndexEntry *last = avformat_index_get_entry(st, k);
            if (last->pos + last->size > end) end = last->pos + last->size;
            next = avformat_index_get_entry(st, k + 1);
        }
        if (!next) { exhausted++; continue; }
        if (!s->have(s->opaque, next->pos, next->size)) return 0;
    }
    if (known && exhausted == known && !s->have(s->opaque, end, SX_FRAGMENT_GUARD)) return 0;
    return 1;
}

// The next thing to present. Returns 1 for a picture scaled to out_w x out_h into
// `out`, 2 for `*frames` frames of 48 kHz stereo i16 sound in `pcm` (room for `cap`),
// 0 at the end, 3/4 waiting on bytes, or an AVERROR. `*at_us` is its time from the
// stream's start in microseconds, or -1.
int sx_next_us(struct sx *s, uint32_t *out, int out_w, int out_h, int16_t *pcm, int cap, int *frames, int64_t *at_us) {
    *frames = 0;
    // Sound the resampler kept back (a decoded frame larger than `cap`) goes out
    // before anything new, so none is lost and the sound never falls behind.
    if (s->resample && swr_get_out_samples(s->resample, 0) > 0) {
        const uint8_t *none[1] = { NULL };
        uint8_t *dst[1] = { (uint8_t *)pcm };
        int n = swr_convert(s->resample, dst, cap, none, 0);
        if (n < 0) return n;
        if (n > 0) { *frames = n; *at_us = -1; return 2; }
    }
    for (;;) {
        // Sound first: it is small, and its ring must never run dry while pictures wait.
        struct decoder *order[2] = { &s->audio, &s->video };
        for (int i = 0; i < 2; i++) {
            struct decoder *d = order[i];
            if (d->done) continue;
            int r = avcodec_receive_frame(d->codec, s->frame);
            if (r == AVERROR_EOF) { d->done = 1; continue; }
            if (r == AVERROR(EAGAIN)) continue;
            if (r < 0) return r;
            *at_us = pts_us(s, d->stream, s->frame);
            r = d == &s->video ? picture(s, out, out_w, out_h) : sound(s, pcm, cap, frames);
            av_frame_unref(s->frame);
            return r;
        }
        if (s->audio.done && s->video.done) {
            // The end: whatever the resampler still holds plays too.
            if (s->resample && !s->flushed) {
                uint8_t *dst[1] = { (uint8_t *)pcm };
                int n = swr_convert(s->resample, dst, cap, NULL, 0);
                if (n <= 0) s->flushed = 1;
                if (n > 0) { *frames = n; *at_us = -1; return 2; }
            }
            return 0;
        }
        // Both decoders were told the end and neither has a frame left.
        if (s->draining) return 0;
        // A growing source (Media Source) answers EIO for bytes that have not arrived
        // yet: forget it and read again, now that more may have come.
        if (s->io->error == AVERROR(EIO) || s->io->eof_reached) { s->io->error = 0; s->io->eof_reached = 0; }
        // The next sample is not all here yet: wait without reading, so none is lost.
        if (!sample_here(s)) return 4;
        int r = av_read_frame(s->format, s->packet);
        // A download read where its bytes have not come yet (a seek ahead): not the
        // end; the caller waits for them and asks again.
        if (r == AVERROR(EIO) && !s->absolute) {
            for (int i = 0; i < SX_TRACKED; i++) if (s->last_pos[i] >= 0) { s->lost++; break; }
            return 3;
        }
        if (r == AVERROR_EOF || r == AVERROR(EIO)) {
            s->draining = 1;
            if (!s->video.done) avcodec_send_packet(s->video.codec, NULL);
            if (!s->audio.done) avcodec_send_packet(s->audio.codec, NULL);
            continue;
        }
        if (r < 0) return r;
        if (s->packet->stream_index < SX_TRACKED) s->last_pos[s->packet->stream_index] = s->packet->pos;
        // Cut short by bytes that had not arrived (`sample_here` should prevent it):
        // counted for the log; the decoder conceals what it can.
        if ((s->packet->flags & AV_PKT_FLAG_CORRUPT) && !s->absolute) s->lost++;
        struct decoder *d = s->packet->stream_index == s->video.stream ? &s->video
                          : s->packet->stream_index == s->audio.stream ? &s->audio : NULL;
        if (d && !d->done) r = avcodec_send_packet(d->codec, s->packet);
        av_packet_unref(s->packet);
        // A damaged packet costs its own frame, not the whole film.
        if (r < 0 && r != AVERROR(EAGAIN) && r != AVERROR_INVALIDDATA) return r;
    }
}

int sx_next(struct sx *s, uint32_t *out, int out_w, int out_h, int16_t *pcm, int cap, int *frames, int64_t *at_ms) {
    int64_t us = -1;
    int r = sx_next_us(s, out, out_w, out_h, pcm, cap, frames, &us);
    *at_ms = us >= 0 ? us / 1000 : -1;
    return r;
}

// Go to `ms` from the file's start: the decoders restart at the key frame at or
// before it. Returns 0 or an AVERROR.
int sx_seek(struct sx *s, int64_t ms) {
    int64_t ts = av_rescale(ms < 0 ? 0 : ms, AV_TIME_BASE, 1000);
    if (s->format->start_time != AV_NOPTS_VALUE) ts += s->format->start_time;
    int r = avformat_seek_file(s->format, -1, INT64_MIN, ts, ts, 0);
    if (r < 0) return r;
    struct decoder *ds[2] = { &s->video, &s->audio };
    for (int i = 0; i < 2; i++) {
        if (!ds[i]->codec) continue;
        avcodec_flush_buffers(ds[i]->codec);
        ds[i]->done = 0;
    }
    if (s->resample) swr_init(s->resample);
    for (int i = 0; i < SX_TRACKED; i++) s->last_pos[i] = -1;
    s->draining = 0;
    s->flushed = 0;
    return 0;
}

void sx_close(struct sx *s) {
    if (!s) return;
    sws_freeContext(s->scale);
    swr_free(&s->resample);
    av_frame_free(&s->scale_dst);
    av_frame_free(&s->frame);
    av_packet_free(&s->packet);
    avcodec_free_context(&s->video.codec);
    avcodec_free_context(&s->audio.codec);
    if (s->format) avformat_close_input(&s->format);
    if (s->io) { av_freep(&s->io->buffer); avio_context_free(&s->io); }
    av_free(s);
}

// The sound tracks (a film's languages, a commentary): how many there are, and in
// *current which of them plays (counted among sound tracks), or -1 for none.
int sx_audio_tracks(struct sx *s, int *current) {
    int n = 0;
    *current = -1;
    for (unsigned i = 0; i < s->format->nb_streams; i++) {
        if (s->format->streams[i]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        if ((int)i == s->audio.stream) *current = n;
        n++;
    }
    return n;
}

// Play sound track `n` (counted among sound tracks) instead. The caller seeks next,
// so the new track starts in step with the pictures. Returns 0 or an AVERROR.
int sx_set_audio_track(struct sx *s, int n) {
    int stream = -1;
    for (unsigned i = 0, k = 0; i < s->format->nb_streams; i++) {
        if (s->format->streams[i]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        if ((int)k++ == n) { stream = (int)i; break; }
    }
    if (stream < 0) return AVERROR(EINVAL);
    if (stream == s->audio.stream) return 0;
    struct decoder d = { 0 };
    const char *name = NULL;
    int r = open_decoder(s, AVMEDIA_TYPE_AUDIO, &d, &name, stream);
    if (r < 0) return r;
    if (d.stream != stream) { avcodec_free_context(&d.codec); return AVERROR_DECODER_NOT_FOUND; }
    avcodec_free_context(&s->audio.codec);
    s->audio = d;
    swr_free(&s->resample);
    return 0;
}

// A tag of the file (title, artist, album, track, date...), from the container or,
// failing that, the sound stream. Returns its length (cut to cap-1), or -1 for none.
int sx_tag(struct sx *s, const char *key, char *out, int cap) {
    AVDictionaryEntry *e = av_dict_get(s->format->metadata, key, NULL, 0);
    if (!e && s->audio.stream >= 0) e = av_dict_get(s->format->streams[s->audio.stream]->metadata, key, NULL, 0);
    if (!e || cap <= 0) return -1;
    int n = (int)strlen(e->value);
    if (n > cap - 1) n = cap - 1;
    memcpy(out, e->value, n);
    out[n] = 0;
    return n;
}

// Chapter `n` of the file: its title (cut to cap-1; empty when it has none) and in
// *start_ms where it starts. Returns how many chapters there are, whatever n is; the
// title and start are written only when n is one of them.
int sx_chapter(struct sx *s, int n, char *out, int cap, int64_t *start_ms) {
    int count = (int)s->format->nb_chapters;
    if (n < 0 || n >= count || cap <= 0) return count;
    AVChapter *c = s->format->chapters[n];
    int64_t ms = av_rescale_q(c->start, c->time_base, (AVRational){1, 1000});
    if (s->format->start_time != AV_NOPTS_VALUE) ms -= s->format->start_time / 1000;
    *start_ms = ms < 0 ? 0 : ms;
    AVDictionaryEntry *e = av_dict_get(c->metadata, "title", NULL, 0);
    int len = e ? (int)strlen(e->value) : 0;
    if (len > cap - 1) len = cap - 1;
    if (len) memcpy(out, e->value, len);
    out[len] = 0;
    return count;
}

// FFmpeg's error text, for the window.
void sx_error(int err, char *buf, int len) { av_strerror(err, buf, len); }

// ---- Frames without a container (WebRTC) ----
// One encoded frame in (a VP8/VP9/H.264 picture or an Opus packet), its picture as
// 0x00RRGGBB or its sound as 48 kHz stereo i16 out.
struct sx_frames {
    AVCodecContext *codec;
    AVPacket *packet;
    AVFrame *frame;
    struct SwsContext *scale;
    SwrContext *resample;
    int scale_w, scale_h, scale_from_w, scale_from_h, scale_fmt;
};

void sx_frames_close(struct sx_frames *f) {
    if (!f) return;
    sws_freeContext(f->scale);
    swr_free(&f->resample);
    av_frame_free(&f->frame);
    av_packet_free(&f->packet);
    avcodec_free_context(&f->codec);
    av_free(f);
}

// which: 1 VP8, 2 VP9, 3 H.264, 4 Opus.
struct sx_frames *sx_frames_open(int which, int *err) {
    enum AVCodecID id = which == 1 ? AV_CODEC_ID_VP8 : which == 2 ? AV_CODEC_ID_VP9 : which == 3 ? AV_CODEC_ID_H264 : AV_CODEC_ID_OPUS;
    const AVCodec *c = avcodec_find_decoder(id);
    *err = 0;
    if (!c) { *err = AVERROR_DECODER_NOT_FOUND; return NULL; }
    struct sx_frames *f = av_mallocz(sizeof *f);
    if (!f) { *err = AVERROR(ENOMEM); return NULL; }
    f->codec = avcodec_alloc_context3(c);
    f->packet = av_packet_alloc();
    f->frame = av_frame_alloc();
    if (!f->codec || !f->packet || !f->frame) { *err = AVERROR(ENOMEM); sx_frames_close(f); return NULL; }
    f->codec->thread_count = 1;
    if (id == AV_CODEC_ID_OPUS) {
        f->codec->sample_rate = 48000;
        av_channel_layout_default(&f->codec->ch_layout, 2);
    }
    int r = avcodec_open2(f->codec, c, NULL);
    if (r < 0) { *err = r; sx_frames_close(f); return NULL; }
    return f;
}

static int frames_send(struct sx_frames *f, const uint8_t *data, int len) {
    av_packet_unref(f->packet);
    int r = av_new_packet(f->packet, len);
    if (r < 0) return r;
    memcpy(f->packet->data, data, len);
    r = avcodec_send_packet(f->codec, f->packet);
    return r == AVERROR(EAGAIN) ? 0 : r;
}

// Decodes one picture. Its own size goes to *w, *h; it is scaled to fit max_w x max_h
// (same shape) into out, whose size goes to *out_w, *out_h. Returns 1 with a picture,
// 0 without one yet, or an FFmpeg error.
int sx_frames_video(struct sx_frames *f, const uint8_t *data, int len, uint32_t *out, int max_w, int max_h, int *w, int *h, int *out_w, int *out_h) {
    int r = frames_send(f, data, len);
    if (r < 0) return r;
    int got = 0;
    for (;;) {
        r = avcodec_receive_frame(f->codec, f->frame);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
        if (r < 0) return r;
        AVFrame *p = f->frame;
        if (p->width <= 0 || p->height <= 0) continue;
        int ow = p->width, oh = p->height;
        if (ow > max_w || oh > max_h) {
            if ((int64_t)ow * max_h > (int64_t)oh * max_w) { oh = (int)((int64_t)oh * max_w / ow); ow = max_w; }
            else { ow = (int)((int64_t)ow * max_h / oh); oh = max_h; }
        }
        if (ow < 1) ow = 1;
        if (oh < 1) oh = 1;
        if (!f->scale || f->scale_w != ow || f->scale_h != oh || f->scale_from_w != p->width || f->scale_from_h != p->height || f->scale_fmt != p->format) {
            sws_freeContext(f->scale);
            f->scale = sws_getContext(p->width, p->height, p->format, ow, oh, AV_PIX_FMT_BGRA, SWS_BILINEAR, NULL, NULL, NULL);
            if (!f->scale) return AVERROR(EINVAL);
            f->scale_w = ow; f->scale_h = oh; f->scale_from_w = p->width; f->scale_from_h = p->height; f->scale_fmt = p->format;
        }
        uint8_t *dst[4] = { (uint8_t *)out, NULL, NULL, NULL };
        int stride[4] = { ow * 4, 0, 0, 0 };
        sws_scale(f->scale, (const uint8_t *const *)p->data, p->linesize, 0, p->height, dst, stride);
        *w = p->width; *h = p->height; *out_w = ow; *out_h = oh;
        got = 1;
        av_frame_unref(p);
    }
    return got;
}

// Decodes one sound packet into at most cap 48 kHz stereo frames. Returns how many.
int sx_frames_audio(struct sx_frames *f, const uint8_t *data, int len, int16_t *pcm, int cap) {
    int r = frames_send(f, data, len);
    if (r < 0) return r;
    int n = 0;
    for (;;) {
        r = avcodec_receive_frame(f->codec, f->frame);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
        if (r < 0) return r;
        AVFrame *p = f->frame;
        if (!f->resample) {
            AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
            r = swr_alloc_set_opts2(&f->resample, &stereo, AV_SAMPLE_FMT_S16, 48000, &p->ch_layout, p->format, p->sample_rate, 0, NULL);
            if (r < 0 || (r = swr_init(f->resample)) < 0) return r < 0 ? r : AVERROR(EINVAL);
        }
        uint8_t *dst[1] = { (uint8_t *)(pcm + 2 * n) };
        int m = swr_convert(f->resample, dst, cap - n, (const uint8_t **)p->extended_data, p->nb_samples);
        if (m > 0) n += m;
        av_frame_unref(p);
        if (n >= cap) break;
    }
    return n;
}

// Lets reads wait for a download's next sample (see `sample_here`).
void sx_set_have(struct sx *s, sx_have_fn have) { s->have = have; }

// Whether the next read can go ahead (the caller asks before decoding again).
int sx_sample_here(struct sx *s) { return sample_here(s); }

// Packets lost to bytes that had not arrived, since the stream was opened.
int sx_lost(struct sx *s) { return s->lost; }
