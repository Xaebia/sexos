/* SPDX-License-Identifier: GPL-3.0-only */
#include "SexosWebKitInternal.h"

#include <algorithm>
#include <cstring>

namespace sexos_webkit {

namespace {

/* Compact 5x7 ASCII glyph bitmap table (printable 0x20..0x7E) for fallback/status rasterization. */
static uint8_t glyph_row(char ch, int row) {
    if (ch >= 'a' && ch <= 'z')
        ch = static_cast<char>(ch - 'a' + 'A');
    switch (ch) {
    case ' ': return 0x00;
    case '.': return row == 6 ? 0x04 : 0x00;
    case ',': return row == 5 ? 0x04 : (row == 6 ? 0x08 : 0x00);
    case ':': return (row == 2 || row == 5) ? 0x04 : 0x00;
    case '/': { static const uint8_t b[7] = {0x01,0x02,0x02,0x04,0x08,0x08,0x10}; return b[row]; }
    case '-': return row == 3 ? 0x1F : 0x00;
    case '_': return row == 6 ? 0x1F : 0x00;
    case '?': { static const uint8_t b[7] = {0x0E,0x11,0x02,0x04,0x04,0x00,0x04}; return b[row]; }
    case '!': { static const uint8_t b[7] = {0x04,0x04,0x04,0x04,0x04,0x00,0x04}; return b[row]; }
    case '0': { static const uint8_t b[7] = {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; return b[row]; }
    case '1': { static const uint8_t b[7] = {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; return b[row]; }
    case '2': { static const uint8_t b[7] = {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}; return b[row]; }
    case '3': { static const uint8_t b[7] = {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}; return b[row]; }
    case '4': { static const uint8_t b[7] = {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; return b[row]; }
    case '5': { static const uint8_t b[7] = {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; return b[row]; }
    case '6': { static const uint8_t b[7] = {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}; return b[row]; }
    case '7': { static const uint8_t b[7] = {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; return b[row]; }
    case '8': { static const uint8_t b[7] = {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; return b[row]; }
    case '9': { static const uint8_t b[7] = {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}; return b[row]; }
    case 'A': { static const uint8_t b[7] = {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; return b[row]; }
    case 'B': { static const uint8_t b[7] = {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; return b[row]; }
    case 'C': { static const uint8_t b[7] = {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; return b[row]; }
    case 'D': { static const uint8_t b[7] = {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}; return b[row]; }
    case 'E': { static const uint8_t b[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; return b[row]; }
    case 'F': { static const uint8_t b[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; return b[row]; }
    case 'G': { static const uint8_t b[7] = {0x0E,0x11,0x10,0x17,0x11,0x11,0x0E}; return b[row]; }
    case 'H': { static const uint8_t b[7] = {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; return b[row]; }
    case 'I': { static const uint8_t b[7] = {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; return b[row]; }
    case 'J': { static const uint8_t b[7] = {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}; return b[row]; }
    case 'K': { static const uint8_t b[7] = {0x11,0x12,0x14,0x18,0x14,0x12,0x11}; return b[row]; }
    case 'L': { static const uint8_t b[7] = {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; return b[row]; }
    case 'M': { static const uint8_t b[7] = {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; return b[row]; }
    case 'N': { static const uint8_t b[7] = {0x11,0x19,0x15,0x13,0x11,0x11,0x11}; return b[row]; }
    case 'O': { static const uint8_t b[7] = {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; return b[row]; }
    case 'P': { static const uint8_t b[7] = {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; return b[row]; }
    case 'Q': { static const uint8_t b[7] = {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}; return b[row]; }
    case 'R': { static const uint8_t b[7] = {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; return b[row]; }
    case 'S': { static const uint8_t b[7] = {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; return b[row]; }
    case 'T': { static const uint8_t b[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; return b[row]; }
    case 'U': { static const uint8_t b[7] = {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; return b[row]; }
    case 'V': { static const uint8_t b[7] = {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; return b[row]; }
    case 'W': { static const uint8_t b[7] = {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; return b[row]; }
    case 'X': { static const uint8_t b[7] = {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; return b[row]; }
    case 'Y': { static const uint8_t b[7] = {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; return b[row]; }
    case 'Z': { static const uint8_t b[7] = {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; return b[row]; }
    default:  return (row == 0 || row == 6) ? 0x0E : 0x0A;
    }
}

static void draw_text(uint32_t *dst,
                      uint32_t w,
                      uint32_t h,
                      int32_t x,
                      int32_t y,
                      const std::string &text,
                      uint32_t color,
                      int scale) {
    int32_t cx = x;
    for (char ch : text) {
        if (cx + 5 * scale > static_cast<int32_t>(w) - 12)
            break;
        if (cx >= 0) {
            for (int row = 0; row < 7; ++row) {
                uint8_t bits = glyph_row(ch, row);
                for (int col = 0; col < 5; ++col) {
                    if ((bits & (1u << (4 - col))) == 0)
                        continue;
                    for (int sy = 0; sy < scale; ++sy) {
                        int32_t py = y + row * scale + sy;
                        if (py < 0 || py >= static_cast<int32_t>(h))
                            continue;
                        for (int sx = 0; sx < scale; ++sx) {
                            int32_t px = cx + col * scale + sx;
                            if (px >= 0 && px < static_cast<int32_t>(w))
                                dst[static_cast<size_t>(py) * w + static_cast<size_t>(px)] = color;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

static void fill_rect(uint32_t *dst,
                      uint32_t w,
                      uint32_t h,
                      int32_t x,
                      int32_t y,
                      int32_t rw,
                      int32_t rh,
                      uint32_t color) {
    int32_t x0 = std::max<int32_t>(0, x);
    int32_t y0 = std::max<int32_t>(0, y);
    int32_t x1 = std::min<int32_t>(static_cast<int32_t>(w), x + rw);
    int32_t y1 = std::min<int32_t>(static_cast<int32_t>(h), y + rh);
    for (int32_t py = y0; py < y1; ++py) {
        uint32_t *row = dst + static_cast<size_t>(py) * w;
        for (int32_t px = x0; px < x1; ++px)
            row[px] = color;
    }
}

} // namespace

PlatformDisplaySexos::PlatformDisplaySexos(uint32_t width, uint32_t height, SexosPlatformCallbacks cb)
    : cb_(cb) {
    resize(width, height);
    if (cb_.swapchain_call) {
        uint64_t caps = 0;
        if (cb_.swapchain_call(cb_.userdata, SEXOS_OP_SWAPCHAIN_QUERY_CAPS, 0, 0, 0, &caps) == 0)
            swapchain_caps_ = caps;
    }
}

void PlatformDisplaySexos::resize(uint32_t width, uint32_t height) {
    uint32_t nw = width == 0 ? 1 : width;
    uint32_t nh = height == 0 ? 1 : height;
    if (nw == width_ && nh == height_ && !buffers_[0].empty())
        return;
    width_ = nw;
    height_ = nh;
    size_t count = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    buffers_[0].assign(count, 0x001E1E2E);
    buffers_[1].assign(count, 0x001E1E2E);
    mark_full_damage();
}

void PlatformDisplaySexos::enqueue_input(const SexosInputEvent &ev) {
    if (ev.kind == SEXOS_INPUT_RESIZE) {
        resize(static_cast<uint32_t>(ev.x), static_cast<uint32_t>(ev.y));
        return;
    }
    if (ev.kind == SEXOS_INPUT_SCROLL) {
        scroll_y_ = std::max<int32_t>(0, scroll_y_ + ev.scroll_dy);
        mark_full_damage();
    }
    pending_inputs_.push_back(ev);
}

std::vector<SexosInputEvent> PlatformDisplaySexos::drain_inputs() {
    std::vector<SexosInputEvent> out;
    out.swap(pending_inputs_);
    return out;
}

int32_t PlatformDisplaySexos::bind_swapchain(uint64_t dmabuf_cap_handle, uint32_t flags) {
    dmabuf_cap_handle_ = dmabuf_cap_handle;
    swapchain_flags_ = flags;
    if (cb_.swapchain_call && dmabuf_cap_handle != 0) {
        uint64_t out = 0;
        uint64_t dims = (static_cast<uint64_t>(width_) << 32) | static_cast<uint64_t>(height_);
        return cb_.swapchain_call(cb_.userdata, SEXOS_OP_SWAPCHAIN_REGISTER_IMAGE, dmabuf_cap_handle, dims, flags, &out);
    }
    return 0;
}

void PlatformDisplaySexos::mark_dirty(int32_t x, int32_t y, uint32_t w, uint32_t h) {
    if (full_damage_ || w == 0 || h == 0)
        return;
    if (dirty_count_ >= SEXOS_WEBKIT_MAX_DIRTY_RECTS) {
        mark_full_damage();
        return;
    }
    dirty_[dirty_count_++] = SexosDirtyRect{x, y, w, h};
}

void PlatformDisplaySexos::mark_full_damage() {
    full_damage_ = true;
    dirty_count_ = 1;
    dirty_[0] = SexosDirtyRect{0, 0, width_, height_};
}

void PlatformDisplaySexos::blit_surface(const uint32_t *src, uint32_t src_w, uint32_t src_h, uint32_t src_stride_pixels) {
    if (!src || src_w == 0 || src_h == 0)
        return;
    uint32_t back_idx = front_idx_ ^ 1;
    std::vector<uint32_t> &back = buffers_[back_idx];
    uint32_t copy_w = std::min(width_, src_w);
    uint32_t copy_h = std::min(height_, src_h);
    for (uint32_t y = 0; y < copy_h; ++y) {
        const uint32_t *srow = src + static_cast<size_t>(y) * src_stride_pixels;
        uint32_t *drow = back.data() + static_cast<size_t>(y) * width_;
        for (uint32_t x = 0; x < copy_w; ++x)
            drow[x] = srow[x] & 0x00FFFFFFu;
    }
    front_idx_ = back_idx;
    sequence_ += 1;
    mark_dirty(0, 0, copy_w, copy_h);
}

void PlatformDisplaySexos::render_document_surface(const std::string &title,
                                                   const std::string &url,
                                                   const std::vector<std::string> &lines,
                                                   int32_t scroll_y,
                                                   bool loading,
                                                   const std::string &error) {
    if (width_ == 0 || height_ == 0)
        return;
    uint32_t back_idx = front_idx_ ^ 1;
    std::vector<uint32_t> &back = buffers_[back_idx];
    uint32_t *dst = back.data();
    std::fill(back.begin(), back.end(), 0x00FAFBFD);

    /* Top WebKit surface header bar. */
    fill_rect(dst, width_, height_, 0, 0, static_cast<int32_t>(width_), 44, 0x001E2433);
    fill_rect(dst, width_, height_, 0, 44, static_cast<int32_t>(width_), 2, loading ? 0x0089B4FA : 0x0045475A);

    std::string heading = title.empty() ? "WebKit (SexOS WPE Port)" : title;
    draw_text(dst, width_, height_, 16, 14, heading, 0x00CDD6F4, 2);

    if (!error.empty()) {
        fill_rect(dst, width_, height_, 16, 60, static_cast<int32_t>(width_) - 32, 36, 0x00FCE8E6);
        draw_text(dst, width_, height_, 24, 70, error, 0x00B3261E, 2);
    }

    int32_t y = (error.empty() ? 64 : 112) - scroll_y;
    if (!url.empty()) {
        draw_text(dst, width_, height_, 20, y, url, 0x00586069, 1);
        y += 22;
    }

    for (const std::string &line : lines) {
        if (y >= static_cast<int32_t>(height_))
            break;
        if (y + 18 >= 46)
            draw_text(dst, width_, height_, 20, y, line, 0x001B1F23, 2);
        y += 22;
    }

    front_idx_ = back_idx;
    sequence_ += 1;
    mark_full_damage();
}

int32_t PlatformDisplaySexos::acquire_frame(SexosWebFrame *out_frame) {
    if (!out_frame || buffers_[front_idx_].empty())
        return -1;
    if (cb_.swapchain_call && dmabuf_cap_handle_ != 0) {
        uint64_t out = 0;
        (void)cb_.swapchain_call(cb_.userdata, SEXOS_OP_SWAPCHAIN_PRESENT, dmabuf_cap_handle_, sequence_, swapchain_flags_, &out);
    }
    out_frame->pixels = buffers_[front_idx_].data();
    out_frame->width = width_;
    out_frame->height = height_;
    out_frame->stride_pixels = width_;
    out_frame->format = dmabuf_cap_handle_ != 0 ? SEXOS_PIXEL_DMABUF_CAP : SEXOS_PIXEL_XRGB8888;
    out_frame->sequence = sequence_;
    out_frame->dmabuf_cap_handle = dmabuf_cap_handle_;
    out_frame->swapchain_flags = swapchain_flags_;
    out_frame->dirty_count = dirty_count_;
    std::memcpy(out_frame->dirty_rects, dirty_, sizeof(dirty_));
    full_damage_ = false;
    dirty_count_ = 0;
    return 0;
}

} // namespace sexos_webkit
