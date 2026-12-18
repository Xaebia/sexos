/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef SEXOS_WEBKIT_INTERNAL_H
#define SEXOS_WEBKIT_INTERNAL_H

#include "SexosWebView.h"
#include "sexos_jsc_platform.h"

#include <cstdint>
#include <string>
#include <vector>

namespace sexos_webkit {

struct NetFetchResult {
    int32_t status_code = 0;
    int32_t err_code = SEXOS_NET_OK;
    std::string final_url;
    std::vector<uint8_t> body;
};

class PlatformDisplaySexos {
public:
    PlatformDisplaySexos(uint32_t width, uint32_t height, SexosPlatformCallbacks cb);

    void resize(uint32_t width, uint32_t height);
    void enqueue_input(const SexosInputEvent &ev);
    std::vector<SexosInputEvent> drain_inputs();

    int32_t bind_swapchain(uint64_t dmabuf_cap_handle, uint32_t flags);
    bool swapchain_ready() const { return dmabuf_cap_handle_ != 0; }
    uint64_t dmabuf_cap() const { return dmabuf_cap_handle_; }

    void mark_dirty(int32_t x, int32_t y, uint32_t w, uint32_t h);
    void mark_full_damage();

    /* Blit an external ARGB/XRGB buffer (e.g. from WPE WebKit export) into the active back buffer. */
    void blit_surface(const uint32_t *src, uint32_t src_w, uint32_t src_h, uint32_t src_stride_pixels);

    /* Render document summary & visible lines into the active pixel buffer when no WPE backend buffer is attached. */
    void render_document_surface(const std::string &title,
                                 const std::string &url,
                                 const std::vector<std::string> &lines,
                                 int32_t scroll_y,
                                 bool loading,
                                 const std::string &error);

    int32_t acquire_frame(SexosWebFrame *out_frame);

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    int32_t scroll_y() const { return scroll_y_; }
    void set_scroll_y(int32_t y) { scroll_y_ = y < 0 ? 0 : y; }

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t front_idx_ = 0;
    std::vector<uint32_t> buffers_[2];
    uint64_t sequence_ = 0;
    uint64_t dmabuf_cap_handle_ = 0;
    uint32_t swapchain_flags_ = 0;
    uint64_t swapchain_caps_ = 0;
    int32_t scroll_y_ = 0;
    SexosDirtyRect dirty_[SEXOS_WEBKIT_MAX_DIRTY_RECTS]{};
    uint32_t dirty_count_ = 0;
    bool full_damage_ = true;
    std::vector<SexosInputEvent> pending_inputs_;
    SexosPlatformCallbacks cb_{};
};

class NetworkSessionSexos {
public:
    explicit NetworkSessionSexos(SexosNetCallbacks cb) : cb_(cb) {}

    bool scheme_allowed(const std::string &url) const;
    NetFetchResult fetch(const std::string &method,
                         const std::string &url,
                         const std::string &headers_raw,
                         const uint8_t *body,
                         size_t body_len);

private:
    SexosNetCallbacks cb_{};
};

class WebProcessHostSexos {
public:
    explicit WebProcessHostSexos(SexosPlatformCallbacks cb) : cb_(cb) {}
    ~WebProcessHostSexos();

    /* Spawns WebProcess and NetworkProcess via posix_spawn + PDX channels (zero fork, zero WRPKRU). */
    bool start_processes();
    void stop_processes();

    /* Checks child status via waitpid(WNOHANG) and detects process faults. */
    void poll_health();

    bool send_navigate(const std::string &url);
    bool send_input(const SexosInputEvent &ev);
    bool send_resize(uint32_t width, uint32_t height);

    bool faulted() const { return faulted_; }
    void mark_faulted(const std::string &reason);
    const std::string &fault_reason() const { return fault_reason_; }
    int32_t web_process_pid() const { return web_pid_; }
    int32_t network_process_pid() const { return net_pid_; }

private:
    int32_t spawn_helper(const char *binary_name, const char *role_arg, int pipe_fd);
    void check_child(int32_t &pid, const char *label);

    SexosPlatformCallbacks cb_{};
    int32_t web_pid_ = -1;
    int32_t net_pid_ = -1;
    int web_ipc_pipe_[2] = {-1, -1};
    int net_ipc_pipe_[2] = {-1, -1};
    bool faulted_ = false;
    std::string fault_reason_;
};

} // namespace sexos_webkit

#endif /* SEXOS_WEBKIT_INTERNAL_H */
