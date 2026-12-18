/* SPDX-License-Identifier: GPL-3.0-only */
#include "SexosWebKitInternal.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <sstream>

using namespace sexos_webkit;

struct SexosWebView {
    PlatformDisplaySexos display;
    NetworkSessionSexos network;
    WebProcessHostSexos process_host;

    std::string url;
    std::string title;
    std::string error;
    std::vector<std::string> rendered_lines;
    std::vector<std::string> back_history;
    std::vector<std::string> forward_history;
    bool loading = false;
    uint32_t progress_pct = 0;

    SexosWebView(uint32_t width, uint32_t height, SexosNetCallbacks net_cb, SexosPlatformCallbacks plat_cb)
        : display(width, height, plat_cb), network(net_cb), process_host(plat_cb) {
        (void)process_host.start_processes();
        display.render_document_surface("Kaleidoscope WebKit", "", {"Ready."}, 0, false, "");
    }
};

namespace {

static void copy_cstr(char *dst, size_t cap, const std::string &src) {
    if (!dst || cap == 0)
        return;
    size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

static std::string extract_tag_text(const std::string &html, const char *open_tag, const char *close_tag) {
    std::string lower(html.size(), '\0');
    std::transform(html.begin(), html.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    size_t a = lower.find(open_tag);
    if (a == std::string::npos)
        return "";
    size_t gt = lower.find('>', a);
    if (gt == std::string::npos)
        return "";
    size_t b = lower.find(close_tag, gt + 1);
    if (b == std::string::npos || b <= gt + 1)
        return "";
    return html.substr(gt + 1, b - (gt + 1));
}

static std::vector<std::string> html_to_lines(const std::string &html) {
    std::vector<std::string> lines;
    std::string cur;
    bool in_tag = false;
    bool in_skip = false;
    std::string tag_buf;

    for (size_t i = 0; i < html.size(); ++i) {
        char ch = html[i];
        if (ch == '<') {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if (in_tag) {
            if (ch == '>') {
                in_tag = false;
                std::string tl(tag_buf.size(), '\0');
                std::transform(tag_buf.begin(), tag_buf.end(), tl.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (tl.rfind("script", 0) == 0 || tl.rfind("style", 0) == 0)
                    in_skip = true;
                else if (tl.rfind("/script", 0) == 0 || tl.rfind("/style", 0) == 0)
                    in_skip = false;
                else if ((tl == "br" || tl == "p" || tl == "/p" || tl == "div" || tl == "/div" ||
                          tl == "li" || tl == "/li" || tl.rfind("h", 0) == 0) && !cur.empty()) {
                    lines.push_back(cur);
                    cur.clear();
                }
            } else {
                tag_buf.push_back(ch);
            }
            continue;
        }
        if (in_skip)
            continue;
        if (ch == '\r' || ch == '\n' || ch == '\t')
            ch = ' ';
        if (ch == ' ' && (cur.empty() || cur.back() == ' '))
            continue;
        cur.push_back(ch);
        if (cur.size() >= 96) {
            lines.push_back(cur);
            cur.clear();
        }
        if (lines.size() >= 120)
            break;
    }
    if (!cur.empty())
        lines.push_back(cur);
    if (lines.empty())
        lines.push_back("(empty document)");
    return lines;
}

static void apply_html(SexosWebView *view, const std::string &html, const std::string &base_url) {
    view->url = base_url;
    view->title = extract_tag_text(html, "<title", "</title>");
    if (view->title.empty())
        view->title = base_url;
    view->rendered_lines = html_to_lines(html);
    view->loading = false;
    view->progress_pct = 100;
    view->display.set_scroll_y(0);
    view->display.render_document_surface(view->title, view->url, view->rendered_lines, 0, false, view->error);
}

} // namespace

extern "C" {

SexosWebView *sexos_webkit_create(uint32_t width,
                                  uint32_t height,
                                  const SexosNetCallbacks *net_cb,
                                  const SexosPlatformCallbacks *plat_cb) {
    SexosNetCallbacks ncb = net_cb ? *net_cb : SexosNetCallbacks{};
    SexosPlatformCallbacks pcb = plat_cb ? *plat_cb : SexosPlatformCallbacks{};
    return new SexosWebView(width, height, ncb, pcb);
}

void sexos_webkit_destroy(SexosWebView *view) {
    delete view;
}

int32_t sexos_webkit_navigate(SexosWebView *view, const char *url_cstr) {
    if (!view || !url_cstr)
        return -1;
    std::string target(url_cstr);
    if (!view->url.empty() && view->url != target)
        view->back_history.push_back(view->url);
    view->forward_history.clear();
    view->url = target;
    view->error.clear();
    view->loading = true;
    view->progress_pct = 15;

    (void)view->process_host.send_navigate(target);
    NetFetchResult res = view->network.fetch("GET", target, "", nullptr, 0);
    if (res.err_code != SEXOS_NET_OK) {
        view->loading = false;
        view->progress_pct = 100;
        view->error = (res.err_code == SEXOS_NET_ERR_DENIED)
                          ? "Network access denied by SexOS (+net required)"
                          : "WebKit load failed";
        view->rendered_lines = {view->error};
        view->display.render_document_surface(view->url, view->url, view->rendered_lines, 0, false, view->error);
        return res.err_code;
    }

    std::string body_str(reinterpret_cast<const char *>(res.body.data()), res.body.size());
    apply_html(view, body_str, res.final_url.empty() ? target : res.final_url);
    return 0;
}

int32_t sexos_webkit_load_html(SexosWebView *view, const char *html, const char *base_url) {
    if (!view || !html)
        return -1;
    view->error.clear();
    apply_html(view, html, base_url ? base_url : "about:blank");
    return 0;
}

int32_t sexos_webkit_go_back(SexosWebView *view) {
    if (!view || view->back_history.empty())
        return -1;
    std::string prev = view->back_history.back();
    view->back_history.pop_back();
    if (!view->url.empty())
        view->forward_history.push_back(view->url);
    view->url.clear();
    return sexos_webkit_navigate(view, prev.c_str());
}

int32_t sexos_webkit_go_forward(SexosWebView *view) {
    if (!view || view->forward_history.empty())
        return -1;
    std::string next = view->forward_history.back();
    view->forward_history.pop_back();
    if (!view->url.empty())
        view->back_history.push_back(view->url);
    view->url.clear();
    return sexos_webkit_navigate(view, next.c_str());
}

int32_t sexos_webkit_reload(SexosWebView *view) {
    if (!view || view->url.empty())
        return -1;
    std::string cur = view->url;
    return sexos_webkit_navigate(view, cur.c_str());
}

void sexos_webkit_stop(SexosWebView *view) {
    if (!view)
        return;
    view->loading = false;
    view->progress_pct = 100;
}

void sexos_webkit_resize(SexosWebView *view, uint32_t width, uint32_t height) {
    if (!view)
        return;
    view->display.resize(width, height);
    (void)view->process_host.send_resize(width, height);
    view->display.render_document_surface(view->title, view->url, view->rendered_lines, view->display.scroll_y(), view->loading, view->error);
}

void sexos_webkit_send_input(SexosWebView *view, const SexosInputEvent *ev) {
    if (!view || !ev)
        return;
    view->display.enqueue_input(*ev);
    (void)view->process_host.send_input(*ev);
    if (ev->kind == SEXOS_INPUT_SCROLL) {
        view->display.render_document_surface(view->title, view->url, view->rendered_lines, view->display.scroll_y(), view->loading, view->error);
    }
}

void sexos_webkit_tick(SexosWebView *view, uint64_t now_ms) {
    (void)now_ms;
    if (!view)
        return;
    sexos_jsc_safepoint_poll();
    view->process_host.poll_health();
    (void)view->display.drain_inputs();
}

int32_t sexos_webkit_acquire_frame(SexosWebView *view, SexosWebFrame *out_frame) {
    if (!view || !out_frame)
        return -1;
    return view->display.acquire_frame(out_frame);
}

void sexos_webkit_get_status(const SexosWebView *view, SexosWebStatus *out_status) {
    if (!out_status)
        return;
    std::memset(out_status, 0, sizeof(*out_status));
    if (!view)
        return;
    out_status->loading = view->loading ? 1 : 0;
    out_status->can_go_back = view->back_history.empty() ? 0 : 1;
    out_status->can_go_forward = view->forward_history.empty() ? 0 : 1;
    out_status->faulted = view->process_host.faulted() ? 1 : 0;
    out_status->full_engine = static_cast<uint8_t>(sexos_webkit_is_full_engine());
    out_status->swapchain_ready = view->display.swapchain_ready() ? 1 : 0;
    out_status->progress_pct = view->progress_pct;
    out_status->web_process_pid = view->process_host.web_process_pid();
    out_status->network_process_pid = view->process_host.network_process_pid();
    out_status->scroll_y = view->display.scroll_y();
    copy_cstr(out_status->url, sizeof(out_status->url), view->url);
    copy_cstr(out_status->title, sizeof(out_status->title), view->title);
    copy_cstr(out_status->error, sizeof(out_status->error), view->process_host.faulted() ? view->process_host.fault_reason() : view->error);
}

int32_t sexos_webkit_bind_swapchain(SexosWebView *view, uint64_t dmabuf_cap_handle, uint32_t flags) {
    if (!view)
        return -1;
    return view->display.bind_swapchain(dmabuf_cap_handle, flags);
}

int32_t sexos_webkit_webprocess_faulted(const SexosWebView *view) {
    return (view && view->process_host.faulted()) ? 1 : 0;
}

int32_t sexos_webkit_is_full_engine(void) {
#ifdef SEXOS_HAVE_WPE_WEBKIT
    return 1;
#else
    return 0;
#endif
}

} // extern "C"
