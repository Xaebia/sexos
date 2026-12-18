/* SPDX-License-Identifier: GPL-3.0-only */
#include "SexosWebKitInternal.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* Global non-signal JSC safepoint & Wasm trap state (declared in sexos_jsc_platform.h). */
SexosJscSafepointControl g_sexos_jsc_safepoint{};

namespace {
SexosWasmTrapHandler g_wasm_trap_handler = nullptr;
void *g_wasm_trap_userdata = nullptr;
} // namespace

extern "C" void sexos_jsc_wasm_register_trap_handler(SexosWasmTrapHandler handler, void *userdata) {
    g_wasm_trap_handler = handler;
    g_wasm_trap_userdata = userdata;
}

extern "C" void sexos_jsc_wasm_trap(SexosWasmTrapCode code, uintptr_t pc) {
    if (g_wasm_trap_handler)
        g_wasm_trap_handler(code, pc, g_wasm_trap_userdata);
}

namespace sexos_webkit {

WebProcessHostSexos::~WebProcessHostSexos() {
    stop_processes();
}

int32_t WebProcessHostSexos::spawn_helper(const char *binary_name, const char *role_arg, int pipe_fd) {
    (void)pipe_fd;
    /*
     * SexOS forbids fork() and WRPKRU. Every subprocess is launched via
     * posix_spawn() (backed by sex_pdx::launch) with zero file actions.
     */
    pid_t pid = -1;
    const char *argv[] = {binary_name, role_arg, nullptr};
    int rc = posix_spawn(&pid,
                         binary_name,
                         nullptr,
                         nullptr,
                         const_cast<char *const *>(argv),
                         environ);
    if (rc != 0)
        return -1;
    return static_cast<int32_t>(pid);
}

static int sexos_open_pipe_nonblock(int fds[2]) {
#if defined(__APPLE__)
    if (pipe(fds) != 0)
        return -1;
    (void)fcntl(fds[0], F_SETFL, O_NONBLOCK);
    (void)fcntl(fds[1], F_SETFL, O_NONBLOCK);
    (void)fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    return 0;
#else
    return pipe2(fds, O_NONBLOCK | O_CLOEXEC);
#endif
}

bool WebProcessHostSexos::start_processes() {
    if (sexos_open_pipe_nonblock(web_ipc_pipe_) != 0) {
        web_ipc_pipe_[0] = -1;
        web_ipc_pipe_[1] = -1;
    }
    if (sexos_open_pipe_nonblock(net_ipc_pipe_) != 0) {
        net_ipc_pipe_[0] = -1;
        net_ipc_pipe_[1] = -1;
    }
    web_pid_ = spawn_helper("/bin/webkit-webprocess", "--webkit-webprocess", web_ipc_pipe_[1]);
    net_pid_ = spawn_helper("/bin/webkit-networkprocess", "--webkit-networkprocess", net_ipc_pipe_[1]);
    return web_pid_ > 0 || net_pid_ > 0;
}

void WebProcessHostSexos::stop_processes() {
    if (web_pid_ > 0) {
        (void)kill(web_pid_, 9);
        int st = 0;
        (void)waitpid(web_pid_, &st, WNOHANG);
        web_pid_ = -1;
    }
    if (net_pid_ > 0) {
        (void)kill(net_pid_, 9);
        int st = 0;
        (void)waitpid(net_pid_, &st, WNOHANG);
        net_pid_ = -1;
    }
    for (int i = 0; i < 2; ++i) {
        if (web_ipc_pipe_[i] >= 0) { close(web_ipc_pipe_[i]); web_ipc_pipe_[i] = -1; }
        if (net_ipc_pipe_[i] >= 0) { close(net_ipc_pipe_[i]); net_ipc_pipe_[i] = -1; }
    }
}

void WebProcessHostSexos::check_child(int32_t &pid, const char *label) {
    if (pid <= 0)
        return;
    int status = 0;
    pid_t r = waitpid(pid, &status, WNOHANG);
    if (r == pid) {
        pid = -1;
        if (WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0))
            mark_faulted(std::string(label) + " exited unexpectedly");
    } else if (r < 0 && errno != EINTR && errno != ECHILD) {
        pid = -1;
        mark_faulted(std::string(label) + " waitpid failed");
    }
}

void WebProcessHostSexos::poll_health() {
    check_child(web_pid_, "WebProcess");
    check_child(net_pid_, "NetworkProcess");
}

void WebProcessHostSexos::mark_faulted(const std::string &reason) {
    faulted_ = true;
    fault_reason_ = reason;
}

bool WebProcessHostSexos::send_navigate(const std::string &url) {
    if (faulted_)
        return false;
    if (cb_.pdx_ipc_send && web_pid_ > 0)
        (void)cb_.pdx_ipc_send(cb_.userdata, static_cast<uint32_t>(web_pid_), 0x574B0001ULL, reinterpret_cast<uintptr_t>(url.c_str()), url.size());
    return true;
}

bool WebProcessHostSexos::send_input(const SexosInputEvent &ev) {
    if (faulted_)
        return false;
    if (cb_.pdx_ipc_send && web_pid_ > 0) {
        uint64_t packed = (static_cast<uint64_t>(ev.kind) << 32) | static_cast<uint64_t>(ev.code);
        uint64_t pos = (static_cast<uint64_t>(static_cast<uint32_t>(ev.x)) << 32) | static_cast<uint32_t>(ev.y);
        (void)cb_.pdx_ipc_send(cb_.userdata, static_cast<uint32_t>(web_pid_), 0x574B0002ULL, packed, pos);
    }
    return true;
}

bool WebProcessHostSexos::send_resize(uint32_t width, uint32_t height) {
    if (faulted_)
        return false;
    if (cb_.pdx_ipc_send && web_pid_ > 0) {
        uint64_t dims = (static_cast<uint64_t>(width) << 32) | static_cast<uint64_t>(height);
        (void)cb_.pdx_ipc_send(cb_.userdata, static_cast<uint32_t>(web_pid_), 0x574B0003ULL, dims, 0);
    }
    return true;
}

} // namespace sexos_webkit
