/* SPDX-License-Identifier: GPL-3.0-only */
#include "sexos_jsc_bridge.h"
#include "sexos_jsc_platform.h"

#include <JavaScriptCore/JavaScript.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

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

struct SexosJscVm {
    JSContextGroupRef group = nullptr;
    JSGlobalContextRef ctx = nullptr;
    JSClassRef host_class = nullptr;
    SexosJscHostCallback host_cb = nullptr;
    void *host_userdata = nullptr;
};

namespace {

std::string js_value_to_utf8(JSContextRef ctx, JSValueRef val) {
    if (!val)
        return {};
    JSValueRef conv_exc = nullptr;
    JSStringRef s = JSValueToStringCopy(ctx, val, &conv_exc);
    if (!s)
        return {};
    size_t max_bytes = JSStringGetMaximumUTF8CStringSize(s);
    std::vector<char> buf(max_bytes > 0 ? max_bytes : 1, '\0');
    size_t n = JSStringGetUTF8CString(s, buf.data(), buf.size());
    JSStringRelease(s);
    if (n == 0)
        return {};
    return std::string(buf.data(), n - 1);
}

void write_out(const std::string &s, char *out_buf, size_t out_cap, size_t *out_len) {
    if (out_len)
        *out_len = s.size();
    if (!out_buf || out_cap == 0)
        return;
    size_t n = std::min(out_cap - 1, s.size());
    if (n > 0)
        std::memcpy(out_buf, s.data(), n);
    out_buf[n] = '\0';
}

JSValueRef host_call_as_function(
    JSContextRef ctx,
    JSObjectRef function,
    JSObjectRef /*thisObject*/,
    size_t argumentCount,
    const JSValueRef arguments[],
    JSValueRef * /*exception*/
) {
    auto *vm = static_cast<SexosJscVm *>(JSObjectGetPrivate(function));
    if (!vm || !vm->host_cb)
        return JSValueMakeUndefined(ctx);

    std::string op = argumentCount >= 1 ? js_value_to_utf8(ctx, arguments[0]) : "";
    std::string arg = argumentCount >= 2 ? js_value_to_utf8(ctx, arguments[1]) : "";
    std::vector<char> reply(65536, '\0');
    size_t reply_len = 0;
    int32_t rc = vm->host_cb(
        vm->host_userdata,
        op.c_str(),
        arg.c_str(),
        reply.data(),
        reply.size(),
        &reply_len
    );
    if (rc != 0)
        return JSValueMakeUndefined(ctx);
    JSStringRef out_s = JSStringCreateWithUTF8CString(reply.data());
    JSValueRef out_v = JSValueMakeString(ctx, out_s);
    JSStringRelease(out_s);
    return out_v;
}

} // namespace

extern "C" {

SexosJscVm *sexos_jsc_create(SexosJscHostCallback cb, void *userdata) {
    auto *vm = new SexosJscVm();
    vm->host_cb = cb;
    vm->host_userdata = userdata;
    vm->group = JSContextGroupCreate();
    if (!vm->group) {
        delete vm;
        return nullptr;
    }
    vm->ctx = JSGlobalContextCreateInGroup(vm->group, nullptr);
    if (!vm->ctx) {
        JSContextGroupRelease(vm->group);
        delete vm;
        return nullptr;
    }
    if (cb) {
        JSClassDefinition def = kJSClassDefinitionEmpty;
        def.className = "SexosHostFn";
        def.callAsFunction = host_call_as_function;
        vm->host_class = JSClassCreate(&def);
        if (vm->host_class) {
            JSObjectRef host_fn = JSObjectMake(vm->ctx, vm->host_class, vm);
            JSObjectRef global_obj = JSContextGetGlobalObject(vm->ctx);
            JSStringRef name = JSStringCreateWithUTF8CString("__sexos_host");
            JSObjectSetProperty(vm->ctx, global_obj, name, host_fn, 0, nullptr);
            JSStringRelease(name);
        }
    }
    return vm;
}

void sexos_jsc_destroy(SexosJscVm *vm) {
    if (!vm)
        return;
    if (vm->host_class)
        JSClassRelease(vm->host_class);
    if (vm->ctx)
        JSGlobalContextRelease(vm->ctx);
    if (vm->group)
        JSContextGroupRelease(vm->group);
    delete vm;
}

int32_t sexos_jsc_eval_script(
    SexosJscVm *vm,
    const char *source,
    const char *source_url,
    int32_t starting_line,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
) {
    if (!vm || !vm->ctx || !source)
        return -22;
    struct MutatorGuard {
        MutatorGuard() { sexos_jsc_mutator_enter(); }
        ~MutatorGuard() { sexos_jsc_mutator_leave(); }
    } guard;
    sexos_jsc_safepoint_poll();
    JSStringRef script = JSStringCreateWithUTF8CString(source);
    JSStringRef url = source_url ? JSStringCreateWithUTF8CString(source_url) : nullptr;
    JSValueRef exception = nullptr;
    int line = starting_line > 0 ? starting_line : 1;
    JSValueRef val = JSEvaluateScript(vm->ctx, script, nullptr, url, line, &exception);
    JSStringRelease(script);
    if (url)
        JSStringRelease(url);

    if (exception) {
        write_out(js_value_to_utf8(vm->ctx, exception), out_buf, out_cap, out_len);
        return -1;
    }
    write_out(js_value_to_utf8(vm->ctx, val), out_buf, out_cap, out_len);
    return 0;
}

int32_t sexos_jsc_eval(
    SexosJscVm *vm,
    const char *source,
    const char *source_url,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
) {
    return sexos_jsc_eval_script(vm, source, source_url, 1, out_buf, out_cap, out_len);
}

int32_t sexos_jsc_gc(SexosJscVm *vm) {
    if (!vm || !vm->ctx)
        return -22;
    JSGarbageCollect(vm->ctx);
    return 0;
}

int32_t sexos_jsc_is_available(void) {
    return 1;
}

const char *sexos_jsc_runtime_version(void) {
    return "webkitglib/2.54-jsc-cloop-sexos";
}

} // extern "C"
