// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). The network is the host's: Kaleidoscope's Rust side
// owns sockets, TLS, the cookie jar and the cache. WebCore hands it one request at a time
// and hears the answer back, all on the engine's thread.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct SexOSNetworkHost {
    void* context;
    // Start one request. `headers` is "Name: value\n" lines. The host must not follow a
    // redirect itself: it reports the 3xx answer and WebCore decides (it owns the
    // cross-origin rules). Returns 0 when the request cannot even start.
    int (*start)(void* context, uint64_t load, const char* method, const char* url, const char* headers, const uint8_t* body, size_t bodyLength);
    // Forget a request. No answer for it may arrive afterwards.
    void (*cancel)(void* context, uint64_t load);
    // Block until at least one answer has been delivered (through the functions below),
    // for the few loads a page may ask for synchronously. May be null: such loads fail.
    void (*wait)(void* context);
    // The cookie jar is the host's too: it adds cookies to the requests it sends and
    // keeps what answers set. These two are for page scripts (document.cookie). Both may
    // be null: pages then see no cookies.
    // The cookies a script at `url` may read, as "a=1; b=2" UTF-8 into `out`; returns the
    // full length. `for_script` 0 also includes the ones scripts may not read (HttpOnly).
    size_t (*cookies)(void* context, const char* url, const char* first_party, int for_script, char* out, size_t capacity);
    // One cookie in Set-Cookie form, set by a script at `url` (`from_script` 1: the host
    // must refuse HttpOnly ones) or by the engine itself.
    void (*set_cookie)(void* context, const char* url, const char* first_party, const char* cookie, int from_script);
};

// The table must outlive every load. Null takes the network away.
void sexos_network_set_host(const struct SexOSNetworkHost*);
const struct SexOSNetworkHost* sexos_network_host(void);

// The host's answers, on the engine's thread, in this order per load: one response, any
// number of data pieces, one finish. `headers` is "Name: value\n" lines.
void sexos_network_response(uint64_t load, int status, const char* headers);
void sexos_network_data(uint64_t load, const uint8_t* bytes, size_t length);
// error 0 = complete. Otherwise the host's own code; 60 = the certificate was refused.
void sexos_network_finish(uint64_t load, int error, const char* message);

#ifdef __cplusplus
}
#endif
