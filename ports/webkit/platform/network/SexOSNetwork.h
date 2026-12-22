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
};

// The table must outlive every load. Null takes the network away.
void sexos_network_set_host(const struct SexOSNetworkHost*);

// The host's answers, on the engine's thread, in this order per load: one response, any
// number of data pieces, one finish. `headers` is "Name: value\n" lines.
void sexos_network_response(uint64_t load, int status, const char* headers);
void sexos_network_data(uint64_t load, const uint8_t* bytes, size_t length);
// error 0 = complete. Otherwise the host's own code; 60 = the certificate was refused.
void sexos_network_finish(uint64_t load, int error, const char* message);

#ifdef __cplusplus
}
#endif
