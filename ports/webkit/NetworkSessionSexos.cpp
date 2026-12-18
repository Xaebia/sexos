/* SPDX-License-Identifier: GPL-3.0-only */
#include "SexosWebKitInternal.h"

#include <cctype>
#include <cstring>

namespace sexos_webkit {

static bool starts_with_ci(const std::string &s, const char *prefix) {
    size_t n = std::strlen(prefix);
    if (s.size() < n)
        return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) != std::tolower(static_cast<unsigned char>(prefix[i])))
            return false;
    }
    return true;
}

bool NetworkSessionSexos::scheme_allowed(const std::string &url) const {
    return starts_with_ci(url, "https://") ||
           starts_with_ci(url, "http://") ||
           starts_with_ci(url, "about:") ||
           starts_with_ci(url, "data:") ||
           (url.size() >= 2 && url[0] == '@' && url[1] == '/');
}

NetFetchResult NetworkSessionSexos::fetch(const std::string &method,
                                          const std::string &url,
                                          const std::string &headers_raw,
                                          const uint8_t *body,
                                          size_t body_len) {
    NetFetchResult result;
    if (!scheme_allowed(url)) {
        result.err_code = SEXOS_NET_ERR_INVALID;
        return result;
    }
    if (!cb_.fetch) {
        result.err_code = SEXOS_NET_ERR_DENIED;
        return result;
    }

    /*
     * Never open raw sockets bypassing SexOS net/PKU permissions: delegate
     * strictly to Kaleidoscope's sex-fetch / sex-tls callback which runs under
     * the window's authenticated +net and Shields policy.
     */
    SexosNetResponse resp{};
    int32_t rc = cb_.fetch(cb_.userdata,
                           method.empty() ? "GET" : method.c_str(),
                           url.c_str(),
                           headers_raw.c_str(),
                           body,
                           body_len,
                           &resp);
    result.status_code = resp.status_code;
    result.err_code = rc != 0 ? rc : resp.err_code;
    if (resp.final_url)
        result.final_url = resp.final_url;
    else
        result.final_url = url;
    if (resp.body && resp.body_len > 0)
        result.body.assign(resp.body, resp.body + resp.body_len);
    if (cb_.free_response)
        cb_.free_response(cb_.userdata, &resp);
    return result;
}

} // namespace sexos_webkit
