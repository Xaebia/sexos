/* SPDX-License-Identifier: GPL-3.0-only */
/*
 * Minimal SexOS bridge smoke test: links sexos_jsc_bridge + JavaScriptCore,
 * evaluates `6 * 7` via sexos_jsc_eval_script, and checks `42`.
 */
#include "sexos_host_platform.h"
#include "sexos_jsc_bridge.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    if (sexos_jsc_is_available() != 1) {
        fprintf(stderr, "[jsc.smoke_eval] bridge unavailable\n");
        return 1;
    }
    if (sexos_webcore_is_full_engine() != 0) {
        fprintf(stderr, "[jsc.smoke_eval] unexpected full_engine=1\n");
        return 1;
    }
    SexosJscVm *vm = sexos_jsc_create(NULL, NULL);
    if (!vm) {
        fprintf(stderr, "[jsc.smoke_eval] failed to create SexosJscVm\n");
        return 1;
    }
    char out[128] = {0};
    size_t out_len = 0;
    int32_t rc = sexos_jsc_eval_script(vm, "6 * 7", "smoke_eval.js", 1, out, sizeof(out), &out_len);
    int gc_rc = sexos_jsc_gc(vm);
    sexos_jsc_destroy(vm);
    if (rc != 0 || gc_rc != 0 || strcmp(out, "42") != 0) {
        fprintf(stderr, "[jsc.smoke_eval] unexpected eval rc=%d gc=%d out='%s'\n", rc, gc_rc, out);
        return 1;
    }
    printf("[jsc.smoke_eval] 6*7=%s version=%s ok=1\n", out, sexos_jsc_runtime_version());
    return 0;
}
