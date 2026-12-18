/* SPDX-License-Identifier: MIT */
#ifndef SEXOS_NVK_PDX_H
#define SEXOS_NVK_PDX_H 1

#include "sexos_nvk_service.h"

/* The real GPU service, reached through sexos_nvk_platform.h. A program's
 * sexos_nvk_service_get() returns this. */
const struct sexos_nvk_service *sexos_nvk_pdx_service(void);

#endif
