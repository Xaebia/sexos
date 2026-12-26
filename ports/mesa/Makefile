# SPDX-License-Identifier: MIT
# Host checks for the SexOS side of the Mesa port.
CC ?= cc
OUT ?= /tmp/sexos-mesa-check
CFLAGS = -std=c11 -D_ISOC11_SOURCE -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O1 -g $(SANITIZE)
check:
	mkdir -p $(OUT)
	python3 check_wire.py
	$(CC) $(CFLAGS) winsys/test_ring.c -o $(OUT)/test_ring
	$(OUT)/test_ring
	$(CC) $(CFLAGS) winsys/test_mem.c winsys/sexos_nvk_mem.c -o $(OUT)/test_mem
	$(OUT)/test_mem
	$(CC) $(CFLAGS) winsys/test_sync.c winsys/sexos_nvk_sync.c -o $(OUT)/test_sync
	$(OUT)/test_sync
	$(CC) $(CFLAGS) winsys/test_ctx.c winsys/sexos_nvk_ctx.c winsys/sexos_nvk_sync.c winsys/sexos_nvk_mem.c -o $(OUT)/test_ctx
	$(OUT)/test_ctx
	$(CC) $(CFLAGS) -I../mesa-nvk winsys/test_pdx.c winsys/sexos_nvk_pdx.c winsys/sexos_nvk_ctx.c winsys/sexos_nvk_sync.c winsys/sexos_nvk_mem.c winsys/sexos_nvk_late.c ../mesa-nvk/device_info_v2.c -o $(OUT)/test_pdx
	$(OUT)/test_pdx
	$(CC) $(CFLAGS) winsys/test_late.c winsys/sexos_nvk_late.c -lpthread -o $(OUT)/test_late
	$(OUT)/test_late
	$(CC) $(CFLAGS) winsys/test_cache.c winsys/sexos_nvk_cache.c -o $(OUT)/test_cache
	$(OUT)/test_cache
	$(CC) $(CFLAGS) winsys/test_swapchain.c winsys/sexos_nvk_swapchain.c -o $(OUT)/test_swapchain
	$(OUT)/test_swapchain
	$(CC) $(CFLAGS) winsys/test_wsi.c winsys/sexos_nvk_wsi.c winsys/sexos_nvk_swapchain.c -o $(OUT)/test_wsi
	$(OUT)/test_wsi
.PHONY: check

# The NVKMD back end against Mesa's real headers and a model GPU service.
#   make check-mesa MESA_SRC=<mesa-26.3.3 tree> MESA_GEN=<build dir with generated headers>
MESA_INC = -Iwinsys -I$(MESA_SRC)/src -I$(MESA_SRC)/include -I$(MESA_SRC)/src/nouveau/vulkan \
  -I$(MESA_SRC)/src/nouveau/headers -I$(MESA_SRC)/src/nouveau/headers/nvidia/classes -I$(MESA_SRC)/src/vulkan/runtime -I$(MESA_SRC)/src/vulkan/util \
  -I$(MESA_SRC)/src/util -I$(MESA_GEN)/src/vulkan/runtime -I$(MESA_GEN)/src/vulkan/util \
  -I$(MESA_GEN)/src -I$(MESA_GEN)/src/nouveau/vulkan -I$(MESA_GEN)/src/nouveau/headers
MESA_DEF = -std=gnu11 -DHAVE_ENDIAN_H -D_GNU_SOURCE -DHAVE_SECURE_GETENV -DHAVE_STRUCT_TIMESPEC \
  -DHAVE_PTHREAD -DHAVE_TIMESPEC_GET -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0
MESA_UTIL = nouveau/vulkan/nvkmd/nvkmd.c util/vma.c util/os_time.c vulkan/runtime/vk_sync.c \
  util/simple_mtx.c util/u_call_once.c c11/impl/threads_posix.c c11/impl/time.c util/rb_tree.c util/futex.c \
  util/cache_ops_null.c vulkan/runtime/vk_sync_dummy.c vulkan/runtime/vk_sync_binary.c \
  vulkan/runtime/vk_sync_timeline.c util/cnd_monotonic.c util/u_queue.c util/u_thread.c
check-mesa:
	mkdir -p $(OUT)
	$(CC) $(MESA_DEF) -g -O1 -Wall -Werror -Wno-unused-parameter -Wno-unused-function $(SANITIZE) $(MESA_INC) \
	  winsys/test_nvkmd.c winsys/nvkmd_sexos.c winsys/sexos_nvk_ctx.c winsys/sexos_nvk_sync.c winsys/sexos_nvk_mem.c \
	  $(addprefix $(MESA_SRC)/src/,$(MESA_UTIL)) -o $(OUT)/test_nvkmd -lpthread
	$(OUT)/test_nvkmd
.PHONY: check-mesa

# The scene check's expected pixels, on any host Vulkan driver (CI and port
# containers use lavapipe: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json).
# Not part of `check`: it needs a Vulkan loader and takes about 10 s.
check-scene-host:
	mkdir -p $(OUT)
	$(CC) -std=c11 -O1 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DSEXOS_NVK_SCENE_HOST \
		winsys/sexos_nvk_scene_check.c -lvulkan -o $(OUT)/scene_host
	$(OUT)/scene_host
.PHONY: check-scene-host

# Ray-query check (VK_KHR_ray_query on the Rays House scene) on any host
# Vulkan driver with ray queries (lavapipe in CI and port containers).
check-rayquery-host:
	mkdir -p $(OUT)
	$(CC) -std=c11 -O1 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DSEXOS_NVK_RQ_HOST \
		winsys/sexos_nvk_rayquery_check.c -lvulkan -lm -o $(OUT)/rayquery_host
	$(OUT)/rayquery_host
.PHONY: check-rayquery-host

# RTX speed check (SM clock estimate from the FP32 rate, VRAM bandwidth) on any
# host Vulkan driver; on lavapipe it only proves the program runs (3 short rounds).
check-speed-host:
	mkdir -p $(OUT)
	$(CC) -std=c11 -O1 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DSEXOS_NVK_SPEED_HOST \
		winsys/sexos_nvk_speed_check.c -lvulkan -o $(OUT)/speed_host
	$(OUT)/speed_host 3 32
.PHONY: check-speed-host

# Scratch memory growing under a running job, on any host Vulkan driver (this checks
# the program and its numbers; the driver under test is NVK on the x17).
check-scratch-host:
	mkdir -p $(OUT)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DSEXOS_NVK_SCRATCH_HOST \
		winsys/sexos_nvk_scratch_check.c -lvulkan -o $(OUT)/scratch_host
	$(OUT)/scratch_host 2 50
.PHONY: check-scratch-host

# Late steering (sexos_nvk_late_check.c) on any host Vulkan driver, with a model of
# the window: the latch, the pictures and after_submit are real, the times are not.
check-late-host:
	mkdir -p $(OUT)
	$(CC) -std=gnu11 -O1 -Wall -Wextra -Werror -DSEXOS_NVK_LATE_HOST \
		winsys/sexos_nvk_late_check.c winsys/sexos_nvk_late.c -lvulkan -lm -lpthread -o $(OUT)/late_host
	$(OUT)/late_host
.PHONY: check-late-host

# Ray tracing pipeline check (VK_KHR_ray_tracing_pipeline, every stage kind)
# against the answers lavapipe gave (winsys/sexos_nvk_rtpipe_check_expect.h).
check-rtpipe-host:
	mkdir -p $(OUT)
	$(CC) -std=c11 -O1 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DSEXOS_NVK_RQ_HOST \
		winsys/sexos_nvk_rtpipe_check.c -lvulkan -lm -o $(OUT)/rtpipe_host
	$(OUT)/rtpipe_host
.PHONY: check-rtpipe-host

# TTU probe plumbing on any host driver (outputs are zero without the NVK
# probe pass; the real answers come from the RTX 3070, see winsys/TTU_CHECK.md).
check-ttu-host:
	mkdir -p $(OUT)
	$(CC) -std=c11 -O1 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DSEXOS_NVK_TTU_HOST \
		winsys/sexos_nvk_ttu_check.c -lvulkan -lm -o $(OUT)/ttu_host
	$(OUT)/ttu_host
.PHONY: check-ttu-host
