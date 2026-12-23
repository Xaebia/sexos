# SPDX-License-Identifier: GPL-3.0-only
# GpuPowerSource::tell adds one bounded (100 ms) call_gpu_driver per AC change and per minute inside the sensor pass; the loop's 64-tick self wait and its receipts are unchanged, 2026-12-23
PIN = ('acpi', '8602b3a528c16997ccb3954cb30325efe7ac78e0c48a035cfea057567c48f56b', 'bd1d13ffcd8f6a2eba9148dc9d1fe6739d84ef86af171c4edd0942ee735a5499')
