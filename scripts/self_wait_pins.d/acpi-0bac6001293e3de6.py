# SPDX-License-Identifier: GPL-3.0-only
# GpuPowerSource::tell adds one bounded (100 ms) call_gpu_driver per AC change and per minute inside the sensor pass, merged with master's residency module; the loop's 64-tick self wait and its receipts are unchanged, 2026-12-24
PIN = ('acpi', '58ab14dbdf6f440cf434cc3829f90112c314ca5085a9827e0950452fbce39166', 'bd1d13ffcd8f6a2eba9148dc9d1fe6739d84ef86af171c4edd0942ee735a5499')
