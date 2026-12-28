# SPDX-License-Identifier: GPL-3.0-only
# ap_s3_entry calls views::s3_reset_core before AP_S3_ACK; wait shape unchanged, 2026-12-28
PIN = ('timed', 'kernel/src/smp.rs', 'da015a0f7806b439c58398f17ae31dee0d5dbe002ac914310e3f9935c7be8d7a')
