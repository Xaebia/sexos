# SPDX-License-Identifier: GPL-3.0-only
# Merge of the boot image capture change (PR 1504: capture_boot_image takes segment spans from the shared image parse) with the GPU memory loan (PR 1501: watches, end_loans). Both were pinned separately; no observer path changed by the merge., 2026-12-18
PIN = ('observer', 'kernel/src/app_resources.rs', '619838006bec92261fcea4daf28b116b62f1fbe4bf182e5a8712f939895fca31')
