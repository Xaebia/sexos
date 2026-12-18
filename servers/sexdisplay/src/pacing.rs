// SPDX-License-Identifier: GPL-3.0-only
//! Animation frame pacing and telemetry, backed by `sex-scanout-pacing`.

pub use sex_scanout_pacing::{
    DirtyRect, DirtyRectAccumulator, FrameMeter, ScanoutPacer, MAX_DIRTY_RECTS, MAX_REFRESH_MHZ,
    MIN_REFRESH_MHZ, SLOW_THRESHOLD_MS,
};

pub type Pacer = ScanoutPacer;
