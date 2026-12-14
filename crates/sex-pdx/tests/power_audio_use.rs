// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bell's AUDIO_USE right: one control, its own kind, nothing else.
use sex_pdx::power::*;

#[test]
fn audio_use_allows_only_audio_stream_counts() {
    assert!(audio_use(control_word(CTL_DGPU_USE, 2 | 1 << 3)));
    assert!(audio_use(control_word(CTL_DGPU_USE, 2)), "zero streams");
    assert!(!audio_use(control_word(CTL_DGPU_USE, 1 | 1 << 3)), "lit displays are the GPU driver's");
    assert!(!audio_use(control_word(CTL_DGPU_USE, 0 | 4 << 3)), "clients");
    assert!(!audio_use(control_word(CTL_DGPU, DGPU_ON)), "power the GPU");
    assert!(!audio_use(control_word(CTL_PROFILE, PROFILE_PERFORMANCE)), "CPU profile");
}
