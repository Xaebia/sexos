#!/usr/bin/env bash
# Bell's rate conversion on the host: pitch, length and seamless joins.
set -euo pipefail
cd "$(dirname "$0")/.."
TEST_DIR="$(mktemp -d)"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test tests/bell_resample.rs -o "$TEST_DIR/bell-resample"
"$TEST_DIR/bell-resample"
rustc --edition=2021 --test tests/bell_jack.rs -o "$TEST_DIR/bell-jack"
"$TEST_DIR/bell-jack"
rustc --edition=2021 --test tests/bell_hdmi.rs -o "$TEST_DIR/bell-hdmi"
"$TEST_DIR/bell-hdmi"
rustc --edition=2021 --test tests/usb_audio.rs -o "$TEST_DIR/usb-audio"
"$TEST_DIR/usb-audio"
rustc --edition=2021 --test tests/bell_mic.rs -o "$TEST_DIR/bell-mic"
"$TEST_DIR/bell-mic"
cat > "$TEST_DIR/sex_pdx_stub.rs" <<EOF
#![no_std]
#[allow(dead_code)]
#[path = "$PWD/crates/sex-pdx/src/memory_region.rs"]
pub mod memory_region;
pub fn get_ticks() -> u64 {
    use core::sync::atomic::{AtomicU64, Ordering};
    static T: AtomicU64 = AtomicU64::new(1);
    T.fetch_add(1, Ordering::Relaxed)
}
pub fn sys_yield() {}
#[macro_export]
macro_rules! serial_record { (\$(\$t:tt)*) => {{ let _ = core::format_args!(\$(\$t)*); }}; }
EOF
rustc --edition=2021 --crate-type rlib --crate-name sex_pdx "$TEST_DIR/sex_pdx_stub.rs" -o "$TEST_DIR/libsex_pdx.rlib"
rustc --edition=2021 --crate-type rlib --crate-name sex_hda_realtek crates/sex-hda-realtek/src/lib.rs -o "$TEST_DIR/libsex_hda_realtek.rlib"
rustc --edition=2021 --test -D warnings --cfg device_model tests/bell_hda_power.rs \
  --extern sex_pdx="$TEST_DIR/libsex_pdx.rlib" \
  --extern sex_hda_realtek="$TEST_DIR/libsex_hda_realtek.rlib" \
  -o "$TEST_DIR/bell-hda-power"
"$TEST_DIR/bell-hda-power"
# Bell's DSP blocks (megawave port): not in the live mix yet, tested on the host.
for m in audio_dsp eq convolver compressor_bus routing audio_pipeline; do
  rustc --edition=2021 --test -D warnings "servers/sexbell/src/$m.rs" -o "$TEST_DIR/bell-$m"
  "$TEST_DIR/bell-$m"
done
