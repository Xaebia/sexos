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
cat > "$TEST_DIR/sex_pdx_stub.rs" <<'RS'
#![allow(dead_code)]
#[macro_export]
macro_rules! serial_record { ($($t:tt)*) => {{ let _ = core::format_args!($($t)*); }}; }
pub mod memory_region {
    #[derive(Clone, Copy)]
    pub struct RegionView { pub region_id: u64, pub virtual_address: u64, pub length: u64, pub dma_address: Option<u64> }
}
pub mod sound_mixer {
    pub const SPEAKER: u8 = 0; pub const HEADPHONE: u8 = 1; pub const LINE_OUT: u8 = 2; pub const MONITOR: u8 = 3;
    pub const OUTPUTS_MAX: usize = 6;
    pub fn outputs(_selected: u64, _kinds: &[u8]) -> u64 { 0 }
}
static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn get_ticks() -> u64 { TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }
pub fn sys_yield() {}
RS
rustc --edition=2021 --crate-type rlib --crate-name sex_pdx "$TEST_DIR/sex_pdx_stub.rs" -o "$TEST_DIR/libsex_pdx.rlib"
rustc --edition=2021 --crate-type rlib --crate-name sex_hda_realtek crates/sex-hda-realtek/src/lib.rs -o "$TEST_DIR/libsex_hda_realtek.rlib"
rustc --edition=2021 --cfg device_model --test tests/bell_hda_power.rs \
  --extern "sex_pdx=$TEST_DIR/libsex_pdx.rlib" \
  --extern "sex_hda_realtek=$TEST_DIR/libsex_hda_realtek.rlib" \
  -o "$TEST_DIR/bell-hda-power"
"$TEST_DIR/bell-hda-power"
# Bell's DSP blocks (megawave port): not in the live mix yet, tested on the host.
for m in audio_dsp eq convolver compressor_bus routing audio_pipeline; do
  rustc --edition=2021 --test -D warnings "servers/sexbell/src/$m.rs" -o "$TEST_DIR/bell-$m"
  "$TEST_DIR/bell-$m"
done
