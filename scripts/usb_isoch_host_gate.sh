#!/usr/bin/env bash
# sexusb isochronous transfers (endpoint parameters, Isoch TRBs) and the UVC camera scan, on the host.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sexos-usb-isoch.XXXXXX")"
trap 'rm -rf "$TEST_DIR"' EXIT
rustc --edition=2021 --test -O -C overflow-checks=on -A dead_code "$ROOT_DIR/tests/sexusb_isoch.rs" -o "$TEST_DIR/tests"
"$TEST_DIR/tests"

cat > "$TEST_DIR/sex_pdx_stub.rs" <<'RS'
#![allow(dead_code)]
#[macro_export]
macro_rules! serial_record { ($($t:tt)*) => {{ let _ = core::format_args!($($t)*); }}; }
pub const SLOT_USB_HOST: u64 = 0x2000;
pub mod dma_pool {
    #[derive(Clone, Copy)]
    pub struct Buf { pub physical_address: u64, pub virtual_address: u64 }
    pub struct DmaRegionPool { pub base: u64, pub phys: u64 }
    impl DmaRegionPool {
        pub fn reserve(&mut self, bytes: u64) -> Result<Buf, ()> {
            let b = Buf { physical_address: self.phys, virtual_address: self.base };
            self.phys += bytes;
            self.base += bytes;
            Ok(b)
        }
    }
}
pub mod device {
    pub fn irq_take() -> u64 { 0 }
}
static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn get_ticks() -> u64 { TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }
pub fn sys_wait_self_ticks(_ticks: u64) -> Result<(), u64> { Ok(()) }
pub fn sys_yield() {}
RS
rustc --edition=2021 --crate-type rlib --crate-name sex_pdx "$TEST_DIR/sex_pdx_stub.rs" -o "$TEST_DIR/libsex_pdx.rlib"
rustc --edition=2021 --test -O -C overflow-checks=on "$ROOT_DIR/tests/usb_xhci_sleep.rs" \
  --extern "sex_pdx=$TEST_DIR/libsex_pdx.rlib" -o "$TEST_DIR/xhci-sleep"
"$TEST_DIR/xhci-sleep"
