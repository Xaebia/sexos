// SPDX-License-Identifier: GPL-3.0-only
//! Intel Gen12 (Tiger Lake) GT RC6 enablement.
//!
//! Without GT RC6 enabled, the integrated GPU stays in RC0 (awake) and holds the
//! SoC package out of PC3/PC6/PC8/PC10 even when all CPU cores are idle.
//!
//! This module maps only the four 4 KiB MMIO pages needed for GT forcewake and
//! RC6 programming — never the display register range (`0x44000..0xCFFFF`,
//! `DC_STATE_EN`, `PWR_WELL_CTL`, pipes/planes) — and follows the Gen12 RC6
//! sequence (`gen12_rc6_enable`), keeping render/media power gating off
//! (`GEN9_PG_ENABLE = 0`) for safety.

use crate::boot_memory::kernel_mmio;
use crate::hal::acpi::stall_us;
use crate::hal::pci::PciDevice;
use crate::serial_println;

const MIN_BAR0_LEN: u64 = 16 * 1024 * 1024;
const PCI_CMD_MEM_SPACE: u32 = 0x0002;

// 4 KiB MMIO page bases (strictly outside the 0x44000..0xCFFFF display range).
const PAGE_RENDER_FW: u64 = 0x0000_0000;
const PAGE_GT_RC6: u64 = 0x0000_A000;
const PAGE_GT_FW_ACK: u64 = 0x0013_0000;
const PAGE_GT_STATUS: u64 = 0x0013_8000;

// GT forcewake and RC6 register offsets within BAR0 (GTTMMADR).
const FORCEWAKE_ACK_RENDER_GEN9: u32 = 0x0000_0D84;
const GEN6_RC_CONTROL: u32 = 0x0000_A090;
const GEN6_RC_STATE: u32 = 0x0000_A094;
const GEN6_RC6_WAKE_RATE_LIMIT: u32 = 0x0000_A098;
const GEN10_MEDIA_WAKE_RATE_LIMIT: u32 = 0x0000_A09C;
const GEN6_RC_EVALUATION_INTERVAL: u32 = 0x0000_A0A0;
const GEN6_RC_IDLE_HYSTERSIS: u32 = 0x0000_A0A4;
const GEN6_RC6_THRESHOLD: u32 = 0x0000_A0AC;
const FORCEWAKE_GT_GEN9: u32 = 0x0000_A188;
const GEN9_PG_ENABLE: u32 = 0x0000_A210;
const FORCEWAKE_ACK_GT_GEN9: u32 = 0x0013_0044;
const GEN6_GT_CORE_STATUS: u32 = 0x0013_8060;

// Masked forcewake bit 0 (kernel domain).
const FORCEWAKE_GT_SET: u32 = 0x0001_0001;
const FORCEWAKE_GT_CLEAR: u32 = 0x0001_0000;
const FORCEWAKE_ACK_BIT: u32 = 1 << 0;

// GEN6_RC_CONTROL bits: HW_MODE (bit 31) | RC6_ENABLE (bit 18).
const GEN6_RC_CTL_HW_MODE: u32 = 1 << 31;
const GEN6_RC_CTL_RC6_ENABLE: u32 = 1 << 18;
const GEN12_RC_CONTROL_ENABLE: u32 = GEN6_RC_CTL_HW_MODE | GEN6_RC_CTL_RC6_ENABLE;

// Gen12 RC6 timing parameters (matching i915 gen12_rc6_enable).
const RC6_WAKE_RATE_LIMIT_VAL: u32 = (54 << 16) | 85;
const MEDIA_WAKE_RATE_LIMIT_VAL: u32 = 150;
const RC_EVALUATION_INTERVAL_VAL: u32 = 125_000;
const RC_IDLE_HYSTERSIS_VAL: u32 = 25;
const RC6_THRESHOLD_VAL: u32 = 50_000;

const FORCEWAKE_POLL_STEP_US: u64 = 10;
const FORCEWAKE_TIMEOUT_US: u64 = 50_000;
const POST_RELEASE_WAIT_US: u64 = 50_000;

struct Rc6Pages {
    render_fw: u64,
    gt_rc6: u64,
    gt_fw_ack: u64,
    gt_status: u64,
}

impl Rc6Pages {
    fn map(bar0: u64) -> Self {
        Self {
            render_fw: kernel_mmio(bar0 + PAGE_RENDER_FW, 4096),
            gt_rc6: kernel_mmio(bar0 + PAGE_GT_RC6, 4096),
            gt_fw_ack: kernel_mmio(bar0 + PAGE_GT_FW_ACK, 4096),
            gt_status: kernel_mmio(bar0 + PAGE_GT_STATUS, 4096),
        }
    }

    fn resolve(&self, offset: u32) -> u64 {
        let page = (offset as u64) & !0xFFF;
        let in_page = (offset as u64) & 0xFFF;
        let base = match page {
            PAGE_RENDER_FW => self.render_fw,
            PAGE_GT_RC6 => self.gt_rc6,
            PAGE_GT_FW_ACK => self.gt_fw_ack,
            PAGE_GT_STATUS => self.gt_status,
            _ => unreachable!("intel_rc6: unmapped register offset"),
        };
        base + in_page
    }

    fn read(&self, offset: u32) -> u32 {
        unsafe { core::ptr::read_volatile(self.resolve(offset) as *const u32) }
    }

    fn write(&self, offset: u32, value: u32) {
        unsafe { core::ptr::write_volatile(self.resolve(offset) as *mut u32, value) }
    }
}

/// Enable GT RC6 on supported Intel Gen12 (Tiger Lake) integrated GPUs.
///
/// Must be called during BOOT (while `kernel_mmio` is available) and is skipped
/// in `safe_start`. Never touches display registers.
pub fn enable(dev: &PciDevice) {
    if !sex_gpu_intel::supported(dev.vendor_id, dev.device_id) {
        return;
    }
    if crate::safe_start() {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=safe_start", dev.device_id);
        return;
    }

    let cmd = dev.read_u32(0x04) & 0xFFFF;
    if cmd & PCI_CMD_MEM_SPACE == 0 {
        serial_println!(
            "[intel.rc6.skip] dev=0x{:04x} reason=mem_space_off cmd=0x{:04x}",
            dev.device_id,
            cmd
        );
        return;
    }

    let Some((bar0, bar_len)) = dev.probe_boot_bar_any(0) else {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=no_bar0", dev.device_id);
        return;
    };
    if bar0 == 0 || bar_len < MIN_BAR0_LEN {
        serial_println!(
            "[intel.rc6.skip] dev=0x{:04x} reason=bar0_small bar0=0x{:x} len=0x{:x}",
            dev.device_id,
            bar0,
            bar_len
        );
        return;
    }

    let mmio = Rc6Pages::map(bar0);

    let ctrl_before = mmio.read(GEN6_RC_CONTROL);
    let state_before = mmio.read(GEN6_RC_STATE);
    let gt_status_before = mmio.read(GEN6_GT_CORE_STATUS);
    let fw_gt_before = mmio.read(FORCEWAKE_ACK_GT_GEN9);
    let fw_ren_before = mmio.read(FORCEWAKE_ACK_RENDER_GEN9);

    if ctrl_before == u32::MAX
        || state_before == u32::MAX
        || gt_status_before == u32::MAX
        || fw_gt_before == u32::MAX
        || fw_ren_before == u32::MAX
    {
        serial_println!(
            "[intel.rc6.skip] dev=0x{:04x} reason=mmio_ff ctrl=0x{:08x} gt_status=0x{:08x} fw_gt=0x{:08x}",
            dev.device_id,
            ctrl_before,
            gt_status_before,
            fw_gt_before
        );
        return;
    }

    serial_println!(
        "[intel.rc6.before] dev=0x{:04x} ctrl=0x{:08x} state=0x{:08x} gt_status=0x{:08x} fw_gt=0x{:08x} fw_ren=0x{:08x}",
        dev.device_id,
        ctrl_before,
        state_before,
        gt_status_before,
        fw_gt_before,
        fw_ren_before
    );
    if fw_gt_before != 0 || fw_ren_before != 0 {
        serial_println!(
            "[intel.rc6.fw_held] dev=0x{:04x} fw_gt=0x{:08x} fw_ren=0x{:08x}",
            dev.device_id,
            fw_gt_before,
            fw_ren_before
        );
    }

    // Take GT forcewake (kernel bit 0) before programming GT RC6 registers.
    mmio.write(FORCEWAKE_GT_GEN9, FORCEWAKE_GT_SET);
    let mut acked = false;
    let mut fw_ack = 0u32;
    let polls = FORCEWAKE_TIMEOUT_US / FORCEWAKE_POLL_STEP_US;
    for _ in 0..=polls {
        fw_ack = mmio.read(FORCEWAKE_ACK_GT_GEN9);
        if fw_ack != u32::MAX && (fw_ack & FORCEWAKE_ACK_BIT) != 0 {
            acked = true;
            break;
        }
        stall_us(FORCEWAKE_POLL_STEP_US);
    }
    if !acked {
        mmio.write(FORCEWAKE_GT_GEN9, FORCEWAKE_GT_CLEAR);
        let _ = mmio.read(FORCEWAKE_ACK_GT_GEN9);
        serial_println!(
            "[intel.rc6.timeout] dev=0x{:04x} fw_gt=0x{:08x} gt_status=0x{:08x}",
            dev.device_id,
            fw_ack,
            mmio.read(GEN6_GT_CORE_STATUS)
        );
        return;
    }

    // Gen12 RC6 programming sequence (render/media PG intentionally kept off).
    mmio.write(GEN9_PG_ENABLE, 0);
    mmio.write(GEN6_RC_CONTROL, 0);
    mmio.write(GEN6_RC_STATE, 0);
    mmio.write(GEN6_RC6_WAKE_RATE_LIMIT, RC6_WAKE_RATE_LIMIT_VAL);
    mmio.write(GEN10_MEDIA_WAKE_RATE_LIMIT, MEDIA_WAKE_RATE_LIMIT_VAL);
    mmio.write(GEN6_RC_EVALUATION_INTERVAL, RC_EVALUATION_INTERVAL_VAL);
    mmio.write(GEN6_RC_IDLE_HYSTERSIS, RC_IDLE_HYSTERSIS_VAL);
    mmio.write(GEN6_RC6_THRESHOLD, RC6_THRESHOLD_VAL);
    mmio.write(GEN6_RC_CONTROL, GEN12_RC_CONTROL_ENABLE);
    // Posting read to ensure GT register writes land before dropping forcewake.
    let _ = mmio.read(GEN6_RC_CONTROL);

    // Release only GT forcewake bit 0 that we took.
    mmio.write(FORCEWAKE_GT_GEN9, FORCEWAKE_GT_CLEAR);
    let _ = mmio.read(FORCEWAKE_ACK_GT_GEN9);

    stall_us(POST_RELEASE_WAIT_US);

    let ctrl_after = mmio.read(GEN6_RC_CONTROL);
    let state_after = mmio.read(GEN6_RC_STATE);
    let gt_status_after = mmio.read(GEN6_GT_CORE_STATUS);
    let fw_gt_after = mmio.read(FORCEWAKE_ACK_GT_GEN9);

    serial_println!(
        "[intel.rc6.after] ctrl=0x{:08x} state=0x{:08x} gt_status=0x{:08x} fw_gt=0x{:08x}",
        ctrl_after,
        state_after,
        gt_status_after,
        fw_gt_after
    );
}
