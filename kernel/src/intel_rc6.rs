// SPDX-License-Identifier: GPL-3.0-only
//! Intel Gen12 (Tiger Lake) GT RC6 enablement (BAR0 GTTMMADR, outside display 0x44000..0xCFFFF).

use crate::boot_memory::kernel_mmio;
use crate::hal::acpi::stall_us;
use crate::hal::pci::PciDevice;
use crate::serial_println;

const MIN_BAR0_LEN: u64 = 16 * 1024 * 1024;
const PCI_CMD_MEM_SPACE: u32 = 0x0002;

const PAGE_RENDER_FW: u64 = 0x0000_0000;
const PAGE_GT_RC6: u64 = 0x0000_A000;
const PAGE_GT_FW_ACK: u64 = 0x0013_0000;
const PAGE_GT_STATUS: u64 = 0x0013_8000;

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
const GEN6_GT_GFX_RC6: u32 = 0x0013_8108;

const FORCEWAKE_GT_SET: u32 = 0x0001_0001;
const FORCEWAKE_GT_CLEAR: u32 = 0x0001_0000;
const FORCEWAKE_ACK_BIT: u32 = 1 << 0;
/// `GEN9_PG_ENABLE` (0xA210): follows Linux `drivers/gpu/drm/i915/gt/intel_rc6.c::gen11_rc6_enable()`
/// (`GEN9_RENDER_PG_ENABLE | GEN9_MEDIA_PG_ENABLE | GEN11_MEDIA_SAMPLER_PG_ENABLE` = `0x7`),
/// zeroed under GT forcewake before programming RC6 thresholds and written after `GEN6_RC_CONTROL`
/// is enabled, then followed by a posting read of `GEN6_RC_CONTROL` before clearing GT forcewake.
const GEN9_PG_ENABLE_VAL: u32 = 0x7;

/// GEN6_RC_CONTROL: HW_MODE (31) | EI_MODE(1) (27) | RC6_ENABLE (18) = 0x8804_0000.
/// Never omit EI_MODE(1): 0x8004_0000 forces GT into RC0 and blocks package C2+.
const GEN6_RC_CTL_HW_MODE: u32 = 1 << 31;
const GEN6_RC_CTL_EI_MODE_1: u32 = 1 << 27;
const GEN6_RC_CTL_RC6_ENABLE: u32 = 1 << 18;
const GEN12_RC_CONTROL_ENABLE: u32 =
    GEN6_RC_CTL_HW_MODE | GEN6_RC_CTL_EI_MODE_1 | GEN6_RC_CTL_RC6_ENABLE;

const RC6_WAKE_RATE_LIMIT_VAL: u32 = (54 << 16) | 85;
const MEDIA_WAKE_RATE_LIMIT_VAL: u32 = 150;
const RC_EVALUATION_INTERVAL_VAL: u32 = 125_000;
const RC_IDLE_HYSTERSIS_VAL: u32 = 25;
const RC6_THRESHOLD_VAL: u32 = 50_000;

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
        let base = match (offset as u64) & !0xFFF {
            PAGE_RENDER_FW => self.render_fw,
            PAGE_GT_RC6 => self.gt_rc6,
            PAGE_GT_FW_ACK => self.gt_fw_ack,
            PAGE_GT_STATUS => self.gt_status,
            _ => unreachable!("intel_rc6: unmapped offset"),
        };
        base + ((offset as u64) & 0xFFF)
    }

    fn read(&self, offset: u32) -> u32 {
        unsafe { core::ptr::read_volatile(self.resolve(offset) as *const u32) }
    }

    fn write(&self, offset: u32, value: u32) {
        unsafe { core::ptr::write_volatile(self.resolve(offset) as *mut u32, value) }
    }
}

fn is_tiger_lake(dev: &PciDevice) -> bool {
    dev.vendor_id == 0x8086
        && matches!(dev.device_id, 0x9a40 | 0x9a49 | 0x9a60 | 0x9a68 | 0x9a70 | 0x9a78)
}

/// Enable Gen12 GT RC6 during BOOT (skipped in `safe_start` and if already in RC6).
pub fn enable(dev: &PciDevice) {
    if !is_tiger_lake(dev) { return; }
    if crate::safe_start() {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=safe_start", dev.device_id);
        return;
    }
    let cmd = dev.read_u32(0x04) & 0xFFFF;
    if cmd & PCI_CMD_MEM_SPACE == 0 {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=mem_space_off cmd=0x{:04x}", dev.device_id, cmd);
        return;
    }
    let Some((bar0, bar_len)) = dev.probe_boot_bar_any(0) else {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=no_bar0", dev.device_id);
        return;
    };
    if bar0 == 0 || bar_len < MIN_BAR0_LEN {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=bar0_small bar0=0x{:x} len=0x{:x}", dev.device_id, bar0, bar_len);
        return;
    }

    let mmio = Rc6Pages::map(bar0);
    let ctrl_before = mmio.read(GEN6_RC_CONTROL);
    let state_before = mmio.read(GEN6_RC_STATE);
    let gt_status_before = mmio.read(GEN6_GT_CORE_STATUS);
    let fw_gt_before = mmio.read(FORCEWAKE_ACK_GT_GEN9);
    let fw_ren_before = mmio.read(FORCEWAKE_ACK_RENDER_GEN9);
    if [ctrl_before, state_before, gt_status_before, fw_gt_before, fw_ren_before].contains(&u32::MAX) {
        serial_println!("[intel.rc6.skip] dev=0x{:04x} reason=mmio_ff", dev.device_id);
        return;
    }
    serial_println!(
        "[intel.rc6.before] dev=0x{:04x} ctrl=0x{:08x} state=0x{:08x} gt_status=0x{:08x} fw_gt=0x{:08x} fw_ren=0x{:08x}",
        dev.device_id, ctrl_before, state_before, gt_status_before, fw_gt_before, fw_ren_before
    );

    // If firmware already has GT parked in RC6 (gt_status[2:0] == 3), keep it untouched.
    if (gt_status_before & 0x7) == 3 && (ctrl_before & GEN12_RC_CONTROL_ENABLE) == GEN12_RC_CONTROL_ENABLE {
        serial_println!(
            "[intel.rc6.keep] dev=0x{:04x} ctrl=0x{:08x} gt_status=0x{:08x} reason=already_rc6",
            dev.device_id, ctrl_before, gt_status_before
        );
        return;
    }

    mmio.write(FORCEWAKE_GT_GEN9, FORCEWAKE_GT_SET);
    let mut acked = false;
    let mut fw_ack = 0u32;
    for _ in 0..=5000 {
        fw_ack = mmio.read(FORCEWAKE_ACK_GT_GEN9);
        if fw_ack != u32::MAX && (fw_ack & FORCEWAKE_ACK_BIT) != 0 {
            acked = true;
            break;
        }
        stall_us(10);
    }
    if !acked {
        mmio.write(FORCEWAKE_GT_GEN9, FORCEWAKE_GT_CLEAR);
        let _ = mmio.read(FORCEWAKE_ACK_GT_GEN9);
        serial_println!("[intel.rc6.timeout] dev=0x{:04x} fw_gt=0x{:08x} gt_status=0x{:08x}", dev.device_id, fw_ack, mmio.read(GEN6_GT_CORE_STATUS));
        return;
    }

    mmio.write(GEN9_PG_ENABLE, 0);
    mmio.write(GEN6_RC_CONTROL, 0);
    mmio.write(GEN6_RC_STATE, 0);
    mmio.write(GEN6_RC6_WAKE_RATE_LIMIT, RC6_WAKE_RATE_LIMIT_VAL);
    mmio.write(GEN10_MEDIA_WAKE_RATE_LIMIT, MEDIA_WAKE_RATE_LIMIT_VAL);
    mmio.write(GEN6_RC_EVALUATION_INTERVAL, RC_EVALUATION_INTERVAL_VAL);
    mmio.write(GEN6_RC_IDLE_HYSTERSIS, RC_IDLE_HYSTERSIS_VAL);
    mmio.write(GEN6_RC6_THRESHOLD, RC6_THRESHOLD_VAL);
    mmio.write(GEN6_RC_CONTROL, GEN12_RC_CONTROL_ENABLE);
    mmio.write(GEN9_PG_ENABLE, GEN9_PG_ENABLE_VAL);
    let _ = mmio.read(GEN6_RC_CONTROL);

    mmio.write(FORCEWAKE_GT_GEN9, FORCEWAKE_GT_CLEAR);
    let _ = mmio.read(FORCEWAKE_ACK_GT_GEN9);
    stall_us(50_000);

    let ctrl_after = mmio.read(GEN6_RC_CONTROL);
    let state_after = mmio.read(GEN6_RC_STATE);
    let gt_status_after = mmio.read(GEN6_GT_CORE_STATUS);
    let fw_gt_after = mmio.read(FORCEWAKE_ACK_GT_GEN9);
    let rc6_res = mmio.read(GEN6_GT_GFX_RC6);
    let wake_guard_ok = (ctrl_after & GEN12_RC_CONTROL_ENABLE) == GEN12_RC_CONTROL_ENABLE
        && (fw_gt_after & FORCEWAKE_ACK_BIT) == 0;
    serial_println!(
        "[intel.rc6.after] ctrl=0x{:08x} state=0x{:08x} gt_status=0x{:08x} fw_gt=0x{:08x} pg=0x{:x} rc6_res={} ei_mode={} wake_guard={}",
        ctrl_after, state_after, gt_status_after, fw_gt_after, GEN9_PG_ENABLE_VAL, rc6_res,
        ((ctrl_after & GEN6_RC_CTL_EI_MODE_1) != 0) as u8, wake_guard_ok as u8
    );
}
