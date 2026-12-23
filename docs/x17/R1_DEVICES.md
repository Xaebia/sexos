# Alienware x17 R1: every part, and what proves it works

Megawave 6 lane P2 (`#1557`). One row per part of the x17 R1 we test on, synced with
[`docs/HARDWARE.md`](../HARDWARE.md) (generated from `crates/sex-hwdb`). "Proven"
means an x17 boot log shows it working on silicon; "wired / host-tested" means the
driver, protocol validation, and replay/unit tests are wired into the service on master,
while physical-silicon visual/audio/hot-plug confirmation on the x17 R1 remains pending.
Evidence lines quote the x17 v421 boot (`/mnt/project-files/hw-replay/x17-v421-boot-tether-2026-12-12.log`)
unless noted otherwise.

| Part | Id | Driver (Linux provenance) | State | Evidence / Host test / Replay trace | Physical-silicon gap, owner |
|---|---|---|---|---|---|
| NVMe SSD (Micron 2300 1 TB, or Samsung) | `1344:5405` | `sexdrive` (`drivers/nvme/host/pci.c`) | proven | `[sexdrive.nvme.drive] ... mdts=9`; `crates/sex-nvme` + `#1411` replay trace | - |
| microSD card reader | USB `0bda:0328` (Realtek "Generic- SD/MMC CRW", SuperSpeed) | `sexusb` mass storage (`drivers/usb/storage/scsiglue.c`) | proven read; hot-plug QEMU-proved | `[sexusb.storage] slot=1 disk=0 name="Generic- SD/MMC CRW" ... mib=1908500`; `usb_storage_gate.py` (`#1586`) | Physical card pull/reinsert on x17 (`#1586`) |
| Webcam (720p) | USB `0c45:6d18` | `sexusb` UVC + `sexuvc` (`drivers/media/usb/uvc/`) | enumerated, formats read | `[sexusb.uvc.format] slot=6 index=1 format=mjpeg ... max=1280x720`; `tests/sexusb_uvc.rs`, `tests/sexusb_isoch.rs` | Streaming proof & IR camera (`#1547`) |
| Built-in mics (DMIC via audio DSP) | `8086:43c8` | `sexbell` SOF (`sound/soc/sof/intel/hda.c`) | wired / host-tested; DSP boots | `[bell.dsp] ready inputs=7 outputs=9 capture_stream=1`; `servers/sexbell/src/mic.rs` (`card_mic_count`, `select_capture_source`), `tests/bell_sof_hdmi_routing.rs` | Physical DMIC capture period proof on x17 (P3) |
| Speakers, headphone jack (ALC289/ALC215) | `8086:43c8` codec `10ec0289` | `sexbell` HDA (`sound/pci/hda/patch_realtek.c`) | proven | `[bell.sound.ready] card=hda ... rate=48000`; `tests/bell_mic.rs`, `tests/bell_jack.rs`, `fuzz/drivers/tests/hw_replay_hda.rs` | - |
| Intel HDMI/DP audio (iGPU) | codec `80862812` | `sexbell` HDA (`sound/pci/hda/patch_hdmi.c`) | found / host-tested | `[bell.hda.display] codec=2 pin=4 converter=3 kind=DisplayPort`; `tests/bell_hdmi.rs` | Physical external monitor output test |
| RTX HDMI audio | `10de:228b` | `sexbell` + `sexgpu-nv` (`sound/pci/hda/hda_intel.c`) | Bell isolation helper wired; kernel/GPU IOMMU on `#1415` | `servers/sexbell/src/hdmi_route.rs` (`IsolationBoundary`, `check_peer`), `servers/sexbell/src/routing.rs`, `tests/bell_sof_hdmi_routing.rs` | Physical `sexgpu-nv` + `kernel/src/iommu.rs` (`SLOT_DISPLAY_HDA_DMA`) isolation receipt (`#1415`) |
| Wi-Fi 6E (Killer AX1675x / AX210) | `8086:2725` | `sexnet` `sex-wifi` (`drivers/net/wireless/intel/iwlwifi/`) | proven | `[wifi.ready] ... channels=110`; `crates/sex-wifi/tests/hw_replay.rs` | WPA3/802.1X (P4) |
| Bluetooth (same card) | USB `8087:0032` | `Cufflinks` + `sexusb` (`drivers/bluetooth/btusb.c`) | controller up | `[cufflinks.firmware] state=operational` | A2DP AAC/HFP (P3, `#1547`) |
| 2.5 GbE (Killer E3100G, RTL8125) | `10ec:3000` | `sexnet` (`drivers/net/ethernet/realtek/r8169_main.c`) | proven | `[sexnet.nic.prepare] ... to=Quiescent`; `tests/sexnet_realtek.rs` | - |
| Touchpad (I2C HID, Synaptics `06cb:ce61`) | `8086:43e8` | `sexinput` (`drivers/hid/i2c-hid/`) | proven (5 fingers, PTP) | `vid=0x06cb pid=0xce61 ... mode=ptp fingers=5`; `crates/sex-i2c-dw`, `crates/sex-hid-touch` | Interrupt line (`irq=none reason=gpio_not_apic_routed`, polled) |
| Keyboard lights (AlienFX) | USB `187c:0550` | `sexusb` (`servers/sexusb/src/alienfx.rs`, HID ELC) | wired / host-tested | `[sexusb.hid.descriptor] slot=4 vendor=0x187c product=0x0550 ... descriptor_bytes=25`; wired `[sexusb.alienfx]`, `tests/alienfx.rs` | Physical x17 LED visual & sleep/wake receipt |
| Fans and power profiles (AWCC) | ACPI `\_SB_.AMW1` WMAX | `sexacpi` (`drivers/platform/x86/dell/alienware-wmi-wmax.c`) | read + curve safety floor wired / host-tested | `[sexacpi.awcc] ... fans=4 sensors=2 profiles=5`; `crates/sex-laptop/src/awcc.rs`, `servers/sexacpi/src/fan_curve.rs`, `wmi.rs` (`[sexacpi.awcc.curve]`) | Physical x17 live custom-curve RPM receipt (`#1274`) |
| Battery, AC, lid, backlight | ACPI EC | `sexacpi` (`drivers/acpi/battery.c`, `ac.c`, `button.c`) | proven | `[sexacpi.ready] ... batteries=1 ac=1 lids=1 ... backlight=1` | Battery row (megawave 5 N2) |
| Thunderbolt 4 / USB-C | `8086:9a1f` | `sexusb` + `sex-thunderbolt` (`drivers/thunderbolt/icm.c`) | NHI found / host-tested | `[sexusb.thunderbolt] nhi=1`; `crates/sex-thunderbolt/tests/icm.rs` | Physical dock & DP monitor plug receipt (`#1547`) |
| USB 3.2 (two xHCI) | `8086:43ed`, `8086:9a17` | `sexusb` (`drivers/usb/host/xhci-pci.c`) | proven | `[sexusb.controllers] held=2 running=2` | - |
| Intel UHD (Tiger Lake-H GT1) | `8086:9a60` | `sexdisplay` (`drivers/gpu/drm/i915/display/`) | proven | Census `service=sexdisplay`; `crates/sex-gpu-intel/tests/hw_replay.rs` | - |
| 360 Hz panel, VRR | eDP on iGPU | `sexdisplay` + `sex-gpu-intel` (`drivers/gpu/drm/i915/display/intel_vrr.c`) | 360 Hz DTD + Adaptive-Sync range clamping wired / host-tested | `crates/sex-gpu-intel/src/{timing,refresh}.rs`, `servers/sexdisplay/src/{vrr_pacer,intel}.rs`, `crates/sex-gpu-intel/tests/refresh.rs` | Physical 360 Hz Adaptive-Sync VRR sweep receipt |
| RTX 3070 Laptop | `10de:24dd` | `sexgpu-nv` | P1 lane | - | P1 |

## Non-x17 Realtek PCIe SD card reader (`sex-sdhci`)

The x17 R1 has no PCIe card reader: every x17 census lists no `10ec:52xx` device (the x17
uses USB `0bda:0328` above). For laptops with Realtek RTS522A (`10ec:522a`) or RTS525A
(`10ec:525a`), `crates/sex-sdhci` (Linux `drivers/misc/cardreader/rtsx_pcr.c` register
model) is wired into `servers/saddle` (`crates/sex-hwdb` `Support::InProgress`), with
host tests (`crates/sex-sdhci/tests/sdhci.rs`), replay tests (`crates/sex-sdhci/tests/hw_replay.rs`),
and fuzz target (`fuzz/drivers/fuzz_targets/drv_sdhci.rs`). Physical silicon receipt
remains pending on a machine carrying `10ec:522a`/`10ec:525a`.
