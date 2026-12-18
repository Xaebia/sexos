# Alienware x17 R1: every part, and what proves it works

Megawave 6 lane P2 (#1557). One row per part of the x17 R1 we test on. "Proven" means a
boot log from the x17 shows it working, with the log line named; "gap" is what is still
missing and who owns it. The evidence column quotes the x17 v421 boot of 2026-12-12
(`/mnt/project-files/hw-replay/x17-v421-boot-tether-2026-12-12.log`) unless it says
otherwise. `scripts/x17/checks/pr-<N>.toml` of the P2 pull request asks a booted x17 for
every one of these lines over the tether, so each image re-proves the list.

| Part | Id | Driver | State | Evidence (log line) | Gap, owner |
|---|---|---|---|---|---|
| NVMe SSD (Micron 2300 1 TB, or Samsung) | `1344:5405` | sexdrive | proven | `[sexdrive.nvme.drive] ... mdts=9` | replay trace filed by #1411 |
| microSD card reader | USB `0bda:0328` (Realtek "Generic- SD/MMC CRW", SuperSpeed) | sexusb mass storage | proven: a 2 TB card read | `[sexusb.storage] slot=1 disk=0 name="Generic- SD/MMC CRW" ... mib=1908500` | card out and back in while running: this PR (P2), QEMU-proved in `usb_storage_gate.py`, x17 step needs a hand on the card |
| Webcam (720p) | USB `0c45:6d18` | sexusb UVC + sexuvc | enumerated, formats read | `[sexusb.uvc.format] slot=6 index=1 format=mjpeg ... max=1280x720` | streaming proof, IR camera: #1547 |
| Built-in mics (DMIC via audio DSP) | `8086:43c8` | sexbell SOF | DSP firmware runs | `[bell.dsp] ready inputs=7 outputs=9 capture_stream=1` | `[bell.mic.card] input=-1`: no capture route chosen yet (P3) |
| Speakers, headphone jack (ALC289/ALC215) | `8086:43c8` codec `10ec0289` | sexbell HDA | proven | `[bell.sound.ready] card=hda ... rate=48000` | - |
| Intel HDMI/DP audio (iGPU) | codec `80862812` | sexbell HDA | found | `[bell.hda.display] codec=2 pin=4 converter=3 kind=DisplayPort` | output test with a monitor |
| RTX HDMI audio | `10de:228b` | sexbell (planned) | gap | census `support=planned` | #1415 (RTX thread) |
| Wi-Fi 6E (Killer AX1675x / AX210) | `8086:2725` | sexnet sex-wifi | proven | `[wifi.ready] ... channels=110` | WPA3/802.1X: P4 |
| Bluetooth (same card) | USB `8087:0032` | Cufflinks | controller up | `[cufflinks.firmware] state=operational` | A2DP AAC/HFP: P3, #1547 |
| 2.5 GbE (Killer E3100G, RTL8125) | `10ec:3000` | sexnet | proven | `[sexnet.nic.prepare] ... to=Quiescent` | - |
| Touchpad (I2C HID, Synaptics `06cb:ce61`) | `8086:43e8` | sexinput | proven (5 fingers, PTP) | `vid=0x06cb pid=0xce61 ... mode=ptp fingers=5` | interrupt line: `irq=none reason=gpio_not_apic_routed` (polled) |
| Keyboard lights (AlienFX) | USB `187c:0550` | none | gap | `[sexusb.hid.descriptor] slot=4 vendor=0x187c product=0x0550 ... descriptor_bytes=25` | needs a driver; next P2 slice |
| Fans and power profiles (AWCC) | ACPI `\_SB_.AMW1` WMAX | sexacpi | read | `[sexacpi.awcc] ... fans=4 sensors=2 profiles=5` | fan curves applied live: #1274 |
| Battery, AC, lid, backlight | ACPI EC | sexacpi | proven | `[sexacpi.ready] ... batteries=1 ac=1 lids=1 ... backlight=1` | battery row: megawave 5 N2 |
| Thunderbolt 4 / USB-C | `8086:9a1f` | sexusb thunderbolt | NHI found | `[sexusb.thunderbolt] nhi=1` | docks, monitors: #1547 |
| USB 3.2 (two xHCI) | `8086:43ed`, `8086:9a17` | sexusb | proven | `[sexusb.controllers] held=2 running=2` | - |
| Intel UHD (Tiger Lake-H GT1) | `8086:9a60` | sexdisplay | proven | census `service=sexdisplay` | - |
| 360 Hz panel, VRR | eDP on the iGPU | sexdisplay | 360 Hz: see `x17-360hz-panel` (PR 1120) | - | VRR: gap |
| RTX 3070 Laptop | `10de:24dd` | sexgpu-nv | P1 lane | - | P1 |

The x17 R1 has no PCIe card reader: the census of every boot lists no `10ec:52xx`
device. A Realtek PCIe reader driver (RTS522A/RTS525A, Gemini's `sex-sdhci` start on
`gemini/mw6-wip-backup-2026-12-18/mw6-p2`) fits other laptops and is kept there until a
machine with one can prove it.
