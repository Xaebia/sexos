# Troubleshooting SexOS

Common problems and concrete recovery steps for bare-metal PCs (especially the **Alienware x17 R1**) and QEMU. For normal usage see the [User Guide](USER.md).

---

## 1. Recovery & Boot Failures

### Boot hangs or freezes before the desktop

Use the arrow keys in the **Limine** boot menu to try fallback modes in order:

1. **SexOS safe start** — disables the riskiest new-hardware paths: NVIDIA power-off, DMA protection (IOMMU), MSI/MSI-X interrupts, Wi-Fi, sound, touchpad, and Intel display register writes (`[kernel.safe_start]` appears in the log).
2. **SexOS without DMA protection** — if safe start works and this also reaches the desktop, the IOMMU setup is the culprit (`[iommu.enabled]` vs `[iommu.absent]`).
3. **Photograph the last boot line** — on a laptop without a serial port, the last white-on-black kernel line before the hang identifies the driver.

### Red "SexOS stopped" screen

A kernel panic or fault displays the red stop screen and restarts automatically after **30 seconds**. Photograph it before it reboots. On the next start, open **Spindle** (`Super+Enter` or `Scroll Lock`) and run:

```text
crashes
```

### Saving hardware & boot logs with no serial port

Plug in a second **FAT or exFAT** USB stick, then in Spindle:

```text
ls /media
cd /media/NAME
hw save              # writes hw-report.txt (hardware lines + newest 200 boot lines)
unmount NAME
```

For intermittent hangs, keep a rolling copy updated every 30 seconds:

```text
hw record            # alternates hw-record-1.txt and hw-record-2.txt
hw record off        # stop recording before unmounting
```

If neither keyboard nor mouse responds on a first boot, pick **"SexOS report to the Mac (no typing)"** (or **"SexOS safe start, report to the Mac"**) in Limine. Spindle writes `/media/Ventoy/sexos-report-1.txt` and `-2.txt` every 30 s and listens on port `7177` for Tether.

### A service crashes while the desktop is running

If `sexfiles`, `sexnet`, `sexdrive`, or another restartable server faults, the kernel restarts it in place. Only the request in flight is lost. Run `crashes` to confirm what restarted and report persistent faults.

---

## 2. Tether (Remote Diagnostics)

**Tether** streams the boot log head and Spindle output to a helper computer (for example your Mac) so you can inspect crashes live without photographing screens.

### Starting a session

On the helper computer (inside the repo checkout):

```sh
python3 scripts/tether_host.py
```

Note the printed IP address, then on SexOS in Spindle (with Ethernet or Wi-Fi connected):

```text
tether 192.168.1.20
```

Send a command from the helper computer:

```sh
python3 scripts/tether_host.py send hw wifi
```

Every remote command prints visibly on the SexOS screen as `remote> ...`.

### Discovery mode (no typing on SexOS)

When SexOS booted with **"report to the Mac (no typing)"** and has network connectivity:

```sh
python3 scripts/tether_host.py connect --scan
```

### Expected Tether guardrails & fixes

- **Commands refused remotely:** `install go`, `update`, and `format` are always refused over Tether.
- **`fetch`, `update`, or `pkg` waits while tethered:** run `tether off` in Spindle first, then retry.
- **Connection blocked on macOS:** allow Python through the macOS firewall prompt once.
- **Ending a session:** run `tether off` in Spindle.

---

## 3. Dual-Boot, Disks & Updates

### `graft` refuses to touch my disk

Expected safety behavior! When SexOS detects an existing operating system's partition table it prints `[sexdrive.disk.foreign] writes=refused` / `foreign-gpt` and refuses destructive writes.

- Run `graft` (no arguments) first to inspect the non-destructive plan.
- Back up everything before running `graft go`.
- Check `docs/user/grafting-and-updates.md` for full A/B slot details.

### Internal NVMe SSD does not appear

Run `hw vmd` and `hw nvme` in Spindle:

- **BIOS is set to `RAID On`:** Leave it there! Switching between `RAID On` and `AHCI/NVMe` breaks existing Windows Intel RAID volumes. Check for `[kernel.vmd.found]` and `[kernel.vmd.done] added=N` (or `[kernel.vmd.skip] reason=...`).
- **4 KiB sector drive refused:** `[sexdrive.nvme.namespace.refused] reason=sector_size lba_bytes=4096` means that drive uses 4 KiB sectors instead of 512-byte sectors (`lba_shift=9`). Do **not** reformat a drive holding data you need.
- **IRQ silent fallback:** `[sexdrive.nvme.irq.silent] ... polling=1` means the SSD works via polling (slower than MSI-X, safe to inspect logs).

### Windows partition under `/media` won't open or is read-only

- **Read-only NTFS is intentional:** `[files.media.mounted] ... format=NTFS ... read_only=1` protects existing Windows installations.
- **Volume missing due to encryption:** `[files.media.bitlocker] ... reason=encrypted` means Windows Device Encryption / BitLocker is enabled; SexOS leaves that volume closed.

### A/B update rollback or selecting a boot entry once

Updates stage into the inactive slot and revert automatically if the new slot fails boot liveness checks. To test a specific Limine entry for **one** reboot only:

```text
boot once nvidia
boot once "ENTRY NAME"
```

---

## 4. Wi-Fi & Networking

### Ethernet fallback

On the Alienware x17 R1, plug an Ethernet cable into the Killer E3100G port (`10ec:8125`, `driven`) whenever Wi-Fi is unconfigured or failing.

### Scanning & joining Wi-Fi in Spindle

```text
wifi                         # show radio state and last scan results
wifi scan                    # scan for networks
wifi join 0 YOUR_PASSPHRASE  # connect to WPA2/WPA3 network index 0
wifi saved                   # list saved networks
wifi save                    # save the active network credentials
wifi forget SSID             # remove a saved network
wifi leave                   # disconnect
```

### Diagnosing Wi-Fi failures

```text
hw wifi
```

Look for:
- `[wifi.chip] ...`, `[wifi.firmware] ...`, `[wifi.alive]`, `[wifi.ready] mac=...` (healthy)
- `[wifi.failed] step=... reason=...` (capture this line when filing a bug report)

Remember the capability rule: apps need `+net` at launch (`run +net kaleidoscope`, `run +net web https://example.com`). A working Wi-Fi link alone does not grant network access to sandboxed apps.

---

## 5. GPU Switching & Displays

### First boot shows blank panel or wrong resolution

- **BIOS Graphics setting:** Keep **Hybrid (Optimus)** enabled on the x17 R1 so the Intel iGPU drives the internal eDP panel while SexOS keeps the RTX 3070 safely managed. In discrete / "Advanced Optimus" mode, the panel is wired directly to the NVIDIA dGPU.
- **`width=1280` instead of native 1920/3840:** Check `hw display` — the `1280x800` Limine fallback entry may have been selected.

### Inspecting and switching the NVIDIA RTX 3070

```text
gpu nvidia status     # prints [sexacpi.gpu.*], [gpu.power], and RTX telemetry
gpu nvidia auto       # hybrid: power on on demand, off 10 s after idle
gpu nvidia off        # keep NVIDIA GPU off (Intel iGPU only)
gpu nvidia on         # keep NVIDIA GPU powered on
gpu nvidia aml 0      # dump firmware GPU power methods (read with: hw sexacpi.gpu.aml)
```

### Booting the NVIDIA GSP-RM entry

The NVIDIA firmware pack is too large for normal system slots, so stage it once onto the EFI system partition before choosing the NVIDIA Limine entry:

```text
fetch https://.../NVGSP.PAK /NVGSP.PAK
firmware nvidia /NVGSP.PAK
boot once nvidia
```

Capture `[nvidia.*]` and `gpu nvidia status` lines if the driver does not come up cleanly.

---

## Filing a Privacy-Safe Bug Report

1. Inspect local crashes with `crashes` and hardware lines with `hw`.
2. **Before pasting logs publicly**, remove Wi-Fi passphrases, tokens, passkeys, email addresses, home paths, local IPs, and MAC addresses by hand (the `sex_pdx::crash_log::scrub_crash_bundle()` scrubber is a library function, not a command you can run on a log yet).
3. Remember: SexOS sends no crash reports itself (the `privacy.telemetry_opt_in` consent setting, config ID `0087`, is OFF by default and sends nothing even when on), so a bug report is the only way we see your crash.
4. Open an issue at <https://github.com/Xaebia/sexos/issues> with the model name, BIOS mode (Hybrid/RAID/AHCI), Limine entry used, and the redacted log snippet.
