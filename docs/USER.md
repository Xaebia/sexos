# SexOS User Guide

Welcome to **SexOS** — a pure-Rust single-address-space operating system (SASOS) built around hardware protection domains (Intel PKU), explicit per-launch capabilities, and zero-copy PDX IPC.

This guide gets a new user from downloading the latest image to booting, installing, using daily apps, and safely inspecting crash diagnostics on an **Alienware x17 R1** or another UEFI x86-64 PC.

> **Status:** SexOS is approaching **1.0 beta** on the Alienware x17 R1 (`#1557`). The latest published release today is **[v1.0.0 "Bedrock"](https://github.com/Xaebia/sexos/releases/tag/v1.0.0-bedrock)**. Rough edges are expected; keep backups before touching internal disks.

---

## Quick Start (5 Steps)

### 1. Download an Image

Grab the published release assets from **[GitHub Releases](https://github.com/Xaebia/sexos/releases/tag/v1.0.0-bedrock)**:

| File | Purpose |
|---|---|
| `sexos-1.0.0-bedrock-x86_64.iso` | Live/bootable x86-64 ISO (~614 MiB) for USB sticks and QEMU |
| `sexos-1.0.0-bedrock-boot.img` | Boot image (~38 MiB) |
| `sexos-1.0.0-bedrock-install-linux.sh` | USB writer helper for Linux |
| `sexos-1.0.0-bedrock-install-macos.command` | USB writer helper for macOS |
| `sexos-1.0.0-bedrock-install-windows.ps1` | USB writer helper for Windows |
| `SHA256SUMS` | SHA-256 checksums for verifying every downloaded asset |

Check upcoming `v1.0-beta` builds on the [Releases page](https://github.com/Xaebia/sexos/releases).

### 2. Verify the Checksum

Always verify your download before writing it to USB:

```sh
# Linux
sha256sum -c SHA256SUMS --ignore-missing

# macOS
shasum -a 256 -c SHA256SUMS
```

### 3. Write the Live USB Stick

Use the platform helper script from the release, or write the ISO directly:

```sh
# Linux (replace /dev/sdX with your USB drive — double-check with lsblk!)
sudo dd if=sexos-1.0.0-bedrock-x86_64.iso of=/dev/sdX bs=4M status=progress oflag=sync
```

On macOS and Windows you can run the release helper script or use balenaEtcher.

### 4. Firmware Settings (Alienware x17 R1 & UEFI PCs)

Before booting from USB (on x17 R1, press **F2** for BIOS and **F12** for the one-time boot menu):

- **UEFI 64-bit:** enabled (CSM / Legacy BIOS off).
- **Secure Boot:** **off** (Limine is not yet signed by a production key).
- **Storage mode:** leave it as it already is (`RAID On` works read-only via Intel VMD; `AHCI/NVMe` exposes drives directly). Do **not** switch storage modes on an existing Windows install.
- **Graphics (laptops with MUX):** **Hybrid / Optimus** so the Intel iGPU drives the internal panel cleanly on first boot.
- **Hardware requirements:** 64-bit x86 CPU with PKU (Intel 10th Gen+ / AMD Zen 3+), 2 GiB RAM minimum (4 GiB+ recommended). See the full [Hardware Compatibility List](HARDWARE.md) and [x17 R1 Device Checklist](handoff/X17_R1_DEVICE_CHECKLIST_2026_11_19.md).

### 5. Boot & Try Before Installing

Boot the USB stick from the UEFI boot menu and select **SexOS** in Limine. Starting from USB does **not** modify your internal SSD; existing Windows/Linux partitions are left untouched (and NTFS volumes mount read-only under `/media` when unencrypted).

If first boot hangs on new hardware, restart and choose **SexOS safe start** or **SexOS without DMA protection** — see [Troubleshooting](TROUBLESHOOTING.md).

---

## Everyday Desktop Controls

The desktop shell is **Silk**, with **SilkBar** along the top edge and **Atlas** for workspace overview.

| Shortcut | Action |
|---|---|
| `Super+Enter` (or `Scroll Lock`) | Open / toggle **Spindle** (terminal & command surface) |
| `Super+D` (or `` ` ``) | Open **Voyeur** launcher / command palette |
| `Super+W` | Open **Atlas** workspace overview |
| `Super+N` | Open **Bell** notification history |
| `Super+H/J/K/L` or `Super+Arrows` | Move focus between tiled windows |
| `Alt+Tab` | Cycle open windows |
| `Alt+=` / `Alt+-` / `Alt+0` | Increase / decrease / reset text scale in focused window |
| `Super+Esc` | Lock the screen immediately |
| `Super+Q` (or `F11`) | Close focused window |
| `Print` | Take an interactive screenshot |

Deep dives for every desktop feature live in [`docs/user/`](user/README.md):
- [Silk Desktop & Navigation](user/desktop-and-navigation.md)
- [Settings & Lock Screen (Tatami)](user/settings-and-lock-screen.md)
- [Security, Capabilities & Collar](user/security-and-capabilities.md)
- [Laptop Power & Battery](user/laptop-power.md)
- [Grafting, Boot & A/B Updates](user/grafting-and-updates.md)

---

## Launching Apps (Zero Ambient Authority)

Programs cannot access your files or the network unless you grant permission at launch:

```text
run jot                     # Local sandbox only (/data/jot)
run vellum @/report.pdf     # Grant read/write access to one specific file
run +net kaleidoscope       # Explicitly grant network access
run +net web https://example.com
```

### Core Daily Apps

- **Spindle** — terminal, script runner, hardware report (`hw`), crash viewer (`crashes`), updates (`update`), and disk installer (`graft`)
- **Kaleidoscope** — graphical web browser (with JS/CSS/layout; see `docs/user/apps/kaleidoscope.md`)
- **Loom** — visual file manager
- **Quil** — code editor / workstation
- **Tatami** — Settings (`/system/settings.toml`)
- **Qupid** — audio & video player
- **Vellum** / **Gaze** — PDF and image viewers
- **Jot** — lightweight notepad
- **Aftercare** — backup & recovery tool
- **Tether** — remote diagnostics bridge to a second computer

For the full catalog of themed apps and suites, see [`docs/user/README.md`](user/README.md) and [Using SexOS](USING_SEXOS.md).

---

## Editions

All SexOS editions are composed from **one kernel and one build** (`spec/editions.toml`):

- **SexOS Deluxe (`flagship`)** — full desktop and app suite
- **SexOS Lite (`ultralight`)** — compact desktop for older or low-memory machines
- **SexOS Server Desktop (`server`)** — storage, network, remote admin, and Spindle console

See [Editions](EDITIONS.md) for details.

---

## Installing onto Disk (Grafting)

In Spindle, `graft` **without arguments** is a safe dry run that inspects GPT tables and prints a plan:

```text
graft          # Non-destructive dry run (plans beside existing OSes)
graft go       # Apply the plan and install into free space
```

Always read the dry-run output carefully and keep a backup. Dual-boot notes and rollback instructions live in [Troubleshooting](TROUBLESHOOTING.md) and [Grafting, Boot & Updates](user/grafting-and-updates.md).

---

## Privacy & Crash Telemetry (Strictly OFF by Default)

SexOS ships with crash telemetry **strictly turned off**:

- Setting: `privacy.telemetry_opt_in` (`sex_config::id::TELEMETRY_OPT_IN`, config ID `87`, default `false` / `0`).
- Local crash records are still kept locally in a 64-sector disk ring so **you** can inspect faults with `crashes` in Spindle even with no serial port.
- The opt-in export helper (`sex_pdx::crash_log::format_telemetry_bundle`) **fails closed** unless `opt_in_setting == 1`, caps payloads at `4096` bytes and `8` records, omits persistent `boot` IDs and `store_index` values, and scrubs sensitive fields via `scrub_crash_bundle()`:
  - Home/media paths (`/home/<user>`, `/Users/<user>`, `C:\Users\<user>`, `/media/<vol>`)
  - Tokens, API keys, passwords, passphrases, passkeys, cookies, `Authorization: Bearer ...`, URL userinfo, PEM private keys
  - Email addresses, IPv4 addresses, MAC addresses, serial/UUID/machine IDs
- Diagnostic fields stay intact (the scrubber is pattern-based: it catches the listed shapes, not every possible personal detail in free text): panic message, `rip`, `addr`, `vector`, `error`, `pd`, `seq`, `uptime_ms`, OS version, and crate versions.

**SexOS 1.0 beta sends no crash reports, whatever this setting says.** No program uploads or sends a crash bundle anywhere; there is no reporter or server yet. The setting records your consent ahead of time, and today it only decides whether the bundle formatter above produces anything. Turning it on sends nothing.

---

## Next Guides

- [Using SexOS (Command & Key Reference)](USING_SEXOS.md)
- [Hardware Compatibility List](HARDWARE.md)
- [Build from Source](BUILD_FROM_SOURCE.md)
- [Troubleshooting (Recovery, Tether, Dual-Boot, Wi-Fi, GPU)](TROUBLESHOOTING.md)
- [1.0 Beta Release Checklist](RELEASE_CHECKLIST_1_0_BETA.md)
