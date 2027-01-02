#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Sharded runner for CI host regressions (`Host regressions`, 4 parallel shards).

Splits the monolithic `host` job into 4 disjoint, domain-balanced shards while
preserving every baseline gate, env var, feature flag, and artifact contract,
batching independent plain `cargo test --locked -p <crate>` invocations per
shard, and closing previously CI-blind host-testable workspace crates.

Usage:
  python3 scripts/ci/host_shard.py --shard 0/4
  python3 scripts/ci/host_shard.py --shard 2/4 --dry-run
  python3 scripts/ci/host_shard.py --list [--shard 1/4]
  python3 scripts/ci/host_shard.py --json
  python3 scripts/ci/host_shard.py --verify
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]

SHARD_COUNT = 4
QUICKJS_ARTIFACT_SHARD = 3

SHARD_DOMAINS: dict[int, str] = {
    0: "core-hw",
    1: "ui-office-docs",
    2: "media-3d",
    3: "js-web-net-fs",
}


@dataclass(frozen=True)
class HostStep:
    """One logical host regression step owned by a single shard."""

    step_id: str
    name: str
    shard: int
    # Kind controls batching:
    # - "cargo-plain": default-feature `cargo test --locked -p <pkgs...>` (batched per shard)
    # - "cargo-release": `cargo test --locked --release -p <pkgs...>` (batched per shard)
    # - "sex-pdx-tests": `cargo test --locked -p sex-pdx --test <tests...>` (batched per shard)
    # - "shell": exact bash command executed verbatim with `bash -euo pipefail -c`
    kind: str
    command: str = ""
    packages: tuple[str, ...] = ()
    pdx_tests: tuple[str, ...] = ()
    origin: str = "baseline"  # "baseline" or "blind-crate"


@dataclass(frozen=True)
class ExecutionUnit:
    """Concrete shell command emitted by the planner for a shard."""

    label: str
    command: str
    step_ids: tuple[str, ...]
    batched: bool = False


# All 129 runnable steps from the baseline monolithic `host` job plus 54
# verified host-safe CI-blind workspace crates (1,201 `#[test]` functions).
# Ordering inside each shard preserves setup dependencies:
# - Shard 0: `rustfmt` runs before `Host proof regressions` (which invokes kernel_size.py).
# - Shard 2: `apt_install.sh ffmpeg` (`moan-export-oracle`) runs before `rtc-host-gate`
#   and `sex-rtc-ffmpeg`.
# - Shard 3: `openssh-server` setup runs before `sex-wg`/`sex-ssh`/`sexgate-core` and
#   `loom-remote`; QuickJS parser differential populates `$RUNNER_TEMP/quickjs-parser-proof`.
HOST_STEPS: tuple[HostStep, ...] = (
    # =========================================================================
    # SHARD 0 — core-hw (Core proofs, kernel models, drivers, GPU/Satin, power)
    # =========================================================================
    HostStep(
        step_id="root-allowlist",
        name="Enforce root allowlist",
        shard=0,
        kind="shell",
        command="bash scripts/dev/check_root_allowlist.sh --strict",
    ),
    HostStep(
        step_id="sexbuild-host-tests",
        name="Rust image builder host tests",
        shard=0,
        kind="shell",
        command="cargo test --locked --manifest-path tools/sexbuild/Cargo.toml",
    ),
    HostStep(
        step_id="rustfmt-component",
        name="rustfmt, for the kernel code budget",
        shard=0,
        kind="shell",
        command="rustup component add rustfmt",
    ),
    HostStep(
        step_id="host-proof-regressions",
        name="Host proof regressions",
        shard=0,
        kind="shell",
        command="PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/tests -p 'test_*.py'",
    ),
    HostStep(
        step_id="abi-freeze",
        name="Verify v1.0 syscall and sex-pdx ABI additive-only freeze",
        shard=0,
        kind="shell",
        command="python3 scripts/check_abi_freeze.py",
    ),
    HostStep(
        step_id="record-pool-gate",
        name="Program record pool size rule on the host",
        shard=0,
        kind="shell",
        command="bash scripts/record_pool_host_gate.sh",
    ),
    HostStep(
        step_id="program-pool-gate",
        name="Program row pool rules on the host",
        shard=0,
        kind="shell",
        command="bash scripts/program_pool_host_gate.sh",
    ),
    HostStep(
        step_id="boot-fb-inventory-gate",
        name="Boot framebuffer inventory rules on the host",
        shard=0,
        kind="shell",
        command="bash scripts/boot_fb_inventory_host_gate.sh",
    ),
    HostStep(
        step_id="iommu-gate",
        name="IOMMU tables, page tables and lending window on the host",
        shard=0,
        kind="shell",
        command="bash scripts/iommu_host_gate.sh",
    ),
    HostStep(
        step_id="lanes-gate",
        name="Per-core I/O lanes (shared rings, adaptive polling, NVMe queues, RSS) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/lanes_host_gate.sh",
    ),
    HostStep(
        step_id="ipc-v2-gate",
        name="IPC v2 endpoints, reply capabilities and notifications on the host",
        shard=0,
        kind="shell",
        command="bash scripts/ipc_v2_host_gate.sh",
    ),
    HostStep(
        step_id="ipc-fastpath-gate",
        name="Core microkernel server IPC fast-path (syscalls 102-104) and one-hop Window::open() gate",
        shard=0,
        kind="shell",
        command="bash scripts/ipc_fastpath_ci_gate.sh",
    ),
    HostStep(
        step_id="kms-gate",
        name="Display model (KMS, EDID), Intel Gen12 and AMD DCN display engines on the host",
        shard=0,
        kind="shell",
        command="bash scripts/kms_host_gate.sh",
    ),
    HostStep(
        step_id="amd-accel-gate",
        name="Radeon acceleration (PSP firmware loading, SMU messages; simulated Strix Halo) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/amd_accel_host_gate.sh",
    ),
    HostStep(
        step_id="nvidia-gsp-gate",
        name="NVIDIA GSP-RM boot (GA104 firmware, VBIOS/FWSEC, WPR2 layout, RPC queues, simulated GPU) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/nvidia_gsp_host_gate.sh",
    ),
    HostStep(
        step_id="satin-gate",
        name="Satin Vulkan compute and Bobbin sm_86 compiler (simulated GA104, nvdisasm oracle) on the host",
        shard=0,
        kind="shell",
        command="SATIN_ORACLE=required bash scripts/satin_host_gate.sh",
    ),
    HostStep(
        step_id="hotplug-gate",
        name="Hot-plug slots and window planning for docks and eGPUs on the host",
        shard=0,
        kind="shell",
        command="bash scripts/hotplug_host_gate.sh",
    ),
    HostStep(
        step_id="sexdrive-dma-gate",
        name="sexdrive DMA lifetime and zero-copy reads on the host",
        shard=0,
        kind="shell",
        command="bash scripts/sexdrive_dma_host_gate.sh",
    ),
    HostStep(
        step_id="raid-gate",
        name="Intel RAID (IMSM metadata, VMD bus) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/raid_host_gate.sh",
    ),
    HostStep(
        step_id="hwdb-gate",
        name="Hardware census table (names, owners, VMD warning) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/hwdb_host_gate.sh",
    ),
    HostStep(
        step_id="sof-gate",
        name="Intel audio DSP (SOF) boot, IPC3 and DMIC graph on the host",
        shard=0,
        kind="shell",
        command="bash scripts/sof_host_gate.sh",
    ),
    HostStep(
        step_id="acp-gate",
        name="AMD audio coprocessor (ACP) power-up, PDM microphones and SoundWire on the host",
        shard=0,
        kind="shell",
        command="bash scripts/acp_host_gate.sh",
    ),
    HostStep(
        step_id="world-leaf-gate",
        name="Forked program record pages (SYS_WORLD) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/world_leaf_host_gate.sh",
    ),
    HostStep(
        step_id="laptop-parts-gate",
        name="Laptop parts (Realtek codec fixups and LEDs, touchpad variants, sensors) on the host",
        shard=0,
        kind="shell",
        command="bash scripts/laptop_parts_host_gate.sh",
    ),
    HostStep(
        step_id="pdx-audio-dsp",
        name="Intel audio DSP lease (sex_pdx::audio_dsp slots, regions, firmware names) on the host",
        shard=0,
        kind="sex-pdx-tests",
        pdx_tests=("audio_dsp",),
    ),
    HostStep(
        step_id="pdx-ruffle",
        name="Ruffle, the shared context menu (wire, layout, keyboard and pointer navigation) on the host",
        shard=0,
        kind="sex-pdx-tests",
        pdx_tests=("ruffle",),
    ),
    HostStep(
        step_id="pdx-nvk-sender",
        name="GPU service sender rule (Spindle reaches only telemetry) on the host",
        shard=0,
        kind="sex-pdx-tests",
        pdx_tests=("nvk_sender", "front_program"),
    ),
    HostStep(
        step_id="driver-sdk-gate",
        name="Driver SDK (Harness), its edu template driver, fuzz hooks and the hardware list on the host",
        shard=0,
        kind="shell",
        command="bash scripts/driver_sdk_host_gate.sh",
    ),
    HostStep(
        step_id="usb-isoch-gate",
        name="USB isochronous endpoints and UVC camera detection on the host",
        shard=0,
        kind="shell",
        command="bash scripts/usb_isoch_host_gate.sh",
    ),
    HostStep(
        step_id="sex-gate-pku",
        name="PKU gate stubs (kernel study Phase 6) built and run under real protection keys on the host",
        shard=0,
        kind="shell",
        command="cargo test --locked -p sex-gate -- --nocapture",
    ),
    HostStep(
        step_id="crash-log-gate",
        name="Crash record format host regressions",
        shard=0,
        kind="shell",
        command="bash scripts/crash_log_host_gate.sh",
    ),
    HostStep(
        step_id="climax-gate",
        name="Climax benchmark, torture runner and thermal throttling analyzer on the host",
        shard=0,
        kind="shell",
        command="bash scripts/climax_host_gate.sh",
    ),
    HostStep(
        step_id="wifi-intel-gate",
        name="Intel Wi-Fi driver core (crypto vectors, handshakes, firmware files, power-up)",
        shard=0,
        kind="shell",
        command="bash scripts/wifi_host_gate.sh",
    ),
    HostStep(
        step_id="wifi-rtw-gate",
        name="Realtek RTL8852CE Wi-Fi driver core (firmware files, PCIe power-on on a simulated chip)",
        shard=0,
        kind="shell",
        command="bash scripts/wifi_rtw_host_gate.sh",
    ),
    HostStep(
        step_id="bt-gate",
        name="Cufflinks Bluetooth host stack (HCI goldens, SMP vectors, Intel firmware load, pairing)",
        shard=0,
        kind="shell",
        command="bash scripts/bt_host_gate.sh",
    ),
    HostStep(
        step_id="thunderbolt-gate",
        name="Thunderbolt 4 host driver core (control ring, CRC-32C, firmware connection manager model)",
        shard=0,
        kind="shell",
        command="bash scripts/thunderbolt_host_gate.sh",
    ),
    HostStep(
        step_id="power-acpi-gate",
        name="Power off and restart through ACPI (host half)",
        shard=0,
        kind="shell",
        command="bash scripts/power_host_gate.sh",
    ),
    HostStep(
        step_id="drag-vm-gate",
        name="Drag VM ABI layouts and VMX/EPT encodings (host half), Crossdress cell on KVM when the runner has it",
        shard=0,
        kind="shell",
        command=(
            "if [ -e /dev/kvm ]; then sudo chmod a+rw /dev/kvm || true; fi\n"
            "bash scripts/drag_host_gate.sh"
        ),
    ),
    HostStep(
        step_id="sex-laptop",
        name="Laptop power model (embedded controller, battery, backlight, thermal, _CRS)",
        shard=0,
        kind="cargo-plain",
        packages=("sex-laptop",),
    ),
    HostStep(
        step_id="sex-amd-pm",
        name="AMD laptop power (SMU mailbox, PMC s2idle/S0ix hints, PMF power slider) on a simulated SMU",
        shard=0,
        kind="cargo-plain",
        packages=("sex-amd-pm",),
    ),
    HostStep(
        step_id="sex-hid-touch",
        name="Touchpad model (I2C HID, report descriptors, contacts, gestures)",
        shard=0,
        kind="cargo-plain",
        packages=("sex-hid-touch",),
    ),
    HostStep(
        step_id="sex-i2c-dw",
        name="DesignWare I2C bus (simulated controller) and the touchpad hand-off wire",
        shard=0,
        kind="shell",
        command="cargo test --locked -p sex-i2c-dw && cargo test --locked -p sex-pdx --test touchpad_found",
    ),
    HostStep(
        step_id="sex-pcipm",
        name="PCIe power management (ASPM, L1 substates, LTR, D-states on a simulated config space)",
        shard=0,
        kind="cargo-plain",
        packages=("sex-pcipm",),
    ),
    HostStep(
        step_id="sex-idle-suspend",
        name="CPU idle states (which MWAIT C-state an idle core enters)",
        shard=0,
        kind="cargo-plain",
        packages=("sex-idle", "sex-suspend"),
    ),
    # Shard 0 blind crates (GPU/Satin/System/Security host-safe crates)
    HostStep(
        step_id="blind-sex-collar",
        name="Collar authority data model and lease broker on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-collar",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-fingerprint",
        name="Biometric USB fingerprint protocol, template extraction and 1:N matcher on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-fingerprint",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-satin-v3",
        name="Satin NVK v3 ring wraparound and SeqCst Dekker wake handshake on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-satin-v3",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-ozaki",
        name="Ozaki Scheme II INT8 residue GEMM and RRNS reconstruction on the host",
        shard=0,
        kind="cargo-release",
        packages=("sex-ozaki",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-elope",
        name="Elope GPU-direct file transfer and simulated GA104 haul/seal shaders on the host",
        shard=0,
        kind="cargo-release",
        packages=("sex-elope",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-zebra-satin",
        name="Zebra Satin Ampere GPU passes, prefill/Elope planners and simulated GPU model on the host",
        shard=0,
        kind="cargo-release",
        packages=("zebra-satin",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-arch-aarch64",
        name="AArch64 architecture instruction/system-register models on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-arch-aarch64",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-build",
        name="SexOS build graph and deterministic SHA-256 Merkle cache on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-build",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-build-gpu",
        name="GPU build pipeline planning and dispatch model on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-build-gpu",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-crypt",
        name="AES-XTS sector encryption and key derivation (sex-crypt) on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-crypt",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-hotswap",
        name="Live server hotswap state transfer and migration protocol on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-hotswap",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-init",
        name="Init service supervision DAG and restart policy model on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-init",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-io-ring",
        name="Lock-free SPSC I/O ring and wait doorbell model on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-io-ring",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-object-model",
        name="Typed kernel/userspace object model invariants on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-object-model",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-ops",
        name="System operations and telemetry backend model on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-ops",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-trust-config",
        name="TLS trust roots configuration parser on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sex-trust-config",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sexc-pool",
        name="SexC pooled slab allocator and pool invariants on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sexc-pool",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-patchwork",
        name="Patchwork package graft manifest and catalog core on the host",
        shard=0,
        kind="cargo-plain",
        packages=("patchwork",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sexstore",
        name="Sexstore persistent dual-page KV/object store server core on the host",
        shard=0,
        kind="cargo-plain",
        packages=("sexstore",),
        origin="blind-crate",
    ),

    # =========================================================================
    # SHARD 1 — ui-office-docs (UI, toolkit, office, fonts, docs, security)
    # =========================================================================
    HostStep(
        step_id="display-decor-gate",
        name="Rounded window corners and soft shadows (Display decoration pass) on the host",
        shard=1,
        kind="shell",
        command="bash scripts/display_decor_host_gate.sh",
    ),
    HostStep(
        step_id="display-modules-gate",
        name="Display library modules (damage regions, cursor plane, glass, pacing, colour) and SilkBar status pills on the host",
        shard=1,
        kind="shell",
        command="bash scripts/display_modules_host_gate.sh",
    ),
    HostStep(
        step_id="scheduler-deadline-gate",
        name="Deadline scheduling class (earliest first, share of each window) on the host",
        shard=1,
        kind="shell",
        command="bash scripts/scheduler_deadline_host_gate.sh",
    ),
    HostStep(
        step_id="silkbar-idle-wake",
        name="SilkBar idle-wake planner (stretched quiet sleeps, clock cadence credit) on the host",
        shard=1,
        kind="shell",
        command='rustc --edition=2021 --test servers/silkbar/src/idle_wake.rs -o "$RUNNER_TEMP/silkbar_idle_wake" && "$RUNNER_TEMP/silkbar_idle_wake"',
    ),
    HostStep(
        step_id="velvet-weft",
        name="Velvet game rules and Weft input integration",
        shard=1,
        kind="shell",
        command="cargo test --locked -p velvet --no-default-features",
    ),
    HostStep(
        step_id="input-modules-gate",
        name="Input gesture, keymap-layer and pointer modules on the host",
        shard=1,
        kind="shell",
        command="bash scripts/input_modules_host_gate.sh",
    ),
    HostStep(
        step_id="program-heap-limit-gate",
        name="Explicit program heap limits with actual Talc",
        shard=1,
        kind="shell",
        command="bash scripts/program_heap_limit_host_gate.sh",
    ),
    HostStep(
        step_id="desktop-recording-gate",
        name="Unarmed recorder custody and restart contracts",
        shard=1,
        kind="shell",
        command="bash scripts/desktop_recording_host_gate.sh",
    ),
    HostStep(
        step_id="recorder-custom-target-check",
        name="Unarmed recorder application custom-target check",
        shard=1,
        kind="shell",
        command=(
            'SEXOS_RECORDER=1 RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie" '
            "cargo check --locked --manifest-path apps/record/Cargo.toml "
            "--target x86_64-sex-app.json "
            "-Z build-std=core,compiler_builtins,alloc "
            "-Z build-std-features=compiler-builtins-mem"
        ),
    ),
    HostStep(
        step_id="desktop-capture-gate",
        name="Native screenshot custody and PNG output on the host",
        shard=1,
        kind="shell",
        command="bash scripts/desktop_capture_host_gate.sh",
    ),
    HostStep(
        step_id="sex-html",
        name="HTML containing-block and replaced sizing",
        shard=1,
        kind="cargo-plain",
        packages=("sex-html",),
    ),
    HostStep(
        step_id="leather-samples",
        name="Leather SDK sample models and real Weft widgets",
        shard=1,
        kind="shell",
        command="cargo test --locked -p leather-samples --no-default-features",
    ),
    HostStep(
        step_id="autofill-gate",
        name="Live autofill capability broker and SDK (host transport)",
        shard=1,
        kind="shell",
        command="bash scripts/autofill_host_gate.sh",
    ),
    HostStep(
        step_id="chastity-gate",
        name="Chastity encrypted vault and Weft UI",
        shard=1,
        kind="shell",
        command="bash scripts/chastity_host_gate.sh",
    ),
    HostStep(
        step_id="settings-gate",
        name="Settings schema, file format, protocol and the Settings program's pages",
        shard=1,
        kind="shell",
        command="bash scripts/settings_host_gate.sh",
    ),
    HostStep(
        step_id="sex-egui",
        name="egui backend (input mapping, CPU rasterizer, whole frames of the egui demo)",
        shard=1,
        kind="cargo-plain",
        packages=("sex-egui",),
    ),
    HostStep(
        step_id="vegavis",
        name="Vegavis, the assistant (Markdown drawing, clock; core tests live in xirtus/Vegavis)",
        shard=1,
        kind="cargo-plain",
        packages=("vegavis",),
    ),
    HostStep(
        step_id="weft-abacus-sexport-valentine",
        name="Weft toolkit and Abacus (layout, input, menus, palette, dialogs, tabs, accessibility)",
        shard=1,
        kind="shell",
        command=(
            "cargo test --locked -p weft --features color-emoji && "
            "cargo test --locked -p abacus --no-default-features && "
            "cargo build --locked -p sexport --no-default-features && "
            "cargo test --locked -p valentine --no-default-features"
        ),
    ),
    HostStep(
        step_id="sex-pkg",
        name="Signed package format and store catalog",
        shard=1,
        kind="cargo-plain",
        packages=("sex-pkg",),
    ),
    HostStep(
        step_id="spreadeagle-docroundtrip",
        name="Spreadeagle workbook engine, office painting and the 20-document round trip (host)",
        shard=1,
        kind="shell",
        command=(
            "cargo test --locked -p spreadeagle -p assuit -p gestalt -p sex-office -p docroundtrip && "
            'bash scripts/docroundtrip.sh "$RUNNER_TEMP/docroundtrip"'
        ),
    ),
    HostStep(
        step_id="sex-keymap",
        name="Keyboard layouts, dead keys and Compose",
        shard=1,
        kind="cargo-plain",
        packages=("sex-keymap",),
    ),
    HostStep(
        step_id="sex-font-icons-theme",
        name="Fonts (fallbacks, colour emoji, bold and italic, hinting, darkening, gamma), icon set and theme tokens",
        shard=1,
        kind="shell",
        command=(
            "cargo test --locked -p sex-font -p sex-icons -p sex-theme --features sex-font/alloc && "
            "python3 scripts/brand/icons.py --check"
        ),
    ),
    HostStep(
        step_id="sex-shape",
        name="Shaping (rustybuzz vs hb-shape), Arabic joining and bidi",
        shard=1,
        kind="shell",
        command="cargo test --locked -p sex-shape --features shaping",
    ),
    HostStep(
        step_id="shuttle-gate",
        name="Shuttle userspace font fallback, RTL/BiDi shaping and font picker on the host",
        shard=1,
        kind="shell",
        command="bash scripts/shuttle_host_gate.sh",
    ),
    HostStep(
        step_id="loom-core",
        name="Loom engines (batch rename, duplicates, usage map, tags, compare) on the host",
        shard=1,
        kind="cargo-plain",
        packages=("loom-core",),
    ),
    HostStep(
        step_id="vellum-edit",
        name="Vellum annotations, forms and incremental PDF saves on the host",
        shard=1,
        kind="cargo-plain",
        packages=("vellum-edit",),
    ),
    HostStep(
        step_id="gaze-codecs",
        name="Gaze decoders (EXIF orientation, JPEG XL, SVG, RAW previews) on the host",
        shard=1,
        kind="shell",
        command="cargo test --locked -p gaze-codecs --all-features",
    ),
    HostStep(
        step_id="pdf-vellum",
        name="Vellum app (annotation geometry, form order, thumbnails) on the host",
        shard=1,
        kind="cargo-plain",
        packages=("pdf",),
    ),
    HostStep(
        step_id="sex-codecs-gate",
        name="Image codecs (WebP, animated GIF, AVIF, HEIC, 4-quadrant fidelity, 50k fuzzer) on the host",
        shard=1,
        kind="shell",
        command="bash scripts/sex_codecs_host_gate.sh",
    ),
    HostStep(
        step_id="aftercare-core",
        name="Aftercare backups (dedup, encryption, restore, prune, check) on the host",
        shard=1,
        kind="shell",
        command="cargo test --locked -p aftercare-core && cargo test --locked -p aftercare-core --features std,remote",
    ),
    HostStep(
        step_id="aftercare-app",
        name="Aftercare app (folder store, restore hashes, settings, schedule) on the host",
        shard=1,
        kind="cargo-plain",
        packages=("aftercare",),
    ),
    HostStep(
        step_id="sex-archive",
        name="Loom archives (zip, tar, 7z, gz, zst, xz) with Python interop on the host",
        shard=1,
        kind="shell",
        command="cargo test --locked -p sex-archive --features std",
    ),
    HostStep(
        step_id="burlesque-gate",
        name="Burlesque presentations engine (PPTX, ODP, presenter view, PDF export) on the host",
        shard=1,
        kind="shell",
        command="bash scripts/burlesque_host_gate.sh",
    ),
    HostStep(
        step_id="sex-ime",
        name="Pinyin input method",
        shard=1,
        kind="cargo-plain",
        packages=("sex-ime",),
    ),
    HostStep(
        step_id="voyeur",
        name="Voyeur search ranking and Abacus answers",
        shard=1,
        kind="cargo-plain",
        packages=("voyeur",),
    ),
    HostStep(
        step_id="sex-mesh",
        name="Mesh history, graphs and layout on the host",
        shard=1,
        kind="cargo-plain",
        packages=("sex-mesh",),
    ),
    HostStep(
        step_id="pdx-screen-share",
        name="Screen sharing wire, picker layout, bank and Shell custody on the host",
        shard=1,
        kind="sex-pdx-tests",
        pdx_tests=(
            "screen_share",
            "program_image",
            "boot_routes",
            "launcher_present",
            "program_pool",
        ),
    ),
    HostStep(
        step_id="tatami-settings",
        name="Tatami settings pages and pointer settings wire on the host",
        shard=1,
        kind="shell",
        command="cargo test --locked -p settings && cargo test --locked -p sex-pdx --test pointer_settings",
    ),
    HostStep(
        step_id="denim",
        name="Denim page compression (compressed RAM codec)",
        shard=1,
        kind="cargo-plain",
        packages=("denim",),
    ),
    HostStep(
        step_id="sex-rfb",
        name="RFB (VNC) client and server codec, byte-exact goldens",
        shard=1,
        kind="cargo-plain",
        packages=("sex-rfb",),
    ),
    HostStep(
        step_id="multipass-shibari-leeloo",
        name="Multipass accounts, Shibari keeper (link fixtures, tokens never leave)",
        shard=1,
        kind="shell",
        command=(
            "cargo test --locked -p shibari -p sex-multipass -p leeloo-wink "
            "-p leeloo-accounts -p leeloo-trousseau -p leeloo-keychain && "
            "cargo test --locked -p leeloo-accounts --no-default-features && "
            "cargo test --locked -p sex-config --features accounts,trousseau,keychain && "
            "cargo test --locked -p sex-pdx --test lock_name --test wink_advert --test wink_lock && "
            "cargo test --locked -p wink"
        ),
    ),
    HostStep(
        step_id="sex-mail",
        name="Valentine mail (IMAP IDLE + SMTP send-then-receive fixture, MIME, threads)",
        shard=1,
        kind="cargo-plain",
        packages=("sex-mail",),
    ),
    HostStep(
        step_id="batik-gate",
        name="Batik layered image editor engine (12 blend modes, brush, adjustments, PSD, ORA) on the host",
        shard=1,
        kind="shell",
        command="bash scripts/batik_host_gate.sh",
    ),
    # Shard 1 blind crates (UI/Photo/Game runtime host-safe crates)
    HostStep(
        step_id="blind-gaze-core",
        name="Gaze photo library catalog, offline gazetteer and non-destructive develop engine on the host",
        shard=1,
        kind="cargo-plain",
        packages=("gaze-core",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-fpkit",
        name="Foreplay (fpkit) SexOS platform runtime, bundle launcher and SDL bridge on the host",
        shard=1,
        kind="cargo-plain",
        packages=("sex-fpkit",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-canvas",
        name="2D canvas compositor and SVG rasterizer (sex-canvas) on the host",
        shard=1,
        kind="cargo-plain",
        packages=("sex-canvas",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-organize",
        name="Workspace and file organizer rules (sex-organize) on the host",
        shard=1,
        kind="cargo-plain",
        packages=("sex-organize",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-spell",
        name="Offline spellchecker lexicon and user ring-word set (sex-spell) on the host",
        shard=1,
        kind="cargo-plain",
        packages=("sex-spell",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-silkbar-model",
        name="SilkBar status bar data model and layout invariants on the host",
        shard=1,
        kind="cargo-plain",
        packages=("silkbar-model",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-tailor-core",
        name="Tailor core engine and layout/perf invariants on the host",
        shard=1,
        kind="cargo-plain",
        packages=("tailor-core",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-store",
        name="Store app catalog, install state and UI model on the host",
        shard=1,
        kind="cargo-plain",
        packages=("store",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sexshop",
        name="Sexshop signed package store service, repo-pin invariant and cache/PDX paths on the host",
        shard=1,
        kind="cargo-plain",
        packages=("sexshop",),
        origin="blind-crate",
    ),

    # =========================================================================
    # SHARD 2 — media-3d (Audio, video, FFmpeg, WebRTC, Cabaret, Splicy, 3D)
    # =========================================================================
    HostStep(
        step_id="moan-weft",
        name="Moan Weft app and project editing",
        shard=2,
        kind="shell",
        command="cargo test --locked -p moan --no-default-features",
    ),
    HostStep(
        step_id="moan-plugin-open",
        name="Moan plugin hosts (CLAP, VST3, LADSPA, LV2) and open plugins rebuilt for SexOS",
        shard=2,
        kind="shell",
        command="MOAN_OPEN_PLUGINS_REQUIRED=1 cargo test --locked -p moan-plugin",
    ),
    HostStep(
        step_id="moan-export-oracle",
        name="Moan native FFmpeg WAV, FLAC and Shine MP3 export oracle",
        shard=2,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh ffmpeg\n"
            "bash scripts/moan_export_host_gate.sh"
        ),
    ),
    HostStep(
        step_id="rtc-host-gate",
        name="WebRTC DTLS-SRTP, SRTP, RTP/RTCP, payload formats, jitter buffer and bandwidth estimate on the host",
        shard=2,
        kind="shell",
        command="bash scripts/rtc_host_gate.sh",
    ),
    HostStep(
        step_id="sex-rtc-ffmpeg",
        name="WebRTC peer connection engine (JSEP, two peers over loopback, VP8 matched against FFmpeg) on the host",
        shard=2,
        kind="shell",
        command="SEX_RTC_REQUIRE_FFMPEG=1 cargo test --locked -p sex-rtc",
    ),
    HostStep(
        step_id="moan-host-gate",
        name="Moan timeline, edits and mixer on the host",
        shard=2,
        kind="shell",
        command="bash scripts/moan_host_gate.sh",
    ),
    HostStep(
        step_id="sound-host-gate",
        name="Bell sound rate conversion on the host",
        shard=2,
        kind="shell",
        command="bash scripts/sound_host_gate.sh",
    ),
    HostStep(
        step_id="qupid-host-gate",
        name="Qupid keep-watching logic (episodes, skip and up-next cards) on the host",
        shard=2,
        kind="shell",
        command="bash scripts/qupid_host_gate.sh",
    ),
    HostStep(
        step_id="sex-kodi",
        name="Qupid Kodi repositories (addons.xml, versions, dependencies, checksums, addon zips) on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-kodi",),
    ),
    HostStep(
        step_id="polyamour-3d",
        name="Polyamour 3D core (meshes, modifiers, booleans, path tracer, glTF/OBJ/STL/PLY/.blend, polyops + Python API)",
        shard=2,
        kind="shell",
        command=(
            "bash scripts/polyamour/check_wasm_guest.sh && "
            "cargo test --locked --release -p sex-3d -p polyamour -p polyamour-sdk -p polyamour-wasm"
        ),
    ),
    HostStep(
        step_id="cabaret-filigree-moan-voice",
        name="Cabaret studio, Filigree fonts and the shared colour, broadcast and audio engines on the host",
        shard=2,
        kind="shell",
        command=(
            "cargo test --locked -p sex-color -p cabaret-core -p cabaret-proto "
            "-p cabaret-plugins -p filigree-core -p moan-core -p moan-plugin -p sex-voice\n"
            "python3 -m unittest discover -q -s crates/sex-voice/adapters -p 'test_*.py'\n"
            "cargo test --locked -p cabaret -p filigree --no-default-features\n"
            "cargo test --locked -p sex-pdx --test cabaret_omatools\n"
            "cargo test --locked -p sex-font --features inspect --lib"
        ),
    ),
    HostStep(
        step_id="whisper-voice-a11y",
        name="Whisper voice (eSpeak NG speech, stop, determinism), its Shell wire and the a11y tree transport",
        shard=2,
        kind="shell",
        command=(
            "cargo test --locked -p sex-speech\n"
            "cargo test --locked -p sex-pdx --test speech_voice\n"
            "cargo test --locked -p sex-pdx --test a11y"
        ),
    ),
    HostStep(
        step_id="sex-splice",
        name="Splicy editing core (timeline, edit by transcript, suggestions, render plan, OTIO)",
        shard=2,
        kind="cargo-plain",
        packages=("sex-splice",),
    ),
    HostStep(
        step_id="splicy-host-gate",
        name="Splicy window (delete a sentence on screen, its frames and sound are gone)",
        shard=2,
        kind="shell",
        command="bash scripts/splicy_host_gate.sh",
    ),
    HostStep(
        step_id="splicy-export-ffmpeg",
        name="Splicy export (WebM VP9+Opus, MP4 H.264+AAC, MP4 AV1+Opus) through system FFmpeg",
        shard=2,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh ffmpeg pkg-config libavcodec-dev libavformat-dev libavutil-dev libswscale-dev\n"
            'python3 scripts/splicy_export_host_gate.py "$RUNNER_TEMP/splicy-export"'
        ),
    ),
    HostStep(
        step_id="kaleidoscope-mediarecorder",
        name="Kaleidoscope MediaRecorder encoder (WebM VP8/VP9 + Opus in pieces, decoded back) through system FFmpeg",
        shard=2,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh pkg-config libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev\n"
            "SEXOS_MEDIA_HOST_FFMPEG=1 cargo test --locked -p sex-media --test live"
        ),
    ),
    HostStep(
        step_id="serenade-host-gate",
        name="Serenade audio recorder engine (VOX, dBFS meters, waveform mipmaps, WAV/cue) on the host",
        shard=2,
        kind="shell",
        command="bash scripts/serenade_host_gate.sh",
    ),
    HostStep(
        step_id="flash-host-gate",
        name="Flash UVC webcam protocol, server and capture app on the host",
        shard=2,
        kind="shell",
        command="bash scripts/flash_host_gate.sh",
    ),
    HostStep(
        step_id="sex-webaudio",
        name="Web Audio graph (mixing, params, filters, analyser FFT, microphone and stream taps) on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-webaudio",),
    ),
    # Shard 2 blind crates (4K60 pacing, GPU rendering, OpenGL/WGSL and media server)
    HostStep(
        step_id="blind-sex-scanout-pacing",
        name="4K60 scanout pacing, frame ring and NV12/YUV->RGBA color conversion on the host",
        shard=2,
        kind="cargo-release",
        packages=("sex-scanout-pacing",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-organza",
        name="Organza GPU rendering and shader resource layer on the host",
        shard=2,
        kind="cargo-plain",
        packages=("organza",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-scene-gpu",
        name="GPU scene graph encoding and draw command model on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-scene-gpu",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-gl",
        name="Software OpenGL/WebGL rasterizer and shader pipeline (sex-gl) on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-gl",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-image",
        name="PNG, JPEG, WebP and GIF decoding and SIMD resampling (sex-image) on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-image",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-media-srv",
        name="Media server catalog, transcode and Jellyfin-compatible core on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-media-srv",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-media-srv-server",
        name="Media server HTTP daemon framing and auth guards on the host",
        shard=2,
        kind="cargo-plain",
        packages=("sex-media-srv-server",),
        origin="blind-crate",
    ),

    # =========================================================================
    # SHARD 3 — js-web-net-fs (JS/QuickJS, Web, networking, storage, SexFS)
    # =========================================================================
    HostStep(
        step_id="volumes-host-gate",
        name="Other systems' filesystems (FAT, exFAT, ext4, NTFS) on the host",
        shard=3,
        kind="shell",
        command="bash scripts/volumes_host_gate.sh",
    ),
    HostStep(
        step_id="sex-shields",
        name="Shields ad and tracker filters (Kaleidoscope, Qupid)",
        shard=3,
        kind="cargo-release",
        packages=("sex-shields",),
    ),
    HostStep(
        step_id="sex-extensions",
        name="Browser extensions (manifests, match patterns, CRX/ZIP, declarativeNetRequest)",
        shard=3,
        kind="cargo-plain",
        packages=("sex-extensions",),
    ),
    HostStep(
        step_id="sex-cobrowse",
        name="Kaleidoscope agent control (MCP over HTTP, page snapshots, screenshots)",
        shard=3,
        kind="cargo-plain",
        packages=("sex-cobrowse",),
    ),
    HostStep(
        step_id="sex-x9-offload",
        name="X9 compute offload scheduler and RRNS sharded matrix offload",
        shard=3,
        kind="cargo-plain",
        packages=("sex-x9-offload",),
    ),
    HostStep(
        step_id="sex-disk-lib",
        name="Disk layouts (GPT, FAT, install beside other systems)",
        shard=3,
        kind="shell",
        command="cargo test --locked -p sex-disk --lib",
    ),
    HostStep(
        step_id="sex-ntp",
        name="SNTP client codec (network time)",
        shard=3,
        kind="cargo-plain",
        packages=("sex-ntp",),
    ),
    HostStep(
        step_id="sexfs-repair-versions",
        name="SexOS filesystem check and repair (injected faults), versions kept on save",
        shard=3,
        kind="shell",
        command=(
            "cargo test --locked --release -p sexfs --features repair --lib && "
            "cargo test --locked --release -p sexfs --test keep_versions && "
            "cargo test --locked -p sex-pdx --test versions"
        ),
    ),
    HostStep(
        step_id="sexfs-model-gate",
        name="SexOS filesystem against a model (small and at scale, verify after every operation), power cuts, atomic replace and the overwrite regression (negative controls)",
        shard=3,
        kind="shell",
        command="bash scripts/sexfs_host_gate.sh",
    ),
    HostStep(
        step_id="corset-host-gate",
        name="Corset disks, GPT editor, FAT32/exFAT/SexFS formatters, SMART and BDSM encryption on the host",
        shard=3,
        kind="shell",
        command="bash scripts/corset_host_gate.sh",
    ),
    HostStep(
        step_id="corset-plans",
        name="Corset plans (step sentences, typed-name confirmation, re-read before apply, write order) on the host",
        shard=3,
        kind="shell",
        command="cargo test --locked -p corset --lib",
    ),
    HostStep(
        step_id="sex-net-lib",
        name="Network stack (IPv6 resolvers, accept backlog, UDP queues) on the host",
        shard=3,
        kind="shell",
        command="cargo test --locked -p sex-net --lib",
    ),
    HostStep(
        step_id="sex-sdp-ice",
        name="WebRTC SDP (Chrome, Firefox, SFU round trips) and STUN/ICE/TURN (RFC 5769 vectors, agents over NAT and relays) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-sdp", "sex-ice"),
    ),
    HostStep(
        step_id="http2-alpn",
        name="HTTP/2 client (HPACK, 50 streams) against a real h2 server, plain and over TLS",
        shard=3,
        kind="shell",
        command=(
            "python3 -m pip install --quiet --user --break-system-packages h2==4.4.1\n"
            "SEXOS_REQUIRE_H2=1 cargo test --locked -p sex-http --lib h2\n"
            "SEXOS_REQUIRE_H2=1 cargo test --locked -p sex-tls --features open-web --lib alpn"
        ),
    ),
    HostStep(
        step_id="wireguard-ssh-sexgate",
        name="WireGuard protocol (Python peer interop) and SSH client (real OpenSSH) on the host",
        shard=3,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh openssh-server\n"
            "# The runner account is password-locked; without PAM sshd refuses locked accounts even for keys.\n"
            'sudo usermod -p \'*\' "$USER"\n'
            "cargo test --locked -p sex-wg\n"
            "cargo test --locked -p sex-pdx --test vpn\n"
            "cargo test --locked -p sex-ssh\n"
            "cargo test --locked -p sexgate-core"
        ),
    ),
    HostStep(
        step_id="loom-remote",
        name="Loom network places (SFTP via real OpenSSH, WebDAV, S3 with SigV4) on the host",
        shard=3,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh openssh-server openssh-sftp-server\n"
            'sudo usermod -p \'*\' "$USER"\n'
            "cargo test --locked -p loom-remote"
        ),
    ),
    HostStep(
        step_id="sex-diskimage",
        name="Disk and CD images (ISO/UDF/qcow2/VHD/VHDX/VMDK, partitions) on the host",
        shard=3,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh xorriso genisoimage udftools qemu-utils gdisk fdisk dosfstools e2fsprogs\n"
            "cargo test --locked -p sex-diskimage"
        ),
    ),
    HostStep(
        step_id="sex-torrent",
        name="BitTorrent engine (sex-torrent) goldens and protocol tests on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-torrent",),
    ),
    HostStep(
        step_id="swingers-host-gate",
        name="Swingers downloads from and seeds to aria2 on the host",
        shard=3,
        kind="shell",
        command=(
            "bash scripts/ci/apt_install.sh aria2 transmission-cli\n"
            "bash scripts/swingers_host_gate.sh"
        ),
    ),
    HostStep(
        step_id="needle-print",
        name="Needle printing and scanning protocols (IPP, PWG raster, DNS-SD, eSCL goldens)",
        shard=3,
        kind="shell",
        command=(
            "cargo test --locked -p sex-print\n"
            "cargo build --locked -p needle\n"
            "python3 scripts/needle_host_test.py"
        ),
    ),
    HostStep(
        step_id="sex-js-baseline-jit",
        name="Experimental JS baseline JIT differential and emitted-code gates",
        shard=3,
        kind="shell",
        command=(
            "SEXJS_NATIVE=0 cargo test --release -p sex-js --features baseline-jit -- --test-threads=1 --nocapture\n"
            "SEXJS_NATIVE=1 cargo test --release -p sex-js --features baseline-jit -- --test-threads=1 --nocapture"
        ),
    ),
    HostStep(
        step_id="quickjs-parser-diff",
        name="QuickJS parser bytecode and semantic differential",
        shard=3,
        kind="shell",
        command=(
            'git init "$RUNNER_TEMP/quickjs-parser-source"\n'
            'git -C "$RUNNER_TEMP/quickjs-parser-source" remote add origin https://github.com/quickjs-ng/quickjs.git\n'
            "ok=0\n"
            "for attempt in 1 2 3 4; do\n"
            '  if timeout 120 git -C "$RUNNER_TEMP/quickjs-parser-source" fetch --depth 1 origin 3c9afc9943323ee9c7dbd123c0cd991448f4b6c2; then ok=1; break; fi\n'
            '  [ "$attempt" -lt 4 ] && sleep "$((1 << attempt))"\n'
            "done\n"
            '[ "$ok" -eq 1 ]\n'
            'python3 scripts/quickjs_parser_continuations_gate.py --quickjs "$RUNNER_TEMP/quickjs-parser-source" --out "$RUNNER_TEMP/quickjs-parser-proof"'
        ),
    ),
    HostStep(
        step_id="web-viewport-kaleidoscope",
        name="Actual Web viewport bounds and tiny toolbar rendering",
        shard=3,
        kind="shell",
        command=(
            'rustc --edition=2021 -O -C overflow-checks=on --test tests/web_viewport.rs -o "$RUNNER_TEMP/web-viewport"\n'
            '"$RUNNER_TEMP/web-viewport"\n'
            "cargo test --locked -p sex-web --test viewport\n"
            "cargo test --locked --offline -p kaleidoscope --no-default-features --release --test browser_script --test browser_html_text"
        ),
    ),
    # Shard 3 blind crates (Acquisition and HTTP/WebSocket/X9 static server)
    HostStep(
        step_id="blind-sex-acquire",
        name="Acquisition and media automation engine (Torznab, qBittorrent API, VPN guard) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-acquire",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-parlor-core",
        name="Parlor HTTP/1.1 static asset, RFC 6455 WebSocket and read-only X9 SXP server on the host",
        shard=3,
        kind="cargo-plain",
        packages=("parlor-core",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-acquire-server",
        name="Acquire daemon HTTP framing and API guards on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-acquire-server",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-agent",
        name="Local AI agent runtime, tool policy and Soma router (sex-agent) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-agent",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-agent-server",
        name="Agent daemon HTTP/WebSocket framing and auth guards on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-agent-server",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-comms",
        name="Comms protocol core, room routing and message framing on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-comms",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-comms-server",
        name="Comms daemon HTTP/WebSocket server and auth guards on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-comms-server",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-debrid",
        name="Debrid media aggregator and HTTP range streamer core on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-debrid",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-debrid-server",
        name="Debrid daemon HTTP framing and path-safety guards on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-debrid-server",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-edge",
        name="Edge reverse proxy router, header rewriter and WebSocket upgrade core on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-edge",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-edge-server",
        name="Edge reverse proxy daemon framing and auth guards on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-edge-server",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-fetch",
        name="Browser Fetch API, cookie jar and CORS header policy (sex-fetch) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-fetch",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-net-config",
        name="Network configuration parser and interface rules (sex-net-config) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-net-config",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-vault",
        name="Vault SMB3/file-sharing protocol core (sex-vault) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-vault",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-vault-server",
        name="Vault daemon secret handling and loopback integration tests on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-vault-server",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-sex-migrate",
        name="System migration scanner and archive packer (sex-migrate) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("sex-migrate",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-tether-proto",
        name="Tether remote-control wire protocol and framing (tether-proto) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("tether-proto",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-tether-bridge",
        name="Tether v2 host ACP multiplexer, MCP server and discovery bridge (tether-bridge) on the host",
        shard=3,
        kind="cargo-plain",
        packages=("tether-bridge",),
        origin="blind-crate",
    ),
    HostStep(
        step_id="blind-delta-git2",
        name="Delta git2-gix adapter shim on the host",
        shard=3,
        kind="cargo-plain",
        packages=("delta-git2",),
        origin="blind-crate",
    ),
)

# Host-safe previously CI-blind workspace crates newly covered by `HOST_STEPS`.
ADDED_BLIND_CRATES: tuple[str, ...] = (
    "delta-git2",
    "gaze-core",
    "organza",
    "parlor-core",
    "patchwork",
    "sex-acquire",
    "sex-acquire-server",
    "sex-agent",
    "sex-agent-server",
    "sex-arch-aarch64",
    "sex-build",
    "sex-build-gpu",
    "sex-canvas",
    "sex-collar",
    "sex-comms",
    "sex-comms-server",
    "sex-crypt",
    "sex-debrid",
    "sex-debrid-server",
    "sex-edge",
    "sex-edge-server",
    "sex-elope",
    "sex-fetch",
    "sex-fingerprint",
    "sex-fpkit",
    "sex-gl",
    "sex-hotswap",
    "sex-image",
    "sex-init",
    "sex-io-ring",
    "sex-media-srv",
    "sex-media-srv-server",
    "sex-migrate",
    "sex-net-config",
    "sex-object-model",
    "sex-ops",
    "sex-organize",
    "sex-ozaki",
    "sex-satin-v3",
    "sex-scanout-pacing",
    "sex-scene-gpu",
    "sex-spell",
    "sex-trust-config",
    "sex-vault",
    "sex-vault-server",
    "sexc-pool",
    "sexshop",
    "sexstore",
    "silkbar-model",
    "store",
    "tailor-core",
    "tether-bridge",
    "tether-proto",
    "zebra-satin",
)

# Crates audited in the CI-blind workspace sweeps that are intentionally NOT
# invoked via workspace `cargo test --locked -p <crate>` on host shards:
EXCLUDED_BLIND_CRATES: dict[str, str] = {
    "sex-gamepad": (
        "standalone [workspace] crate outside root Cargo.toml; already compiled "
        "and unit-tested on host in scripts/tests/test_sex_gamepad.py (shard 0)"
    ),
    "sex-sdl": (
        "target-only (target_os = hermit): crates/sex-sdl/src/lib.rs imports "
        "sex_fpkit::sdl_bridge unconditionally while Cargo.toml gates sex-fpkit "
        "under [target.'cfg(target_os = \"hermit\")'.dependencies]"
    ),
    "qupid-player": (
        "host-incompatible allocator: crates/qupid-player/Cargo.toml depends on "
        "sex-app with default `heap` feature registering SexOS's Talc "
        "#[global_allocator] backed by SexOS PDX syscalls"
    ),
    "sex-app": (
        "host-incompatible allocator: crates/sex-app/Cargo.toml enables default "
        "`heap` feature registering SexOS's Talc #[global_allocator]; heap limits "
        "are verified via scripts/program_heap_limit_host_gate.sh (shard 1)"
    ),
    "sex-crossdress-vk": (
        "Linux x86_64 Vulkan/Lavapipe/Wine/DXVK integration tests "
        "(#![cfg(all(target_os = \"linux\", target_arch = \"x86_64\"))]); "
        "covered by .github/workflows/mesa-nvk.yml"
    ),
    "sex-libc": (
        "depends on sex-app whose src/lib.rs & src/tls.rs use unconditional "
        "x86_64 inline asm!; covered on x86_64 by .github/workflows/jsc.yml"
    ),
    "sex-std": (
        "x86_64-sex-std.json Hermit PAL depending on sex-app whose src/lib.rs & "
        "src/tls.rs use unconditional x86_64 inline asm!"
    ),
}


def parse_shard_spec(spec: str) -> tuple[int, int]:
    """Parse `<i>/<N>` into `(shard_index, shard_total)` and validate bounds."""
    if "/" not in spec:
        raise ValueError(f"invalid --shard {spec!r}: expected <index>/<total> (e.g. 0/{SHARD_COUNT})")
    left, right = spec.split("/", 1)
    try:
        index = int(left)
        total = int(right)
    except ValueError as exc:
        raise ValueError(f"invalid --shard {spec!r}: non-integer index or total") from exc
    if total != SHARD_COUNT:
        raise ValueError(f"unsupported shard total {total} in {spec!r}: expected {SHARD_COUNT}")
    if not (0 <= index < total):
        raise ValueError(f"shard index {index} out of range 0..{total - 1}")
    return index, total


def steps_for_shard(shard: int) -> list[HostStep]:
    """Return the ordered logical `HostStep`s assigned to `shard`."""
    if shard not in SHARD_DOMAINS:
        raise ValueError(f"invalid shard {shard}: expected one of {sorted(SHARD_DOMAINS)}")
    return [s for s in HOST_STEPS if s.shard == shard]


def build_execution_plan(shard: int) -> list[ExecutionUnit]:
    """Build the ordered concrete shell commands for `shard`.

    Independent plain `cargo test --locked -p <pkgs>`, `--release -p <pkgs>`, and
    `-p sex-pdx --test <tests>` steps belonging to `shard` are coalesced into one
    batched Cargo invocation per kind (in deterministic order) to avoid repeated
    workspace metadata resolution overhead while preserving every shell gate,
    custom env var, and special feature/target invocation verbatim.
    """
    steps = steps_for_shard(shard)
    units: list[ExecutionUnit] = []

    plain_pkgs: list[str] = []
    plain_ids: list[str] = []
    release_pkgs: list[str] = []
    release_ids: list[str] = []
    pdx_tests: list[str] = []
    pdx_ids: list[str] = []

    for step in steps:
        if step.kind == "cargo-plain":
            for pkg in step.packages:
                if pkg not in plain_pkgs:
                    plain_pkgs.append(pkg)
            plain_ids.append(step.step_id)
        elif step.kind == "cargo-release":
            for pkg in step.packages:
                if pkg not in release_pkgs:
                    release_pkgs.append(pkg)
            release_ids.append(step.step_id)
        elif step.kind == "sex-pdx-tests":
            for test_name in step.pdx_tests:
                if test_name not in pdx_tests:
                    pdx_tests.append(test_name)
            pdx_ids.append(step.step_id)
        elif step.kind == "shell":
            units.append(
                ExecutionUnit(
                    label=step.name,
                    command=step.command,
                    step_ids=(step.step_id,),
                    batched=False,
                )
            )
        else:
            raise ValueError(f"unknown step kind {step.kind!r} on step {step.step_id!r}")

    if pdx_tests:
        flags = " ".join(f"--test {t}" for t in pdx_tests)
        units.append(
            ExecutionUnit(
                label=f"Batched sex-pdx integration tests ({len(pdx_tests)} targets, shard {shard}/{SHARD_COUNT})",
                command=f"cargo test --locked -p sex-pdx {flags}",
                step_ids=tuple(pdx_ids),
                batched=True,
            )
        )

    if plain_pkgs:
        flags = " ".join(f"-p {p}" for p in plain_pkgs)
        units.append(
            ExecutionUnit(
                label=f"Batched host crate tests ({len(plain_pkgs)} crates, shard {shard}/{SHARD_COUNT})",
                command=f"cargo test --locked {flags}",
                step_ids=tuple(plain_ids),
                batched=True,
            )
        )

    if release_pkgs:
        flags = " ".join(f"-p {p}" for p in release_pkgs)
        units.append(
            ExecutionUnit(
                label=f"Batched release host crate tests ({len(release_pkgs)} crates, shard {shard}/{SHARD_COUNT})",
                command=f"cargo test --locked --release {flags}",
                step_ids=tuple(release_ids),
                batched=True,
            )
        )

    return units


def summary_dict(shard: int | None = None) -> dict[str, object]:
    """Structured summary of shard assignments and execution units."""
    shards = [shard] if shard is not None else list(range(SHARD_COUNT))
    out_shards = {}
    for s in shards:
        st = steps_for_shard(s)
        plan = build_execution_plan(s)
        out_shards[str(s)] = {
            "domain": SHARD_DOMAINS[s],
            "logical_steps": len(st),
            "baseline_steps": sum(1 for x in st if x.origin == "baseline"),
            "blind_crate_steps": sum(1 for x in st if x.origin == "blind-crate"),
            "execution_units": len(plan),
            "units": [
                {
                    "label": u.label,
                    "batched": u.batched,
                    "step_ids": list(u.step_ids),
                    "command": u.command,
                }
                for u in plan
            ],
        }
    return {
        "shard_count": SHARD_COUNT,
        "quickjs_artifact_shard": QUICKJS_ARTIFACT_SHARD,
        "total_logical_steps": len(HOST_STEPS),
        "total_baseline_steps": sum(1 for x in HOST_STEPS if x.origin == "baseline"),
        "total_blind_crate_steps": sum(1 for x in HOST_STEPS if x.origin == "blind-crate"),
        "added_blind_crates": list(ADDED_BLIND_CRATES),
        "excluded_blind_crates": dict(EXCLUDED_BLIND_CRATES),
        "shards": out_shards,
    }


def run_shard(shard: int, dry_run: bool = False) -> int:
    """Execute all planned commands for `shard` sequentially, failing fast."""
    plan = build_execution_plan(shard)
    domain = SHARD_DOMAINS[shard]
    env = dict(os.environ)
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if not env.get("RUNNER_TEMP"):
        temp_dir = tempfile.TemporaryDirectory(prefix=f"sexos-host-shard-{shard}-")
        env["RUNNER_TEMP"] = temp_dir.name

    is_gha = env.get("GITHUB_ACTIONS") == "true"
    shard_t0 = time.monotonic()
    print(
        f"[host-shard {shard}/{SHARD_COUNT} ({domain})] "
        f"{len(plan)} execution units ({len(steps_for_shard(shard))} logical steps)",
        flush=True,
    )

    try:
        for idx, unit in enumerate(plan, start=1):
            header = f"[{idx}/{len(plan)}] {unit.label}"
            if dry_run:
                print(f"DRY-RUN {header}")
                for line in unit.command.splitlines():
                    print(f"  $ {line}")
                continue

            if is_gha:
                print(f"::group::{header}", flush=True)
            else:
                print(f"=== {header} ===", flush=True)

            t0 = time.monotonic()
            proc = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", unit.command],
                cwd=ROOT,
                env=env,
            )
            dt = time.monotonic() - t0
            if is_gha:
                print("::endgroup::", flush=True)

            if proc.returncode != 0:
                print(
                    f"[host-shard {shard}/{SHARD_COUNT}] FAIL unit {idx}/{len(plan)} "
                    f"({unit.label!r}, steps={list(unit.step_ids)}) exit={proc.returncode} after {dt:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                return proc.returncode
            print(f"[host-shard {shard}/{SHARD_COUNT}] PASS {header} ({dt:.1f}s)", flush=True)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    total_dt = time.monotonic() - shard_t0
    print(
        f"[host-shard {shard}/{SHARD_COUNT} ({domain})] ALL {len(plan)} units PASSED in {total_dt:.1f}s",
        flush=True,
    )
    return 0


def verify_plan() -> list[str]:
    """Run static self-checks on the 4-way shard partition and blind-crate lists."""
    errors: list[str] = []

    step_ids = [s.step_id for s in HOST_STEPS]
    if len(step_ids) != len(set(step_ids)):
        errors.append("duplicate step_id in HOST_STEPS")

    blind_pkgs: list[str] = []
    for s in HOST_STEPS:
        if s.shard not in SHARD_DOMAINS:
            errors.append(f"step {s.step_id!r} has invalid shard {s.shard!r}")
        if s.origin == "blind-crate":
            blind_pkgs.extend(s.packages)

    if sorted(blind_pkgs) != sorted(ADDED_BLIND_CRATES) or len(blind_pkgs) != len(set(blind_pkgs)):
        errors.append(
            f"blind-crate steps {sorted(blind_pkgs)} do not match ADDED_BLIND_CRATES {sorted(ADDED_BLIND_CRATES)}"
        )

    if list(ADDED_BLIND_CRATES) != sorted(ADDED_BLIND_CRATES):
        errors.append("ADDED_BLIND_CRATES is not sorted alphabetically")

    overlap = set(ADDED_BLIND_CRATES) & set(EXCLUDED_BLIND_CRATES)
    if overlap:
        errors.append(f"crates present in both ADDED and EXCLUDED: {sorted(overlap)}")

    seen_ids: list[str] = []
    all_cmds: list[str] = []
    for sh in range(SHARD_COUNT):
        plan = build_execution_plan(sh)
        if not plan:
            errors.append(f"shard {sh} has 0 execution units")
        for unit in plan:
            seen_ids.extend(unit.step_ids)
            all_cmds.append(unit.command)
            if "--skip" in unit.command:
                errors.append(f"forbidden --skip flag in unit {unit.label!r}")
            chk = subprocess.run(["bash", "-n"], input=unit.command, text=True, capture_output=True)
            if chk.returncode != 0:
                errors.append(f"bash -n failed for {unit.label!r}: {chk.stderr.strip()}")

    if set(seen_ids) != set(step_ids) or len(seen_ids) != len(step_ids):
        errors.append("execution plan does not partition HOST_STEPS exactly")

    joined = "\n".join(all_cmds)
    for script_rel in sorted(set(re.findall(r"scripts/[\w/.-]+\.(?:sh|py)", joined))):
        if not (ROOT / script_rel).is_file():
            errors.append(f"referenced script missing: {script_rel}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one shard of SexOS CI host regressions.")
    parser.add_argument(
        "--shard",
        help=f"Shard selector <index>/{SHARD_COUNT} (e.g. 0/{SHARD_COUNT}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List planned execution units and exit without running them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands for --shard without executing them.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print shard plan summary as JSON and exit.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify shard partition invariants, script references, and bash syntax.",
    )
    args = parser.parse_args(argv)

    shard: int | None = None
    if args.shard is not None:
        try:
            shard, _ = parse_shard_spec(args.shard)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.verify:
        errors = verify_plan()
        if errors:
            for err in errors:
                print(f"VERIFY FAIL: {err}", file=sys.stderr)
            return 1
        s = summary_dict()
        shard_counts = ", ".join(
            f"s{k}={v['logical_steps']}steps/{v['execution_units']}units"
            for k, v in s["shards"].items()
        )
        print(
            f"VERIFY OK: {s['total_logical_steps']} steps "
            f"({s['total_baseline_steps']} baseline + {s['total_blind_crate_steps']} blind crates, "
            f"{len(EXCLUDED_BLIND_CRATES)} excluded) across {SHARD_COUNT} shards ({shard_counts})"
        )
        return 0

    if args.json:
        print(json.dumps(summary_dict(shard), indent=2))
        return 0

    if args.list:
        shards = [shard] if shard is not None else list(range(SHARD_COUNT))
        for s in shards:
            plan = build_execution_plan(s)
            steps = steps_for_shard(s)
            print(
                f"Shard {s}/{SHARD_COUNT} ({SHARD_DOMAINS[s]}): "
                f"{len(steps)} logical steps -> {len(plan)} execution units"
            )
            for idx, unit in enumerate(plan, start=1):
                tag = "[batch] " if unit.batched else ""
                print(f"  {idx:02d}. {tag}{unit.label}")
        return 0

    if shard is None:
        print(
            f"error: --shard <index>/{SHARD_COUNT} is required unless --list, --json, or --verify is set",
            file=sys.stderr,
        )
        return 2

    return run_shard(shard, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
