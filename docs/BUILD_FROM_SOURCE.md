# Building SexOS from Source

SexOS uses a **single sealed build entrypoint** (`make full`, which runs `scripts/entrypoint_build.sh`). Direct `make iso`, `make run-sasos`, `make build-tools`, and legacy internal targets intentionally fail so every build matches the pinned contract (`sexos_build_spec.toml` and `sexos_contract.toml`).

---

## 1. Prerequisites

### Toolchain

The pinned Rust toolchain is declared in [`rust-toolchain.toml`](../rust-toolchain.toml):

- **Channel:** `nightly-2026-07-22`
- **Component:** `rust-src`
- **Target:** `x86_64-unknown-none`

Install via `rustup`:

```sh
rustup toolchain install nightly-2026-07-22 --component rust-src --target x86_64-unknown-none
```

### Host tools

Install standard image/emulation tools for your platform:

- `python3` (3.11+ — required for `tomllib` in `scripts/x17/run_checks.py` and test scripts)
- `bash` and `coreutils` (`sha256sum`)
- `qemu-system-x86_64` (to run images locally)
- `xorriso` and `mtools` (for ISO / FAT image packaging)
- `ruby` (optional, used by `scripts/tests/test_workflow_build_scalars.py` to parse workflow YAML)

---

## 2. Clone & Build the Sealed ISO

```sh
git clone https://github.com/Xaebia/sexos.git
cd sexos
make full
```

`make full` executes `./scripts/entrypoint_build.sh`, which checks:
1. `python3 scripts/check_architectural_truth.py`
2. `python3 scripts/check_nonunix_target.py`
3. `python3 scripts/check_tls_platform.py`
4. `sexos_contract.toml` SHA-256 against `sexos_build_spec.toml`
5. Every file listed in `ABI_INPUTS` against `spec/abi_inputs.sha256`
6. Every stage defined in `sexos_build_spec.toml` (kernel, ring-3 servers, apps, firmware packs, font pack, `boot.img`, and `sexos-v1.0.0.iso`)

> **Do not commit** ISOs, `target/` directories, or `.sync_*.db` files. See [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## 3. Booting in QEMU

Run the built image (or a downloaded release ISO) through `./dev.sh`:

```sh
# Graphical window with SDL + USB tablet input
SEXOS_ISO=sexos-v1.0.0.iso ./dev.sh run

# Headless serial console
SEXOS_ISO=sexos-v1.0.0.iso SEXOS_QEMU_DISPLAY=none ./dev.sh run

# Print the assembled QEMU command without launching
QEMU_PRINT_CMD=1 SEXOS_ISO=sexos-v1.0.0.iso ./dev.sh run
```

Useful environment overrides supported by `./dev.sh`:
- `QEMU_BIN=/path/to/qemu-system-x86_64`
- `SEXUSB_QEMU_DEVICE=tablet-display-sdl|mouse|tablet|kbd|kbd-display-sdl|kbd+tablet`
- `SEXOS_QEMU_DISPLAY=sdl|sdl-grab|gtk|gtk-grab|none`
- `SEXUSB_XHCI_TRACE=1` (xHCI TRB/event tracing)
- `SEXOS_QEMU_I8042=off` (route keyboard strictly via USB HID)
- `SEXOS_QEMU_QMP=1` (enable QMP socket)

---

## 4. Composing Editions (No Rebuild Required)

Editions (`flagship` / SexOS Deluxe, `ultralight` / SexOS Lite, `server` / SexOS Server Desktop) share one kernel and build:

```sh
python3 scripts/compose_edition.py --report
python3 scripts/compose_edition.py ultralight --out out/ultralight --iso
```

See [Editions](EDITIONS.md).

---

## 5. Fast Host Checks & Tests

When working in a git worktree, always point `CARGO_TARGET_DIR` outside the worktree (for example `/tmp/sexos-dev`) so you don't fill the repo with `target/` caches:

```sh
# Crash record encoding, disk ring slot selection, and privacy-bounded telemetry scrubber
bash scripts/crash_log_host_gate.sh

# Config schema & TOML round-trip tests
CARGO_TARGET_DIR=/tmp/sexos-dev cargo test -p sex-config --lib

# Syscall and config ID claim-file uniqueness
python3 scripts/tests/test_allocations.py

# Hardware compatibility list drift check (generated from crates/sex-hwdb and hw-reports/)
python3 scripts/hardware_list.py --check

# Architectural truth and wait-pin verification
python3 scripts/check_architectural_truth.py
python3 scripts/self_wait_pin.py check

# Build & validate the GitHub Pages static site bundle
python3 scripts/build_pages_site.py --out /tmp/sexos-pages --check
python3 scripts/tests/test_pages_site.py
```

---

## 6. Changing an ABI File or Reserving an ID

- **Config IDs & syscalls:** Claim the number first in `spec/allocations/config/NNNN.toml` or `spec/allocations/syscall/NNN.toml`, then verify with `python3 scripts/tests/test_allocations.py`.
- **ABI inputs (`spec/abi_inputs.sha256`):** After a deliberate change to any file in `ABI_INPUTS` (listed in `scripts/entrypoint_build.sh`), re-pin with:
  ```sh
  bash scripts/update_abi_hashes.sh
  ```
  Note: `scripts/update_abi_hashes.sh` always rewrites `spec/abi_inputs.sha256`. To verify without rewriting, compare `grep -v '^$' spec/abi_inputs.sha256 | sort -k2` against `sha256sum <inputs> | sort -k2` (the exact check used by `scripts/entrypoint_build.sh`).
- **Hardware list (`docs/HARDWARE.md`):** Never hand-edit it. Update `crates/sex-hwdb` or add a report under `hw-reports/`, then run `python3 scripts/hardware_list.py`.
- **Self-wait pins:** Check with `python3 scripts/self_wait_pin.py check`. Only run `self_wait_pin.py add` after actually reviewing the wait shape.

---

## 7. Building the Docs Site Locally

```sh
python3 scripts/build_pages_site.py --out /tmp/sexos-pages --check
python3 -m http.server -d /tmp/sexos-pages 8080
```

Open `http://127.0.0.1:8080/` to preview the exact static bundle deployed by `.github/workflows/pages.yml`.
