#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Settings on the host: the sex-config schema, file format and protocol, and the
# Settings program's pages, search and value steps (apps/settings/src/model.rs).
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test -q --locked -p sex-config -p sex-time
cargo test -q --locked -p sex-config --features password
out="$(mktemp -d)"; trap 'rm -rf "$out"' EXIT
rustc --edition 2021 --crate-type rlib --crate-name sex_config crates/sex-config/src/lib.rs -o "$out/libsex_config.rlib"
rustc --edition 2021 --test -A dead_code --extern sex_config="$out/libsex_config.rlib" apps/settings/src/model.rs -o "$out/settings-model"
"$out/settings-model" -q
# Setup's Language step reads sex-l10n's language table (which needs libm): built by cargo.
cargo build -q --locked -p sex-l10n
tdir="${CARGO_TARGET_DIR:-target}"
rustc --edition 2021 --test -A dead_code --extern sex_config="$out/libsex_config.rlib" --extern sex_l10n="$tdir/debug/libsex_l10n.rlib" -L dependency="$tdir/debug/deps" apps/settings/src/setup.rs -o "$out/settings-setup"
"$out/settings-setup" -q
rustc --edition 2021 --test -A dead_code apps/settings/src/grants.rs -o "$out/settings-grants"
"$out/settings-grants" -q
# Tatami's R3 pages: About's lines, and the Shell's reading of the Shortcuts page.
rustc --edition 2021 --test -A dead_code apps/settings/src/about.rs -o "$out/settings-about"
"$out/settings-about" -q
# Updates, Storage and About's version and image hash: Files' lines (sex_pdx::facts) as text.
rustc --edition 2021 --test -A dead_code apps/settings/src/facts.rs -o "$out/settings-facts"
"$out/settings-facts" -q
# Live OTA update index parsing, URL builders and user-configurable dotfiles.conf.
rustc --edition 2021 --test -A dead_code apps/settings/src/updates.rs -o "$out/settings-updates"
"$out/settings-updates" -q
# Direct self-update facts/trial/attempts parser & artifact path builders.
rustc --edition 2021 --test -A dead_code apps/settings/src/updater.rs -o "$out/settings-updater"
"$out/settings-updater" -q
rustc --edition 2021 --test -A dead_code --extern sex_config="$out/libsex_config.rlib" tests/shortcuts.rs -o "$out/shortcuts"
"$out/shortcuts" -q
rustc --edition 2021 --test -A dead_code tests/screen_state.rs -o "$out/screen-state" && "$out/screen-state" -q
# Idle held off while media plays: the Shell asks Bell before an idle step.
rustc --edition 2021 --test servers/silk-shell/src/idle_media.rs -o "$out/idle-media" && "$out/idle-media" -q
# Startup-at-login single source of truth: tether & spindle enabled by default, unticking suppresses boot launch.
rustc --edition 2021 --test --extern sex_config="$out/libsex_config.rlib" servers/silk-shell/src/startup.rs -o "$out/shell-startup" && "$out/shell-startup" -q
# First-boot OOBE vs upgraded-system deferral & immediate Spindle/Tether launch.
rustc --edition 2021 --test --extern sex_config="$out/libsex_config.rlib" servers/silk-shell/src/boot_windows.rs -o "$out/shell-boot-windows" && "$out/shell-boot-windows" -q
# sexfiles config_store authorization: /bin/spindle may only write SETUP_LATER, never other keys.
rustc --edition 2021 --test --extern sex_config="$out/libsex_config.rlib" servers/sexfiles/src/config_store.rs -o "$out/files-config-store" && "$out/files-config-store" -q
# Dynamic Spotlight & Settings per-app permissions (/system/app-permissions.cfg).
rustc --edition 2021 --test tests/app_permissions.rs -o "$out/app-permissions" && "$out/app-permissions" -q
# Hyprland UX (focus-follows-mouse, compact tile drag/resize) & dormant Quil/Linen exclusion.
rustc --edition 2021 --test servers/silk-shell/src/hypr_ux.rs -o "$out/shell-hypr-ux" && "$out/shell-hypr-ux" -q
echo "[settings.host.gate] PASS"
