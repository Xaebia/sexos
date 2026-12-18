# 2026-12-18T16-55-00Z_sexos_mw3_oobe_x17_blocker

- **Timestamp:** `2026-12-18T16:55:00Z`
- **Teacher:** `anthropic/claude-opus-4-6` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust-os-shell`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/sexos-mw3-oobe bash scripts/settings_host_gate.sh + cross-builds (silk-shell, spindle, sexfiles, settings) + kernel/shell guardrails` (repaired=False)

## Task
Fix x17 PR #1526 OOBE blockers: detect existing user/home/settings/Tether evidence on disk to auto-defer OOBE without touching settings, remove SPINDLE_PENDING/Tether OOBE hold, add remote Spindle setup later command, skip login/home-lock OOBE steps when account exists, and add both silk-shell boot_windows host tests.

## Context
Repo: SexOS (.worktrees/mw3-oobe, branch mw3/oobe merged with origin/master 98df38201), crates/servers/apps: sex-config, sexfiles, silk-shell, spindle, settings

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Root-caused both x17 blockers: (1) boot_windows::poll returned early inside `if OOBE_ACTIVE` before reaching `if !SPINDLE_PENDING`, and startup::poll blocked on `oobe_blocking`, preventing Spindle and Tether from starting whenever tatami ran; (2) boot_windows only checked SETUP_DONE==0 && SETUP_LATER==0 without inspecting on-disk evidence (/home, account/password, /system configs, Tether host/Mac id), triggering OOBE on upgraded machines; (3) sexfiles config_store::writer checked SPINDLE_TARGETS (BOOT Whorl) but omitted program_is(caller, b"spindle") for `/bin/spindle`; (4) settings/main.rs pending_oobe ignored SETUP_LATER and setup.rs never skipped Step::Account when an account/passkey/password/home existed.
**Action:**
```
Add sex_config::wire::BOOT_EVIDENCE + evidence flags; serve BOOT_EVIDENCE and allow program_is(spindle) in sexfiles; query BOOT_EVIDENCE in silk-shell config_watch; refactor silk-shell boot_windows into BootState + BootHost so upgraded disks auto-set SETUP_LATER=1 without launching tatami and fresh disks start Spindle/Tether immediately alongside tatami; add spindle setup_command (setup later/status + autoconf tether auto-defer); update settings setup.rs/candy_gui.rs/main.rs to skip Step::Account over existing login/home-lock and respect SETUP_LATER.
```
**Observation:**
```
Initial cargo build without -Z build-std-features=compiler-builtins-mem and without sexfiles soft-crypto rustflags hit undefined memset/memcpy on settings and LLVM split-result error on polyval/aes; standalone rustc --test on setup_command.rs flagged dead_code warnings on Waiting/Setup outside #[cfg(not(test))].
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Gate setup_command Waiting/Setup under #[cfg(not(test))], build settings with -Z build-std=core,compiler_builtins,alloc -Z build-std-features=compiler-builtins-mem, and build sexfiles with the canonical soft-crypto rustflags from sexos_build_spec.toml (removing temporary iso_root afterward to keep worktree clean).
**Action:**
```
Re-run cross-compiles (silk-shell, spindle, settings, sexfiles), settings_host_gate.sh (including boot_windows.rs), spindle host tests, test_kernel_design_guardrails.py, check_architectural_truth.py, and shell guardrail suites.
```
**Observation:**
```
All 4 ELF binaries built cleanly; settings_host_gate.sh passed (sex-config 25, sex-time 17, sex-config+password 27, model 13, setup 7, grants 3, about 1, facts 3, updates 7, shortcuts 3, screen_state 1, idle_media 4, startup 5, boot_windows 3, app_permissions 11, hypr_ux 5); spindle setup_command 1 + complete 1 passed; kernel guardrails 12/12, shell input custody, lifecycle capacity, spindle status (8 tests + 4 mutants), program_term_native_denial 12/12, palette_commands 6/6 all passed.
```
