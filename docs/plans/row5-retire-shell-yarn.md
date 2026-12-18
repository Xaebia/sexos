# Row 5 Cut Checklist: Retire Legacy In-Shell `yarn.rs` Terminal in `silk-shell`

> **Status:** Ready to cut the moment `#1306`/`#1310` and `#1132` merge.  
> **Audited on:** `origin/master` (`71f20a827`), Dec 7, 2026.  
> **Honest net `rustfmt` lines:** **~-1,200 lines** (`servers/silk-shell/src/shell/yarn.rs`: `1,123` fmt lines + ~80–120 lines in `state.rs`/`consts.rs`/`main.rs`; zero new shared code).

---

## 1. Prerequisites
- `#1306` / `#1310` (Batch 1g `silk-shell` proof switches) merged.
- `#1132` (remove boot Linen) merged.

---

## 2. Exact Files & Symbols to Delete
1. **Delete `servers/silk-shell/src/shell/yarn.rs`** (`1,123` `rustfmt` lines):
   - `SPINDLE_VI_PREV_BUF`, `SPINDLE_VI_PREV_LEN`, `SPIDERWEB_RESULTS`, `SpindleSessionState`, `yarn_append_output`, `spindle_vi_*`, `spiderweb_*`, `spindle_session_switch`, `spindle_dispatch`.
2. **Edit `servers/silk-shell/src/shell/mod.rs`:**
   - Remove `mod yarn;` (L45) and `pub(crate) use self::yarn::*;` (L89).
3. **Edit `servers/silk-shell/src/shell/consts.rs`:**
   - Remove `YARN_CMD_BUF_CAP`, `YARN_OUTPUT_LINES`, `YARN_OUTPUT_LINE_CAP`, `YARN_HISTORY_CAP` (L556–562).
4. **Edit `servers/silk-shell/src/shell/state.rs`:**
   - Remove `SPINDLE_VI_NORMAL`, `SPINDLE_VI_CUR`, `SPINDLE_VI_PENDING_D`, `SPIDERWEB_OPEN`, `YarnSession`, and `static mut YARN` (L303–340).
   - **KEEP** `SPINDLE_VIEWS` (L70) — that is the live viewport delivery channel to real `apps/spindle` (used in `display_client.rs`, `frames.rs`, `frame_tabs.rs`, `main.rs:224,1289`, and `tests/desktop_content.rs`).
5. **Edit `servers/silk-shell/src/main.rs`:**
   - Remove `yarn_append_output(...)` calls at L767–771 (inside the synthetic keyboard route block; keep the serial proof markers if any gate checks them).
   - In the `FOCUSED_SURFACE_ID == SURFACE_ID_SPINDLE && is_spindle_text_key(scancode)` branch (L1924–2008):
     - **KEEP** `pdx_call(SLOT_SPINDLE, OP_HID_EVENT, spindle_key_word(scancode), 1, EV_KEY)`, `[silk-shell.main_dispatch.spindle.reach]`, `[spindle.input.recv]`, and `[silk-shell.key.route]`.
     - **KEEP** the Enter marker `if scancode == 0x1C { serial_println!("[spindle.enter] len=0"); }` — **`scripts/program_start_gate.py:37` greps `[spindle.enter]`**, and `apps/spindle` does NOT emit it!
     - Delete the legacy shadow-emulator block (`SPINDLE_CTRL_DOWN` Ctrl+W/R/P, `SPIDERWEB_OPEN`, `SPINDLE_VI_NORMAL`, `spindle_dispatch`, `spindle_vi_delete_at`, `spindle_vi_insert_at`, `YARN.*`).

---

## 3. Gate & Marker Verification Checklist
- `scripts/program_start_gate.py`: greps `[spindle.enter]` → **preserved** at `main.rs` Enter dispatch.
- `scripts/spindle_viewport_gate.py`: rewrites `[spindle.line.cursor]` to `[spindle.cursor.view]` (emitted by `apps/spindle`) → unaffected.
- `scripts/spindle_calc_gate.py`: greps `[spindle.line.backspace]` and `[spindle.line.ctrl]` (emitted by `apps/spindle`) → unaffected.
- Run before opening PR:
  - `python3 scripts/check_architectural_truth.py`
  - All Shell host gates (`scripts/*shell*_gate.sh`)
  - `python3 scripts/self_wait_pin.py check`
  - `python3 scripts/ci/gate_programs.py --check`
  - `python3 -m unittest discover -s scripts/tests`
  - `cargo check --locked --offline -p silk-shell --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`
- Label **`x17-train`** with a check file (`scripts/x17/checks/pr-<N>.toml`) exercising Spindle typing + Enter + Backspace + Ctrl+R/W in real `apps/spindle`.
