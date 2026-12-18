# Quil Q1: Port Ctrl+Shift+U Unicode Hex Entry into `crates/quil-ui`

- **Date:** 2026-12-07
- **Base:** `origin/master` (`71f20a827`)
- **Summary:**
  - Ported Ctrl+Shift+U Unicode hex code-point entry from `servers/quil/src/unicode_input.rs` into `crates/quil-ui/src/unicode_input.rs` and wired it into `App::key()` so `apps/quil` (the Quil editor run on x17) reaches 100% user-facing feature parity with legacy BOOT `servers/quil`.
  - Added unit tests in `crates/quil-ui/src/tests.rs` verifying `Ctrl+Shift+U 00e9 Enter` → `é`, Backspace editing + Space commit for supplementary-plane emoji (`U+1F600`), surrogate `U+D800` refusal, and `Esc` cancellation.
  - Added `docs/plans/quil-boot-retirement-survey.md` handing off the Stage 2 (`servers/quil`) retirement survey (slots, Shell glue, and ~12 gates) to the "Remove the old boot apps" thread.
