# Title bars stay dark noir candy on every workspace (2026-12-06, x17 v380 regression)

- servers/silk-shell/src/shell/appearance.rs: the "chrome follows the desktop theme"
  flag sent with OP_APPEARANCE_TOKENS now depends only on the preset
  (`chrome_follows_theme(preset_idx)`). An accent tint (each workspace's default
  accent applied by `switch_scene`, the Control Hub accent tile) no longer turns it
  off, so Display keeps the per-window candy palette instead of painting every title
  bar with the default preset's flat teal-green tab colour (0x7AAFA4). Accent tints
  still reach the SilkBar (SetTintAccent). Same root as the F5/F6 "lime bars"
  (v344), which only closed the key path.
- scripts/tests/test_title_bar_candy_chrome.py pins the rule.
