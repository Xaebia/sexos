# Title bar window menu opens in Ruffle (Ruffle stage 5b)

- A right click (or Ctrl+click) on a title bar now opens ONE window menu, in
  Ruffle, KDE style: Maximise/Restore (Super+F), Float/Tile (Super+V), Tile
  Left, Tile Right, Ungroup (groups only), Move to Workspace > (the other
  workspaces), Window Colour > (Auto + the 8 candy swatches, current checked,
  real swatches), Minimise, Close (Super+W, red). The old flat window menu
  (decorations::WindowMenu, Display window_menu.rs) and the separate Ctrl+click
  "window context" SilkBar menu are no longer opened; their code stays for now
  (host tests still cover the model) and can be pruned later.
- Shell: `ruffle_glue::open_window` builds it (owner `window`);
  `decorations_glue::window_menu_answer` runs the row with the old actions
  (Ungroup still deferred until the click ends; Tile Left/Right through the
  SilkBar's own actions on the focused window).
- Receipts: `[shell.decor.menu] open=1 frame= sid= rows=27|28 x= y= via=ruffle`,
  `[shell.decor.menu] open=0 reason=chose action=<name>|dismissed`.
- Gates moved to Ruffle receipts/geometry: window_decorations_gate (Float =
  row 1), window_groups_gate (Ungroup = row 4, 28 rows), glass_panels_gate
  (panel=ruffle glass; rows and rules from the Ruffle layout).
- Checks: silk-shell cargo check, clipboard_host_gate PASS,
  check_architectural_truth PASS. QEMU gates run on CI.
- Fix found by window_decorations_gate in CI: a left press that Ruffle took
  (choosing a row, or closing the menu) still ran the Shell's click path, which
  focused (and clicked) the window under the menu row. `ruffle_glue::
  press_was_taken` now stops `click_hit_test_and_focus` for that press. This was
  true for every Ruffle menu since stage 1; the old window menu consumed its
  presses inside the click path, so it only showed once the window menu moved.
