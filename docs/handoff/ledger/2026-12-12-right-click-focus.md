# Right click focuses the window under the pointer (Ruffle stage 5b)

- Shell: a right-button press on a program window's content now focuses that
  window before the press reaches the program (`right_press_focus` in
  shell/focus.rs, called from the button path in shell/input.rs). Before, only a
  left click focused, so on the x17 the Tether chat field needed a left click
  before its right-click menu took keys.
- Ruffle: a button press records the window under the pointer by hit test
  (`note_button_press`), not only the last hovered window, so a press that
  arrives without a pointer move (tether clicks) still counts as touching it.
- Receipt: `[shell.click_focus.right] id=<surface> ok=<0|1>`.
- Checks: silk-shell cargo check; scripts/clipboard_host_gate.sh PASS.
