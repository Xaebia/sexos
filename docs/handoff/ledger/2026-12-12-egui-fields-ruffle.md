# egui text field menus open in Ruffle (Ruffle stage 5b)

- sex-egui's NoirTextEdit right-click / Ctrl+click menu (spelling fixes, Ignore,
  Learn, Cut/Copy/Paste/Select All) now shows as the system context menu
  (Ruffle) on SexOS, so egui apps (Tassel, Vegavis, Moan Studio) match every
  other field. If the desktop refuses it, the field draws its own popup as
  before; on the host it always draws its own.
- The window loop (run.rs) passes `Event::Menu` answers to
  `sex_egui::menu_answer`; the field takes its answer next frame
  (`take_menu_answer`) and runs the chosen action.
- Receipt `[egui.menu] via=ruffle rows=N token=T`.
- Checks: `cargo test -p sex-egui`; Tassel checked for the SexOS target.
