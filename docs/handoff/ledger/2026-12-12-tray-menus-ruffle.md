# Panel (tray) item menus open in Ruffle (Ruffle stage 5b)

- A program's panel item menu (`OP_TRAY_ITEM` rows) now opens in Ruffle, the one
  context menu, below the item's icon and in the item's colour, instead of the
  panel's own flat menu. Left or right press on the icon opens it.
- Shell: `Tray::take_menu` hands the open menu to `ruffle_glue::open_tray`
  (owner `tray`); Ruffle's answer comes back through
  `tray_items_glue::menu_answer` -> `Tray::choose`, which tells the program the
  same `Event::Menu { item, row }` as before. No wire change for programs.
- Display's old tray menu section stays (shown=0); nothing sends it rows now.
- Receipts: `[shell.tray_items.menu] open=1 ... icon=X,Y via=ruffle`,
  `[shell.ruffle] open=1 owner=tray`, `[shell.tray_items.menu] open=0
  reason=chose|dismissed ...`.
- Checks: tests/tray_items.rs (new test, 14 pass); scripts/tray_items_gate.py
  now clicks the Ruffle row from `[display.ruffle.draw]`.
