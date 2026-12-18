# Polyamour pointer menus open in Ruffle (Ruffle stage 5b)

- Polyamour's pointer menus (right-click menus, Shift+A Add, the editors'
  operator menus: every `Popup` opened at the pointer, not under a header
  button) now show as Ruffle menus, drawn by the desktop above every window.
  Header dropdowns (File, View, ...) stay Polyamour's own menu bar.
- apps/polyamour/src/ruffle_menu.rs turns a `Popup` into a Ruffle `Menu` (title
  as header, separators, headings, checks, submenus up to Ruffle's depth) plus
  the operators its rows run. Too many rows or too deep: Polyamour's own popup.
- App::take_pointer_menu / restore_menu; main.rs shows it with
  sex_app::menu::show and runs the chosen operator; on Refused it falls back to
  its own popup. Receipts `[polyamour.menu] via=ruffle ...`.
- Checks: `cargo test -p polyamour --lib ruffle_menu` (3 new); Polyamour checked
  for the SexOS target.
