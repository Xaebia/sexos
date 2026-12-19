# The installer link comes back by itself when its Whorl window closes (2026-12-19)

On 2026-12-19 11:09Z the x17's installer link (Whorl's tether to `tether_host.py`,
port 7177) ended when Andreas closed a batch of empty windows: the Whorl window
holding it was one of them (same boot, no crash in `crashes`). The Whorl window he
opened next (catalog target 25) did not reconnect, because only the boot window
(`SPINDLE_TARGETS[0]`) ever read `/data/tether.conf`. Typing then went wrong twice:
one line printed only the usage text, and `tether end`, `tether leave` and
`tether quit` each tried to dial a computer of that name.

## What changed

- `crates/tether-proto/src/link.rs`: `/system/tether.link` (`sex_pdx::fs::TETHER_LINK`),
  one fixed-length line `SEXOS-TETHER-LINK 1 owner= at= state= to= port= tries=`.
  The Whorl window with a tether writes it on each change of state and every 10 s
  while it runs; 30 s without a write means its window is gone. `state=off` = typed
  `tether off` (stays off on this boot). Every program may read it (`@/system/tether.link`,
  sexfiles grant next to `tether.host`).
- Spindle `autoconf.rs`: a Whorl window opened after boot reads the line. Another
  window holding it: wait and look again every 15 s (takes over once that window has
  closed). Off: nothing. Otherwise: start the saved tether straight away (no Wi-Fi step,
  no second Tether app window). Serial `[spindle.tether.pickup]`.
- `crates/spindle-shell/src/tether_words.rs` (host-tested): the address parsing moved
  here, plus `understand`: `tether` alone reconnects the saved Mac (or searches if none
  is saved), `HOST PORT` and `connect HOST` work, `stop/end/leave/quit/exit/disconnect/
  close` mean off, `tether status`, `tether help`, and a plain word that cannot be an
  address gets a hint instead of being dialled. Port 7177 stays the default and the
  connect line says so.
- Tether app: the bottom bar's right half and the tray tip show the installer link
  (up / connecting / retrying / searching / down because its window closed / off),
  read every 3 s.

- Closing the window never drops the link: the Whorl window holding it tells Shell
  (`spindle_status::OP_HOLDS_LINK` 0x27E, target|task, 1/0; Shell checks it against the
  live custody entry like status notices). Shell's Close then parks that window in the
  SilkBar (`KeepInSilkBar`) instead of ending it; serial
  `[shell.bg_apps.close] ... keep=installer_link`. `silk close` on that window parks it
  too (`[shell.silk.close] ... keep=1`). Explicit Quit still ends it, and the
  pickup above covers that.

Check: `scripts/x17/checks/pr-tether-pickup.toml` (window-close part by hand).
