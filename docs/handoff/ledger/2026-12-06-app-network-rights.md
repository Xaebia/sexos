# Per-app network access in Settings, honoured by every launch path (2026-12-06)

Asked by Andreas after Stream Tube opened from Spotlight had no network while
`run +net streamtube` worked.

- crates/sex-config/src/app_rights.rs: one table of shipped apps and whether each may
  reach the network. Two `Kind::Set` settings hold the bits: `privacy.network_apps`
  (id 66) and `privacy.network_apps_more` (id 67), append-only lists of at most 31
  apps each. On out of the box: kaleidoscope, streamtube, vegavis, sexport, valentine,
  tailor, tether, flirt, gossip, sexshop, brootlite, qupid, swingers, tatami, cabaret,
  rendezvous, hookup, lurk, needle, moan-studio, spindle, zebra. Everything else listed
  is off until the person switches it on.
- Files (servers/sexfiles program_store::load): when it loads a system program (disk
  store or `/bin/NAME`, never a look-alike file) that the table names, its reply to
  Shell carries the person's answer: `program_store::loaded_with_rights` (ABI: bits 49
  "Settings name it" and 50 "may use the network" of the loaded reply; old readers
  ignore them). Serial `[files.rights.network] program= allowed=`.
- Shell (shell/programs.rs apply_settings_rights): the person's own starts (Spotlight,
  launcher, SilkBar, Control Hub) take Settings' answer as it is, so switching an app
  off in Settings wins over the launchers' old built-in guesses. A run Spindle or a
  program asked for (Loom opening a file, `run NAME`) gains the network where Settings
  allow it and keeps an explicit `run +net`. Serial `[shell.program.rights]`.
- Settings > Privacy & Security: new "Network Access" card, one switch per app with its
  launcher colour and monogram, two columns, count of apps online. Applies from the
  app's next start.
- Not yet: a Keyholder passkey prompt (Collar) before switching an app on; microphone
  and camera rows in the same table; grafted packages keep their own consent records
  (Application Permissions card).
