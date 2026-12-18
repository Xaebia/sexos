# 2026-12-17: unattended x17 installs on the Mac (x17-auto)

Remote Control on the Mac kept stopping, so x17 installs now run from a launchd helper:
`tools/x17/x17_auto.py`, installed once with `bash tools/x17/x17_auto_install.sh`.

- Keeps `tether_host.py serve` (logs in sexwork/tether/logs) and `tether-bridge serve` running.
- Installs each request file `sexwork/x17-auto/requests/*.json`
  (`{"run": CI_RUN, "version": N, "nvidia": bool, "no_programs": bool, "skip_update": bool}`)
  with tools/x17_release.py after `gh run watch` says the run passed. Only those fields are read.
- When the programs step fails for want of the bridge, it waits for the x17's Tether app and
  writes the programs again with `--skip-update`.
- Keeps itself current: every 10 minutes it takes tools/x17/x17_auto.py from merged master.
  So helper changes land through PRs like any other code; nobody runs a step on the Mac.

First use: v460 (plain master) was refused by the x17 for lacking the sexfs reads=2 mark
(PR 1467); v461 (master + 1467 + 1498 + 1173) installed and was accepted.
