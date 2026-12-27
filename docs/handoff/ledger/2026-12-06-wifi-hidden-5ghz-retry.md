# Wi-Fi auto-join: one rescan for a hidden 5 GHz network (2026-12-06)

From Codex's worktree branch codex/x17-wifi-fiveghz-retry (10eb0d0fd, backup on Xaebia), brought
to master by "Bring x17-only code back to master". Spindle's boot auto-join prefers a named
5 GHz saved network over 2.4 GHz (then signal, then saved order). When the only 5 GHz beacon of
the right security is hidden (blank SSID), it scans once more before settling on 2.4 GHz; a
hidden BSSID is never joined by guess. Log: `[spindle.wifi.auto] rescan_hidden_five=1`.
Host: `cargo test -p sex-wifi --test driver`. x17 check owed before merge (patch
/mnt/project-files/x17-to-master/wifi-5ghz/).
