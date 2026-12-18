# Web extensions gate: count only the blocked check's own requests

`program_web_extensions_gate.py` cleared the host's request log before the
extension install, then asserted after the next page load that no blocked URL
was requested. Images of the earlier, pre-install load (when nothing is
blocked) could still reach the host after that clear, so the gate failed with
`['/site/extensions/blocked-by-extension.png', '/site/extensions/blocked-dynamic.png',
'/sample.crx', '/site/extensions/page.html']` while the extension had logged its
three blocks correctly. Seen in merge queue groups of 1173, 1324 and 1510 on
2026-12-17/18 (passed in 1508, 1467, 1315, 1283, 1180 groups). The log is now
cleared again right before that load.
