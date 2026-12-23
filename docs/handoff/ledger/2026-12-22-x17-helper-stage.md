# 2026-12-22: x17-auto writes staged test programs

`{"stage": true}` in `requests/NAME.json` writes every file under
`sexwork/x17-auto/stage/NAME/{bin,data,models}/` to the same path on the x17 through the
Tether bridge. Test programs over 16 MiB (JavaScriptCore, WebKit's webshot, rays-house) could
not reach the x17 before: `tether_host.py push-file` stops at 16 MiB. Links are skipped, so only
files placed in that folder leave the Mac. The target folder must exist (`mkdir` over tether).
