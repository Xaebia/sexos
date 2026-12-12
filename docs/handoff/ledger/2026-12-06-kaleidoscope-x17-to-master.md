# Kaleidoscope from the x17 tree to master (2026-12-06)

Thread "Bring x17-only code back to master". Replaces draft PR #1124.

Kaleidoscope (apps/web) and the engine crates it uses come to master at the versions
that run on the x17 in test/x17-380, so master and the x17 stop carrying two browsers.

- Method: per-file 3-way merge, base 8e673e842 (x17/master merge-base), ours master,
  theirs test/x17-380. Where both sides had written the same feature (late pictures,
  data:/blob: fetch, base64), the x17 version is kept: it is the one proven on the laptop.
  apps/web/src/main.rs and crates/sex-web/examples/site.rs are the x17 files whole.
- Master pieces kept: sex-js megawave modules and `prelude()` override, sex-web megawave
  modules, sex-app (master's file; only #1124's net timing + `Exchange::resume_after_pause` added,
  NOT the x17 folder-handle reads, which land with the handles PR).
- In: native YouTube watch views on-device (watch_*.rs, crates/sex-youtube), Codex's
  downloads pause/resume/history + Site Settings + staged state_file saves (x17 commit
  713364a86, the codex-apps Kaleidoscope bundle), script-time Stop and live address bar,
  selector match index, [web.pace], sex-js workers/WebAssembly/native instance, sex-gl
  forward/liveness/native exec, sex-html servo colours, video full screen (needs #1194).
- Left out: `Event::Menu` arm in apps/web (Ruffle menus, #1110, not on master yet).
- Also from #1124: Shields gate waits for the late block lines (13e0203e).
- Host: `cargo test -p sex-html -p sex-web -p sex-gl -p sex-youtube -p sex-js` green;
  `cargo check -p web --bin web --target x86_64-sex-app.json` clean.
