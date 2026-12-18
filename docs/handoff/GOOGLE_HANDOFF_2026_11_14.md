> **Superseded 2026-11-18:** these tasks moved to the DeepSeek agent. See DEEPSEEK_HANDOFF_2026_11_18.md and run `sexos-agent <task>`.

# SexOS: handoff for Google agent (2026-11-14)

Repo: github.com/xirtus/sexos (local: /Users/xmacbookm5/Projects/Sex). Claude's threads are paused by usage limits; please pick up the tasks below, which **no Claude thread or ChatGPT currently owns**, so there are no merge collisions.

## Ground rules (read first)
- SexOS is a pure-Rust single-address-space microkernel using PKU. It is **not** Unix/Linux/POSIX. POSIX/C compat lives only in userspace libraries, never kernel APIs. Read `docs/DESIGN_GUARDRAILS.md` and `docs/BRIDGE_LEDGER.md`.
- **Do not touch the kernel** (line budget 21,500). Apps and servers only.
- **Names**: follow `docs/handoff/APP_NAMES_2026_11_14.md`. No plain names (fabric, romance, psychedelic or pun themes).
- **UI**: build app windows on **Weft** (shared toolkit, PR #220) or egui on the SexOS backend. Silk is the desktop shell; don't write your own widget drawing.
- **Opening files in other apps**: use the shell launch/open request (desktop shell workstream C), not ad-hoc IPC.
- License: our code GPL-3; MIT and GPL-2 deps are fine.
- Log your work (prefix rounds with "G-") in `docs/handoff/SEXOS_FEATURE_LEDGER_2026_11_02.md` so they don't collide with Claude's.
- Each change: small PR, host tests + a QEMU gate (see existing `scripts/` gates), merge only on green CI (auto-merge is on). Rebase often; master moves fast.
- Mac: don't loop rebuild+launch; clean build artifacts.

## Tasks for this agent (in priority order)
ChatGPT is building Moan (DAW), a games pack, Leather SDK samples and Abacus extras, so leave those alone too.

1. **Test coverage and CI health**: find crates with few host tests and add them; make flaky QEMU gates deterministic; cut CI time (it runs ~1 hour). No behaviour changes.
2. **Fonts and text shaping**: font fallback (emoji, CJK, Arabic/Hebrew right-to-left) and a font picker shared by apps, as a userspace crate.
3. **Image codecs crate**: fast, fuzzed decoders for WebP, AVIF, HEIC and GIF animation for Gaze and the browser, as a library only (no app UI).
4. **Docs**: a user guide in `docs/user/` covering each app by its themed name, with screenshots from QEMU gates.
5. **Fuzzing**: cargo-fuzz targets for file parsers (docx, xlsx, EPUB, torrent, archive readers); file bugs as issues with repro files.

## Owned by Claude threads, so don't take these
Splicy video editor, Qupid player, Kaleidoscope browser, Quil editor, Spindle terminal, Loom/Gaze/Aftercare, office suite (Spreadeagle, Assuit), Polyamour 3D, Swingers torrents, Date/Crush/Bodice/Gossip/Hookup/Rendezvous, Valentine/Flirt/Multipass, Voyeur/Mesh/sexshop/Chastity/Tatami, Cufflinks/Needle/Lurk/Drag, Weft toolkit, desktop shell, accessibility, app renames.
