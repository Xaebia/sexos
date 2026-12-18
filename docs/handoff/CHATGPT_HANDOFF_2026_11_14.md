# SexOS: handoff for ChatGPT (2026-11-14)

Repo: github.com/xirtus/sexos (local: /Users/xmacbookm5/Projects/Sex). Claude's threads are paused by usage limits; please pick up the apps below, which **no Claude thread currently owns**, so there are no merge collisions.

## Ground rules (read first)
- SexOS is a pure-Rust single-address-space microkernel using PKU. It is **not** Unix/Linux/POSIX. POSIX/C compat lives only in userspace libraries, never kernel APIs. Read `docs/DESIGN_GUARDRAILS.md` and `docs/BRIDGE_LEDGER.md`.
- **Do not touch the kernel** (line budget 21,500). Apps and servers only.
- **Names**: follow `docs/handoff/APP_NAMES_2026_11_14.md`. No plain names (fabric, romance, psychedelic or pun themes).
- **UI**: build app windows on **Weft** (shared toolkit, PR #220) or egui on the SexOS backend. Silk is the desktop shell; don't write your own widget drawing.
- **Opening files in other apps**: use the shell launch/open request (desktop shell workstream C), not ad-hoc IPC.
- License: our code GPL-3; MIT and GPL-2 deps are fine.
- Log your work in `docs/handoff/SEXOS_FEATURE_LEDGER_2026_11_02.md` using your own round numbers (ChatGPT ledger ~171+), so they don't collide with Claude's.
- Each change: small PR, host tests + a QEMU gate (see existing `scripts/` gates), merge only on green CI (auto-merge is on). Rebase often; master moves fast.
- Mac: don't loop rebuild+launch; clean build artifacts.

## Apps to build (in priority order)

1. **Moan, the audio workstation (DAW)**: multitrack timeline, record from mic, cut/fade/gain, mixer with per-track volume/pan, effects (EQ, compressor, reverb), export WAV/FLAC/MP3 via our FFmpeg port. Learn from Ardour/Audacity UX. Use the existing sound rings (see audio/media workstream).
2. **Chastity, the password vault**: encrypted vault file (Argon2id + XChaCha20-Poly1305), unlock prompt, generator, autofill API other apps can call (Multipass and Valentine need it to keep sign-ins across reboots). KeePassXC (.kdbx) import.
3. **Games pack**: small original games on Weft/egui (e.g. Mahjong-style tiles, Minesweeper-style, 2048-style, a card game). Original art only.
4. **Leather SDK samples and docs**: a "hello app" template on Weft, a tutorial in `docs/`, and 3 example apps (text editor, image viewer, network fetch) that third-party devs can copy.
5. **Abacus extras**: scientific and programmer modes, history, unit conversion (Abacus base is in PR #220).

## Owned by Claude threads, so don't take these
Splicy video editor, Qupid player, Kaleidoscope browser, Quil editor, Spindle terminal, Loom/Gaze/Aftercare, office suite (Spreadeagle, Assuit), Polyamour 3D, Swingers torrents, Date/Crush/Bodice/Gossip/Hookup/Rendezvous, Valentine/Flirt/Multipass, Voyeur/Mesh/sexshop/Tatami, Cufflinks/Needle/Lurk/Drag, Weft toolkit, desktop shell, accessibility, app renames.
