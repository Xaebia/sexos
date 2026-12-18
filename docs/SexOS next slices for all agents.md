# SexOS next slices for all agents

Nov 29, 2026 · @Andreas Xirtus

## Short answer

The biggest wins next week are not new features. They are three bottlenecks that slow every agent: the x17 can only prove changes by hand, the kernel has 12 lines of budget left with its pass-2 rework half done, and the desktop shell is one 29,518-line file that every UI thread edits.

- **Claude** takes the hard, risky core: finish kernel pass 2 (delete the old mailbox, events instead of tick polling, tickless idle on TSC-deadline and x2APIC), split the shell, automate x17 proof over the tether, and keep the hardware threads (RTX 3070, audio, Intel GPU) going.
- **Gemini (Neon)** takes measurement and the creative apps: a SexOS-versus-Linux scoreboard in the KVM CI lane, driver parser fuzzing, and the Moan, Splicy and Polyamour app repos.
- **Codex Sol** takes proof and hygiene with zero kernel lines: models for the last unmodelled kernel files, the nightly CI failure, repo clean-up and a host-tested Collar rights library.
- **Codex Astra** takes the office and productivity apps: Assuit, Spreadeagle, Vellum, Abacus, Dreamroot and Valentine, each built for the SexOS target, not only host tests.

**Fable:** yes, but only for the three or four slices where one mistake costs days: kernel pass 2, the shell split, and the Collar rights service. Fable 5.2 costs twice Opus 5.5 per token ($8/$40 against $4/$20 per million tokens at API rates), so the drivers, apps and x17 loops stay on Opus.

## Assessment

Ranked by how much each area holds back "better than Linux as Andreas's daily driver on the x17". Evidence is from master at 45402b5d (2026-11-29) unless a PR is named.

| Rank | Area | Gap today | Evidence | Lane |
| --- | --- | --- | --- | --- |
| 1 | x17 proof loop | Every x17-facing fix is proven by Andreas looking at the screen. Test images pile up as open PRs. | Open "test: x17 image" PRs 903 to 927 (10 of them); v21 from master broke the tether and trackpad | Claude (OTA thread) |
| 2 | Kernel pass 2 | Half done. Old mailbox IPC still lives beside v2; tick still polls housekeeping; no tickless idle, so the x17 wakes 1,000 times a second. | kernel/src 24,588 of 24,600 non-blank lines; `message_ring` 37 hits in 18 files, `ReplyCredits` still present; zero hits for TSC-deadline, x2APIC, scheduling contexts, deferred work | Claude on Fable |
| 3 | Desktop shell (Silk) | One giant file, so every UI thread conflicts and gate hashes break on any edit. | servers/silk-shell/src/main.rs 29,518 lines (46,789 in the server) | Claude on Fable |
| 4 | RTX 3070 | GSP boot code has never run on the x17; the card sits in D3cold. | #930 (on/off) open; GSP firmware on ESP merged | Claude (existing thread) |
| 5 | Audio | Moan crackles on the x17; built-in mics need the SOF DSP path. | Thread "Fix Moan scratchy audio" blocked; #858, #861, #862 open | Claude (existing threads) |
| 6 | Rights and security | No root, but Collar (the rights broker) is design only; SMAP still in audit mode steps. | Users and rights design; decisions 2 to 6 open | Claude on Fable + Codex Sol library |
| 7 | Proof over pins | Several kernel files still guarded by source-hash pins instead of models. | K6 left: interrupts, program\_workers, program\_records, init, syscalls, pd/create | Codex Sol |
| 8 | Proof we beat Linux | Head-to-head numbers are from 2026-11-10 and TCG; no standing scoreboard. | LIMITS\_AND\_PERFORMANCE plan; KVM lane exists since #414 | Gemini |
| 9 | Office and productivity apps | Codex's earlier app bins often failed to build for the SexOS target; 280 stacked PRs were landed in one go. | #820 still open; superseded PRs 793 to 818 open | Codex Astra |
| 10 | Creative apps | Moan, Splicy, Polyamour are big (176k, 273k, 181k Rust lines) and move fast in their own repos. | App repos at 2026-11-29 | Gemini |
| 11 | Driver robustness | Wi-Fi, Bluetooth, HID, UVC and TLS parsers take bytes from the air or USB; fuzzing covers only some. | fuzz/drivers exists, coverage unknown | Gemini |
| 12 | Repo and CI hygiene | 330 open PRs; last nightly full run failed; stray folders at repo root. | Nightly Rust CI 2026-11-29 17:48Z failed; root folders "Let's craft the content.docs", "Now produce the SEARCH" | Codex Sol |

Already owned and moving, so not re-planned here: Kaleidoscope speed and YouTube, Zebra and Bobbin, Vegavis, filesystem hardening items 3 to 7, Leeloo login, Intel display, cursor latency.

## Lanes

Each lane owns its folders outright for the week. Anything outside its own folders goes through a handoff note in docs/handoff/, not a direct edit.

| Lane | Owns (may edit) | Must not touch | Branches and worktrees |
| --- | --- | --- | --- |
| Claude kernel thread (Fable) | kernel/src, crates/sex-pdx ABI, kernel guardrail budget | apps/ | claude/project-thread-\* |
| Claude shell thread (Fable) | servers/silk-shell, servers/silkbar | kernel/src | claude/project-thread-\* |
| Claude hardware threads (Opus) | their existing servers and driver crates (sexgpu-nv, sexbell, sexacpi, sexdisplay, sexnet) | kernel/src except via the kernel thread | claude/project-thread-\* |
| Gemini (Neon) | tools/bench, scripts/*bench*, fuzz/drivers and fuzz/fuzz\_targets, xirtus/moan, xirtus/splicy, xirtus/polyamour, apps/moan\*, apps/splicy\*, apps/polyamour | kernel/src, servers/, silk-shell | gemini/\* in Sex/.worktrees/gemini-\* |
| Codex Sol | fuzz/models, tests/model\_\*.rs, scripts/tests, .github/workflows (nightly only), repo root clean-up, new crates/sex-collar | kernel/src, servers/, apps/ | codex/sol-\* in Sex/.worktrees/codex-sol-\* |
| Codex Astra | apps/assuit, apps/spreadeagle, apps/pdf (Vellum), apps/abacus, apps/calendar (Dreamroot), and their \*-core crates | kernel/src, servers/, crates/sex-app, crates/weft | codex/astra-\* in Sex/.worktrees/codex-astra-\* |

Shared files everyone may append to, never rewrite: docs/handoff/ledger/ (one new file per change), scripts/self\_wait\_pins.py (one line each), spec/abi\_inputs.sha256 (regenerate with scripts/update\_abi\_hashes.sh).

## Claude threads

Four new threads plus the ones already running. The kernel thread goes first because it frees the line budget everyone else is squeezed by.

| Slice | Model | What "done" means | Order |
| --- | --- | --- | --- |
| **C1. Finish kernel pass 2** (K1e, K2c/d, K4, then K3b) | Fable 5.2, effort high | Mailbox, ReplyCredits and syscalls 100/101/28/29 deleted (about 900 lines back); tick runs only queued work; TSC-deadline timer, x2APIC and tickless idle, x17 boot log shows `tsc_deadline=1 x2apic=1`; idle wakeups 10 a second or fewer; then scheduling contexts | One PR at a time, each proven on the x17 before merge |
| **C2. Split the Silk shell** | Fable 5.2 | main.rs broken into modules with no behaviour change, gate hashes re-pinned once; then the event loop waits on one v2 endpoint plus a bound notification (pass 2 R1) | Starts after test 55 lands; UI threads pause shell edits for that PR |
| **C3. Automatic x17 proof** | Opus 5.5 | After each OTA install, one tether command runs a checklist (boot log markers, Wi-Fi, trackpad, sound out, mic, NVMe, GPU state, Spindle, Loom) and writes pass/fail to logs; merges cite that report | Owned by the OTA thread, starts now |
| **C4. Collar rights service** | Fable 5.2 | Ring-3 Collar in the Core organ on v2 caps, Shell consent card, first rights (graft, power, network, disks), using Sol's library | After Andreas answers decisions 2 to 6 |
| C5. RTX 3070 GSP on the x17 | Opus 5.5 | `boot once nvidia` gives `[nvidia.gsp]` lines and a first compute run | Existing thread |
| C6. Clean audio and built-in mics | Opus 5.5 | Moan plays clean on the x17; SOF mics record (#858, #861, #862) | Existing threads |
| C7. PR clean-up after test 55 | Opus 5.5 | Test-image PRs 903 to 927 closed once 55 is the proven slot; #820 landed or closed | Coordinator |

Why Fable for C1, C2 and C4: they are long, single-owner refactors where the model must hold the whole kernel or shell in mind and a subtle mistake shows up days later as a race. Why not for the rest: driver and app work is short loops against real hardware, where speed and cost matter more than depth.

## Gemini (Neon) week list

Paste the block below into Gemini as its brief. The same text is in project files at plans/agents-week-2026-11-30/GEMINI\_NEON\_WEEK.md.

```text
# Gemini (Neon): week of 2026-11-30

Read first: docs/DESIGN_GUARDRAILS.md, docs/handoff/GEMINI_HANDOFF_2026_11_26.md.
Your lane: measurement, parser fuzzing, creative apps. Do NOT edit kernel/src, servers/, or servers/silk-shell.
Branches gemini/*, worktrees Sex/.worktrees/gemini-*. At most 3 open PRs at a time.
Each PR names the gate or test it proves, adds one ledger file docs/handoff/ledger/2026-12-DD-topic.md,
turns on auto-merge, and merges only on green. Long runs go to GitHub CI, not your Mac.
You build on an arm64 Mac: x86_64 cfg code is compiled out, so push and let CI run before calling it done.
Delete target/, images and worktrees on the Mac when each task is done.

1. SexOS vs Linux scoreboard (biggest item). Extend tools/bench and scripts/program_bench_gate.py
   so the KVM CI lane (-cpu host) measures, for SexOS and for the Ubuntu kernel in tools/bench/linux:
   syscall, IPC round trip (1 and 4 cores), file create/stat/read 4K at 1 and 4 cores,
   app launch to first frame, boot to desktop, loopback TCP throughput, idle wakeups per second.
   Medians of 3 (scripts/bench_median.py). Output one table into the job log and
   docs/perf/SCOREBOARD.md. No kernel changes; if a probe needs kernel help, write it up for Claude.
2. Network-facing parser fuzzing. fuzz/drivers already covers Wi-Fi RX, HID touch, UVC, NVMe, xHCI,
   and fuzz/fuzz_targets covers BT GATT, HTTP HPACK, mail and documents. Add cargo-fuzz targets for what
   is still uncovered and reachable from the network: sex-tls records and handshake, sex-dtls, sex-srtp,
   sex-rtp, sex-sdp, sex-ice (STUN), sex-wg (WireGuard), sex-ssh, sex-dav, Wi-Fi EAPOL/SAE in sex-wifi,
   BT HCI/L2CAP in sex-bt. Seed corpora in fuzz/seeds. Hook them into the nightly assurance job
   (.github/workflows/assurance.yml) with a time cap. Any crash found: fix it in the crate with a
   regression test, one PR per crate.
3. Moan (xirtus/moan): on the Mac build, polish Moan Studio's mixer and plugin browser to the
   macOS/KDE look rule (no text-only UI), and make every document action use Save/Save As/Open.
   Do not change the x17 audio path (Bell, apps/moan on SexOS): a Claude thread owns the crackle fix.
4. Splicy (xirtus/splicy): export speed. Profile WebM/H.264/AV1 export on the Mac, cut the worst
   hot spot, report before/after seconds for a 60 s 1080p clip.
5. Polyamour (work in apps/polyamour inside sexos; xirtus/polyamour is a mirror, open no PRs there):
   first read the last Polyamour ledgers (2026-11-29-polyamour-*.md); pick one gap from the
   Blender-parity list and finish it.
6. Friday: write docs/handoff/GEMINI_WEEK_2026_11_30_REPORT.md: what merged, scoreboard numbers,
   fuzz crashes found, what is left.
```

## Codex (Sol and Astra) week list

Paste the whole block into Codex; Sol takes its part, Astra its own. The same text is in project files at plans/agents-week-2026-11-30/CODEX\_SOL\_ASTRA\_WEEK.md.

```text
# Codex: week of 2026-11-30 (Sol = proof and hygiene, Astra = office apps)

Read first: docs/DESIGN_GUARDRAILS.md and docs/handoff/ledger/README.md.
Both: do NOT edit kernel/src or servers/. No stacked drafts deeper than 3. At most 4 open PRs per agent.
Every app or program PR must pass, locally, for the SexOS target, not only host tests:
  cargo check --locked --release -p <crate> --target x86_64-sex-std.json -Z build-std=std,panic_abort
Each PR names the test it proves, adds one ledger file docs/handoff/ledger/2026-12-DD-topic.md,
turns on auto-merge, and merges only on green. Do not workflow_dispatch CI per branch; let the PR run.
Self-wait pins: one tuple per line in scripts/self_wait_pins.py; on conflict take master's side and re-add yours.

## Sol (branches codex/sol-*, worktrees Sex/.worktrees/codex-sol-*)
1. Nightly CI: find why the scheduled full Rust CI run of 2026-11-29 17:48 UTC failed. Fix it if the
   cause is in scripts/ or tests/; if it is in kernel or a server, write the cause up in a ledger file
   and stop.
2. Kernel models (K6, zero kernel lines): add loom/proptest/Kani models in fuzz/models and tests/model_*.rs
   for kernel/src/program_workers.rs and program_records.rs, then interrupts.rs and pd/create.
   When a model covers a file's wait functions, drop that file's fn-v1 pin (see tests/model_scheduler_wait.rs
   for the pattern). If fuzz/models/build.rs rewrites stop matching, fix build.rs, never the kernel.
3. Repo root clean-up: remove the stray folders "Let's craft the content.docs", "Now produce the SEARCH",
   "Please provide the specific change you'd like to make to `docs" and move one-off root scripts
   (sexos_final_boss.sh, surgical_finality_v2.sh, boot_phase20.sh, verify_fix.sh, qemuX*.sh) into attic/
   only after grepping that nothing in Makefile, scripts/ or .github/ calls them.
4. Collar library: new crate crates/sex-collar (GPL-2.0-or-later OR MIT), host-tested, no service:
   rights enum (graft, update, power, network, disks, people, devices, clock, tether, diary),
   a Grant (one right, one target, one run, expiry), a doas-style rules-file parser for /system/collar/rules,
   and a diary log record format. No root, no uid 0, no sudo word. Claude wires it into a service later.
5. Close your own superseded PRs (793 to 818 range) only after #820 has merged; no comments.

## Astra (branches codex/astra-*, worktrees Sex/.worktrees/codex-astra-*)
1. Build check: add one CI step (needs.changes scope full, listed in build's needs) that runs the
   SexOS-target cargo check above for every app bin you own, so a bin that does not build is red on the PR.
   Tell Sol before you push it; Sol owns the nightly workflow and you share .github/workflows.
2. Assuit (writer): KDE/macOS-style GUI pass (menu bar, toolbar, styles panel), DOCX and ODT round-trip
   tests on 5 real documents in fixtures/.
3. Spreadeagle (sheets): formula coverage against the IronCalc function list; list and close the top 20
   missing functions; charts keep their type on ODS save.
4. Vellum (PDF, apps/pdf): page render time under 50 ms for a 20-page text PDF at 1080p; text selection and
   annotation save.
5. Abacus (apps/abacus) and Dreamroot (apps/calendar, program /bin/date): each app's own colour,
   KDE default keys, Save/Save As/Open through Loom where they hold documents.
6. Friday: docs/handoff/CODEX_WEEK_2026_11_30_REPORT.md for both agents.
Valentine mail waits for the Leeloo keychain API; do not start it this week.
```

## Rules every agent follows this week

1. **x17 prove-before-merge.** Anything that changes what the x17 runs merges only after the OTA thread has installed it over the tether and the C3 checklist passes. Test version numbers come from the OTA thread.
2. **Zero kernel lines outside C1.** The kernel has 12 lines of budget left. Only the kernel thread edits kernel/src until K1e frees room.
3. **Shell freeze for the split.** While the C2 split PR is open, other threads send shell changes as handoff notes, not edits.
4. **Long runs on GitHub CI.** Full builds, QEMU gates and suites run in CI, not in the cloud container or on the Mac.
5. **One ledger file per change** in docs/handoff/ledger/, never appended to an old one.
6. **Few open PRs.** Gemini 3, each Codex agent 4, no stacks deeper than 3; every PR names the gate it proves.
7. **Mac stays clean.** Delete target/, images and worktrees when a task ends; everything lives under /Users/xmacbookm5/Projects/Sex/.
8. **Words in the UI:** graft, prune, hotswap, Reboot; our own app names only.

## Open questions for Andreas

- [ ] OK to run C1 (kernel pass 2), C2 (shell split) and C4 (Collar) on Fable 5.2? It uses the plan roughly twice as fast per token as Opus 5.5.
- [ ] Collar decisions 2 to 6 from the users-and-rights design (Keyholder can't read others' homes, grant lasts one task, passkey first, no sudo word, names). C4 starts once these are answered.
- [ ] May #820 (Codex's combined app landing, open since 2026-11-25) merge or be closed, so the 280 superseded Codex PRs can go?
- [ ] Does Gemini still run on your Mac this week, and do Sol and Astra have their own worktrees there, or should they work from GitHub only?
