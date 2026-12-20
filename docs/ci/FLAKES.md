# CI flake ledger

A green run should mean green the first time. A **flake** is a gate that fails and then
passes on a re-run of the same commit, or fails on a PR whose diff cannot touch it.

## Rules

1. **Every re-run gets a line.** Before (or right after) re-running a failed job, add or
   update its row below: gate, failed step, what the log says, run link. Find candidates
   with `python3 scripts/ci/flakes.py [HOURS]` (both pools, flakes first).
2. **Twice means an owner.** A gate that flakes twice gets an owner in the table: the
   thread that owns the code it tests, or the CI thread when the cause is in the harness.
3. **Fix the cause, not the timeout.** Raising a timeout or adding a retry is a fix only
   when the log shows the work finished late and the time limit itself was wrong. A gate
   that has to retry says so in its log (`[gate.<name>.retype]` and similar) so the
   retry rate stays visible.
4. **Closed rows stay** for a week with the PR that fixed them, then move to the
   history section as one line.

## Open and recently fixed (2026-12-02 to 2026-12-05, both pools)

| Gate (job :: step) | Seen | What the log shows | Cause | State / owner |
| --- | --- | --- | --- | --- |
| Browser gates :: MV3 extension | 4 (3 passed on re-run) | Page opened as a DuckDuckGo search of `http:/10.0.2.2...`; then `page saw data-recoloured` timed out | One typed key lost on its way into the omnibox (`//` became `/`). Likely the PS/2 poller reordering a release behind the next press: see "Lost keys" below | Gate now waits until the omnibox holds the URL (it can trail the keys by seconds; `[web.suggest] typed=`), types it once more if a key is missing, and logs `[gate.extensions.retype]` (L03 PR). Guest cause: open, CI thread |
| Programs :: Signed packages, first-run grant (chello) | 2 | `FAIL select times out` | chello timed `select` with `gettimeofday`; the wall clock steps when the network sets civil time | Fixed: times it on `CLOCK_MONOTONIC`, prints the values when it fails (L03 PR) |
| Productivity :: Batik PSD export | 1 | Export click landed at y=3, PSD never exported | `control()` read the log while `[batik.control] ... y=192` was half written and clicked y=1 | Fixed: control and canvas lines must end in a newline (L03 PR). The same pattern (`findall(...(\d+)', text())[-1]`) is in about 45 other gates: fix when one flakes |
| Lossless encoder :: Kaleidoscope MediaRecorder pieces | 2 | `pieces 3` for a 6.6 s recording | A pass that came more than a slice late put several slices in one piece; the gate counted passes | Fixed: recorder logs `[web.recorder.piece.late] slices=N`, gate counts slices (L03 PR) |
| Browser gates :: Shields, address-bar page | 1 | No tracker reached the server, but blocked count was not 4 | Counted `[web.shields.blocked]` the moment the page's own script ran; the last refusal can log after it | Fixed: waits up to 60 s for the four receipts (L03 PR) |
| Browser media :: MSE seek picture count | 1 | `93 pictures around the seek` | Fixed window did not follow where the seek started | Fixed earlier on master (window from `seek from`) |
| Crossdress Linux L1 | 4 | Child line printed, then no `userspace ok`; VM stopped (`reason=halted`, guest log ends `reboot: System halted`) | The test init's last line sat in the guest tty's send queue (sent on THR-empty interrupts) when `reboot()` halted the CPU; printk lines are synchronous | Fixed: init drains the tty (`TCSBRK` 1) before `reboot()` (ledger 2026-12-13-crossdress-init-tcdrain) |
| Programs :: Live autofill two-app consent | 3 (2 passed on re-run) | `chastity-probe` never started in 300 s; vault then idle-locked | `run chastity-probe` typed into Spindle did not run: likely the same lost-key class | Open. Owner: CI thread (lost keys) |
| Programs :: Moan waveform reopen | 1 | Spindle never received `r` | Lost key | Open (lost keys) |
| Phone link :: Hookup second launch | 2 (same PR, both attempts) | `[hookup.ready]` logged but no `[hookup.listening]`/`announced`: the app never drained its first events | App stuck between `ready` and its first event drain (window creation) on its second launch | Open. Owner: Hookup |
| Disks :: Intel RAID 0 read only | 2 (both passed on re-run) | `[shell.app.registered.reply] target=15 ... committed=1` timed out | Not read yet | Open |
| Proof builds (app-resource) | 3 | `view was not committed` / `incomplete name intents` | Not read yet; may be real on those branches | Open |
| Disks :: laptop battery/lid/power (ACPI) | 1 | `shell.power.request op=off ok=1` timed out | Not read yet | Watch |
| Desktop shell :: Settings last across a restart | 1 | `settings.set key=11 value=23` timed out | Not read yet | Watch |
| Programs :: SDL2 program | 1 | `[sdltest] fullscreen` timed out | Not read yet | Watch |
| Memory :: heap twice the RAM at 12 GiB (nightly) | master | timed out | See scheduled-CI notes | Kernel thread |

## Lost keys

Three gates lost a typed key in December (omnibox `//`, Spindle `run ...`, Spindle `r`).
QMP `send-key` holds each key 40-80 ms and QEMU queues the next key behind the release, so
the host side sends them in order.

Likely cause (2026-12-06, not yet seen in a log): the kernel's stuck-byte poller
(`keyboard::take_pending`, called when sexinput finds the input ring empty) reads port
0x60 itself once a byte has waited 30 ms for IRQ1, and handed that byte straight back to
sexinput. IRQ1 is taken on another core. When IRQ1 came late (a core with interrupts off
for 30 ms, easy under nested KVM with serial logging), IRQ1 could read byte A and the
poller the next byte B, and B reached sexinput before IRQ1 queued A. For `//` that is
press, press, release, release: Shell takes the second press as the keyboard's own
repeat of the held key (`key_repeat.rs`) and drops it. Fix: IRQ1 and the poller read the
port and queue the byte under one lock, and the poller's byte goes through the ring too.

Second cause (2026-12-06, from the x17): `lock::input` ate the first input event after
the screen dimmed or blanked, keys included. Over Tether `keys ctrl+n` at a dim screen
lost the Ctrl press and typed `n`; `alt+space` lost Alt. A gate that waits long enough
for the dim and then types (`r` in Moan, `run chastity-probe`) loses its first key the
same way. Now waking eats only pointer events and a non-modifier key typed at a blank
screen; modifiers, releases and any key at a merely dim screen go through.

Evidence to watch: the extension gate's retype now prints `[gate.extensions.lost_key]`
counts of `[kernel.ps2.polled]`, `[ps2.input_ring.drop]`, `[sexinput.key.uncertain]`,
`[sexinput.key.rejected]` and `[shell.app.input.full]` into the job log. A lost key with
`polled` 0 means this was not it: look at Shell next (raise `[silk-shell.hid.recv]`'s
budget for the typing window).

## History

- 2026-11-19 chello spawn timeout / `app.exit.notice` storm: flaky-CI thread.
- 2026-11-17 keyboard-proof "missing park→expiry→return join": fixed in #385.
- 2026-11-17 Limine "Booting automatically in 1" pre-kernel hang: fixed (limine-countdown).
