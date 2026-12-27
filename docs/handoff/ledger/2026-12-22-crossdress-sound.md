# Crossdress: Windows games have sound (megawave 6 lane P12)

Date: 2026-12-22. Issue #1557, lane P12.

## What changed

The cell's own WINMM.dll (`crates/sex-crossdress-vk/guest/win/winmm.c`) has one wave
output device: `waveOutGetNumDevs`, `waveOutGetDevCapsW`, `waveOutOpen` (PCM 8, 16 and
32 bit and 32-bit float, one or two channels, 4 to 192 kHz; callback function, event
or none), `waveOutPrepareHeader`, `waveOutUnprepareHeader`, `waveOutWrite`,
`waveOutReset`, `waveOutPause`, `waveOutRestart`, `waveOutClose`, `waveOutGetID`,
`waveOutSetVolume`, `waveOutGetVolume`.

A thread of the DLL plays the queue: each buffer becomes 16-bit stereo frames and goes
to the host (host call 30, op 5: frames, count, rate; the answer is how many were
taken). When a buffer is through, the program gets `WOM_DONE`. `crossdress-vk` writes
the frames into the program's sound ring (`sex_app::sound::Sound`, the ring's rate set
to the program's), so the ring sets the pace; without a ring the frames are dropped at
the pace they would play. Line: `[crossdress.vk.sound] ring=1 rate=22050`.

SDL2 and OpenAL fall back to this device: WASAPI needs COM objects the cell does not
have and DirectSound is a failing stub.

Not done: volume (accepted, not applied), recording, MIDI music, more than one open
device. A buffer counts as played when the ring took it, so `WOM_DONE` comes earlier
than on Windows by what the ring holds.

## Numbers (test host; the test takes frames at a sound card's pace and counts them)

DevilutionX, 150 s: opens the device at 22,050 Hz and plays 659,456 frames (its intro
video's sound), 80 frames presented, 0 refused Vulkan calls.

## Checks

- `cargo test --locked -p sex-crossdress -p sex-crossdress-vk`: all pass.
- `scripts/drag_host_gate.sh`: PASS. `apps/crossdress-vk/build.sh`: builds.

## x17

Not run yet: whether Bell plays the ring of this program is the open question there.
