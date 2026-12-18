# Calls: sound and pictures line up (megawave 6 P7, slice 1)

Kaleidoscope's WebRTC sender stamped pictures with `elapsed_90kHz ^ SSRC`. XOR
with a constant is not an offset: timestamps jumped backwards and forwards by
up to the SSRC's low bits, and the Sender Reports used a third line
(`now * 90`), so no receiver (Chrome, Meet, Jitsi, or us) could tie pictures to
sound. Sound reports left out the samples waiting to fill a packet.

- `sex-rtc`: pictures are stamped `SSRC + elapsed 90 kHz ticks` (wrapping);
  reports use the same line; sound reports add the samples still buffered.
  Received Sender Reports are kept per track (`Transceiver::remote_sr`).
- `sex-rtc::lipsync`: RTP time to sender time (RFC 3550 6.4.1), and a lip-sync
  clock that holds a picture until the sound captured with it plays (at most
  500 ms), with skew figures against ITU-R BT.1359 (sound up to 45 ms early or
  125 ms late goes unnoticed).
- Kaleidoscope (`apps/web/src/rtc.rs`): remote pictures wait encoded until due,
  then decode in order; the jitter buffer names the packet it played. Every
  10 s: `[web.call] key=.. fps=.. skew_p95_ms=.. sync=ok|off|unmeasured` and
  `[web.call.sound] .. played=.. concealed=.. jitter_ms=..`.
- `about:meet#auto+screen` starts the loopback call by itself and sends a
  screen share as a second track (as Meet and Jitsi do), for x17 checks.

Named guess: the speaker ring's own latency is not counted (small next to the
jitter buffer). Host proof: `cargo test -p sex-rtc` (the loopback test fails
with the old XOR: lag -4712..1889 ms) and `cargo test -p sex-webaudio`.
