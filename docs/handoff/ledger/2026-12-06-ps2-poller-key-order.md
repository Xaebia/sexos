# PS/2 keys keep their order when the stuck-byte poller runs (2026-12-06)

Mega wave lane L03 (lost typed keys in CI). `keyboard::take_pending` (the poller for a
byte IRQ1 never took, added for the x17's first boot) read port 0x60 and returned the
byte straight to sexinput, while IRQ1, on another core, read the byte before it and had
not yet queued it. The later byte overtook the earlier one; a release behind the next
press of the same key made Shell drop that press as a hardware repeat (`//` -> `/`).

Now IRQ1 (`keyboard::read_scancode(queue)`) and the poller read the port and push into
`INPUT_RING` under one lock (`keyboard::PORT`), and the poller's byte reaches sexinput
through the ring. `[kernel.ps2.polled]` gains `queued=`. The MV3 extension gate prints
`[gate.extensions.lost_key]` input counters when it has to retype. x17-facing (built-in
keyboard is PS/2): goes on an x17 train before it merges.

Also `servers/silk-shell/src/lock.rs`: the event that wakes a dim or blank screen was
eaten, keys included, so Tether's `keys ctrl+n` after the dim typed `n` (x17 377) and
`alt+space` lost Alt. Waking now eats only pointer events and a non-modifier key at a
blank screen.
