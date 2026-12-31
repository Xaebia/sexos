# Prism: video controls that can be seen, and a name for pages that ask without end (2026-12-31)

From the x17 run of 2026-12-24 (image v641, `/mnt/project-files/x17-logs/v641/`).

**Video controls.** A finished video could not be started again by hand. The engine's own
controls were there, but WebKit's portable theme reads the button pictures from GLib resources
or a Windows bundle and returns nothing anywhere else, so every button was empty.
`ports/webkit/sexos_port.py` now writes the pictures of
`Modules/modern-media-controls/images/adwaita` into the engine
(`platform/sexos/MediaControlIconsSexOS.cpp`) and gives the theme an `OS(SEXOS)` branch that
serves them. `webshot` has a new told-only step: a paused `<video controls>`, how much light
ink its bar has, and whether a click at the bottom left reaches the host
(`[webshot] controls title=... light=N clicked_at=X`). It is not judged yet: read the first
run, then make it a pass or fail line.

**Pages that ask without end.** `https://www.w3schools.com/html/html5_video.asp` went from 54
to 2,209 requests in minutes behind a consent dialog. The log only had totals. Prism now writes
`[prism.net.busy] asked=N failed=M most: 37x https://... | ...` every 250 requests (addresses
without their query), so the next run names what repeats. No behaviour changed; the cause is
still unknown.
