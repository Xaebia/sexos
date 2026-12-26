# Organza desktop: no recording while the link is down

x17 A/B, Doom at 854x515 for 60 s on the same source and driver (1c8b2d998):
- neither Organza feature: ~325-331 fps after the title
- organza-service only: 328-333
- organza-desktop only (the link never answers): 301-310
- both: 264-306

So Display's side cost the most, even when no frame reached the RTX: it recorded every program row, called PD53, got a refusal, and then copied the runs back one volatile pixel at a time.

Changes (servers/sexdisplay/src/organza_out.rs):
- `begin` records nothing while the link is paused or absent, so text_run copies at once as without Organza.
- A refusal of u64::MAX (a GPU service built without Organza) pauses the link like a missing answer, and Display no longer asks every frame.
- The CPU fallback copy uses plain reads, so it vectorizes.

Not yet addressed: with the link up, Display still waits for PD53 on frames that carry other windows' runs.
