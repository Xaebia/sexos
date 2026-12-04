# LG R535 two-surface ownership draft

The verified x17 LG R535 v4 capture starts with a 3840×2160 C67E window at
`SET_OFFSET=0x22000` and later sets 1920×1080 at `SET_OFFSET=0x42000`.
These offsets are in 256-byte units, giving GPU-local origins `0x2200000`
and `0x4200000`. The first visible-footprint size is `0x1fa4000` bytes;
the second is `0x7e9000`. Rounded up to SexOS's 64 KiB allocation boundary,
their owned extents are `0x2200000..0x41b0000` and
`0x4200000..0x49f0000`, with a disjoint `0x50000` gap.

`DisplayVram::reserve_lg_oracle_two_scanouts` is an explicit opt-in host
allocator path. It validates both exact ranges against the same eligible
R535 host FB region, the firmware ceiling, a complete caller-supplied live
inventory, and every service-owned reservation. It commits both at once or
neither. The existing one-surface allocator does not call it. The 4K surface
can be staged separately before channel binding, and neither extent is
released by dropping the returned layout receipt.

This branch supplies ownership only. It does not install the 4K RAMHT image
context, encode the initial 4K window packet, or switch C67E to the 1080p
surface. Those require a separate source-matched display commit and the same
GPU epoch lifetime checks. No command from this branch has run on the x17.

Source: [verified LG v4 display map](https://github.com/xirtus/sexos/blob/6dde264/docs/handoff/data/x17_r535_ventoy_hdmi/analysis/v4_display_map.json).
