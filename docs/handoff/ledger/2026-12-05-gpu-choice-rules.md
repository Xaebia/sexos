# 2026-12-05 Hybrid graphics H2: GPU choice rules

Plan: https://claude.ai/artifact/Wy8CYsHLHGbKHqNrJvJEKz (stage H2).

`sex_pdx::gpu_choice::choose(app default, Settings choice, launch flag, facts)`: flag
beats Settings beats the app's catalog default; `Auto` at a stronger level defers.
Ordinary apps stay on the integrated GPU. Catalog `gpu = "rtx"` / `"rtx-exclusive"`
(Sexport games, Zebra/Vegavis, Polyamour render, Crossdress GPU VMs) get the discrete GPU on
mains; on battery an app left on Automatic stays integrated, an explicit High performance
choice still wakes the discrete GPU. No discrete GPU, or another program holds it
exclusively: integrated, with the reason. Host tests: `cargo test -p sex-pdx --test gpu_choice`.

Not wired yet: catalog field, Settings pane, launcher flag, NVK device order and holds.
