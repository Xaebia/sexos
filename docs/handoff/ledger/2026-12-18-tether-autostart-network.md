# Tether autostart asks for the network

Spindle opens the Tether app at boot (PR 1173) with `OP_RUN` and a zero third word, so the
app ran without `+net` and sexnet refused every dial to the Mac's tether-bridge
(`[tether.autoconnect] event=poll_err err=NotAllowed`, x17 v472 and v473). Programs over
16 MiB and the self-build kit go only through the bridge, so none were written.
Spindle now passes `program_store::RUN_NETWORK`. Proven by hand on the x17 (v473):
`run +net tether` connected at once (`Host Hello received`, `event=live`).

## Self-build kit through the bridge
`tools/x17/x17_auto.py` takes a kit request `{"run": RUN, "kit": true}`: it downloads that CI
run's `x17-selfbuild-kit` artifact (PR 1516) and writes rustc, cargo, clang, wild and sexbuild
to /bin and stage.tar to /data/sexbuild/ through the bridge's `fs_write`, like
tools/x17_release.py does for large programs. No new listener on the Mac.
