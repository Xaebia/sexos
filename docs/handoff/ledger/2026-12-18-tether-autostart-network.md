# Tether autostart asks for the network

Spindle opens the Tether app at boot (PR 1173) with `OP_RUN` and a zero third word, so the
app ran without `+net` and sexnet refused every dial to the Mac's tether-bridge
(`[tether.autoconnect] event=poll_err err=NotAllowed`, x17 v472 and v473). Programs over
16 MiB and the self-build kit go only through the bridge, so none were written.
Spindle now passes `program_store::RUN_NETWORK`. Proven by hand on the x17 (v473):
`run +net tether` connected at once (`Host Hello received`, `event=live`).
