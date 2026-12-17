# Restore #1195's CI gate commit that the squash left out

Date: 2026-12-13
Files: .github/workflows/ci.yml, scripts/program_web_session_gate.py

#1195 (Kaleidoscope at the x17 versions) merged at 09:09Z on 2026-12-12 without its last
commit 9e57f757 "CI: Kaleidoscope gates for the x17 browser" (pushed 04:04:03Z, the PR
was enqueued 04:04:07Z from the head before it). Master then failed two gates in every
merge-group run, so nothing merged after f4188c5c9:
- Boot and runtime gates: program_start_gate with spreadeagle,kaleidoscope,assuit on one
  disk: "programs need 63 MiB; the store holds 63 MiB" (the x17 Kaleidoscope is bigger).
- Browser gates: program_web_session_gate waited for a console line the x17 browser no
  longer logs once a private tab exists: "session over its time bound".
This cherry-picks 9e57f757 unchanged: two disks for the big-programs start gate, and the
session gate waits on [web.loaded] and checks no private content reached the log.
