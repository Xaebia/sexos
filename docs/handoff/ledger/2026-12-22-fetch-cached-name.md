# A second `fetch` of the same host said "name not found"

- Seen on the x17 (v607, v608): the first lookup of a name works, every later one within
  its cache time fails. 160 of 160 repeated `fetch` commands failed on v607.
- Cause: sexnet answers a name in its DNS cache at once (OK + address) and keeps no
  question open. Spindle's `fetch` and `tether NAME`, and Kaleidoscope's page loader, took
  that answer for "asked" and then asked for the pending answer, which sexnet answers
  NO_NAME. PR 1537 fixed the same mistake in sex-app; these three have their own loops.
- Fix: an OK answer to the question itself is the address. No ABI change.
