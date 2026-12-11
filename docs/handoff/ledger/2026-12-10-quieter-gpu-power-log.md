# Quieter GPU power logging, busy release retried a minute later (x17-proven image 379+)

- `[sexacpi.gpu.fw]` firmware dumps (two lines each, four per power cycle) are logged only
  when a phase reads differently from its last log. main-entry-run1 (image 379) lost the
  second wake's driver lines out of the log ring to them.
- A release answered busy (HDMI lit, not yet reported as a Displays use) is asked again
  after `KEPT_RETRY_MS` (60 s) instead of every idle window (10 s); power stays on.
