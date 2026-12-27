## Desktop close check: a half-written view is looked at again (2026-12-25)

- "App resource retirement and normal desktop close" ended with "incomplete name intents" in the queue run
  of 1863. The check read the log between Linen's `[linen.list.text]` line and its `[linen.list.label]`
  lines; the saved log has all of them.
- `verify_pixels` already returns that as an error to look again; the selection check beside it raised it.
  The selection is now compared once the pixels pass, on the same log text. Passing still needs both.
