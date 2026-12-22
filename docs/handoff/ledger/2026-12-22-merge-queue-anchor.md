# Merge queue: the 4th entry also runs every gate, so the front can land early

- On 2026-12-22 nothing landed on master from 04:45Z until evening. Only the two deepest
  merge-queue entries ran gates; the 1670 group and then the 1324 group failed (WebRTC sound
  gate from #1587), and the six entries ahead of them, which were all fine, waited the whole time.
- scripts/ci/merge_group_wait.sh: the entry at queue position MQ_ANCHOR (default 4; 0 turns it
  off) now runs every gate too. When its `build` passes, the entries ahead mirror it (existing
  rule) and entries 1-4 merge while the deeper groups are still testing.
- Cost: one more full gate set per queue cycle (about 30 runner jobs). Xaebia + surculus have
  80 runners.
- Checked by simulating six queue refs in a local bare repo with a stubbed `gh`: entry 3 waits,
  entry 4 runs as the anchor, entry 5 runs as one of the two deepest.
