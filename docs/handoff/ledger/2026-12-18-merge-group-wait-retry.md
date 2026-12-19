# Merge-queue waiter survives a failed git ls-remote

During GitHub's network trouble on 2026-12-18 (~19:55-21:30Z) the waiter of 1542's
group died with exit 128 after an hour of waiting: `git ls-remote` failed once under
`set -e`. scripts/ci/merge_group_wait.sh now logs the failure and tries again at the
next poll, so a blip no longer marks a queue entry failed.
