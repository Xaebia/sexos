# A program's heap lock sleeps instead of spinning

All tasks of a program share one heap (`crates/sex-app/src/heap.rs`). A task that
found it taken used to spin until it was free. With more busy tasks than cores
that can keep the holder from running. Now it looks 100 times (GUESS: about one
allocation) and then sleeps on the lock's word with the wait and wake calls that
programs already have. No new call and no ABI change.

Seen on the x17 with Fernbank: versions 21 and 24 did not end within 5 s of
Close, so Shell took their pages, and their threads were found spinning on this
lock. Version 25 and later carry this change and end in 0.7 to 1.2 s.
Frame times did not change: the lock is rarely contended while playing.
