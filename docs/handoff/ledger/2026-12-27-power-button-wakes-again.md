# The power button wakes a sleeping desktop again

Since #1675 the power button did nothing after Sleep from the launcher, so with the lid open the
machine stayed dark. The interrupt handler handed every press during sleep to `sleep_commit`'s wait
loop, but the desktop's own Sleep (`CTL_SLEEP`) never enters that loop, so nobody took the press.
`WAKE_MASK` is now 0 unless `sleep_commit` is waiting, and a press goes to the desktop then, as before.
A `sleep_commit` caller that passes a wake mask of 0 also sends the press to the desktop now; before, it was dropped.

The kernel also tells only one read about a press, and the Shell read the power state in three places
(the tray battery and each launcher row too), which dropped a press that came while the launcher was
drawn. All of them now go through `power_now`, which keeps the press for the next poll.

Proof: `scripts/laptop_power_gate.py` sleeps from the launcher and wakes with the power button. On an
image of master the press was lost for 60 s; with this kernel the desktop, the drive and a file read
came back. No kernel lines added.
