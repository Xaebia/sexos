# RTX: an unanswered firmware request says why

Date: 2026-12-26

From the review of Gemini's PR 1928 (four modules ported from the MIT licensed nvdriver).

## In the driver now

- **Why a request got no answer.** After a timeout the queue indices say whether the
  firmware never read the request, read it and stayed silent, or left a message half
  written. The `[nvidia.release]` stop line ends with `why=`, and a lane that cannot be
  torn down logs `phase=last_unanswered`.
- **A card that is gone** (all registers read as ones) ends the wait within 10 ms instead
  of 2 s.
- **Whole error text.** The firmware's text was cut at 120 bytes, which lost the kind of
  access at the end of a page fault's text. `phase=lane_xid` is now `xid= chid= text=`.
- **Exception 139 is no fault.** In 535.113.01 it only says that the notices before it were
  handled. Taken for a fault that names no lane, it would have stopped every program. It has
  not been seen on the x17.

## Not taken, and why

- Spin then sleep while waiting: nvdriver slept in steps of about 30 us. Our wait polls
  every 10 us, so there is no rounding to win back.
- The copy engine clearing: the washing lane already clears freed memory in the background.
  In the x17 logs the last batch of each clear took 0 to 5 ms and no allocation waited.
- Answering `FB_GET_INFO` on the CPU: nothing in the driver sends it.
- `XID_FAST_PATH = 141` is 580's number. 535's is 139 (`nverror.h`).
- Its `GPU_GET_RECOVERY_ACTION` control (0x2080_01b2) is another command in 535:
  `INTERNAL_CONF_COMPUTE_ENCRYPTION_CONTROL` (`ctrl2080internal.h`). It must not be sent there.

## Checked

Host tests of `sex-gpu-nv`, with a simulated firmware that ignores a request, stays silent,
or belongs to a card that is gone. The timeout paths themselves cannot be caused safely on
the x17; the error text can, with a program that faults.
