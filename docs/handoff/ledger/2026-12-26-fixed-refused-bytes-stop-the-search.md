# The layout search stops on refused bytes no layout can move

Queue run 51943996391 (group of PR 1842) failed with "stdhello holds a refused
instruction at every layout tried" after 512 relinks, about 17 minutes. The log kept
only the last hit's address, so the cause could not be read from it, and the same commit
builds clean in the cloud container (also under the runner's paths).

A program of stdhello's size (0.7 MiB of code) meets a chance displacement about once in
twenty layouts. 512 misses in a row therefore mean bytes the layout does not move: the
end of one instruction and the start of the next (`rol $0xf,%ebx` then `add %ebp,%edi`
is `c1 c3 0f 01 ef`), or a constant. This is a reading of the numbers, not of the
binary, which is gone.

## What changed

- Every hit line now shows the bytes around the hit, the refused ones in brackets
  (`scripts/key_bytes.py`, `tools/sexbuild` `KeyHit::near`).
- Both builders stop when the same bytes are refused at 8 layouts in a row and say so:
  "holds the same refused bytes at 8 layouts in a row (...): this is fixed code, not a
  displacement, and no layout moves it" (`FixedHits` in `tools/sexbuild/src/driver.rs`,
  the search loop in `scripts/sexos_build_trace.sh`). The scan itself is as strict as
  before.

## Not done

The fixed case is not cured: it needs the bytes from the next failure to say which
function makes them and how to make the compiler emit something else there.
