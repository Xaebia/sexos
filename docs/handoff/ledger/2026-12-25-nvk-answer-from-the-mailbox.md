# A GPU call finds its answer in the program's mailbox

Date: 2026-12-25

## What happened

Fernbank on the x17 (v653, v654) stood still for 4.00 to 4.12 s, one to three times in
1,200 frames, in different steps of a frame, while nearly every core was idle.

## Cause

4,000 ms is `CALL_TIMEOUT_MS`, the limit of a call to the NVK service. A program's tasks
share one inbox. A task that is handed another's answer puts it in the sex_app mailbox
(the window's event check and file requests do that, and `is_answer` names the GPU
service). `sexos_nvk_platform_call` never looked there, so it waited out its limit. The
kick's result is not used and the work had run, so nothing else showed it.

Read from the code; the x17 run decides.

## Change

`sexos_nvk_platform_call` looks in the mailbox first, then in the inbox. Answers left
from an earlier call that ran out are dropped before a new call (calls are serialized).
A call that still runs out logs `[nvk.call] no answer op=...`.

## Checks

Builds in Fernbank. x17: pending.
