# Proof builds (profiles matrix): time limit 120 -> 180 minutes

`Proof builds (${{ matrix.gate }})` builds a full profile image and runs its gate.
On 2026-12-27, merge-queue run 52079126920 (PR #1955) had two matrix gates
cancelled at the 120-minute cap under runner contention:

- `Proof builds (app-resource)`: 08:15:52Z -> 10:16:07Z
- `Proof builds (drivers)`: 08:18:51Z -> 10:19:05Z

Raising `timeout-minutes` from 120 to 180 keeps the matrix gates below the
210-minute cap of `image`/`wild-linker`/`recording` and well below the
360-minute merge-queue check limit.
