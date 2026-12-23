# NVK service: free the golden GR client before a live release

x17 v608 (master + nvk-program-service, dormant NVIDIA entry): `gpu nvidia off` after
`gpu nvidia on` failed with `[nvidia.release] stopped reason=Gsp("timed out waiting for an RPC reply")`,
although the lane teardown had logged `phase=lane_teardown ... freed=object,peers,channel,vas,root`.
The golden GR channel (`GOLDEN_CHANNEL` 0xf1f0_0000 under `rm_tree::FRESH_CLIENT`, plus its
C797 object and VAS) was never freed. `close_for_release` now stops that channel and frees the
FRESH_CLIENT root, logging `[nvidia.nvk.program] phase=release_golden ...`.

GUESS (not yet proven): GSP-RM leaves the unload RPC unanswered while a client still holds a
GR channel. Proof: x17 on/off cycles with the NVK service on.
