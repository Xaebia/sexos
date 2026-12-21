# moonshot-pd-fusion — host tools (no production code)

Moonshot #11 · baseline `73acfafcb6a5dd554e1c59cd64e7dfa9647b241b` · branch `moonshot/pd-fusion`

Everything here is a host-side analysis / model. No production file is changed and
nothing was built or booted for this branch. The report is
`sexwork/moonshots/pd-fusion/RESULT.md` in the main checkout.

| file | what it does |
|---|---|
| `survey.py` | parses `crates/sex-pdx/src/boot_routes.rs` (48 routes), censuses `pdx_call*(SLOT_X, …)` source sites in `servers/` + `apps/` (502), and distils the four recorded x17 boot logs (budgeted evidence, not a census) |
| `evidence-logs-2026-12-18_19.json` | the distilled snapshot: per-log observed edge set, defer/by-caller counts, 0x4B counts, history bytes, gate ping ticks, display counters |
| `history_fusion_model.py` | host model of the smallest fusion probe: spindle→sexfiles 0x4B history LOAD, boundary transport (oracle) vs fused direct call, plus a fault / revocation / bit-flip falsifier |
| `crosscheck_wire.py` | compiles the **real** `crates/sex-pdx/src/spindle_history.rs` with `rustc` and checks the Python wire-codec port against it (13 probes) |
| `test_survey.py`, `test_history_fusion_model.py` | 23 `unittest` tests |

```sh
cd <worktree>
python3 -m unittest discover -s tools/moonshot-pd-fusion -p 'test_*.py' -v   # 23 tests
python3 tools/moonshot-pd-fusion/survey.py
python3 tools/moonshot-pd-fusion/history_fusion_model.py
python3 tools/moonshot-pd-fusion/crosscheck_wire.py
```

With the x17 logs (main checkout; paths from the worktree):

```sh
python3 tools/moonshot-pd-fusion/survey.py \
  --log ../../sexwork/x17-logs-tmp/v525-boot.log \
  --log ../../sexwork/x17-logs-out/v530-rtx.log \
  --log ../../sexwork/x17-logs-out/v531-organza12.log \
  --log ../../sexwork/x17-logs-out/v533-boot.log
```

Key numbers (asserted by the tests):

* routes: 48 definitions (12/23/7/3/3 arrays), 20 OPT, 13 needs, 1 ring, 44 distinct
  caller→target pairs; 41 distinct edges in the v525/v533 boots, 43 with the GPU in
  v530/v531.
* call surface: 502 direct `pdx_call*` sites; sexdisplay 223, sexfiles 58, silk-shell
  51; top pair silk-shell→sexdisplay 206.
* spindle→sexfiles history load: `history_bytes=3085`, `entries=22` in all four logs
  ⇒ `1 OPEN_LOAD + 1 STAT + ceil(3085/4) READ + 1 CLOSE = 775` synchronous round trips.
  Logs confirm `seq=1..52` sampled 0x4B calls in order and 424/423/415/558 deferred
  0x4B requests from caller 12 (unbudgeted `sexfiles.defer.stash` lines).
* the model runs the same 775-call load over both transports with an identical
  transcript; a one-bit flipped reply is caught; a revoked route and a handler fault
  show the two things a fusion must keep proving (authority, containment).
