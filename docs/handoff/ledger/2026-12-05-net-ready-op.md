# sexnet READY: many flows' readiness in one call; SEND takes the whole region (2026-12-05, lane L06)

- `sex_pdx::web::READY` (kind 24): the region holds up to 255 of the caller's flow
  numbers; sexnet writes one byte of `READY_*` bits per flow (readable, writable, hup,
  opening, unknown for TLS flows) and answers how many are ready. ABI addition, no
  change to existing kinds; an older sexnet answers FAILED/INVALID and sex-std then asks
  each socket as before (remembered per program).
- sex-net: `open_flow_ready`, `open_udp_ready` (smoltcp `can_recv`/`can_send`, no side effect).
- sex-app: `net::direct::ready`, `Socket::flow`.
- sex-std `sys_poll`: one READY call for all sockets of a poll round (two or more), then
  only the sockets it marks are read or accepted from. POLLOUT on a stream now waits for
  real send room (it was always reported, so a full send queue made tokio spin).
- sexnet SEND took 1 KiB of the request per call (a stack copy); it now takes the whole
  request from the shared region (up to 64 KiB), so a large write is one round trip
  per send-buffer's worth instead of one per KiB.
- check_self_wait.py: new digest for crates/sex-pdx/src/web.rs (constants only).
