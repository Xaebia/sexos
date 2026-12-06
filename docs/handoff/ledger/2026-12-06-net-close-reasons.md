# sexnet: why a flow closed, and a long-stream QEMU check (2026-12-06, lane L06)

The x17 tether dropped during pulls sent in 6 KiB chunks (12 KiB hex lines) after
#1165 let one SEND take the whole request: STATE answered PEER_CLOSED/CLOSED after
1.5-3.6 MB. With 1 KiB chunks it stays up. This change records the cause next time.

- sex-net `Engine::open_close_detail`: why a flow is no longer open ("reset" = the
  peer's RST, "timeout" = closed with the peer still set: 30 s with nothing from the
  peer or a local abort, "fin" = the peer closed), its unsent/unread bytes, the TX frame
  queue and capacity, and `rx_held` (times a received frame waited because the TX
  queue was full; smoltcp needs TX room to take a frame, so a stuck TX queue also
  starves ACKs).
- sexnet records `[net.open.closed] flow= why= unsent= unread= tx_frames=N/CAP rx_held=`
  once per flow, on STATE or a failed SEND.
- apps/stdnet-async: `TCP 8 MiB in 12 KiB writes` (the tether's pattern) through the
  echo service, content checked, `[stdnet-async.stream] bytes= ms=`; the gate needs
  13/13 and shows `[net.open.closed]` lines when a check fails.
