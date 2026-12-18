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

Second commit (asked for after Stream Tube on image 380 showed connect_ms 3.6-4.9 s and
~3 Mbit/s with many empty receives):
- `[net.engine] rx_in= tx_out= d_rx= d_tx= rx_held= rx_peak= tx_peak= cap= link_tx_full= wifi=`
  every 10 s while frames move (`Engine::engine_report`; `link_tx_full` = times the Wi-Fi
  TX ring had no room for a frame).
- `[net.open.slow_connect] flow= ms= peer= tx_queued=` once when a CONNECT took 1 s or more
  to leave Opening (sexnet's side of a client's connect_ms; ARP and SYN retries included).
- Behaviour change: the stack now takes a received frame while its TX queue holds up to
  twice the burst capacity (was: none once the queue was full). A received frame's reply is
  at most an ACK, and refusing it also held back the ACKs that open the send window, so a
  busy Wi-Fi TX ring starved receives and could time a sending flow out.
