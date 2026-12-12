# Tether finds the Mac when its address changes (2026-12-12)

On 2026-12-12 the Mac's DHCP address moved (192.168.1.177 to .236) and the x17 kept
dialing the old one until Andreas typed the new address. Now both tethers find the
Mac again by themselves.

## How

- `crates/tether-proto/src/discovery.rs`: one-line UDP messages on port **7176**
  (7177 Spindle tether, 7178/7179 Tether v2): `SEXOS-TETHER-FIND 1 svc=spindle|app`
  broadcast by SexOS, answered straight back by the host with
  `SEXOS-TETHER-HERE 1 svc=.. port=.. id=.. name=..`. `accept` takes only the saved
  Mac's id; with no id, a saved name must match; with neither, the first Mac.
- Mac id: 16 hex digits in `~/.sexos-tether-id`, shared by `tether_host.py` and
  `tether-bridge`.
- Spindle (`tether_command.rs`): after a failed connect attempt (one search per
  attempt) the tether binds a UDP socket on flow 3, asks every second for 5 s, then
  connects where the Mac answered, or to the saved address if nobody did. On the
  link the address and `id=` are saved in `/data/tether.conf` (second line; old
  first-line readers are unaffected). New: `tether find` (no address at all),
  `tether id [ID|forget]` (the host sends `tether id ID` on every connection), and
  `tether test-moved` (x17 check: drops the link and aims at 192.0.2.1, the search
  must bring it back). Serial lines `[spindle.tether.search]`, `[spindle.tether.found]`.
- Tether app: after a failed dial, the same search for `svc=app` before the next dial;
  `mac_id=` in tether.cfg, learned from the bridge's Hello (`"mac_id"`).
- Host: `tether_host.py serve` and `tether-bridge serve` answer on UDP 7176
  (SO_REUSEPORT, both at once). `tether_host.py serve --no-discovery` and
  `SEXOS_TETHER_NO_DISCOVERY=1` turn it off.
- Proof: `crates/sex-net` test that a bound UDP port takes broadcast datagrams and
  sends a broadcast; tether-proto, tether-bridge, tether app config and
  `scripts/tests/test_tether_host.py` tests; x17 check `scripts/x17/checks/pr-1462.toml`.

## Trust

Nothing here is secret. Anyone who can broadcast on the LAN could already answer for
the old address, so this adds no new way in; the Tether app still pairs with its PIN
(mutual tag), and Spindle's tether stays a trusted-LAN tool.
