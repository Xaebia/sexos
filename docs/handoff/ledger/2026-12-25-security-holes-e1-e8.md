# Security holes from the polish20 parking lot (E1 to E8)

Date: 2026-12-25

## Fixed

- **SSH client (`sex-ssh`), the worst one.** Before the first NEWKEYS a packet is
  neither encrypted nor authenticated, yet the client took login and channel messages
  there. A server, or anyone in between, that sent USERAUTH_SUCCESS and a channel
  confirmation in the clear was sent the command in the clear, with no host key ever
  shown or checked. Now only transport messages count until the keys are in use, only
  NEWKEYS follows the KEX reply, and login and channel messages need their own stage.
- **SSH server (`sex-ssh`, sexgate).** It took SERVICE_REQUEST and USERAUTH_REQUEST in
  the clear between its KEX reply and the client's NEWKEYS. A login still needed the
  user's key signature over the session id, so this was no way in without the key.
- **Strict KEX (Terrapin), both sides.** A packet in front of the KEXINIT and an IGNORE
  between the KEX reply and NEWKEYS are now fatal, as OpenSSH's PROTOCOL asks.
- **TURN client (`sex-ice`).** An answer without MESSAGE-INTEGRITY to a signed request
  was believed, so a relayed address could be forged by someone on the path. It is now
  dropped (RFC 8489 section 9.2.5), except the errors 400, 401 and 438.
- **Calendar (`sex-calendar`).** `BYDAY=€` in an `.ics` file panicked (a split inside a
  character). INTERVAL is held to a million, so year and month sums stay in range.
- **Disk encryption (`sex-crypt`).** The Argon2id memory, the key made from the
  password, the AES round keys and the unwrapped key on a wrong password are wiped; the
  key check compares in constant time. The header format is unchanged.
- **WebGL 2 (`sex-gl`).** `plan_all_instances` is an iterator, so the page's instance
  count sizes nothing. Only tests call it today.
- **Polyamour add-ons (`polyamour-sdk`).** The WebAssembly allocator never gave memory
  back. Freed blocks go on a list per size and are used again. `spiral_rust.wasm` is
  rebuilt with it.

## Looked at, no hole

- `sex-http` `sse_webtransport.rs`: the reserved length is our own message's, at most
  1,028 bytes, checked the line before. Decoding copies only bytes that arrived.
- `sex-uvc`: the reserved lengths are 2 to 12 bytes, and our own packets'.
- `sex-arch-aarch64` `dtb_boot.rs`: `with_capacity(totalsize)` is in the builder that
  writes a table, sized by what it holds. The parser checks `totalsize` against the
  blob and caps depth, nodes and properties.

## Checks

`cargo test` for sex-ssh, sex-ice, sex-calendar, sex-crypt, sex-gl, polyamour-sdk,
polyamour-wasm, sexgate-core, loom-remote, corset-core and sex-rtc. sex-ssh, sexgate-core
and loom-remote ran against real OpenSSH. The new SSH, TURN and BYDAY tests fail on the
code before this change.
