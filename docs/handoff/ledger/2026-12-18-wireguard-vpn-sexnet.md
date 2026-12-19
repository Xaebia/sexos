# WireGuard VPN in sexnet (megawave 6 lane P4, slice 1)

sex-wg had the WireGuard protocol but nothing used it. `sex_wg::frame::Shim` now sits
between sexnet's IP stack and its link (Wi-Fi or wired): off-link IPv4 goes through the
peer with its source turned into the tunnel address (checksums adjusted per RFC 1624),
TCP SYNs get their MSS clamped to the tunnel MTU (1420 - 40), DNS to the LAN resolver
goes to the tunnel's resolver, and off-link IPv6 is dropped so nothing leaks around the
tunnel. The stack (smoltcp) is unchanged and keeps its LAN address; the gateway's MAC
comes from the stack's own frames. Spindle's `vpn up|down` sets it up; keys stay in
sexnet's memory for the boot only.

ABI: new `sex_pdx::vpn` actions 0x40-0x47 on sexnet's desktop opcode
(`wifi_status::OP` 0x2E8), no new opcode. Next slices: import a wg-quick file in
Settings, keys in Leeloo, split tunnel (vpn_policy), IPv6 inside the tunnel.
