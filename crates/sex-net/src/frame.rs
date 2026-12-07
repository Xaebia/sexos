// SPDX-License-Identifier: GPL-3.0-only
//! Allocation-free Ethernet + IPv4 + TCP frame serialization backed by
//! `smoltcp::wire`, shared by `sexnet` so callers never hand-roll header bytes
//! or Internet checksums.

use smoltcp::wire::{
    EthernetAddress, EthernetFrame, EthernetProtocol, IpAddress, IpProtocol, Ipv4Address,
    Ipv4Packet, TcpPacket, TcpSeqNumber,
};

/// Minimum Ethernet frame payload length before FCS (RFC 894 / IEEE 802.3).
pub const MIN_ETHERNET_FRAME: usize = 60;

/// Parameters for an Ethernet + IPv4 + TCP frame (20-byte IPv4, 20-byte TCP).
#[derive(Clone, Copy, Debug)]
pub struct Ipv4TcpFrame<'a> {
    pub dst_mac: [u8; 6],
    pub src_mac: [u8; 6],
    pub ip_ident: u16,
    pub ttl: u8,
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub src_port: u16,
    pub dst_port: u16,
    pub seq: u32,
    pub ack: u32,
    pub flags: u8,
    pub window: u16,
    pub payload: &'a [u8],
}

/// Serialize a complete Ethernet + IPv4 + TCP frame into `out` using
/// `smoltcp::wire` header builders and checksums, zero-padding to at least
/// `MIN_ETHERNET_FRAME` bytes.
///
/// Returns `(padded_frame_len, tcp_checksum)` on success, or `None` if `out`
/// is too small or the IPv4 length overflows `u16`.
pub fn build_ipv4_tcp_frame(spec: &Ipv4TcpFrame<'_>, out: &mut [u8]) -> Option<(usize, u16)> {
    let tcp_len = 20usize.checked_add(spec.payload.len())?;
    let ipv4_len = 20usize.checked_add(tcp_len)?;
    if ipv4_len > u16::MAX as usize {
        return None;
    }
    let raw_len = 14usize.checked_add(ipv4_len)?;
    let padded_len = raw_len.max(MIN_ETHERNET_FRAME);
    if padded_len > out.len() {
        return None;
    }
    out[..padded_len].fill(0);
    let src_ip = Ipv4Address::from_octets(spec.src_ip);
    let dst_ip = Ipv4Address::from_octets(spec.dst_ip);
    let mut eth = EthernetFrame::new_unchecked(&mut out[..raw_len]);
    eth.set_dst_addr(EthernetAddress(spec.dst_mac));
    eth.set_src_addr(EthernetAddress(spec.src_mac));
    eth.set_ethertype(EthernetProtocol::Ipv4);
    let mut ip = Ipv4Packet::new_unchecked(eth.payload_mut());
    ip.set_version(4);
    ip.set_header_len(20);
    ip.set_total_len(ipv4_len as u16);
    ip.set_ident(spec.ip_ident);
    ip.set_hop_limit(spec.ttl);
    ip.set_next_header(IpProtocol::Tcp);
    ip.set_src_addr(src_ip);
    ip.set_dst_addr(dst_ip);
    ip.fill_checksum();
    let mut tcp = TcpPacket::new_unchecked(ip.payload_mut());
    tcp.set_src_port(spec.src_port);
    tcp.set_dst_port(spec.dst_port);
    tcp.set_seq_number(TcpSeqNumber(spec.seq as i32));
    tcp.set_ack_number(TcpSeqNumber(spec.ack as i32));
    tcp.set_header_len(20);
    tcp.set_fin((spec.flags & 0x01) != 0);
    tcp.set_syn((spec.flags & 0x02) != 0);
    tcp.set_rst((spec.flags & 0x04) != 0);
    tcp.set_psh((spec.flags & 0x08) != 0);
    tcp.set_ack((spec.flags & 0x10) != 0);
    tcp.set_urg((spec.flags & 0x20) != 0);
    tcp.set_window_len(spec.window);
    tcp.payload_mut().copy_from_slice(spec.payload);
    tcp.fill_checksum(&IpAddress::Ipv4(src_ip), &IpAddress::Ipv4(dst_ip));
    Some((padded_len, tcp.checksum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syn_frame_pads_to_60_and_passes_smoltcp_checksum_checks() {
        let mut buf = [0xAAu8; 128];
        let spec = Ipv4TcpFrame {
            dst_mac: [0x52, 0x55, 0x0A, 0x00, 0x02, 0x02],
            src_mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
            ip_ident: 0,
            ttl: 64,
            src_ip: [10, 0, 2, 15],
            dst_ip: [10, 0, 2, 2],
            src_port: 49152,
            dst_port: 80,
            seq: 0x1234_5678,
            ack: 0,
            flags: 0x02,
            window: 65535,
            payload: &[],
        };
        let (len, csum) = build_ipv4_tcp_frame(&spec, &mut buf).unwrap();
        assert_eq!(len, MIN_ETHERNET_FRAME);
        assert_eq!(&buf[54..60], &[0u8; 6]);
        let eth = EthernetFrame::new_checked(&buf[..54]).unwrap();
        assert_eq!(eth.ethertype(), EthernetProtocol::Ipv4);
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        assert!(ip.verify_checksum());
        let tcp = TcpPacket::new_checked(ip.payload()).unwrap();
        assert!(tcp.syn() && !tcp.ack());
        assert_eq!(tcp.checksum(), csum);
        assert!(tcp.verify_checksum(
            &IpAddress::Ipv4(Ipv4Address::new(10, 0, 2, 15)),
            &IpAddress::Ipv4(Ipv4Address::new(10, 0, 2, 2)),
        ));
    }

    #[test]
    fn psh_ack_odd_payload_passes_checksum_and_checks_capacity() {
        let mut buf = [0u8; 128];
        let payload = b"GET / HTTP/1.1\r\n\r"; // 17 bytes (odd)
        let spec = Ipv4TcpFrame {
            dst_mac: [0x52, 0x55, 0x0A, 0x00, 0x02, 0x02],
            src_mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
            ip_ident: 5,
            ttl: 64,
            src_ip: [10, 0, 2, 15],
            dst_ip: [93, 184, 216, 34],
            src_port: 49152,
            dst_port: 80,
            seq: 100,
            ack: 200,
            flags: 0x18,
            window: 0xFAF0,
            payload,
        };
        let (len, csum) = build_ipv4_tcp_frame(&spec, &mut buf).unwrap();
        assert_eq!(len, 54 + payload.len());
        let eth = EthernetFrame::new_checked(&buf[..len]).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        assert!(ip.verify_checksum());
        let tcp = TcpPacket::new_checked(ip.payload()).unwrap();
        assert!(tcp.psh() && tcp.ack());
        assert_eq!(tcp.payload(), payload);
        assert_eq!(tcp.checksum(), csum);
        assert!(tcp.verify_checksum(
            &IpAddress::Ipv4(Ipv4Address::new(10, 0, 2, 15)),
            &IpAddress::Ipv4(Ipv4Address::new(93, 184, 216, 34)),
        ));
        let mut tiny = [0u8; 40];
        assert_eq!(build_ipv4_tcp_frame(&spec, &mut tiny), None);
    }
}
