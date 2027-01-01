// SPDX-License-Identifier: GPL-3.0-only
//! Wire-exact parity, security invariant, and BEFORE->AFTER performance tests for `sex-wg`.

use core::hint::black_box;
use std::time::Instant;

use sex_wg::{
    blake2s,
    frame::{Egress, Ingress, Settings, Shim, DEFAULT_MTU},
    public_key, tai64n, AllowedIps, AppPolicyTable, Cidr, Error, IpAddr, PolicyError, Received,
    RekeyPolicy, Tunnel, DATA_HEADER, INITIATION_BYTES, REJECT_AFTER_TIME, RESPONSE_BYTES,
};

fn key(b: u8) -> [u8; 32] {
    [b; 32]
}

fn det_rng(seed: u8) -> impl FnMut(&mut [u8]) {
    let mut n = seed;
    move |buf: &mut [u8]| {
        for x in buf.iter_mut() {
            n = n.wrapping_mul(31).wrapping_add(7);
            *x = n;
        }
    }
}

fn ipv4_pkt(src: [u8; 4], dst: [u8; 4], total_len: usize, fill: u8) -> Vec<u8> {
    assert!(total_len >= 20);
    let mut p = vec![fill; total_len];
    p[0] = 0x45;
    p[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
    p[9] = 17;
    p[12..16].copy_from_slice(&src);
    p[16..20].copy_from_slice(&dst);
    p
}

fn ipv6_pkt(src: [u8; 16], dst: [u8; 16], payload_len: usize, fill: u8) -> Vec<u8> {
    let mut p = vec![fill; 40 + payload_len];
    p[0] = 0x60;
    p[4..6].copy_from_slice(&(payload_len as u16).to_be_bytes());
    p[8..24].copy_from_slice(&src);
    p[24..40].copy_from_slice(&dst);
    p
}

fn pair() -> (Tunnel, Tunnel, u64) {
    let (a, b) = (key(1), key(2));
    let mut i = Tunnel::new(a, public_key(&b), Some(key(9)));
    let mut r = Tunnel::new(b, public_key(&a), Some(key(9)));
    let mut rr = det_rng(5);
    let init = i.initiate(1000, key(3), 0x1111, tai64n(1_700_000_000, 0));
    let Received::Reply(resp) = r.receive(1000, &init, &mut rr).unwrap() else {
        panic!("expected handshake response");
    };
    assert_eq!(resp.len(), RESPONSE_BYTES);
    let Received::Reply(ka) = i.receive(1001, &resp, &mut rr).unwrap() else {
        panic!("expected confirming keepalive");
    };
    assert_eq!(r.receive(1001, &ka, &mut rr), Ok(Received::Keepalive));
    (i, r, 1001)
}

/// Independent naive RFC 7693 BLAKE2s reference (mirrors pre-optimization baseline).
mod ref_blake2s {
    const IV: [u32; 8] = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
        0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
    ];
    const SIGMA: [[usize; 16]; 10] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
        [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
        [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
        [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
        [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
        [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
        [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
        [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
        [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    ];

    pub struct State {
        h: [u32; 8],
        t: u64,
        buf: [u8; 64],
        len: usize,
        out: usize,
    }
    impl State {
        pub fn new(out: usize, key: &[u8]) -> Self {
            let mut h = IV;
            h[0] ^= 0x0101_0000 ^ ((key.len() as u32) << 8) ^ out as u32;
            let mut s = Self { h, t: 0, buf: [0; 64], len: 0, out };
            if !key.is_empty() {
                s.buf[..key.len()].copy_from_slice(key);
                s.len = 64;
            }
            s
        }
        fn compress(&mut self, last: bool) {
            let mut m = [0u32; 16];
            for (i, w) in m.iter_mut().enumerate() {
                *w = u32::from_le_bytes(self.buf[i * 4..i * 4 + 4].try_into().unwrap());
            }
            let mut v = [0u32; 16];
            v[..8].copy_from_slice(&self.h);
            v[8..].copy_from_slice(&IV);
            v[12] ^= self.t as u32;
            v[13] ^= (self.t >> 32) as u32;
            if last {
                v[14] = !v[14];
            }
            let g = |v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32| {
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
                v[d] = (v[d] ^ v[a]).rotate_right(16);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(12);
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
                v[d] = (v[d] ^ v[a]).rotate_right(8);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(7);
            };
            for s in SIGMA.iter() {
                g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
                g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
                g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
                g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
                g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
                g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
                g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
                g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
            }
            for i in 0..8 {
                self.h[i] ^= v[i] ^ v[i + 8];
            }
        }
        pub fn update(&mut self, mut data: &[u8]) -> &mut Self {
            while !data.is_empty() {
                if self.len == 64 {
                    self.t += 64;
                    self.compress(false);
                    self.len = 0;
                }
                let n = (64 - self.len).min(data.len());
                self.buf[self.len..self.len + n].copy_from_slice(&data[..n]);
                self.len += n;
                data = &data[n..];
            }
            self
        }
        pub fn finish(&mut self, out: &mut [u8]) {
            self.t += self.len as u64;
            self.buf[self.len..].fill(0);
            self.compress(true);
            let mut full = [0u8; 32];
            for (i, w) in self.h.iter().enumerate() {
                full[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            out.copy_from_slice(&full[..self.out]);
        }
    }
    pub fn hash(parts: &[&[u8]]) -> [u8; 32] {
        let mut s = State::new(32, &[]);
        for p in parts {
            s.update(p);
        }
        let mut o = [0u8; 32];
        s.finish(&mut o);
        o
    }
    pub fn mac(key: &[u8], data: &[u8]) -> [u8; 16] {
        let mut o = [0u8; 16];
        State::new(16, key).update(data).finish(&mut o);
        o
    }
    pub fn hmac(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
        let mut k = [0u8; 64];
        if key.len() > 64 {
            k[..32].copy_from_slice(&hash(&[key]));
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let (mut ipad, mut opad) = ([0x36u8; 64], [0x5cu8; 64]);
        for i in 0..64 {
            ipad[i] ^= k[i];
            opad[i] ^= k[i];
        }
        let mut inner = State::new(32, &[]);
        inner.update(&ipad);
        for p in parts {
            inner.update(p);
        }
        let mut ih = [0u8; 32];
        inner.finish(&mut ih);
        hash(&[&opad, &ih])
    }
    pub fn kdf<const N: usize>(key: &[u8; 32], input: &[u8]) -> [[u8; 32]; N] {
        let t0 = hmac(key, &[input]);
        let mut out = [[0u8; 32]; N];
        let mut prev = [0u8; 32];
        for i in 0..N {
            prev = if i == 0 {
                hmac(&t0, &[&[1]])
            } else {
                hmac(&t0, &[&prev, &[i as u8 + 1]])
            };
            out[i] = prev;
        }
        out
    }
}

/// Naive O(N) linear reference for AllowedIps and AppPolicyTable (mirrors pre-optimization baseline).
struct LinearAllowedIps(Vec<Cidr>);
impl LinearAllowedIps {
    fn allows(&self, ip: IpAddr) -> bool {
        self.0.iter().any(|c| c.contains(ip))
    }
    fn best_prefix_match(&self, ip: IpAddr) -> Option<u8> {
        self.0
            .iter()
            .filter(|c| c.contains(ip))
            .map(Cidr::prefix_len)
            .max()
    }
}

struct LinearAppPolicyTable(Vec<(String, [u8; 32], LinearAllowedIps)>);
impl LinearAppPolicyTable {
    fn grant(&mut self, app: &str, peer: [u8; 32], cidrs: Vec<Cidr>) {
        if let Some(r) = self.0.iter_mut().find(|r| r.0 == app && r.1 == peer) {
            r.2 = LinearAllowedIps(cidrs);
        } else {
            self.0.push((app.to_string(), peer, LinearAllowedIps(cidrs)));
        }
    }
    fn route_outbound(&self, app: &str, dst: IpAddr) -> Option<[u8; 32]> {
        let mut best: Option<(u8, [u8; 32])> = None;
        for (a, p, ips) in &self.0 {
            if a == app {
                if let Some(pref) = ips.best_prefix_match(dst) {
                    if best.is_none_or(|(bp, _)| pref > bp) {
                        best = Some((pref, *p));
                    }
                }
            }
        }
        best.map(|(_, p)| p)
    }
    fn authorize_outbound(&self, app: &str, peer: &[u8; 32], pkt: &[u8]) -> Result<(), PolicyError> {
        let rule = self
            .0
            .iter()
            .find(|r| r.0 == app && &r.1 == peer)
            .ok_or(PolicyError::PeerNotAuthorized)?;
        let (_src, dst) = sex_wg::extract_ip_addrs(pkt)?;
        if !rule.2.allows(dst) {
            return Err(PolicyError::AllowedIpDenied);
        }
        match self.route_outbound(app, dst) {
            Some(p) if &p == peer => Ok(()),
            _ => Err(PolicyError::AllowedIpDenied),
        }
    }
}

#[test]
fn wire_exact_seal_open_in_place_and_into_parity() {
    let (mut i1, mut r1, now) = pair();
    let (mut i2, mut r2, _) = pair();
    let (mut i3, mut r3, _) = pair();
    let mut rr = det_rng(7);

    // Overflow guard on sealed_len.
    assert_eq!(Tunnel::sealed_len(usize::MAX), None);
    assert_eq!(Tunnel::sealed_len(usize::MAX - 15), None);
    assert_eq!(Tunnel::sealed_len(0), Some(DATA_HEADER + 16));

    // Keepalive wire-exact parity across send / seal_into / seal_in_place and receive / open_into / open_in_place.
    let ka_vec = i1.send(now, &[]).unwrap();
    let mut ka_into = [0u8; 64];
    let n_into = i2.seal_into(now, &[], &mut ka_into).unwrap();
    let mut ka_in_place = [0u8; 64];
    let n_in_place = i3.seal_in_place(now, &mut ka_in_place, 0).unwrap();
    assert_eq!(ka_vec.as_slice(), &ka_into[..n_into]);
    assert_eq!(ka_vec.as_slice(), &ka_in_place[..n_in_place]);
    assert_eq!(r1.receive(now, &ka_vec, &mut rr), Ok(Received::Keepalive));
    assert_eq!(r2.open_into(now, &ka_into[..n_into], &mut []), Ok(None));
    assert_eq!(r3.open_in_place(now, &mut ka_in_place[..n_in_place]), Ok(None));

    // IPv4 boundary lengths.
    for len in [20, 21, 31, 32, 33, 47, 48, 49, 64, 512, 1400, 1420] {
        let pkt = ipv4_pkt([10, 0, 0, 2], [10, 0, 0, 1], len, (len & 0xff) as u8);
        let expected_wire = Tunnel::sealed_len(len).unwrap();

        let wire1 = i1.send(now, &pkt).unwrap();
        let mut wire2 = [0u8; 2048];
        let n2 = i2.seal_into(now, &pkt, &mut wire2).unwrap();
        let mut wire3 = [0u8; 2048];
        wire3[DATA_HEADER..DATA_HEADER + len].copy_from_slice(&pkt);
        let n3 = i3.seal_in_place(now, &mut wire3, len).unwrap();

        assert_eq!(wire1.len(), expected_wire);
        assert_eq!(wire1.as_slice(), &wire2[..n2]);
        assert_eq!(wire1.as_slice(), &wire3[..n3]);

        // Open via all three APIs and assert exact plaintext equality.
        assert_eq!(r1.receive(now, &wire1, &mut rr), Ok(Received::Packet(pkt.clone())));
        let mut out2 = [0u8; 2048];
        let len2 = r2.open_into(now, &wire2[..n2], &mut out2).unwrap().unwrap();
        assert_eq!(&out2[..len2], pkt.as_slice());
        let len3 = r3.open_in_place(now, &mut wire3[..n3]).unwrap().unwrap();
        assert_eq!(&wire3[DATA_HEADER..DATA_HEADER + len3], pkt.as_slice());
    }

    // IPv6 wire-exact parity.
    let v6 = ipv6_pkt([0xfd; 16], [0xfe; 16], 113, 0x77);
    let w1 = i1.send(now, &v6).unwrap();
    let mut w2 = [0u8; 512];
    let n2 = i2.seal_into(now, &v6, &mut w2).unwrap();
    assert_eq!(w1.as_slice(), &w2[..n2]);
    let mut out = [0u8; 512];
    let got = r2.open_into(now, &w2[..n2], &mut out).unwrap().unwrap();
    assert_eq!(&out[..got], v6.as_slice());
}

#[test]
fn blake2s_and_x25519_parity_across_chunkings_and_keys() {
    for len in [0usize, 1, 15, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 255, 1024] {
        let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8).collect();
        let k = key((len & 0xff) as u8);

        assert_eq!(blake2s::hash(&[&data]), ref_blake2s::hash(&[&data]));
        assert_eq!(blake2s::mac(&k, &data), ref_blake2s::mac(&k, &data));
        assert_eq!(blake2s::hmac(&k, &[&data]), ref_blake2s::hmac(&k, &[&data]));
        assert_eq!(
            blake2s::hmac(&data, &[b"part1", &data, b"part3"]),
            ref_blake2s::hmac(&data, &[b"part1", &data, b"part3"])
        );
        assert_eq!(blake2s::kdf::<1>(&k, &data), ref_blake2s::kdf::<1>(&k, &data));
        assert_eq!(blake2s::kdf::<2>(&k, &data), ref_blake2s::kdf::<2>(&k, &data));
        assert_eq!(blake2s::kdf::<3>(&k, &data), ref_blake2s::kdf::<3>(&k, &data));

        // Streaming chunk boundary parity.
        for step in [1usize, 7, 63, 64, 65] {
            let mut st = blake2s::State::new(32, &k);
            let mut r_st = ref_blake2s::State::new(32, &k);
            for chunk in data.chunks(step) {
                st.update(chunk);
                r_st.update(chunk);
            }
            let (mut o1, mut o2) = ([0u8; 32], [0u8; 32]);
            st.finish(&mut o1);
            r_st.finish(&mut o2);
            assert_eq!(o1, o2, "mismatch for len={len} step={step}");
        }
    }

    // X25519 public_key edge scalars & RFC 7748 Diffie-Hellman symmetry across 32 pairs.
    let mut rng = det_rng(99);
    for idx in 0..32u8 {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        if idx == 0 {
            a = [0u8; 32];
            b = [0xffu8; 32];
        } else {
            rng(&mut a);
            rng(&mut b);
        }
        let pa = public_key(&a);
        let pb = public_key(&b);
        let mut t1 = Tunnel::new(a, pb, None);
        let mut t2 = Tunnel::new(b, pa, None);
        let init = t1.initiate(10, a, 1, tai64n(1_700_000_000, idx as u32));
        let Received::Reply(resp) = t2.receive(10, &init, &mut rng).unwrap() else {
            panic!("handshake failed for keypair {idx}");
        };
        let Received::Reply(ka) = t1.receive(11, &resp, &mut rng).unwrap() else {
            panic!("complete failed for keypair {idx}");
        };
        assert_eq!(t2.receive(11, &ka, &mut rng), Ok(Received::Keepalive));
    }
}

#[test]
fn radix_trie_allowed_ips_and_app_policy_exact_parity() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u32
    };

    // 1) AllowedIps IPv4 + IPv6 parity over 1,000 V4 + 500 V6 CIDRs (with overlaps & duplicates).
    let mut trie_ips = AllowedIps::new();
    let mut lin_vec = Vec::new();
    // Edge prefixes including /0, /1, /31, /32.
    for cidr_s in [
        "10.0.0.0/8",
        "10.20.30.0/24",
        "10.20.30.40/32",
        "10.20.30.40/32", // duplicate
        "10.20.30.40/31",
        "192.168.0.0/16",
        "128.0.0.0/1",
        "2001:db8::/32",
        "2001:db8:1::/48",
        "2001:db8:1::42/128",
        "fd00::/8",
    ] {
        let c = Cidr::parse(cidr_s).unwrap();
        trie_ips.add(c);
        if !lin_vec.contains(&c) {
            lin_vec.push(c);
        }
    }
    for _ in 0..800 {
        let ip = next_u32().to_be_bytes();
        let pref = (next_u32() % 33) as u8;
        let c = Cidr::v4(ip, pref).unwrap();
        if pref == 0 {
            continue; // test non-catch-all first
        }
        trie_ips.add(c);
        if !lin_vec.contains(&c) {
            lin_vec.push(c);
        }
    }
    for _ in 0..400 {
        let mut ip = [0u8; 16];
        for chunk in ip.chunks_exact_mut(4) {
            chunk.copy_from_slice(&next_u32().to_be_bytes());
        }
        let pref = 1 + (next_u32() % 128) as u8;
        let c = Cidr::v6(ip, pref).unwrap();
        trie_ips.add(c);
        if !lin_vec.contains(&c) {
            lin_vec.push(c);
        }
    }
    let lin_ips = LinearAllowedIps(lin_vec.clone());
    assert_eq!(trie_ips.cidrs(), lin_vec.as_slice());

    for _ in 0..3000 {
        let probe_v4 = IpAddr::V4(next_u32().to_be_bytes());
        assert_eq!(trie_ips.allows(probe_v4), lin_ips.allows(probe_v4));
        assert_eq!(
            trie_ips.best_prefix_match(probe_v4),
            lin_ips.best_prefix_match(probe_v4)
        );
        let mut v6 = [0u8; 16];
        for chunk in v6.chunks_exact_mut(4) {
            chunk.copy_from_slice(&next_u32().to_be_bytes());
        }
        let probe_v6 = IpAddr::V6(v6);
        assert_eq!(trie_ips.allows(probe_v6), lin_ips.allows(probe_v6));
        assert_eq!(
            trie_ips.best_prefix_match(probe_v6),
            lin_ips.best_prefix_match(probe_v6)
        );
    }

    // Add /0 catch-all in reverse order (inserted AFTER more specific routes).
    let catch4 = Cidr::parse("0.0.0.0/0").unwrap();
    let catch6 = Cidr::parse("::/0").unwrap();
    trie_ips.add(catch4);
    trie_ips.add(catch6);
    assert!(trie_ips.allows(IpAddr::V4([1, 2, 3, 4])));
    assert!(trie_ips.allows(IpAddr::V6([0xaa; 16])));
    assert_eq!(trie_ips.best_prefix_match(IpAddr::V4([10, 20, 30, 40])), Some(32));
    assert_eq!(
        trie_ips.best_prefix_match(IpAddr::parse("2001:db8:1::42").unwrap()),
        Some(128)
    );

    // 2) AppPolicyTable parity including exact-CIDR tie-breaking, replacement, and revocation.
    let mut table = AppPolicyTable::new();
    let mut lin_table = LinearAppPolicyTable(Vec::new());
    let p1 = key(11);
    let p2 = key(22);
    let p3 = key(33);

    let c_p1 = vec![
        Cidr::parse("10.0.0.0/16").unwrap(),
        Cidr::parse("10.5.0.0/24").unwrap(),
        Cidr::parse("2001:db8::/32").unwrap(),
    ];
    let c_p2 = vec![
        Cidr::parse("10.5.0.0/24").unwrap(), // exact tie with p1 -> p1 must win!
        Cidr::parse("10.5.0.128/25").unwrap(), // more specific -> p2 wins!
        Cidr::parse("2001:db8:abcd::/48").unwrap(),
    ];
    let c_p3 = vec![Cidr::parse("0.0.0.0/0").unwrap()];

    table
        .grant_peer("/apps/net", p1, AllowedIps::from_cidrs(c_p1.clone()))
        .unwrap();
    table
        .grant_peer("/apps/net", p2, AllowedIps::from_cidrs(c_p2.clone()))
        .unwrap();
    table
        .grant_peer("/apps/net", p3, AllowedIps::from_cidrs(c_p3.clone()))
        .unwrap();
    lin_table.grant("/apps/net", p1, c_p1);
    lin_table.grant("/apps/net", p2, c_p2);
    lin_table.grant("/apps/net", p3, c_p3);

    for probe_s in [
        "10.5.0.1",
        "10.5.0.200",
        "10.0.99.1",
        "8.8.8.8",
        "2001:db8::1",
        "2001:db8:abcd::9",
        "fe80::1",
    ] {
        let ip = IpAddr::parse(probe_s).unwrap();
        assert_eq!(
            table.route_outbound("/apps/net", ip),
            lin_table.route_outbound("/apps/net", ip),
            "route mismatch for {probe_s}"
        );
        if let IpAddr::V4(dst) = ip {
            let pkt = ipv4_pkt([10, 99, 0, 1], dst, 24, 0);
            for peer in [&p1, &p2, &p3, &key(99)] {
                assert_eq!(
                    table.authorize_outbound("/apps/net", peer, &pkt),
                    lin_table.authorize_outbound("/apps/net", peer, &pkt),
                );
            }
        }
    }

    // Error priority: unauthorized peer on malformed packet MUST return PeerNotAuthorized, not MalformedPacket.
    assert_eq!(
        table.authorize_outbound("/apps/net", &key(99), &[0u8; 4]),
        Err(PolicyError::PeerNotAuthorized)
    );
    assert_eq!(
        table.authorize_outbound("/apps/net", &p1, &[0u8; 4]),
        Err(PolicyError::MalformedPacket)
    );

    // Revoke p1 -> tie on 10.5.0.0/24 now resolves to p2!
    assert!(table.revoke_peer("/apps/net", &p1));
    assert_eq!(
        table.route_outbound("/apps/net", IpAddr::V4([10, 5, 0, 1])),
        Some(p2)
    );
    assert_eq!(table.revoke_app("/apps/net"), 2);
    assert_eq!(table.route_outbound("/apps/net", IpAddr::V4([10, 5, 0, 1])), None);

    // IPv4/IPv6 strict parser edge cases.
    assert_eq!(IpAddr::parse("::").unwrap(), IpAddr::V6([0; 16]));
    assert_eq!(
        IpAddr::parse("::1").unwrap(),
        IpAddr::V6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    );
    assert_eq!(
        IpAddr::parse("2001:db8:85a3::8a2e:370:7334").unwrap(),
        IpAddr::V6([0x20, 0x01, 0x0d, 0xb8, 0x85, 0xa3, 0, 0, 0, 0, 0x8a, 0x2e, 0x03, 0x70, 0x73, 0x34])
    );
    for bad in [
        "",
        "1.2.3",
        "1.2.3.4.5",
        "1.2.3.256",
        "1.2.3.",
        ".1.2.3",
        "+1.2.3.4",
        "1:2:3:4:5:6:7",
        "1:2:3:4:5:6:7:8:9",
        "1::2::3",
        "1::2:3:4:5:6:7:8",
        "12345::1",
        "1::g",
        "1:::",
    ] {
        assert!(IpAddr::parse(bad).is_err(), "expected invalid IP: {bad:?}");
    }
}

#[test]
fn security_replay_bad_mac_oversized_counter_wrap_and_zeroization() {
    let (mut i, mut r, now) = pair();
    let mut rr = det_rng(13);

    // 1) Undersized caller buffers MUST return Malformed without bumping counters or poisoning replay window.
    let pkt = ipv4_pkt([10, 0, 0, 2], [10, 0, 0, 1], 64, 0x33);
    let tx_before = i.session_stats(now).unwrap().tx_messages;
    let mut tiny = [0u8; 32];
    assert_eq!(i.seal_into(now, &pkt, &mut tiny), Err(Error::Malformed));
    assert_eq!(i.seal_in_place(now, &mut tiny, 64), Err(Error::Malformed));
    assert_eq!(i.session_stats(now).unwrap().tx_messages, tx_before);

    let wire = i.send(now, &pkt).unwrap();
    assert_eq!(r.open_into(now, &wire, &mut tiny), Err(Error::Malformed));
    // Valid buffer still accepts the exact same packet afterwards (window was NOT dirtied).
    let mut out = [0xAAu8; 128];
    let got = r.open_into(now, &wire, &mut out).unwrap().unwrap();
    assert_eq!(&out[..got], pkt.as_slice());
    // Replaying the same wire packet via open_into and open_in_place MUST fail with Replay.
    assert_eq!(r.open_into(now, &wire, &mut out), Err(Error::Replay));
    let mut wire_mut = wire.clone();
    assert_eq!(r.open_in_place(now, &mut wire_mut), Err(Error::Replay));

    // 2) Tampered AEAD tag/ciphertext MUST fail authentication, zeroize output buffer, and NOT dirty replay window.
    let wire_good = i.send(now, &pkt).unwrap();
    let mut wire_bad = wire_good.clone();
    let last = wire_bad.len() - 1;
    wire_bad[last] ^= 0x01;
    out.fill(0xCC);
    assert_eq!(r.open_into(now, &wire_bad, &mut out), Err(Error::Authentication));
    let ct_len = wire_bad.len() - DATA_HEADER - 16;
    assert!(
        out[..ct_len].iter().all(|&b| b == 0),
        "failed open_into must zeroize output slice"
    );
    assert_eq!(r.open_in_place(now, &mut wire_bad), Err(Error::Authentication));
    assert!(
        wire_bad[DATA_HEADER..DATA_HEADER + ct_len].iter().all(|&b| b == 0),
        "failed open_in_place must zeroize ciphertext slice"
    );
    // Original untampered packet still decrypts cleanly!
    assert_eq!(r.open_into(now, &wire_good, &mut out), Ok(Some(pkt.len())));

    // 3) Bad MAC1 on initiation, response, and cookie_reply.
    let mut bad_init = i.initiate(now + 1, key(44), 0x4444, tai64n(1_700_000_050, 0));
    bad_init[INITIATION_BYTES - 32] ^= 0x80;
    assert_eq!(r.receive(now + 1, &bad_init, &mut rr), Err(Error::Authentication));
    assert_eq!(
        r.cookie_reply(&bad_init, &key(0x55), b"1.2.3.4:51820", [7; 24]),
        Err(Error::Authentication)
    );

    // 4) Low-order Curve25519 peer public key refused on respond.
    let low_order = [0u8; 32];
    let mut t_low = Tunnel::new(key(1), low_order, None);
    let init_low = t_low.initiate(now, key(55), 1, tai64n(1_700_000_060, 0));
    assert_eq!(t_low.receive(now, &init_low, &mut rr), Err(Error::Authentication));

    // 5) Counter ceiling & session expiry enforcement on zero-alloc APIs.
    r.set_rekey_policy(RekeyPolicy::new(10_000, 20_000, 4, 4));
    // Counters 0, 1, 2 were already accepted above; counter 3 is allowed, counter 4 rejected!
    let m3 = i.send(now, &pkt).unwrap();
    let m4 = i.send(now, &pkt).unwrap();
    assert_eq!(r.open_into(now, &m3, &mut out), Ok(Some(pkt.len())));
    assert_eq!(r.open_into(now, &m4, &mut out), Err(Error::Replay));
    assert_eq!(
        i.seal_into(now + REJECT_AFTER_TIME, &pkt, &mut out),
        Err(Error::NoSession)
    );

    // 6) AllowedIPs enforcement on seal_into / seal_in_place / open_into.
    let (mut ai, mut ar, t0) = pair();
    let mut allowed_out = AllowedIps::new();
    allowed_out.add(Cidr::parse("10.10.0.0/24").unwrap());
    ai.set_allowed_ips(Some(allowed_out));
    let mut allowed_in = AllowedIps::new();
    allowed_in.add(Cidr::parse("10.20.0.0/24").unwrap());
    ar.set_allowed_ips(Some(allowed_in));

    let bad_dst = ipv4_pkt([10, 20, 0, 1], [192, 168, 1, 1], 40, 1);
    let mut buf = [0u8; 256];
    let tx_before = ai.session_stats(t0).unwrap().tx_messages;
    assert_eq!(ai.seal_into(t0, &bad_dst, &mut buf), Err(Error::AllowedIpDenied));
    buf[DATA_HEADER..DATA_HEADER + bad_dst.len()].copy_from_slice(&bad_dst);
    assert_eq!(ai.seal_in_place(t0, &mut buf, bad_dst.len()), Err(Error::AllowedIpDenied));
    assert_eq!(ai.session_stats(t0).unwrap().tx_messages, tx_before);

    let spoofed_src = ipv4_pkt([10, 99, 0, 1], [10, 10, 0, 5], 40, 2);
    let n = ai.seal_into(t0, &spoofed_src, &mut buf).unwrap();
    let mut rx = [0xFFu8; 256];
    assert_eq!(ar.open_into(t0, &buf[..n], &mut rx), Err(Error::AllowedIpDenied));
    let ct_len = n - DATA_HEADER - 16;
    assert!(rx[..ct_len].iter().all(|&b| b == 0));

    // 7) Oversized frame dropped cleanly by Shim::egress.
    let settings = Settings {
        lan: [192, 168, 1, 20],
        lan_prefix: 24,
        lan_dns: [192, 168, 1, 1],
        address: [10, 66, 0, 2],
        dns: None,
        endpoint: [203, 0, 113, 7],
        endpoint_port: 51820,
        listen_port: 40001,
        mtu: DEFAULT_MTU,
    };
    let mut shim = Shim::new(ai, settings);
    let big_ip = ipv4_pkt([192, 168, 1, 20], [8, 8, 8, 8], 1480, 0x11);
    let mut big_frame = Vec::with_capacity(14 + big_ip.len());
    big_frame.extend_from_slice(&[2, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 2, 8, 0]);
    big_frame.extend_from_slice(&big_ip);
    assert_eq!(shim.egress(t0, 0, &big_frame, &mut rr), Egress::Dropped);
    assert_eq!(shim.ingress(t0, 0, &[0u8; 10], &mut rr), Ingress::Pass);
}

#[test]
fn perf_benchmarks_before_vs_after() {
    let scale: u32 = if cfg!(debug_assertions) { 200 } else { 50_000 };
    let hs_iters: u32 = if cfg!(debug_assertions) { 5 } else { 200 };

    // 1. AllowedIps (512 CIDRs): linear scan BEFORE vs compressed radix trie AFTER.
    let mut cidrs = Vec::with_capacity(512);
    let mut trie_ips = AllowedIps::new();
    for i in 0u32..512 {
        let c = Cidr::v4([10, ((i >> 8) & 0xff) as u8, (i & 0xff) as u8, 0], 24).unwrap();
        cidrs.push(c);
        trie_ips.add(c);
    }
    let lin_ips = LinearAllowedIps(cidrs);
    let hit = IpAddr::V4([10, 1, 250, 42]);
    let miss = IpAddr::V4([172, 16, 99, 1]);

    let t0 = Instant::now();
    let mut acc_b = 0u32;
    for _ in 0..scale {
        if lin_ips.allows(black_box(hit)) { acc_b += 1; }
        if lin_ips.allows(black_box(miss)) { acc_b += 1; }
    }
    let dt_allowed_before = t0.elapsed();

    let t0 = Instant::now();
    let mut acc_a = 0u32;
    for _ in 0..scale {
        if trie_ips.allows(black_box(hit)) { acc_a += 1; }
        if trie_ips.allows(black_box(miss)) { acc_a += 1; }
    }
    let dt_allowed_after = t0.elapsed();
    assert_eq!(acc_b, acc_a);

    // 2. AppPolicyTable (32 apps x 16 peers x 16 CIDRs = 8,192 CIDRs): linear BEFORE vs indexed trie AFTER.
    let mut lin_tbl = LinearAppPolicyTable(Vec::new());
    let mut idx_tbl = AppPolicyTable::new();
    for app_i in 0..32u32 {
        let app = format!("/apps/service-{app_i:02}");
        for peer_i in 0..16u32 {
            let mut pk = [0u8; 32];
            pk[0] = app_i as u8;
            pk[1] = peer_i as u8;
            let mut cvec = Vec::with_capacity(16);
            let mut aips = AllowedIps::new();
            for c_i in 0..16u32 {
                let c = Cidr::v4([10, app_i as u8, (peer_i * 16 + c_i) as u8, 0], 24).unwrap();
                cvec.push(c);
                aips.add(c);
            }
            lin_tbl.grant(&app, pk, cvec);
            idx_tbl.grant_peer(&app, pk, aips).unwrap();
        }
    }
    let target_pkt = ipv4_pkt([10, 0, 0, 1], [10, 31, 255, 7], 64, 0);
    let mut target_peer = [0u8; 32];
    target_peer[0] = 31;
    target_peer[1] = 15;

    let t0 = Instant::now();
    let mut ok_b = 0u32;
    for _ in 0..scale {
        if lin_tbl
            .authorize_outbound(black_box("/apps/service-31"), black_box(&target_peer), black_box(&target_pkt))
            .is_ok()
        {
            ok_b += 1;
        }
    }
    let dt_policy_before = t0.elapsed();

    let t0 = Instant::now();
    let mut ok_a = 0u32;
    for _ in 0..scale {
        if idx_tbl
            .authorize_outbound(black_box("/apps/service-31"), black_box(&target_peer), black_box(&target_pkt))
            .is_ok()
        {
            ok_a += 1;
        }
    }
    let dt_policy_after = t0.elapsed();
    assert_eq!(ok_b, ok_a);

    // 3. BLAKE2s KDF3: naive BEFORE vs precomputed-HMAC 4-wide AFTER.
    let k = key(0x33);
    let input = [0x5au8; 32];
    let t0 = Instant::now();
    let mut kb = 0u8;
    for _ in 0..scale {
        let [a, b, c] = ref_blake2s::kdf::<3>(black_box(&k), black_box(&input));
        kb ^= a[0] ^ b[0] ^ c[0];
    }
    let dt_kdf_before = t0.elapsed();

    let t0 = Instant::now();
    let mut ka = 0u8;
    for _ in 0..scale {
        let [a, b, c] = blake2s::kdf::<3>(black_box(&k), black_box(&input));
        ka ^= a[0] ^ b[0] ^ c[0];
    }
    let dt_kdf_after = t0.elapsed();
    assert_eq!(black_box(kb), black_box(ka));

    // 4. Transport 64B packet: heap-allocating send/receive vs zero-alloc seal_in_place/open_in_place.
    let (mut ti1, mut tr1, now) = pair();
    let (mut ti2, mut tr2, _) = pair();
    let mut rr = det_rng(3);
    let pkt64 = ipv4_pkt([10, 0, 0, 2], [10, 0, 0, 1], 64, 0x42);

    let t0 = Instant::now();
    let mut sb = 0usize;
    for _ in 0..scale {
        let wire = ti1.send(now, black_box(&pkt64)).unwrap();
        let Received::Packet(out) = tr1.receive(now, black_box(&wire), &mut rr).unwrap() else {
            panic!()
        };
        sb ^= out.len();
    }
    let dt_tx_alloc = t0.elapsed();

    let mut scratch = [0u8; 256];
    let t0 = Instant::now();
    let mut sa = 0usize;
    for _ in 0..scale {
        scratch[DATA_HEADER..DATA_HEADER + 64].copy_from_slice(black_box(&pkt64));
        let n = ti2.seal_in_place(now, &mut scratch, 64).unwrap();
        let len = tr2.open_in_place(now, &mut scratch[..n]).unwrap().unwrap();
        sa ^= len;
    }
    let dt_tx_inplace = t0.elapsed();
    assert_eq!(black_box(sb), black_box(sa));

    // 5. Full Noise_IKpsk2 handshake (initiate + respond + complete + confirm).
    let (a, b) = (key(1), key(2));
    let mut hi = Tunnel::new(a, public_key(&b), Some(key(9)));
    let mut hr = Tunnel::new(b, public_key(&a), Some(key(9)));
    let t0 = Instant::now();
    for step in 0..hs_iters {
        let init = hi.initiate(
            1000 + step as u64,
            key(3),
            0x1000 + step,
            tai64n(1_700_000_000 + step as u64, 0),
        );
        let Received::Reply(resp) = hr.receive(1000 + step as u64, black_box(&init), &mut rr).unwrap() else {
            panic!()
        };
        let Received::Reply(ka) = hi.receive(1000 + step as u64, black_box(&resp), &mut rr).unwrap() else {
            panic!()
        };
        let _ = black_box(hr.receive(1000 + step as u64, black_box(&ka), &mut rr).unwrap());
    }
    let dt_hs = t0.elapsed();

    let ns = |d: std::time::Duration, n: u32| d.as_nanos() as f64 / n as f64;
    println!(
        "allowed_ips_512_allows: BEFORE {:.1} ns -> AFTER {:.1} ns ({:.1}x)",
        ns(dt_allowed_before, scale),
        ns(dt_allowed_after, scale),
        dt_allowed_before.as_nanos() as f64 / dt_allowed_after.as_nanos().max(1) as f64
    );
    println!(
        "app_policy_8192cidrs:   BEFORE {:.1} ns -> AFTER {:.1} ns ({:.1}x)",
        ns(dt_policy_before, scale),
        ns(dt_policy_after, scale),
        dt_policy_before.as_nanos() as f64 / dt_policy_after.as_nanos().max(1) as f64
    );
    println!(
        "blake2s_kdf3:           BEFORE {:.1} ns -> AFTER {:.1} ns ({:.2}x)",
        ns(dt_kdf_before, scale),
        ns(dt_kdf_after, scale),
        dt_kdf_before.as_nanos() as f64 / dt_kdf_after.as_nanos().max(1) as f64
    );
    println!(
        "transport_64B_inplace:  ALLOC  {:.1} ns -> INPLACE {:.1} ns ({:.2}x)",
        ns(dt_tx_alloc, scale),
        ns(dt_tx_inplace, scale),
        dt_tx_alloc.as_nanos() as f64 / dt_tx_inplace.as_nanos().max(1) as f64
    );
    println!(
        "noise_handshake_full:   AFTER  {:.1} us/op",
        ns(dt_hs, hs_iters) / 1000.0
    );
}
