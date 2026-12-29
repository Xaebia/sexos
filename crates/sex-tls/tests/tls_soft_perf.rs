// SPDX-License-Identifier: GPL-3.0-only
#![cfg(feature = "open-web")]
#![allow(unexpected_cfgs)]

use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use aes_gcm::aead::{generic_array::GenericArray, AeadInPlace, KeyInit};
use p256::ecdsa::signature::Signer as _;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::UnbufferedClientConnection;
use rustls::crypto::cipher::{make_tls13_aad, Iv, Nonce};
use rustls::server::UnbufferedServerConnection;
use rustls::sign::{CertifiedKey, Signer, SigningKey};
use rustls::time_provider::TimeProvider;
use rustls::unbuffered::{ConnectionState, EncodeError, UnbufferedStatus};
use rustls::{
    CipherSuite, ClientConfig, DigitallySignedStruct, Error, ServerConfig, SignatureAlgorithm,
    SignatureScheme,
};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};
use sex_tls::open::{ClientCache, CursorBuf, Session};

#[derive(Debug)]
struct FixedTime(u64);
impl TimeProvider for FixedTime {
    fn current_time(&self) -> Option<UnixTime> {
        Some(UnixTime::since_unix_epoch(std::time::Duration::from_secs(
            self.0,
        )))
    }
}

const RECORD_LEN: usize = 16 * 1024;
const AEAD_RECORDS: usize = 1_000;
const STREAM_RECORDS_RELEASE: usize = 1_024; // 16 MiB
const STREAM_RECORDS_DEBUG: usize = 64; // 1 MiB in debug so `cargo test` stays fast
const CLIENT_READ_CHUNK: usize = 64 * 1024; // sex_pdx::web::REGION_BYTES
const SOCKET_BUF_CAP: usize = 256 * 1024; // sex_net::OPEN_RX_BYTES

#[derive(Debug)]
struct BenchP256Key {
    key: p256::ecdsa::SigningKey,
}

impl BenchP256Key {
    fn new() -> Self {
        let key = p256::ecdsa::SigningKey::from_slice(&[0x37u8; 32]).expect("valid P-256 key");
        Self { key }
    }
}

#[derive(Debug)]
struct BenchP256Signer {
    key: p256::ecdsa::SigningKey,
}

impl Signer for BenchP256Signer {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        let sig: p256::ecdsa::DerSignature = self.key.sign(message);
        Ok(sig.as_bytes().to_vec())
    }

    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ECDSA_NISTP256_SHA256
    }
}

impl SigningKey for BenchP256Key {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        if offered.contains(&SignatureScheme::ECDSA_NISTP256_SHA256) {
            Some(Box::new(BenchP256Signer {
                key: self.key.clone(),
            }))
        } else {
            None
        }
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }
}

#[derive(Debug)]
struct BenchAcceptAllVerifier;

impl ServerCertVerifier for BenchAcceptAllVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ECDSA_NISTP256_SHA256]
    }
}

fn summarize_ns(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let min_ms = samples_ns[0] as f64 / 1_000_000.0;
    let p50_ms = samples_ns[n / 2] as f64 / 1_000_000.0;
    let p99_idx = ((n - 1) * 99) / 100;
    let p99_ms = samples_ns[p99_idx] as f64 / 1_000_000.0;
    (min_ms, p50_ms, p99_ms)
}

fn bench_tls13_aead_roundtrip<A>(cipher: &A, records: usize) -> u64
where
    A: AeadInPlace<
        NonceSize = aes_gcm::aead::consts::U12,
        TagSize = aes_gcm::aead::consts::U16,
    >,
{
    let iv = Iv::new([0xA5u8; 12]);
    let mut plaintext = vec![0u8; RECORD_LEN];
    for (i, b) in plaintext.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) ^ (i >> 5)) as u8;
    }
    let mut buf = Vec::with_capacity(RECORD_LEN + 1 + 16);
    let mut acc = 0u64;

    for seq in 0..records as u64 {
        buf.clear();
        buf.extend_from_slice(black_box(&plaintext));
        buf.push(0x17); // ApplicationData inner content type
        let total = buf.len() + 16;
        let aad = make_tls13_aad(total);
        let nonce = Nonce::new(&iv, seq).0;
        let tag = cipher
            .encrypt_in_place_detached(GenericArray::from_slice(&nonce), &aad, &mut buf)
            .expect("encrypt");
        buf.extend_from_slice(&tag);

        let body_len = buf.len() - 16;
        let (body, tag_bytes) = buf.split_at_mut(body_len);
        cipher
            .decrypt_in_place_detached(
                GenericArray::from_slice(&nonce),
                &aad,
                body,
                GenericArray::from_slice(tag_bytes),
            )
            .expect("decrypt");
        assert_eq!(body[RECORD_LEN], 0x17);
        acc = acc.wrapping_add(black_box(body[0]) as u64 + black_box(body[RECORD_LEN - 1]) as u64);
    }
    assert_eq!(&buf[..RECORD_LEN], plaintext.as_slice());
    black_box(acc)
}

#[test]
fn bench_aead_16mib_aes128gcm_vs_chacha20poly1305() {
    let records = if cfg!(debug_assertions) { 64 } else { AEAD_RECORDS };
    let samples = if cfg!(debug_assertions) { 1 } else { 7 };

    let aes = aes_gcm::Aes128Gcm::new_from_slice(&[0x11u8; 16]).expect("aes128 key");
    let chacha =
        chacha20poly1305::ChaCha20Poly1305::new_from_slice(&[0x22u8; 32]).expect("chacha key");

    // Warmup
    black_box(bench_tls13_aead_roundtrip(&aes, records.min(64)));
    black_box(bench_tls13_aead_roundtrip(&chacha, records.min(64)));

    let mut aes_ns = Vec::with_capacity(samples);
    let mut chacha_ns = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        black_box(bench_tls13_aead_roundtrip(&aes, records));
        aes_ns.push(t0.elapsed().as_nanos());

        let t1 = Instant::now();
        black_box(bench_tls13_aead_roundtrip(&chacha, records));
        chacha_ns.push(t1.elapsed().as_nanos());
    }

    let mib = (records * RECORD_LEN) as f64 / (1024.0 * 1024.0);
    let (aes_min, aes_p50, aes_p99) = summarize_ns(aes_ns);
    let (cc_min, cc_p50, cc_p99) = summarize_ns(chacha_ns);
    let aes_mib_s = mib / (aes_p50 / 1_000.0);
    let cc_mib_s = mib / (cc_p50 / 1_000.0);
    let ratio = aes_p50 / cc_p50;

    println!(
        "[bench.aead] soft_cfg={} records={} ({:.3} MiB enc+dec)",
        cfg!(any(aes_force_soft, polyval_force_soft)),
        records,
        mib
    );
    println!(
        "  AES-128-GCM       : min={:.2} ms  p50={:.2} ms  p99={:.2} ms  ({:.2} MiB/s enc+dec, {:.2} MiB/s per-dir)",
        aes_min,
        aes_p50,
        aes_p99,
        aes_mib_s,
        aes_mib_s * 2.0
    );
    println!(
        "  ChaCha20-Poly1305 : min={:.2} ms  p50={:.2} ms  p99={:.2} ms  ({:.2} MiB/s enc+dec, {:.2} MiB/s per-dir)",
        cc_min,
        cc_p50,
        cc_p99,
        cc_mib_s,
        cc_mib_s * 2.0
    );
    println!("  ChaCha20 / AES-GCM speedup: {:.2}x", ratio);
}

struct StreamResult {
    suite: CipherSuite,
    elapsed_ns: u128,
    poll_calls: usize,
    pump_turns: usize,
    total_bytes: usize,
    checksum: u64,
}

fn run_in_memory_tls13_stream(
    wire_in_cap: usize,
    queue_cap: usize,
    records: usize,
) -> StreamResult {
    // Seed sex-tls provider RNG via Session::start.
    let _seed_probe =
        Session::start("bench.sexos.test", &mut [0x5Au8; 32], 1_750_000_000).expect("seed rng");

    let cache = ClientCache::new();
    let base_cfg = cache
        .config_for(1_750_000_000, &[b"http/1.1"])
        .expect("client config");
    let provider = base_cfg.crypto_provider().clone();

    let time = Arc::new(FixedTime(1_750_000_000));
    let client_cfg = Arc::new(
        ClientConfig::builder_with_details(provider.clone(), time.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .expect("tls13 client")
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(BenchAcceptAllVerifier))
            .with_no_client_auth(),
    );

    let cert_key = CertifiedKey::new(
        vec![CertificateDer::from(vec![0x30, 0x03, 0x01, 0x01, 0x00])],
        Arc::new(BenchP256Key::new()),
    );
    let mut server_cfg = ServerConfig::builder_with_details(provider, time)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls13 server")
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(rustls::sign::SingleCertAndKey::from(cert_key)));
    server_cfg.ignore_client_order = false;
    let server_cfg = Arc::new(server_cfg);

    let sni = ServerName::try_from("bench.sexos.test").unwrap().to_owned();
    let mut client = UnbufferedClientConnection::new(client_cfg, sni).expect("client conn");
    let mut server = UnbufferedServerConnection::new(server_cfg).expect("server conn");

    let mut s2c_pipe: VecDeque<u8> = VecDeque::with_capacity(SOCKET_BUF_CAP);
    let mut c2s_pipe: VecDeque<u8> = VecDeque::with_capacity(64 * 1024);

    let mut wire_in = CursorBuf::new();
    wire_in.try_reserve_exact(wire_in_cap).expect("reserve wire_in");
    let mut wire_out = CursorBuf::new();
    let mut plain_in = CursorBuf::new();
    let mut srv_wire_in = CursorBuf::new();
    let mut srv_wire_out = CursorBuf::new();

    // Complete TLS 1.3 handshake first (both sides unbuffered, pure in-memory).
    let mut client_ready = false;
    let mut server_ready = false;
    for _ in 0..256 {
        // c2s -> server
        while let Some(b) = c2s_pipe.pop_front() {
            srv_wire_in.extend_from_slice(&[b]);
        }
        for _ in 0..64 {
            let UnbufferedStatus { mut discard, state } =
                server.process_tls_records(srv_wire_in.as_mut_slice());
            let mut more = true;
            match state.expect("server handshake state") {
                ConnectionState::ReadTraffic(mut t) => {
                    while let Some(r) = t.next_record() {
                        discard += r.expect("srv record").discard;
                    }
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let mut buf = [0u8; 4096];
                    match enc.encode(&mut buf) {
                        Ok(n) => srv_wire_out.extend_from_slice(&buf[..n]),
                        Err(EncodeError::InsufficientSize(need)) => {
                            let mut big = vec![0u8; need.required_size];
                            let n = enc.encode(&mut big).expect("srv encode big");
                            srv_wire_out.extend_from_slice(&big[..n]);
                        }
                        Err(e) => panic!("srv encode error: {e:?}"),
                    }
                }
                ConnectionState::TransmitTlsData(tx) => tx.done(),
                ConnectionState::BlockedHandshake => more = false,
                ConnectionState::WriteTraffic(_) => {
                    server_ready = true;
                    more = false;
                }
                _ => more = false,
            }
            srv_wire_in.consume(discard);
            if !more && discard == 0 {
                break;
            }
        }
        let mut out_tmp = [0u8; 16384];
        loop {
            let n = srv_wire_out.read_into(&mut out_tmp);
            if n == 0 {
                break;
            }
            s2c_pipe.extend(&out_tmp[..n]);
        }

        // s2c -> client.wire_in
        let room = if plain_in.len() >= queue_cap {
            0
        } else {
            wire_in_cap.saturating_sub(wire_in.len())
        };
        if room > 0 && !s2c_pipe.is_empty() {
            let take = room.min(s2c_pipe.len());
            let mut tmp = vec![0u8; take];
            for b in &mut tmp {
                *b = s2c_pipe.pop_front().unwrap();
            }
            wire_in.extend_from_slice(&tmp);
        }
        // Client poll
        for _ in 0..64 {
            let UnbufferedStatus { mut discard, state } =
                client.process_tls_records(wire_in.as_mut_slice());
            let mut more = true;
            match state.expect("client handshake state") {
                ConnectionState::ReadTraffic(mut t) => {
                    while let Some(r) = t.next_record() {
                        let r = r.expect("record");
                        discard += r.discard;
                        plain_in.extend_from_slice(r.payload);
                    }
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let mut buf = [0u8; 4096];
                    match enc.encode(&mut buf) {
                        Ok(n) => wire_out.extend_from_slice(&buf[..n]),
                        Err(EncodeError::InsufficientSize(need)) => {
                            let mut big = vec![0u8; need.required_size];
                            let n = enc.encode(&mut big).expect("encode big");
                            wire_out.extend_from_slice(&big[..n]);
                        }
                        Err(e) => panic!("encode error: {e:?}"),
                    }
                }
                ConnectionState::TransmitTlsData(tx) => tx.done(),
                ConnectionState::BlockedHandshake => more = false,
                ConnectionState::WriteTraffic(_) => {
                    client_ready = true;
                    more = false;
                }
                _ => more = false,
            }
            wire_in.consume(discard);
            if !more && discard == 0 {
                break;
            }
        }
        loop {
            let n = wire_out.read_into(&mut out_tmp);
            if n == 0 {
                break;
            }
            c2s_pipe.extend(&out_tmp[..n]);
        }
        if client_ready && server_ready && c2s_pipe.is_empty() && s2c_pipe.is_empty() {
            break;
        }
    }
    assert!(client_ready && server_ready, "TLS 1.3 handshake must complete");
    let suite = client
        .negotiated_cipher_suite()
        .expect("negotiated suite")
        .suite();

    let total_target = records * RECORD_LEN;
    let mut payload = vec![0u8; RECORD_LEN];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 17 + 3) & 0xFF) as u8;
    }

    let mut server_sent_records = 0usize;
    let mut client_recv_bytes = 0usize;
    let mut checksum = 0u64;
    let mut poll_calls = 0usize;
    let mut pump_turns = 0usize;
    let mut read_buf = vec![0u8; CLIENT_READ_CHUNK];
    let mut rx_chunk = [0u8; 16 * 1024];
    let mut enc_buf = vec![0u8; RECORD_LEN + 64];

    let started = Instant::now();
    while client_recv_bytes < total_target {
        // Fill simulated smoltcp OPEN_RX_BYTES (256 KiB) socket buffer from server.
        while server_sent_records < records && s2c_pipe.len() + RECORD_LEN + 64 <= SOCKET_BUF_CAP {
            let UnbufferedStatus { discard, state } = server.process_tls_records(&mut []);
            assert_eq!(discard, 0);
            match state.expect("server write state") {
                ConnectionState::WriteTraffic(mut wt) => {
                    let n = wt
                        .encrypt(black_box(&payload), &mut enc_buf)
                        .expect("server encrypt");
                    s2c_pipe.extend(&enc_buf[..n]);
                    server_sent_records += 1;
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let mut tmp = [0u8; 4096];
                    if let Ok(n) = enc.encode(&mut tmp) {
                        s2c_pipe.extend(&tmp[..n]);
                    }
                }
                ConnectionState::TransmitTlsData(tx) => tx.done(),
                other => panic!("unexpected server state: {other:?}"),
            }
        }

        // Simulate one `sexnet::web::Slot::pump` turn: drain s2c_pipe into `wire_in` up to `wire_room()`,
        // then run `poll()` ONCE for the batch.
        pump_turns += 1;
        loop {
            let room = if plain_in.len() >= queue_cap {
                0
            } else {
                wire_in_cap.saturating_sub(wire_in.len())
            }
            .min(rx_chunk.len());
            if room == 0 || s2c_pipe.is_empty() {
                break;
            }
            let take = room.min(s2c_pipe.len());
            for b in &mut rx_chunk[..take] {
                *b = s2c_pipe.pop_front().unwrap();
            }
            wire_in.extend_from_slice(&rx_chunk[..take]);
        }

        // One Session::poll() call.
        poll_calls += 1;
        for _ in 0..64 {
            let rx_paused = plain_in.len() >= queue_cap;
            let incoming = if rx_paused {
                &mut [][..]
            } else {
                wire_in.as_mut_slice()
            };
            let UnbufferedStatus { mut discard, state } = client.process_tls_records(incoming);
            let mut more = true;
            match state.expect("stream state") {
                ConnectionState::ReadTraffic(mut t) => {
                    while let Some(r) = t.next_record() {
                        let r = r.expect("record");
                        discard += r.discard;
                        plain_in.extend_from_slice(r.payload);
                    }
                }
                ConnectionState::WriteTraffic(_) => more = false,
                ConnectionState::EncodeTlsData(mut enc) => {
                    let mut buf = [0u8; 4096];
                    if let Ok(n) = enc.encode(&mut buf) {
                        wire_out.extend_from_slice(&buf[..n]);
                    }
                }
                ConnectionState::TransmitTlsData(tx) => tx.done(),
                _ => more = false,
            }
            wire_in.consume(discard);
            if !more && discard == 0 {
                break;
            }
        }

        // Client drains decrypted bytes in REGION_BYTES (64 KiB) chunks.
        let n = plain_in.read_into(&mut read_buf);
        if n > 0 {
            for (j, &b) in read_buf[..n].iter().enumerate() {
                let offset = (client_recv_bytes + j) % RECORD_LEN;
                debug_assert_eq!(b, payload[offset]);
            }
            // Strided chunk-independent checksum across the decrypted bytes.
            let mut idx = (64 - (client_recv_bytes % 64)) % 64;
            while idx < n {
                checksum = checksum.wrapping_add(black_box(read_buf[idx]) as u64);
                idx += 64;
            }
            client_recv_bytes += n;
        }
    }
    let elapsed_ns = started.elapsed().as_nanos();

    StreamResult {
        suite,
        elapsed_ns,
        poll_calls,
        pump_turns,
        total_bytes: client_recv_bytes,
        checksum: black_box(checksum),
    }
}

#[test]
fn suites_order_matches_crypto_cfg_and_retains_aes_gcm() {
    let cache = ClientCache::new();
    let cfg = cache
        .config_for(1_750_000_000, &[b"http/1.1"])
        .expect("client config");
    let suites: Vec<CipherSuite> = cfg
        .crypto_provider()
        .cipher_suites
        .iter()
        .map(|s| s.suite())
        .collect();
    assert_eq!(suites.len(), 9);
    assert!(suites.contains(&CipherSuite::TLS13_AES_128_GCM_SHA256));
    assert!(suites.contains(&CipherSuite::TLS13_AES_256_GCM_SHA384));
    assert!(suites.contains(&CipherSuite::TLS13_CHACHA20_POLY1305_SHA256));
    if cfg!(any(aes_force_soft, polyval_force_soft)) {
        assert_eq!(suites[0], CipherSuite::TLS13_CHACHA20_POLY1305_SHA256);
        assert_eq!(
            suites[3],
            CipherSuite::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256
        );
        assert_eq!(
            suites[4],
            CipherSuite::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256
        );
    } else {
        assert_eq!(suites[0], CipherSuite::TLS13_AES_128_GCM_SHA256);
    }
}

#[test]
fn bench_tls13_streaming_16mib_in_memory() {
    let probe =
        Session::start("bench.sexos.test", &mut [0x12u8; 32], 1_750_000_000).expect("probe");
    let wire_in_cap = probe.wire_room();
    let queue_cap = probe.send_room();
    assert_eq!(wire_in_cap, 68 * 1024);
    assert_eq!(queue_cap, 128 * 1024);

    let records = if cfg!(debug_assertions) {
        STREAM_RECORDS_DEBUG
    } else {
        STREAM_RECORDS_RELEASE
    };
    let samples = if cfg!(debug_assertions) { 1 } else { 5 };

    // Warmup
    let warm = run_in_memory_tls13_stream(wire_in_cap, queue_cap, records.min(64));
    assert_eq!(warm.total_bytes, records.min(64) * RECORD_LEN);

    let mut times_ns = Vec::with_capacity(samples);
    let mut last_polls = 0;
    let mut last_turns = 0;
    let mut last_suite = warm.suite;
    let mut last_cksum = 0;

    for _ in 0..samples {
        let r = run_in_memory_tls13_stream(wire_in_cap, queue_cap, records);
        assert_eq!(r.total_bytes, records * RECORD_LEN);
        times_ns.push(r.elapsed_ns);
        last_polls = r.poll_calls;
        last_turns = r.pump_turns;
        last_suite = r.suite;
        last_cksum = r.checksum;
    }
    if cfg!(any(aes_force_soft, polyval_force_soft)) {
        assert_eq!(last_suite, CipherSuite::TLS13_CHACHA20_POLY1305_SHA256);
    } else {
        assert_eq!(last_suite, CipherSuite::TLS13_AES_128_GCM_SHA256);
    }
    assert_eq!(last_polls, records / 4, "68 KiB WIRE_IN must batch 4x 16 KiB records per poll");

    let mib = (records * RECORD_LEN) as f64 / (1024.0 * 1024.0);
    let (min_ms, p50_ms, p99_ms) = summarize_ns(times_ns);
    let mib_s = mib / (p50_ms / 1_000.0);

    println!(
        "[bench.stream] soft_cfg={} suite={:?} WIRE_IN={} QUEUE={} records={} ({:.2} MiB)",
        cfg!(any(aes_force_soft, polyval_force_soft)),
        last_suite,
        wire_in_cap,
        queue_cap,
        records,
        mib
    );
    println!(
        "  min={:.2} ms  p50={:.2} ms  p99={:.2} ms  throughput={:.2} MiB/s  poll_calls={}  pump_turns={}  cksum={}",
        min_ms, p50_ms, p99_ms, mib_s, last_polls, last_turns, last_cksum
    );
}
