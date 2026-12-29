// SPDX-License-Identifier: GPL-3.0-only
//! Falsification micro-benchmark and counter audit for `sex-wifi` RX/TX hot paths.
//! Feeds 10,000 realistic 1,500-byte 802.11 QoS protected data MPDUs through
//! `Link::poll_with` (burst and single-frame) and 10,000 1,500-byte Ethernet
//! frames through `Link::send` + `TxQueue::release`, recording exact DMA read/write,
//! `rx_status`, `rx_free`, and MMIO doorbell counts plus min/p50/p99 timings.
use core::cell::Cell;
use core::hint::black_box;
use core::mem::size_of;
use core::sync::atomic::{fence, Ordering};
use std::time::Instant;

use sex_wifi::{
    ax, ba, bringup::Bringup, cmdq::CommandQueue, context::{self, Dma, DmaRead, Layout},
    csr::{self, Registers}, devices, ieee80211 as w, join, link::{self, Link},
    rx, scan, tx::{self, TxQueue}, ucode,
};

const AP: [u8; 6] = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
const STA: [u8; 6] = [0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0xee];
const GW: [u8; 6] = [0x02, 0x99, 0x00, 0x00, 0x00, 0x01];
const DMA_BASE: u64 = 0x2_0000_0000;
const DMA_BYTES: u64 = 4 << 20;
const ETH_LEN: usize = 1500;
const IP_LEN: usize = ETH_LEN - 14;
const FRAMES: usize = 10_000;

fn synthetic_firmware() -> Vec<u8> {
    let mut f = vec![0u8; 4];
    f.extend_from_slice(&ucode::MAGIC.to_le_bytes());
    let mut text = [0u8; 64];
    text[..12].copy_from_slice(b"77.perf.sexs");
    f.extend_from_slice(&text);
    f.extend_from_slice(&(77u32 << 8 | 1 << 24).to_le_bytes());
    f.extend_from_slice(&[0u8; 12]);
    let mut tlv = |kind: u32, data: &[u8]| {
        f.extend_from_slice(&kind.to_le_bytes());
        f.extend_from_slice(&(data.len() as u32).to_le_bytes());
        f.extend_from_slice(data);
        while f.len() % 4 != 0 {
            f.push(0);
        }
    };
    let section = |off: u32, len: usize, fill: u8| {
        let mut v = off.to_le_bytes().to_vec();
        v.extend(std::iter::repeat(fill).take(len));
        v
    };
    tlv(19, &section(0x0040_0000, 5000, 1));
    tlv(19, &section(ucode::CPU1_CPU2_SEPARATOR, 0, 0));
    tlv(19, &section(0x0080_0000, 7000, 3));
    tlv(19, &section(ucode::PAGING_SEPARATOR, 0, 0));
    tlv(19, &section(0, 4096, 4));
    tlv(36, &[83, 0, 0, 0, 0x34, 0x12, 0, 0, 77, 0, 0, 0]);
    tlv(52, &[0xee; 1234]);
    f
}

fn wifi6_elements() -> Vec<u8> {
    let mut e = vec![45, 26, 0x63, 0x01, 0x17, 0xff, 0xff];
    e.extend_from_slice(&[0; 21]);
    e.extend_from_slice(&[61, 22, 36, 0x05, 0]);
    e.extend_from_slice(&[0; 19]);
    e.extend_from_slice(&[191, 12, 0x30, 0x01, 0x80, 0x03, 0xfa, 0xff, 0, 0, 0xfa, 0xff, 0, 0]);
    e.extend_from_slice(&[192, 5, 1, 42, 0, 0xfc, 0xff]);
    e.extend_from_slice(&[255, 22, 35, 0, 0, 0x20, 0, 0, 0, 0x04, 0x20, 0x08, 0, 0, 0, 0, 0, 0, 0x80, 0, 0xfa, 0xff, 0xfa, 0xff]);
    e.extend_from_slice(&[255, 7, 36, 0, 0, 0, 9, 0xfc, 0xff]);
    e.extend_from_slice(&[221, 24, 0x00, 0x50, 0xf2, 2, 1, 1, 0, 0, 0x03, 0xa4, 0, 0, 0x27, 0xa4, 0, 0, 0x42, 0x43, 0x5e, 0, 0x62, 0x32, 0x2f, 0]);
    e
}

struct CountingDma {
    mem: Vec<u8>,
    rx_status: context::Range,
    rx_used: context::Range,
    rx_free: context::Range,
    tx_ring: context::Range,
    tx_buffers: context::Range,
    tx_byte_counts: context::Range,
    reads: Cell<u64>,
    read_bytes: Cell<u64>,
    rx_status_reads: Cell<u64>,
    rx_used_reads: Cell<u64>,
    writes: u64,
    write_bytes: u64,
    rx_free_writes: u64,
    tx_buf_writes: u64,
    tx_ring_writes: u64,
    tx_bc_writes: u64,
}

impl CountingDma {
    fn new(size: usize) -> Self {
        let z = context::Range { offset: 0, len: 0 };
        Self {
            mem: vec![0u8; size],
            rx_status: z,
            rx_used: z,
            rx_free: z,
            tx_ring: z,
            tx_buffers: z,
            tx_byte_counts: z,
            reads: Cell::new(0),
            read_bytes: Cell::new(0),
            rx_status_reads: Cell::new(0),
            rx_used_reads: Cell::new(0),
            writes: 0,
            write_bytes: 0,
            rx_free_writes: 0,
            tx_buf_writes: 0,
            tx_ring_writes: 0,
            tx_bc_writes: 0,
        }
    }

    fn bind_layout(&mut self, l: &Layout) {
        self.rx_status = l.rx_status;
        self.rx_used = l.rx_used;
        self.rx_free = l.rx_free;
        self.tx_ring = l.tx_ring;
        self.tx_buffers = l.tx_buffers;
        self.tx_byte_counts = l.tx_byte_counts;
    }

    fn reset_counts(&mut self) {
        self.reads.set(0);
        self.read_bytes.set(0);
        self.rx_status_reads.set(0);
        self.rx_used_reads.set(0);
        self.writes = 0;
        self.write_bytes = 0;
        self.rx_free_writes = 0;
        self.tx_buf_writes = 0;
        self.tx_ring_writes = 0;
        self.tx_bc_writes = 0;
    }

    fn in_range(r: context::Range, off: u64) -> bool {
        r.len > 0 && off >= r.offset && off < r.offset + r.len
    }
}

impl Dma for CountingDma {
    fn write(&mut self, offset: u64, bytes: &[u8]) {
        let o = offset as usize;
        self.mem[o..o + bytes.len()].copy_from_slice(bytes);
        // Match sexnet Pool::write Release fence per DMA write.
        fence(Ordering::Release);
        self.writes += 1;
        self.write_bytes += bytes.len() as u64;
        if Self::in_range(self.rx_free, offset) {
            self.rx_free_writes += 1;
        } else if Self::in_range(self.tx_buffers, offset) {
            self.tx_buf_writes += 1;
        } else if Self::in_range(self.tx_ring, offset) {
            self.tx_ring_writes += 1;
        } else if Self::in_range(self.tx_byte_counts, offset) {
            self.tx_bc_writes += 1;
        }
    }

    fn zero(&mut self, offset: u64, len: u64) {
        let o = offset as usize;
        self.mem[o..o + len as usize].fill(0);
        fence(Ordering::SeqCst);
    }
}

impl DmaRead for CountingDma {
    fn read(&self, offset: u64, out: &mut [u8]) {
        // Match sexnet Pool::read Acquire fence per DMA read.
        fence(Ordering::Acquire);
        let o = offset as usize;
        out.copy_from_slice(&self.mem[o..o + out.len()]);
        self.reads.set(self.reads.get() + 1);
        self.read_bytes.set(self.read_bytes.get() + out.len() as u64);
        if Self::in_range(self.rx_status, offset) {
            self.rx_status_reads.set(self.rx_status_reads.get() + 1);
        } else if Self::in_range(self.rx_used, offset) {
            self.rx_used_reads.set(self.rx_used_reads.get() + 1);
        }
    }
}

struct CountingRegs {
    reads: u64,
    writes: u64,
    tx_doorbells: u64,
    rx_kicks: u64,
}

impl CountingRegs {
    fn new() -> Self {
        Self { reads: 0, writes: 0, tx_doorbells: 0, rx_kicks: 0 }
    }
    fn reset_counts(&mut self) {
        self.reads = 0;
        self.writes = 0;
        self.tx_doorbells = 0;
        self.rx_kicks = 0;
    }
}

impl Registers for CountingRegs {
    fn read(&mut self, offset: u32) -> u32 {
        self.reads += 1;
        if offset == csr::INT { 0 } else { 0 }
    }
    fn write(&mut self, offset: u32, _value: u32) {
        self.writes += 1;
        if offset == csr::TARG_WRPTR {
            self.tx_doorbells += 1;
        } else if offset == rx::RFH_Q0_FRBDCB_WIDX_TRG {
            self.rx_kicks += 1;
        }
    }
}

/// Builds a realistic 1,500-byte Ethernet payload encapsulated as an AX210 padded
/// RX MPDU (`REPLY_RX_MPDU_CMD`), returning the template packet and offsets for
/// fast per-frame PN, SN, and reorder-word patching outside the timed region.
struct MpduTemplate {
    packet: Vec<u8>,
    sn_off: usize,
    pn_off: usize,
    reorder_off: usize,
}

fn make_mpdu_template() -> MpduTemplate {
    // 26-byte QoS Data header (From-DS, Protected), TID 0.
    let mut frame = vec![0u8; 26];
    frame[0..2].copy_from_slice(&(w::FC_QOS_DATA | w::FC_FROM_DS | w::FC_PROTECTED).to_le_bytes());
    frame[4..10].copy_from_slice(&STA);
    frame[10..16].copy_from_slice(&AP);
    frame[16..22].copy_from_slice(&GW);
    // 8-byte CCMP IV (ExtIV=1, key_id=0).
    frame.extend_from_slice(&[1, 0, 0, 0x20, 0, 0, 0, 0]);
    // 2-byte hardware pad inserted after CCMP IV (MPDU_PAD = 0x20).
    frame.extend_from_slice(&[0, 0]);
    // 8-byte LLC/SNAP (IPv4).
    frame.extend_from_slice(&[0xaa, 0xaa, 0x03, 0x00, 0x00, 0x00, 0x08, 0x00]);
    // 1,486-byte IPv4 packet (total Ethernet frame = 14 + 1486 = 1500 B).
    let mut ip = vec![0x5au8; IP_LEN];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&(IP_LEN as u16).to_be_bytes());
    frame.extend_from_slice(&ip);
    // 8-byte trailing MIC (cut off by link::declared).
    frame.extend_from_slice(&[0xee; 8]);

    // 64-byte AX210 RX MPDU descriptor.
    let mut desc = vec![0u8; 64];
    desc[0..2].copy_from_slice(&(frame.len() as u16).to_le_bytes());
    desc[3] = 0x20; // MPDU_PAD
    let status: u32 = 3 | (2 << 8) | (1 << 6) | (1 << 11); // CRC_OK | OVERRUN_OK | CCM | MIC_OK | DEC_DONE
    desc[12..16].copy_from_slice(&status.to_le_bytes());
    desc[40] = 40;
    desc[42] = 36;

    let data_len = desc.len() + frame.len();
    let mut pkt = Vec::with_capacity(8 + data_len);
    pkt.extend_from_slice(&((4 + data_len) as u32).to_le_bytes());
    pkt.extend_from_slice(&[scan::REPLY_RX_MPDU_CMD, 0, 0, 0x80]);
    pkt.extend_from_slice(&desc);
    pkt.extend_from_slice(&frame);

    MpduTemplate {
        packet: pkt,
        sn_off: 8 + 64 + 22,
        pn_off: 8 + 64 + 26,
        reorder_off: 8 + 16,
    }
}

fn patch_rx_page(
    mem: &mut [u8],
    layout: &Layout,
    rbid: u16,
    tpl: &MpduTemplate,
    pn: u64,
    sn: u16,
    baid: u8,
) {
    let off = rx::Rx::buffer(layout, rbid).offset as usize;
    let dst = &mut mem[off..off + tpl.packet.len()];
    dst.copy_from_slice(&tpl.packet);
    dst[tpl.sn_off..tpl.sn_off + 2].copy_from_slice(&((sn & 0xfff) << 4).to_le_bytes());
    let pb = pn.to_le_bytes();
    dst[tpl.pn_off] = pb[0];
    dst[tpl.pn_off + 1] = pb[1];
    dst[tpl.pn_off + 4] = pb[2];
    dst[tpl.pn_off + 5] = pb[3];
    dst[tpl.pn_off + 6] = pb[4];
    dst[tpl.pn_off + 7] = pb[5];
    let nssn = (sn.wrapping_add(1)) & 0xfff;
    let reorder = (nssn as u32) | (((sn & 0xfff) as u32) << 12) | ((baid as u32) << 24);
    dst[tpl.reorder_off..tpl.reorder_off + 4].copy_from_slice(&reorder.to_le_bytes());
}

fn setup_link() -> (Bringup, CommandQueue, Link, CountingDma, CountingRegs, Box<[ba::Slots; ba::SESSIONS]>) {
    let fw_file = synthetic_firmware();
    let fw = ucode::Firmware::parse(&fw_file).unwrap();
    let chip = devices::identify(0x2725, 0x1674, 0x420, 0x0010d000).unwrap();
    let mut dma = CountingDma::new(DMA_BYTES as usize);
    let b = Bringup::prepare(chip, &fw, &mut dma, DMA_BASE, DMA_BYTES, 0x420, 0).unwrap();
    dma.bind_layout(&b.layout);
    let cmdq = CommandQueue::new(chip.family);
    let mut target = join::Target {
        bssid: AP,
        channel: 36,
        beacon_interval: 100,
        dtim_period: 1,
        rates: 0xff0,
        basic_cck: 0,
        basic_ofdm: 0x15,
        short_slot: true,
        short_preamble: false,
        peer: ax::peer_of(&wifi6_elements()),
        ours: ax::Ours {
            tx_antennas: 3,
            rx_antennas: 3,
            max_width: ax::Width::W160,
            vht: true,
            he_ctxt: 2,
            he_mbssid: true,
            tlc: 4,
        },
    };
    let _ = &mut target;
    let mut link = Link::new(TxQueue::new(chip.family), target, STA, chip.family, true)
        .with_block_ack(2);
    // Mark multicast settled & install an active BA session on TID 0 (BAID 5).
    link.multicast = link::Setup::On;
    link.rate_control = link::RateControl::On;
    link.ba[0] = Some(ba::Session::new(0, 5, 0, ba::WINDOW as u16));

    // Allocate BA slots without placing [Slots; SESSIONS] on the stack.
    let mut v: Vec<ba::Slots> = Vec::with_capacity(ba::SESSIONS);
    for _ in 0..ba::SESSIONS {
        v.push(ba::Slots::EMPTY);
    }
    let slots: Box<[ba::Slots; ba::SESSIONS]> = v.into_boxed_slice().try_into().ok().unwrap();
    (b, cmdq, link, dma, CountingRegs::new(), slots)
}

fn summarize(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    (min, p50, p99)
}

fn run_rx_scenario(burst: usize, rounds: usize) {
    let tpl = make_mpdu_template();
    let (mut b, mut cmdq, mut link, mut dma, mut regs, mut slots) = setup_link();
    let mut next_hw_closed: usize = 0;
    let mut pn: u64 = 1;
    let mut sn: u16 = 0;

    let mut samples = Vec::with_capacity(rounds);
    let mut last_counts = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);

    for iter in 0..(rounds + 2) {
        dma.reset_counts();
        regs.reset_counts();
        let mut total_ns: u128 = 0;
        let mut delivered: usize = 0;
        let mut delivered_bytes: usize = 0;
        let dropped_before = link.dropped;

        let mut remaining = FRAMES;
        while remaining > 0 {
            let n = remaining.min(burst);
            // Harness fills `n` RX buffers & updates used ring + status (untimed).
            for k in 0..n {
                let ring_idx = (next_hw_closed + k) % context::RX_RING_COUNT;
                let rbid = ((ring_idx) % context::RX_BUFFERS) as u16;
                patch_rx_page(&mut dma.mem, &b.layout, rbid, &tpl, pn, sn, 5);
                let used_off = (b.layout.rx_used.offset + ring_idx as u64 * 32 + 4) as usize;
                dma.mem[used_off..used_off + 2].copy_from_slice(&rbid.to_le_bytes());
                pn += 1;
                sn = (sn + 1) & 0xfff;
            }
            next_hw_closed = (next_hw_closed + n) % context::RX_RING_COUNT;
            let st_off = b.layout.rx_status.offset as usize;
            dma.mem[st_off..st_off + 2].copy_from_slice(&(next_hw_closed as u16).to_le_bytes());

            let t0 = Instant::now();
            let up = link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |eth| {
                delivered += 1;
                delivered_bytes += black_box(eth.len());
                black_box(eth[14]);
            });
            total_ns += t0.elapsed().as_nanos();
            assert!(up);
            remaining -= n;
        }
        assert_eq!(delivered, FRAMES);
        assert_eq!(delivered_bytes, FRAMES * ETH_LEN);
        assert_eq!(link.dropped, dropped_before, "zero drops expected");

        if iter >= 2 {
            let ns_per_frame = total_ns as f64 / FRAMES as f64;
            samples.push(ns_per_frame);
            last_counts = (
                dma.reads.get(),
                dma.rx_status_reads.get(),
                dma.rx_used_reads.get(),
                dma.read_bytes.get(),
                dma.writes,
                dma.rx_free_writes,
                regs.reads,
                regs.rx_kicks,
            );
        }
    }

    let (min_ns, p50_ns, p99_ns) = summarize(&mut samples);
    let mib_s_p50 = (ETH_LEN as f64 / (1024.0 * 1024.0)) / (p50_ns * 1e-9);
    let mib_s_min = (ETH_LEN as f64 / (1024.0 * 1024.0)) / (min_ns * 1e-9);
    println!(
        "[bench.rx burst={burst:2}] ns/frame min={min_ns:7.1} p50={p50_ns:7.1} p99={p99_ns:7.1} | MiB/s p50={mib_s_p50:7.1} min={mib_s_min:7.1} | dma_reads={} rx_status={} rx_used={} read_B={} dma_writes={} rx_free_writes={} mmio_r={} rx_kicks={}",
        last_counts.0, last_counts.1, last_counts.2, last_counts.3,
        last_counts.4, last_counts.5, last_counts.6, last_counts.7,
    );
}

fn run_idle_poll_scenario(rounds: usize) {
    let (mut b, mut cmdq, mut link, mut dma, mut regs, mut slots) = setup_link();
    let mut samples = Vec::with_capacity(rounds);
    let mut last_reads = 0u64;
    for iter in 0..(rounds + 2) {
        dma.reset_counts();
        regs.reset_counts();
        let t0 = Instant::now();
        for _ in 0..FRAMES {
            let up = link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |e| {
                black_box(e.len());
            });
            black_box(up);
        }
        let elapsed = t0.elapsed().as_nanos();
        if iter >= 2 {
            samples.push(elapsed as f64 / FRAMES as f64);
            last_reads = dma.reads.get();
        }
    }
    let (min_ns, p50_ns, p99_ns) = summarize(&mut samples);
    println!(
        "[bench.idle_poll] ns/poll  min={min_ns:7.1} p50={p50_ns:7.1} p99={p99_ns:7.1} | dma_reads={last_reads}",
    );
}

fn run_tx_single_scenario(rounds: usize) {
    let (b, _cmdq, mut link, mut dma, mut regs, _slots) = setup_link();
    let mut eth = vec![0x33u8; ETH_LEN];
    eth[0..6].copy_from_slice(&GW);
    eth[6..12].copy_from_slice(&STA);
    eth[12..14].copy_from_slice(&[0x08, 0x00]);
    eth[14] = 0x45;
    eth[16..18].copy_from_slice(&(IP_LEN as u16).to_be_bytes());

    let mut samples = Vec::with_capacity(rounds);
    let mut last_counts = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);

    for iter in 0..(rounds + 2) {
        dma.reset_counts();
        regs.reset_counts();
        let mut total_ns: u128 = 0;
        let mut sent = 0usize;
        while sent < FRAMES {
            let chunk = (FRAMES - sent).min(16);
            let t0 = Instant::now();
            for _ in 0..chunk {
                link.send(&b, &mut regs, &mut dma, black_box(&eth)).unwrap();
            }
            let ssn = link.tx.hw;
            link.tx.release(&mut dma, &b.layout, tx::Status { index: 0, status: tx::STATUS_SUCCESS, retries: 0, ssn });
            total_ns += t0.elapsed().as_nanos();
            assert_eq!(link.tx.queued, 0);
            sent += chunk;
        }
        if iter >= 2 {
            samples.push(total_ns as f64 / FRAMES as f64);
            last_counts = (
                dma.writes,
                dma.write_bytes,
                dma.tx_buf_writes,
                dma.tx_ring_writes,
                dma.tx_bc_writes,
                regs.tx_doorbells,
            );
        }
    }
    let (min_ns, p50_ns, p99_ns) = summarize(&mut samples);
    let mib_s_p50 = (ETH_LEN as f64 / (1024.0 * 1024.0)) / (p50_ns * 1e-9);
    let mib_s_min = (ETH_LEN as f64 / (1024.0 * 1024.0)) / (min_ns * 1e-9);
    println!(
        "[bench.tx single]   ns/frame min={min_ns:7.1} p50={p50_ns:7.1} p99={p99_ns:7.1} | MiB/s p50={mib_s_p50:7.1} min={mib_s_min:7.1} | dma_writes={} write_B={} tx_buf={} tx_ring={} tx_bc={} doorbells={}",
        last_counts.0, last_counts.1, last_counts.2, last_counts.3, last_counts.4, last_counts.5,
    );
}

fn run_tx_batch_scenario(batch: usize, rounds: usize) {
    let (b, _cmdq, mut link, mut dma, mut regs, _slots) = setup_link();
    let mut eth = vec![0x33u8; ETH_LEN];
    eth[0..6].copy_from_slice(&GW);
    eth[6..12].copy_from_slice(&STA);
    eth[12..14].copy_from_slice(&[0x08, 0x00]);
    eth[14] = 0x45;
    eth[16..18].copy_from_slice(&(IP_LEN as u16).to_be_bytes());
    let refs: Vec<&[u8]> = vec![eth.as_slice(); batch];

    let mut samples = Vec::with_capacity(rounds);
    let mut last_counts = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);

    for iter in 0..(rounds + 2) {
        dma.reset_counts();
        regs.reset_counts();
        let mut total_ns: u128 = 0;
        let mut sent = 0usize;
        while sent < FRAMES {
            let chunk = (FRAMES - sent).min(batch);
            let t0 = Instant::now();
            let n = link.send_batch(&b, &mut regs, &mut dma, black_box(&refs[..chunk])).unwrap();
            assert_eq!(n, chunk);
            let ssn = link.tx.hw;
            link.tx.release(&mut dma, &b.layout, tx::Status { index: 0, status: tx::STATUS_SUCCESS, retries: 0, ssn });
            total_ns += t0.elapsed().as_nanos();
            assert_eq!(link.tx.queued, 0);
            sent += chunk;
        }
        if iter >= 2 {
            samples.push(total_ns as f64 / FRAMES as f64);
            last_counts = (
                dma.writes,
                dma.write_bytes,
                dma.tx_buf_writes,
                dma.tx_ring_writes,
                dma.tx_bc_writes,
                regs.tx_doorbells,
            );
        }
    }
    let (min_ns, p50_ns, p99_ns) = summarize(&mut samples);
    let mib_s_p50 = (ETH_LEN as f64 / (1024.0 * 1024.0)) / (p50_ns * 1e-9);
    let mib_s_min = (ETH_LEN as f64 / (1024.0 * 1024.0)) / (min_ns * 1e-9);
    println!(
        "[bench.tx batch={batch:2}] ns/frame min={min_ns:7.1} p50={p50_ns:7.1} p99={p99_ns:7.1} | MiB/s p50={mib_s_p50:7.1} min={mib_s_min:7.1} | dma_writes={} write_B={} tx_buf={} tx_ring={} tx_bc={} doorbells={}",
        last_counts.0, last_counts.1, last_counts.2, last_counts.3, last_counts.4, last_counts.5,
    );
}

#[test]
fn wifi_rx_tx_perf_bench() {
    println!(
        "[sizes] Link={} Bringup={} ba::Session={} ba::Slots={} ba::WINDOW={}",
        size_of::<Link>(),
        size_of::<Bringup>(),
        size_of::<ba::Session>(),
        size_of::<ba::Slots>(),
        ba::WINDOW,
    );
    let rounds = if cfg!(debug_assertions) { 3 } else { 11 };
    run_rx_scenario(64, rounds);
    run_rx_scenario(1, rounds);
    run_idle_poll_scenario(rounds);
    run_tx_single_scenario(rounds);
    run_tx_batch_scenario(16, rounds);
}

#[test]
fn rx_fence_hoist_and_post_batch_wraparound_both_families() {
    let fw_file = synthetic_firmware();
    let fw = ucode::Firmware::parse(&fw_file).unwrap();
    let image = fw.image();
    for family in [devices::Family::Ax210, devices::Family::Gen22000] {
        let layout = Layout::plan(family, &image, 1234, DMA_BYTES).unwrap();
        let mut dma_single = CountingDma::new(DMA_BYTES as usize);
        let mut dma_batch = CountingDma::new(DMA_BYTES as usize);
        dma_single.bind_layout(&layout);
        dma_batch.bind_layout(&layout);
        let mut rx_single = rx::Rx::new(family);
        let mut rx_batch = rx::Rx::new(family);

        // Advance `write` close to RX_RING_COUNT (512) so post_batch wraps across 511 -> 0.
        for i in 0..496u16 {
            let id = i % context::RX_BUFFERS as u16;
            rx_single.post(&mut dma_single, &layout, DMA_BASE, id);
            rx_batch.post(&mut dma_batch, &layout, DMA_BASE, id);
        }
        dma_single.reset_counts();
        dma_batch.reset_counts();

        let ids: Vec<u16> = (0..40u16).map(|k| (k * 3) % context::RX_BUFFERS as u16).collect();
        for &id in &ids {
            rx_single.post(&mut dma_single, &layout, DMA_BASE, id);
        }
        rx_batch.post_batch(&mut dma_batch, &layout, DMA_BASE, &ids);

        assert_eq!(rx_single.write, rx_batch.write);
        assert_eq!(rx_batch.write, (496 + 40) % context::RX_RING_COUNT as u16);
        let f_off = layout.rx_free.offset as usize;
        let f_len = layout.rx_free.len as usize;
        assert_eq!(&dma_single.mem[f_off..f_off + f_len], &dma_batch.mem[f_off..f_off + f_len]);
        assert_eq!(dma_single.rx_free_writes, 40);
        // 496..512 (16 entries) + 0..24 (24 entries) = 2 coalesced writes!
        assert_eq!(dma_batch.rx_free_writes, 2);

        // Verify cached `Rx::next()` reads `rx_status` only at burst start & end (2 reads for 32 frames).
        let burst = 32usize;
        for k in 0..burst {
            let rbid = (k as u16) % context::RX_BUFFERS as u16;
            if family == devices::Family::Ax210 {
                let off = (layout.rx_used.offset + k as u64 * 32 + 4) as usize;
                dma_batch.mem[off..off + 2].copy_from_slice(&rbid.to_le_bytes());
            } else {
                let off = (layout.rx_used.offset + k as u64 * 4) as usize;
                dma_batch.mem[off..off + 4].copy_from_slice(&(rbid as u32).to_le_bytes());
            }
        }
        let st = layout.rx_status.offset as usize;
        dma_batch.mem[st..st + 2].copy_from_slice(&(burst as u16).to_le_bytes());
        dma_batch.reset_counts();
        let mut got = Vec::new();
        while let Some(res) = rx_batch.next(&dma_batch, &layout) {
            got.push(res.unwrap());
        }
        assert_eq!(got.len(), burst);
        assert_eq!(dma_batch.rx_status_reads.get(), 2, "burst start + end confirmation only");
    }
}

#[test]
fn tx_batch_matches_single_and_coalesces_release_across_wrap() {
    let (b1, _, mut link_single, mut dma_single, mut regs_single, _) = setup_link();
    let (b2, _, mut link_batch, mut dma_batch, mut regs_batch, _) = setup_link();

    let mut frames_storage = Vec::new();
    for k in 0..24u8 {
        let mut eth = vec![0x40u8.wrapping_add(k); 120 + k as usize * 17];
        eth[0..6].copy_from_slice(&GW);
        eth[6..12].copy_from_slice(&STA);
        eth[12..14].copy_from_slice(&[0x08, 0x00]);
        eth[14] = 0x45;
        let ip_len = (eth.len() - 14) as u16;
        eth[16..18].copy_from_slice(&ip_len.to_be_bytes());
        frames_storage.push(eth);
    }

    // Advance both queues near ring index 248 so a 16-frame batch wraps 255 -> 0!
    for round in 0..15 {
        let batch_refs: Vec<&[u8]> = frames_storage[..16].iter().map(|v| v.as_slice()).collect();
        for &f in &batch_refs {
            link_single.send(&b1, &mut regs_single, &mut dma_single, f).unwrap();
        }
        let n = link_batch.send_batch(&b2, &mut regs_batch, &mut dma_batch, &batch_refs).unwrap();
        assert_eq!(n, 16);
        assert_eq!(link_single.tx.cur, link_batch.tx.cur);
        assert_eq!(link_single.tx.hw, link_batch.tx.hw);

        // Byte-for-byte DMA equivalence across tx_buffers, tx_ring, tx_byte_counts on wrap round.
        if round == 14 {
            for r in [b1.layout.tx_buffers, b1.layout.tx_ring, b1.layout.tx_byte_counts] {
                let (o, l) = (r.offset as usize, r.len as usize);
                assert_eq!(&dma_single.mem[o..o + l], &dma_batch.mem[o..o + l]);
            }
        }

        let ssn = link_single.tx.hw;
        link_single.tx.release(&mut dma_single, &b1.layout, tx::Status { index: 0, status: tx::STATUS_SUCCESS, retries: 0, ssn });
        link_batch.tx.release(&mut dma_batch, &b2.layout, tx::Status { index: 0, status: tx::STATUS_SUCCESS, retries: 0, ssn });
        assert_eq!(link_single.tx.queued, 0);
        assert_eq!(link_batch.tx.queued, 0);
    }

    // Wrap-around batch (cur == 240, send 24 -> wraps 255 -> 0..8): verify doorbell and bc write coalescing.
    dma_batch.reset_counts();
    regs_batch.reset_counts();
    let wrap_refs: Vec<&[u8]> = frames_storage.iter().map(|v| v.as_slice()).collect();
    assert_eq!(link_batch.tx.cur, 240);
    let n = link_batch.send_batch(&b2, &mut regs_batch, &mut dma_batch, &wrap_refs).unwrap();
    assert_eq!(n, 24);
    assert_eq!(link_batch.tx.cur, 8);
    assert_eq!(regs_batch.tx_doorbells, 1, "single doorbell for 24-frame wrapping batch");
    assert_eq!(dma_batch.tx_bc_writes, 2, "two contiguous byte-count chunks across ring wrap");
    assert_eq!(dma_batch.tx_buf_writes, 24, "single contiguous slot write per frame");

    // Coalesced release across ring wrap (240..256 + 0..8 = 2 writes).
    dma_batch.reset_counts();
    let ssn = link_batch.tx.hw;
    link_batch.tx.release(&mut dma_batch, &b2.layout, tx::Status { index: 0, status: tx::STATUS_SUCCESS, retries: 0, ssn });
    assert_eq!(link_batch.tx.queued, 0);
    assert_eq!(dma_batch.tx_bc_writes, 2, "coalesced release zeroing across ring wrap");
    let bc_off = b2.layout.tx_byte_counts.offset as usize;
    assert!(dma_batch.mem[bc_off..bc_off + 512].iter().all(|&b| b == 0));
}

#[test]
fn ba256_window_reorder_wraparound_dup_jump_and_amsdu() {
    assert_eq!(ba::WINDOW, 256);

    // 1. Mode-aware ADDBA window negotiation: HE gets 256, HT/VHT capped at 64.
    let req256 = ba::AddbaRequest { token: 1, tid: 0, amsdu: true, window: 256, timeout: 0, ssn: 4000 };
    let req0 = ba::AddbaRequest { token: 2, tid: 0, amsdu: false, window: 0, timeout: 0, ssn: 0 };
    assert_eq!(ba::window_for(&req256), 256);
    assert_eq!(ba::window_for_mode(&req256, true), 256);
    assert_eq!(ba::window_for_mode(&req256, false), 64);
    assert_eq!(ba::window_for_mode(&req0, true), 256);
    assert_eq!(ba::window_for_mode(&req0, false), 64);

    // 2. Full 256-slot out-of-order reorder across 4095 -> 0 sequence wrap-around.
    let mut s = ba::Session::new(0, 5, 4000, 256);
    let word = |sn: u16, nssn: u16| (nssn as u32 & 0xfff) | ((sn as u32 & 0xfff) << 12) | (5u32 << 24);
    let mut slot_to_sn = [u16::MAX; ba::WINDOW];
    // Deliver SN 4001..=4255 (mod 4096 -> 4001..=4095, 0..=159) in reverse order while SN 4000 is missing.
    for offset in (1u16..256).rev() {
        let sn = (4000 + offset) & 0xfff;
        match s.frame(word(sn, 4000), 0, false, false, None) {
            ba::Verdict::Hold(slot) => {
                assert_eq!(slot_to_sn[slot], u16::MAX, "no slot collision at sn={sn}");
                slot_to_sn[slot] = sn;
            }
            other => panic!("expected Hold for sn={sn}, got {other:?}"),
        }
    }
    assert_eq!(s.stored, 255);
    // Duplicate of a held frame in the upper half of the 256-bit bitmap must be dropped.
    assert_eq!(s.frame(word(159, 4000), 0, false, false, None), ba::Verdict::Drop);
    // Now SN 4000 arrives with NSSN = 160 (4000 + 256 mod 4096): holds 4000 then releases all 256 in exact order!
    let slot0 = match s.frame(word(4000, 160), 0, false, false, None) {
        ba::Verdict::Hold(slot) => slot,
        other => panic!("expected Hold for sn=4000 while 255 held, got {other:?}"),
    };
    slot_to_sn[slot0] = 4000;
    let mut out = Vec::new();
    s.release(160, |slot| out.push(slot_to_sn[slot]));
    let expected: Vec<u16> = (0u16..256).map(|k| (4000 + k) & 0xfff).collect();
    assert_eq!(out, expected);
    assert_eq!(s.stored, 0);
    assert_eq!(s.head(), 160);

    // 3. Non-power-of-two negotiated window (100) across 4095 -> 0 wrap-around: zero slot aliasing!
    let mut s100 = ba::Session::new(0, 5, 4000, 100);
    let mut seen = [false; ba::WINDOW];
    for offset in 1u16..100 {
        let sn = (4000 + offset) & 0xfff;
        let ba::Verdict::Hold(slot) = s100.frame(word(sn, 4000), 0, false, false, None) else {
            panic!("expected Hold at offset={offset} sn={sn}");
        };
        assert!(!seen[slot], "non-power-of-two wrap collision at sn={sn} slot={slot}");
        seen[slot] = true;
    }
    assert_eq!(s100.stored, 99);

    // 4. Standalone out-of-window jump: `sn` jumps +300 ahead while older frames are held.
    let mut sj = ba::Session::new(0, 5, 10, 256);
    assert!(matches!(sj.frame(word(12, 10), 0, false, false, None), ba::Verdict::Hold(_)));
    assert_eq!(sj.window_shift_target(word(310, 200), 0), Some(55));
    // Calling `frame` directly without pre-release still keeps stored/bitmap consistent.
    assert!(matches!(sj.frame(word(310, 200), 0, false, false, None), ba::Verdict::Hold(_)));
    assert_eq!(sj.head(), 55);
    assert_eq!(sj.stored, 1);

    // 5. End-to-end Link::poll_with: out-of-window jump releases older held frames BEFORE the jumped frame,
    //    AND unsplit A-MSDU subframes decapsulate cleanly without any 4 KiB `sub` buffer.
    let (mut b, mut cmdq, mut link, mut dma, mut regs, mut slots) = setup_link();
    let tpl = make_mpdu_template();
    let mut hw_closed = 0usize;
    let deliver_sn = |dma: &mut CountingDma, layout: &Layout, hw_closed: &mut usize, pn: u64, sn: u16, nssn: u16| {
        let ring_idx = *hw_closed % context::RX_RING_COUNT;
        let rbid = (ring_idx % context::RX_BUFFERS) as u16;
        patch_rx_page(&mut dma.mem, layout, rbid, &tpl, pn, sn, 5);
        // Patch NSSN explicitly and stamp IPv4 identification bytes with `sn` for order check.
        let off = rx::Rx::buffer(layout, rbid).offset as usize;
        let reorder = (nssn as u32 & 0xfff) | ((sn as u32 & 0xfff) << 12) | (5u32 << 24);
        dma.mem[off + tpl.reorder_off..off + tpl.reorder_off + 4].copy_from_slice(&reorder.to_le_bytes());
        let id_off = off + 8 + 64 + 26 + 8 + 2 + 8 + 4;
        dma.mem[id_off..id_off + 2].copy_from_slice(&sn.to_be_bytes());
        let u_off = (layout.rx_used.offset + ring_idx as u64 * 32 + 4) as usize;
        dma.mem[u_off..u_off + 2].copy_from_slice(&rbid.to_le_bytes());
        *hw_closed = (*hw_closed + 1) % context::RX_RING_COUNT;
        let st = layout.rx_status.offset as usize;
        dma.mem[st..st + 2].copy_from_slice(&(*hw_closed as u16).to_le_bytes());
    };

    // Frame 0 arrives in order (sets valid=true), frame 2 held (hole at 1), then jump to SN 300 (NSSN 301).
    deliver_sn(&mut dma, &b.layout, &mut hw_closed, 10, 0, 1);
    deliver_sn(&mut dma, &b.layout, &mut hw_closed, 12, 2, 1);
    deliver_sn(&mut dma, &b.layout, &mut hw_closed, 310, 300, 301);
    let mut got_sns = Vec::new();
    assert!(link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |eth| {
        got_sns.push(u16::from_be_bytes([eth[18], eth[19]]));
    }));
    assert_eq!(got_sns, vec![0, 2, 300], "held frame 2 released in order before jumped frame 300");
    assert_eq!(link.ba[0].unwrap().stored, 0);

    // Unsplit 2-subframe A-MSDU at SN 301 (NSSN 302) with distinct SA addresses.
    let mut f = vec![0u8; 26];
    f[0..2].copy_from_slice(&(w::FC_QOS_DATA | w::FC_FROM_DS | w::FC_PROTECTED).to_le_bytes());
    f[4..10].copy_from_slice(&STA);
    f[10..16].copy_from_slice(&AP);
    f[16..22].copy_from_slice(&AP);
    f[22..24].copy_from_slice(&(301u16 << 4).to_le_bytes());
    f[24] = 0x80; // TID 0 + A-MSDU present
    let pn = 311u64.to_le_bytes();
    f.extend_from_slice(&[pn[0], pn[1], 0, 0x20, pn[2], pn[3], pn[4], pn[5]]);
    let gw2 = [0x02, 0x99, 0, 0, 0, 2];
    for (k, (sa, tag)) in [(GW, 0x71u8), (gw2, 0x72u8)].into_iter().enumerate() {
        let mut ip = vec![tag; 28];
        ip[0] = 0x45;
        ip[2..4].copy_from_slice(&28u16.to_be_bytes());
        let mut msdu = vec![0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00];
        msdu.extend_from_slice(&ip);
        f.extend_from_slice(&STA);
        f.extend_from_slice(&sa);
        f.extend_from_slice(&(msdu.len() as u16).to_be_bytes());
        f.extend_from_slice(&msdu);
        if k == 0 { while (f.len() - 34) % 4 != 0 { f.push(0); } }
    }
    f.extend_from_slice(&[0xee; 8]);
    let mut desc = vec![0u8; 64];
    desc[0..2].copy_from_slice(&(f.len() as u16).to_le_bytes());
    let status: u32 = 3 | (2 << 8) | (1 << 6) | (1 << 11);
    desc[12..16].copy_from_slice(&status.to_le_bytes());
    let reorder: u32 = 302 | (301 << 12) | (5 << 24);
    desc[16..20].copy_from_slice(&reorder.to_le_bytes());
    let mut pkt = Vec::new();
    pkt.extend_from_slice(&((4 + desc.len() + f.len()) as u32).to_le_bytes());
    pkt.extend_from_slice(&[scan::REPLY_RX_MPDU_CMD, 0, 0, 0x80]);
    pkt.extend_from_slice(&desc);
    pkt.extend_from_slice(&f);

    let ring_idx = hw_closed % context::RX_RING_COUNT;
    let rbid = (ring_idx % context::RX_BUFFERS) as u16;
    let off = rx::Rx::buffer(&b.layout, rbid).offset as usize;
    dma.mem[off..off + pkt.len()].copy_from_slice(&pkt);
    let u_off = (b.layout.rx_used.offset + ring_idx as u64 * 32 + 4) as usize;
    dma.mem[u_off..u_off + 2].copy_from_slice(&rbid.to_le_bytes());
    hw_closed = (hw_closed + 1) % context::RX_RING_COUNT;
    let st = b.layout.rx_status.offset as usize;
    dma.mem[st..st + 2].copy_from_slice(&(hw_closed as u16).to_le_bytes());

    let mut subs: Vec<([u8; 6], u8)> = Vec::new();
    assert!(link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |eth| {
        subs.push((eth[6..12].try_into().unwrap(), eth[15]));
    }));
    assert_eq!(subs, vec![(GW, 0x71), (gw2, 0x72)]);
}

#[test]
fn ba_antipodal_sn_dup_jump_oversize_hold_and_he_vs_ht_addba() {
    let word = |sn: u16, nssn: u16| (nssn as u32 & 0xfff) | ((sn as u32 & 0xfff) << 12) | (5u32 << 24);

    // 1. Antipodal SN (`dist == 0x800`, IEEE 802.11-2020 §10.24.7.3) must be dropped
    //    (both single MPDU and A-MSDU index > 0) and must not corrupt `slot(head)`.
    for head in [0u16, 100, 2048, 4095] {
        let mut s = ba::Session::new(0, 5, head, 256);
        // Mark session valid by holding `head + 1` while `head` is still awaited.
        let next = (head + 1) & 0xfff;
        assert!(matches!(s.frame(word(next, head), 0, false, false, None), ba::Verdict::Hold(_)));
        assert_eq!(s.stored, 1);
        let antipodal = (head + 0x800) & 0xfff;
        assert_eq!(s.frame(word(antipodal, head), 0, false, false, None), ba::Verdict::Drop);
        assert_eq!(s.frame(word(antipodal, head), 0, false, false, Some((1, true))), ba::Verdict::Drop);
        assert_eq!(s.stored, 1, "antipodal SN must not allocate a reorder slot");
        assert_eq!(s.head(), head);
        // The real next frame (`sn == head`) still holds/releases cleanly.
        assert!(matches!(s.frame(word(head, (head + 2) & 0xfff), 0, false, false, None), ba::Verdict::Hold(_)));
        let mut released = 0;
        s.release((head + 2) & 0xfff, |_| released += 1);
        assert_eq!(released, 2);
        assert_eq!(s.stored, 0);
        // Also when `stored == 0`: antipodal SN is dropped and real `sn == head` passes cleanly.
        let head2 = s.head();
        let antipodal2 = (head2 + 0x800) & 0xfff;
        assert_eq!(s.frame(word(antipodal2, head2), 0, false, false, None), ba::Verdict::Drop);
        assert_eq!(s.stored, 0);
        assert_eq!(s.frame(word(head2, (head2 + 1) & 0xfff), 0, false, false, None), ba::Verdict::Pass);
        assert_eq!(s.head(), (head2 + 1) & 0xfff);
    }

    // 2. Out-of-window A-MSDU `index > 0` must not alias an in-window held slot.
    let mut sa = ba::Session::new(0, 5, 10, 256);
    assert!(matches!(sa.frame(word(12, 10), 0, false, false, None), ba::Verdict::Hold(_)));
    // `sn = 268` has `268 & 255 == 12` (same slot as held 12), `dist = 258 >= 256`.
    // It must NOT return `Verdict::Pass` by aliasing slot 12; it shifts window instead.
    assert!(matches!(sa.frame(word(268, 10), 0, false, false, Some((1, true))), ba::Verdict::Hold(_)));

    // 3. Duplicate frame ahead of window in `Link::poll_with` must NOT flush held frames.
    let (mut b, mut cmdq, mut link, mut dma, mut regs, mut slots) = setup_link();
    let tpl = make_mpdu_template();
    let mut hw_closed = 0usize;
    let push_pkt = |dma: &mut CountingDma, layout: &Layout, hw_closed: &mut usize, pkt: &[u8]| {
        let ring_idx = *hw_closed % context::RX_RING_COUNT;
        let rbid = (ring_idx % context::RX_BUFFERS) as u16;
        let off = rx::Rx::buffer(layout, rbid).offset as usize;
        dma.mem[off..off + pkt.len()].copy_from_slice(pkt);
        let u_off = (layout.rx_used.offset + ring_idx as u64 * 32 + 4) as usize;
        dma.mem[u_off..u_off + 2].copy_from_slice(&rbid.to_le_bytes());
        *hw_closed = (*hw_closed + 1) % context::RX_RING_COUNT;
        let st = layout.rx_status.offset as usize;
        dma.mem[st..st + 2].copy_from_slice(&(*hw_closed as u16).to_le_bytes());
    };
    let make_data_pkt = |pn: u64, sn: u16, nssn: u16, dup: bool| {
        let mut pkt = tpl.packet.clone();
        pkt[tpl.sn_off..tpl.sn_off + 2].copy_from_slice(&((sn & 0xfff) << 4).to_le_bytes());
        let pb = pn.to_le_bytes();
        pkt[tpl.pn_off] = pb[0];
        pkt[tpl.pn_off + 1] = pb[1];
        pkt[tpl.pn_off + 4] = pb[2];
        pkt[tpl.pn_off + 5] = pb[3];
        pkt[tpl.pn_off + 6] = pb[4];
        pkt[tpl.pn_off + 7] = pb[5];
        let reorder = (nssn as u32 & 0xfff) | ((sn as u32 & 0xfff) << 12) | (5u32 << 24);
        pkt[tpl.reorder_off..tpl.reorder_off + 4].copy_from_slice(&reorder.to_le_bytes());
        if dup {
            // Set firmware duplicate flag (bit 22) AND 802.11 FC Retry bit (byte 1 bit 3).
            let st_off = 8 + 12;
            let status = u32::from_le_bytes(pkt[st_off..st_off + 4].try_into().unwrap()) | (1 << 22);
            pkt[st_off..st_off + 4].copy_from_slice(&status.to_le_bytes());
            pkt[8 + 64 + 1] |= 0x08;
        }
        pkt
    };
    push_pkt(&mut dma, &b.layout, &mut hw_closed, &make_data_pkt(1, 0, 1, false));
    push_pkt(&mut dma, &b.layout, &mut hw_closed, &make_data_pkt(3, 2, 1, false));
    push_pkt(&mut dma, &b.layout, &mut hw_closed, &make_data_pkt(301, 300, 1, true));
    let mut got = 0usize;
    assert!(link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |_| got += 1));
    assert_eq!(got, 1, "only SN 0 delivered; duplicate SN 300 did not flush held SN 2");
    assert_eq!(link.ba[0].unwrap().head(), 1);
    assert_eq!(link.ba[0].unwrap().stored, 1);

    // 4. Oversized (> MAX_ETHERNET) non-IP/ARP/EAPOL out-of-order frame must drop safely without panicking.
    let mut big_frame = vec![0u8; 26];
    big_frame[0..2].copy_from_slice(&(w::FC_QOS_DATA | w::FC_FROM_DS | w::FC_PROTECTED).to_le_bytes());
    big_frame[4..10].copy_from_slice(&STA);
    big_frame[10..16].copy_from_slice(&AP);
    big_frame[16..22].copy_from_slice(&GW);
    big_frame[22..24].copy_from_slice(&(3u16 << 4).to_le_bytes());
    let pb = 4u64.to_le_bytes();
    big_frame.extend_from_slice(&[pb[0], pb[1], 0, 0x20, pb[2], pb[3], pb[4], pb[5]]);
    // Unknown EtherType 0x88cc with 1,540-byte payload => 1,554-byte Ethernet frame > MAX_ETHERNET (1,514).
    big_frame.extend_from_slice(&[0xaa, 0xaa, 3, 0, 0, 0, 0x88, 0xcc]);
    big_frame.extend_from_slice(&vec![0xab; 1540]);
    let mut big_desc = vec![0u8; 64];
    big_desc[0..2].copy_from_slice(&(big_frame.len() as u16).to_le_bytes());
    let ok_status: u32 = 3 | (2 << 8) | (1 << 6) | (1 << 11);
    big_desc[12..16].copy_from_slice(&ok_status.to_le_bytes());
    big_desc[16..20].copy_from_slice(&word(3, 1).to_le_bytes());
    let mut big_pkt = Vec::new();
    big_pkt.extend_from_slice(&((4 + big_desc.len() + big_frame.len()) as u32).to_le_bytes());
    big_pkt.extend_from_slice(&[scan::REPLY_RX_MPDU_CMD, 0, 0, 0x80]);
    big_pkt.extend_from_slice(&big_desc);
    big_pkt.extend_from_slice(&big_frame);
    let dropped_before = link.dropped;
    push_pkt(&mut dma, &b.layout, &mut hw_closed, &big_pkt);
    push_pkt(&mut dma, &b.layout, &mut hw_closed, &make_data_pkt(2, 1, 4, false));
    let mut delivered_after = 0usize;
    assert!(link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |_| delivered_after += 1));
    assert_eq!(delivered_after, 2, "SN 1 and SN 2 delivered cleanly; oversized SN 3 dropped without panic");
    assert_eq!(link.dropped, dropped_before + 1);
    assert_eq!(link.ba[0].unwrap().stored, 0);

    // 5. End-to-end Link ADDBA negotiation: HE negotiates 256 while HT/VHT caps at 64.
    for (is_he, want_window) in [(true, 256u16), (false, 64u16)] {
        let (mut b, mut cmdq, mut link, mut dma, mut regs, mut slots) = setup_link();
        if !is_he {
            // Strip HE elements from a fresh Link so `target.mode().he == false` while `ht == true`.
            let mut peer = ax::peer_of(&wifi6_elements());
            peer.he = None;
            peer.he_op = None;
            let target = join::Target {
                bssid: AP,
                channel: 36,
                beacon_interval: 100,
                dtim_period: 1,
                rates: 0xff0,
                basic_cck: 0,
                basic_ofdm: 0x15,
                short_slot: true,
                short_preamble: false,
                peer,
                ours: ax::Ours { tx_antennas: 3, rx_antennas: 3, max_width: ax::Width::W80, vht: true, he_ctxt: 0, he_mbssid: false, tlc: 4 },
            };
            assert!(target.mode().ht && !target.mode().he);
            link = Link::new(TxQueue::new(devices::Family::Ax210), target, STA, devices::Family::Ax210, true).with_block_ack(2);
            link.multicast = link::Setup::On;
            link.rate_control = link::RateControl::On;
        } else {
            link.ba = [None; ba::SESSIONS];
        }
        let mut hw_closed = 0usize;
        // Build ADDBA Request Action frame asking for TID 0, window = 256, SSN = 42.
        let mut req_frame = vec![0u8; 24];
        req_frame[0..2].copy_from_slice(&ba::FC_ACTION.to_le_bytes());
        req_frame[4..10].copy_from_slice(&STA);
        req_frame[10..16].copy_from_slice(&AP);
        req_frame[16..22].copy_from_slice(&AP);
        let params: u16 = (1 << 1) | (256 << 6);
        req_frame.extend_from_slice(&[
            ba::CATEGORY_BLOCK_ACK, ba::ADDBA_REQUEST, 9,
            params as u8, (params >> 8) as u8, 0, 0,
            (42u16 << 4) as u8, ((42u16 << 4) >> 8) as u8,
        ]);
        let mut desc = vec![0u8; 64];
        desc[0..2].copy_from_slice(&(req_frame.len() as u16).to_le_bytes());
        desc[12..16].copy_from_slice(&3u32.to_le_bytes());
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&((4 + desc.len() + req_frame.len()) as u32).to_le_bytes());
        pkt.extend_from_slice(&[scan::REPLY_RX_MPDU_CMD, 0, 0, 0x80]);
        pkt.extend_from_slice(&desc);
        pkt.extend_from_slice(&req_frame);
        push_pkt(&mut dma, &b.layout, &mut hw_closed, &pkt);

        // Poll 1: parses ADDBA Request and sends RX_BAID_ALLOCATION_CONFIG_CMD to firmware.
        assert!(link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 1000, Some(&mut slots), |_| {}));
        let sent_cmd = cmdq.pending.expect("RX_BAID_ALLOCATION_CONFIG_CMD queued");
        assert_eq!(sent_cmd.opcode, ba::RX_BAID_ALLOCATION_CONFIG_CMD);
        let cmd_buf_off = sex_wifi::cmdq::CommandQueue::buffer(&b.layout, sent_cmd.index as u16).offset as usize + sex_wifi::hcmd::WIDE_HEADER;
        let fw_window = u16::from_le_bytes([dma.mem[cmd_buf_off + 14], dma.mem[cmd_buf_off + 15]]);
        assert_eq!(fw_window, want_window, "firmware BAID command window (is_he={is_he})");

        // Answer firmware command with BAID = 5.
        let mut ans = Vec::new();
        ans.extend_from_slice(&(8u32).to_le_bytes());
        ans.extend_from_slice(&[ba::RX_BAID_ALLOCATION_CONFIG_CMD, sex_wifi::hcmd::DATA_PATH_GROUP, sent_cmd.index, 0]);
        ans.extend_from_slice(&5u32.to_le_bytes());
        push_pkt(&mut dma, &b.layout, &mut hw_closed, &ans);

        // Poll 2: installs BA session and transmits ADDBA Response frame on TX queue.
        assert!(link.poll_with(&mut b, &mut cmdq, &mut regs, &mut dma, 2000, Some(&mut slots), |_| {}));
        let sess = link.ba[0].expect("BA session active");
        assert_eq!(sess.window, want_window, "session window (is_he={is_he})");
        assert_eq!(link.tx.sent, 1, "ADDBA response transmitted");
        // Inspect the transmitted ADDBA Response frame in TX buffer slot 0:
        // [CMD_HEADER(4) | GEN3_BYTES(28) | MGMT_HEADER(24) | body(9)].
        let tx_off = b.layout.tx_buffers.offset as usize + tx::CMD_HEADER + tx::GEN3_BYTES + w::MGMT_HEADER;
        assert_eq!(&dma.mem[tx_off..tx_off + 3], &[ba::CATEGORY_BLOCK_ACK, ba::ADDBA_RESPONSE, 9]);
        let resp_status = u16::from_le_bytes([dma.mem[tx_off + 3], dma.mem[tx_off + 4]]);
        let resp_params = u16::from_le_bytes([dma.mem[tx_off + 5], dma.mem[tx_off + 6]]);
        assert_eq!(resp_status, ba::STATUS_SUCCESS);
        assert_eq!(resp_params, (1 << 1) | (want_window << 6), "wire ADDBA response window (is_he={is_he})");
    }
}
