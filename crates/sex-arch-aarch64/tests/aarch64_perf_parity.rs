// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, adversarial hardening, and release `black_box` microbenchmarks
//! for `sex-arch-aarch64` (`dtb_boot`, `gicv3_timer`, `paging_mmu`, `virtio_mmio`).

use std::hint::black_box;
use std::time::Instant;

use sex_arch_aarch64::dtb_boot::{
    Aarch64BootInfo, FDT_BEGIN_NODE, FDT_END, FDT_HEADER_SIZE, FDT_MAGIC, FDT_PROP,
    FdtBuilder, FdtError, FdtTree, FdtView, MAX_FDT_DEPTH, MAX_FDT_PROPS_PER_NODE,
    MAX_MEM_RSV_ENTRIES,
};
use sex_arch_aarch64::gicv3_timer::{
    GicError, GicV3, IDLE_PRIORITY, INTID_NON_SECURE_PHYS_TIMER, INTID_SPURIOUS, SPI_MAX, SPI_MIN,
    Sgi1r, TimerFreqHz,
};
use sex_arch_aarch64::paging_mmu::{
    Aarch64AddressSpace, AccessPerms, Asid, BLOCK_SIZE_2M, MAX_PA_48BIT, MairEl1Config, MapError,
    MapFlags, MemoryAttrIdx, PAGE_SIZE_4K, Shareability, TTBR0_MAX_VA, TTBR1_MIN_VA,
    TcrEl1Config, TlbiOp,
};
use sex_arch_aarch64::virtio_mmio::{
    SplitVirtqueue, VRING_DESC_F_INDIRECT, VRING_DESC_F_NEXT, VirtioBlkRequest, VirtioError,
    VirtioNetHdr, VirtqBuffer, VirtqUsedElem,
};

fn build_rich_qemu_virt_dtb() -> Vec<u8> {
    let mut b = FdtBuilder::new();
    b.boot_cpuid_phys(0);
    b.add_mem_reservation(0x4000_0000, 0x0001_0000);
    b.add_mem_reservation(0x4800_0000, 0x0020_0000);

    b.begin_node("")
        .prop_str("compatible", "linux,dummy-virt")
        .prop_str("model", "linux,dummy-virt")
        .prop_u32("#address-cells", 2)
        .prop_u32("#size-cells", 2);

    b.begin_node("chosen")
        .prop_str(
            "bootargs",
            "console=ttyAMA0 earlycon=pl011,0x09000000 root=/dev/vda",
        )
        .prop_str("stdout-path", "/pl011@9000000:115200n8")
        .end_node();

    b.begin_node("memory@40000000")
        .prop_str("device_type", "memory")
        .prop_reg(&[(0x4000_0000, 0x1_0000_0000)], 2, 2)
        .end_node();

    b.begin_node("cpus")
        .prop_u32("#address-cells", 1)
        .prop_u32("#size-cells", 0);
    for id in 0u32..8 {
        let name = format!("cpu@{}", id);
        b.begin_node(&name)
            .prop_str("device_type", "cpu")
            .prop_str("compatible", "arm,cortex-a72")
            .prop_str("enable-method", "psci")
            .prop_u32("reg", id)
            .end_node();
    }
    b.end_node();

    b.begin_node("intc@8000000")
        .prop_str("compatible", "arm,gic-v3")
        .prop_u32("#interrupt-cells", 3)
        .prop_empty("interrupt-controller")
        .prop_reg(
            &[(0x0800_0000, 0x0001_0000), (0x080A_0000, 0x00F6_0000)],
            2,
            2,
        )
        .end_node();

    b.begin_node("pl011@9000000")
        .prop_str_list("compatible", &["arm,pl011", "arm,primecell"])
        .prop_reg(&[(0x0900_0000, 0x1000)], 2, 2)
        .prop_u32_list("interrupts", &[0, 1, 4])
        .end_node();

    for slot in 0u64..32 {
        let base = 0x0A00_0000 + slot * 0x200;
        let name = format!("virtio_mmio@{:x}", base);
        b.begin_node(&name)
            .prop_str("compatible", "virtio,mmio")
            .prop_reg(&[(base, 0x200)], 2, 2)
            .prop_u32_list("interrupts", &[0, 16 + (slot as u32), 1])
            .end_node();
    }

    for i in 0u32..32 {
        let name = format!("gpio-line@{}", i);
        b.begin_node(&name)
            .prop_str_list("compatible", &["arm,pl061", "arm,primecell"])
            .prop_reg(&[(0x0903_0000 + (i as u64) * 0x1000, 0x1000)], 2, 2)
            .prop_u32("phandle", 100 + i)
            .prop_str("status", "okay")
            .end_node();
    }

    b.end_node();
    b.finish()
}

// ============================================================================
// 1. DTB Streaming vs AST Parity & Adversarial Malformed DTB Hardening
// ============================================================================

#[test]
fn dtb_streaming_vs_ast_bit_exact_parity() {
    let dtb = build_rich_qemu_virt_dtb();
    let tree = FdtTree::parse(&dtb).expect("AST parse");
    let ast_info = Aarch64BootInfo::from_fdt(&tree).expect("AST boot info");
    let stream_info = Aarch64BootInfo::from_dtb(&dtb).expect("streaming boot info");
    assert_eq!(stream_info, ast_info);

    let view = FdtView::parse(&dtb).expect("FdtView parse");
    assert_eq!(view.header(), tree.header);
    assert_eq!(view.mem_reservation_count(), tree.mem_reservations.len());
    let view_rsvs: Vec<_> = view.iter_mem_reservations().collect();
    assert_eq!(view_rsvs, tree.mem_reservations);

    // Zero-alloc find_prop_by_path parity against FdtTree::find_node
    for (path, prop) in [
        ("/", "model"),
        ("/chosen", "bootargs"),
        ("/chosen", "stdout-path"),
        ("/cpus/cpu@3", "enable-method"),
        ("/pl011@9000000", "compatible"),
        ("/virtio_mmio@a003e00", "interrupts"),
        ("/nonexistent", "reg"),
    ] {
        let expected = tree
            .find_node(path)
            .and_then(|n| n.prop(prop))
            .map(|p| p.value.as_slice());
        let actual = view
            .find_prop_by_path(path, prop)
            .expect("valid view lookup");
        assert_eq!(actual, expected, "mismatch for {path}:{prop}");
    }
}

#[test]
fn dtb_chosen_after_uart_and_nested_buses_parity() {
    let mut b = FdtBuilder::new();
    b.boot_cpuid_phys(3);
    b.begin_node("")
        .prop_u32("#address-cells", 2)
        .prop_u32("#size-cells", 2);

    // Nested bus with 1-cell addresses & sizes, containing UART + VirtIO
    b.begin_node("soc")
        .prop_u32("#address-cells", 1)
        .prop_u32("#size-cells", 1);
    b.begin_node("uart@1000")
        .prop_str("compatible", "arm,pl011")
        .prop_reg(&[(0x0900_0000, 0x1000)], 1, 1)
        .end_node();
    b.begin_node("uart@2000")
        .prop_str_list("compatible", &["vendor,custom", "arm,pl011"])
        .prop_reg(&[(0x0902_0000, 0x1000)], 1, 1)
        .end_node();
    b.begin_node("vdev@3000")
        .prop_str("compatible", "virtio,mmio")
        .prop_reg(&[(0x0A10_0000, 0x200)], 1, 1)
        .prop_u32_list("interrupts", &[1, 14, 4]) // PPI 14 + 16 = 30
        .end_node();
    b.end_node(); // /soc

    // /chosen appears AFTER /soc/uart@2000 and picks the second UART!
    b.begin_node("chosen")
        .prop_str("bootargs", "first-wins")
        .prop_str("bootargs", "second-ignored")
        .prop_str("stdout-path", "/soc/uart@2000:921600n8")
        .end_node();

    // Non-spec late #size-cells after child node triggers parity fallback safely
    b.end_node();
    let dtb = b.finish();

    let ast = Aarch64BootInfo::from_fdt(&FdtTree::parse(&dtb).unwrap()).unwrap();
    let stream = Aarch64BootInfo::from_dtb(&dtb).unwrap();
    assert_eq!(stream, ast);
    assert_eq!(stream.bootargs.as_deref(), Some("first-wins"));
    assert_eq!(
        stream.pl011_uart.as_ref().map(|u| u.node_path.as_str()),
        Some("/soc/uart@2000")
    );
    assert_eq!(stream.virtio_mmio[0].irq, Some(30));

    // Explicit non-spec DTB with #address-cells declared AFTER a child node:
    let mut late = FdtBuilder::new();
    late.begin_node("");
    late.begin_node("memory@10000000")
        .prop_str("device_type", "memory")
        .prop_reg(&[(0x1000_0000, 0x0400_0000)], 1, 1)
        .end_node();
    late.prop_u32("#address-cells", 1)
        .prop_u32("#size-cells", 1)
        .end_node();
    let late_dtb = late.finish();
    let ast_late = Aarch64BootInfo::from_fdt(&FdtTree::parse(&late_dtb).unwrap()).unwrap();
    let stream_late = Aarch64BootInfo::from_dtb(&late_dtb).unwrap();
    assert_eq!(stream_late, ast_late);
    assert_eq!(stream_late.total_memory_bytes, 0x0400_0000);
}

#[test]
fn dtb_adversarial_malformed_corpus_exact_error_parity() {
    let base = build_rich_qemu_virt_dtb();
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();

    // 1. Empty & short headers
    cases.push(("empty", vec![]));
    cases.push(("39_bytes", vec![0u8; 39]));

    // 2. Bad magic
    let mut bad_magic = base.clone();
    bad_magic[0..4].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    cases.push(("bad_magic", bad_magic));

    // 3. totalsize = u32::MAX
    let mut huge_total = base.clone();
    huge_total[4..8].copy_from_slice(&u32::MAX.to_be_bytes());
    cases.push(("totalsize_u32_max", huge_total));

    // 4. off_dt_struct + size_dt_struct u32 overflow
    let mut struct_ovf = base.clone();
    struct_ovf[8..12].copy_from_slice(&0xFFFF_FFF0u32.to_be_bytes());
    struct_ovf[36..40].copy_from_slice(&0x100u32.to_be_bytes());
    cases.push(("struct_u32_overflow", struct_ovf));

    // 5. off_dt_strings + size_dt_strings u32 overflow
    let mut str_ovf = base.clone();
    str_ovf[12..16].copy_from_slice(&0xFFFF_FFF0u32.to_be_bytes());
    str_ovf[32..36].copy_from_slice(&0x100u32.to_be_bytes());
    cases.push(("strings_u32_overflow", str_ovf));

    // 6. Invalid UTF-8 in node name
    let mut bad_utf8_node = base.clone();
    let off_struct = u32::from_be_bytes(base[8..12].try_into().unwrap()) as usize;
    // Root node name is at off_struct + 4 (empty ""); inject 0xFF before NUL in first child or root
    bad_utf8_node[off_struct + 4] = 0xFF;
    bad_utf8_node[off_struct + 5] = 0x00;
    cases.push(("invalid_utf8_node_name", bad_utf8_node));

    // 7. Invalid UTF-8 in property name in dt_strings
    let mut bad_utf8_prop = base.clone();
    let off_strings = u32::from_be_bytes(base[12..16].try_into().unwrap()) as usize;
    bad_utf8_prop[off_strings] = 0xFF;
    cases.push(("invalid_utf8_prop_name", bad_utf8_prop));

    // 8. FDT_PROP val_len = u32::MAX (overflow on cursor + val_len)
    let mut prop_len_ovf = base.clone();
    // Root BEGIN_NODE (4) + "" padded (4) => first FDT_PROP at +8, val_len at +12
    prop_len_ovf[off_struct + 12..off_struct + 16].copy_from_slice(&u32::MAX.to_be_bytes());
    cases.push(("prop_val_len_u32_max", prop_len_ovf));

    // 9. Unknown token
    let mut bad_tok = base.clone();
    bad_tok[off_struct..off_struct + 4].copy_from_slice(&0x0000_0077u32.to_be_bytes());
    cases.push(("unknown_token", bad_tok));

    // 10. Property outside node
    let mut prop_outside = Vec::new();
    let mut hdr = [0u8; FDT_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&FDT_MAGIC.to_be_bytes());
    let off_rsv = FDT_HEADER_SIZE as u32;
    let off_st = off_rsv + 16;
    let st_bytes: Vec<u8> = [FDT_PROP, 0, 0, FDT_END]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
    let off_str = off_st + st_bytes.len() as u32;
    let str_bytes = b"a\0";
    let total = off_str + str_bytes.len() as u32;
    hdr[4..8].copy_from_slice(&total.to_be_bytes());
    hdr[8..12].copy_from_slice(&off_st.to_be_bytes());
    hdr[12..16].copy_from_slice(&off_str.to_be_bytes());
    hdr[16..20].copy_from_slice(&off_rsv.to_be_bytes());
    hdr[20..24].copy_from_slice(&17u32.to_be_bytes());
    hdr[24..28].copy_from_slice(&16u32.to_be_bytes());
    hdr[32..36].copy_from_slice(&(str_bytes.len() as u32).to_be_bytes());
    hdr[36..40].copy_from_slice(&(st_bytes.len() as u32).to_be_bytes());
    prop_outside.extend_from_slice(&hdr);
    prop_outside.extend_from_slice(&[0u8; 16]);
    prop_outside.extend_from_slice(&st_bytes);
    prop_outside.extend_from_slice(str_bytes);
    cases.push(("prop_outside_node", prop_outside));

    // 11. Multiple root nodes
    let mut two_roots = FdtBuilder::new();
    two_roots.begin_node("").end_node().begin_node("").end_node();
    cases.push(("multiple_roots", two_roots.finish()));

    // 12. Unclosed node at FDT_END
    let mut unclosed = FdtBuilder::new();
    unclosed.begin_node("");
    cases.push(("unclosed_root", unclosed.finish()));

    // 13. Unexpected FDT_END_NODE
    let mut extra_end = FdtBuilder::new();
    extra_end.begin_node("").end_node().end_node();
    cases.push(("unexpected_end_node", extra_end.finish()));

    // 14. Missing root node (only FDT_END)
    let empty_tree = FdtBuilder::new();
    cases.push(("missing_root", empty_tree.finish()));

    // 15. Too many memory reservations (> MAX_MEM_RSV_ENTRIES)
    let mut many_rsv = FdtBuilder::new();
    for i in 0..=(MAX_MEM_RSV_ENTRIES as u64) {
        many_rsv.add_mem_reservation(0x4000_0000 + i * 0x1000, 0x1000);
    }
    many_rsv.begin_node("").end_node();
    cases.push(("too_many_rsv", many_rsv.finish()));

    // 16. Too many properties per node (> MAX_FDT_PROPS_PER_NODE)
    let mut many_props = FdtBuilder::new();
    many_props.begin_node("");
    for _ in 0..=MAX_FDT_PROPS_PER_NODE {
        many_props.prop_empty("p");
    }
    many_props.end_node();
    cases.push(("too_many_props", many_props.finish()));

    // 17. Depth limit exceeded
    let mut deep = FdtBuilder::new();
    deep.begin_node("");
    for i in 0..MAX_FDT_DEPTH {
        deep.begin_node(&format!("d{}", i));
    }
    for _ in 0..=MAX_FDT_DEPTH {
        deep.end_node();
    }
    cases.push(("depth_exceeded", deep.finish()));

    // 18. Malformed `reg` property length not divisible by cell stride
    let mut bad_reg = FdtBuilder::new();
    bad_reg
        .begin_node("")
        .prop_u32("#address-cells", 2)
        .prop_u32("#size-cells", 2)
        .begin_node("memory@40000000")
        .prop_str("device_type", "memory")
        .prop_bytes("reg", &[1, 2, 3, 4, 5])
        .end_node()
        .end_node();
    cases.push(("malformed_reg", bad_reg.finish()));

    // 19. Structural error AFTER malformed reg -> structural error must take precedence!
    let mut reg_then_bad = FdtBuilder::new();
    reg_then_bad
        .begin_node("")
        .prop_u32("#address-cells", 2)
        .prop_u32("#size-cells", 2)
        .begin_node("memory@40000000")
        .prop_str("device_type", "memory")
        .prop_bytes("reg", &[1, 2, 3])
        .end_node(); // deliberately unclosed root!
    cases.push(("reg_then_unclosed_root", reg_then_bad.finish()));

    // Also test trailing garbage padding truncation (FDT_BEGIN_NODE without 4-byte align room)
    let mut trunc_pad = Vec::new();
    let st_short: Vec<u8> = [
        FDT_BEGIN_NODE.to_be_bytes().as_slice(),
        b"ab\0", // 7 bytes total — missing 1 padding byte to align to 4!
    ]
    .concat();
    let mut hdr2 = [0u8; FDT_HEADER_SIZE];
    hdr2[0..4].copy_from_slice(&FDT_MAGIC.to_be_bytes());
    let off_st2 = (FDT_HEADER_SIZE + 16) as u32;
    let off_str2 = off_st2 + st_short.len() as u32;
    hdr2[4..8].copy_from_slice(&off_str2.to_be_bytes());
    hdr2[8..12].copy_from_slice(&off_st2.to_be_bytes());
    hdr2[12..16].copy_from_slice(&off_str2.to_be_bytes());
    hdr2[16..20].copy_from_slice(&(FDT_HEADER_SIZE as u32).to_be_bytes());
    hdr2[20..24].copy_from_slice(&17u32.to_be_bytes());
    hdr2[24..28].copy_from_slice(&16u32.to_be_bytes());
    hdr2[32..36].copy_from_slice(&0u32.to_be_bytes());
    hdr2[36..40].copy_from_slice(&(st_short.len() as u32).to_be_bytes());
    trunc_pad.extend_from_slice(&hdr2);
    trunc_pad.extend_from_slice(&[0u8; 16]);
    trunc_pad.extend_from_slice(&st_short);
    cases.push(("truncated_node_pad", trunc_pad));

    for (label, blob) in cases {
        let ast_res = FdtTree::parse(&blob).and_then(|t| Aarch64BootInfo::from_fdt(&t));
        let stream_res = Aarch64BootInfo::from_dtb(&blob);
        assert!(
            ast_res.is_err(),
            "case `{label}` expected Err, got {:?}",
            ast_res
        );
        assert_eq!(
            stream_res, ast_res,
            "streaming vs AST error mismatch on case `{label}`"
        );
    }

    // Confirm exact error variant on precedence case
    assert_eq!(
        Aarch64BootInfo::from_dtb(&{
            let mut b = FdtBuilder::new();
            b.begin_node("")
                .begin_node("memory@0")
                .prop_bytes("reg", &[1, 2, 3])
                .end_node();
            b.finish()
        }),
        Err(FdtError::UnclosedNodesAtEnd)
    );
}

// ============================================================================
// 2. GICv3 Bitmap Arbitration & Timer Exactness / Overflow Hardening
// ============================================================================

#[test]
fn gicv3_full_988_spi_arbitration_and_deep_nesting_parity() {
    let mut gic = GicV3::new(4);

    // Enable & route SPIs across all 16 bitmap words (32..=1019) to different CPUs.
    for intid in SPI_MIN..=SPI_MAX {
        let cpu = (intid as usize) & 3;
        gic.route_spi(intid, cpu).unwrap();
        gic.enable_irq(cpu, intid).unwrap();
        // Priority cycles across 0x10..0xF0 so tie-breaking & priority ordering both trigger.
        let prio = 0x10 + ((intid * 7) % 220) as u8;
        gic.set_priority(cpu, intid, prio).unwrap();
    }

    // Assert 40 SPIs + 8 private IRQs on CPU 0 and verify strict (prio, intid) delivery order.
    let mut expected: Vec<(u8, u32)> = Vec::new();
    for p in [0u32, 3, 15, 16, 26, 27, 29, 30] {
        let prio = 0x20 + ((p * 13) % 180) as u8;
        gic.enable_irq(0, p).unwrap();
        gic.set_priority(0, p, prio).unwrap();
        gic.set_pending(0, p).unwrap();
        expected.push((prio, p));
    }
    for step in 0..40u32 {
        let intid = SPI_MIN + step * 24; // all divisible by 4 -> routed to CPU 0
        if intid <= SPI_MAX {
            gic.set_pending(0, intid).unwrap();
            expected.push((gic.gicd.priority(intid).unwrap(), intid));
        }
    }
    // Also set pending SPIs routed to CPU 1..3 — must NEVER leak to CPU 0.
    for intid in [33u32, 34, 35, 501, 1019] {
        gic.set_pending(0, intid).unwrap();
    }

    expected.sort();
    for &(_, want_id) in &expected {
        assert_eq!(gic.read_iar1(0).unwrap(), want_id);
        gic.write_eoir1(0, want_id).unwrap();
    }
    assert_eq!(gic.read_iar1(0).unwrap(), INTID_SPURIOUS);

    // Deep nesting (> 16 levels) to exercise Icc inline -> overflow stack spill & unwind!
    let mut nested_ids = Vec::new();
    for depth in 0..24u32 {
        let intid = SPI_MIN + depth * 4;
        let prio = 0xF0 - (depth as u8) * 8; // strictly decreasing (higher priority)
        gic.set_priority(0, intid, prio).unwrap();
        gic.set_pending(0, intid).unwrap();
        assert_eq!(gic.read_iar1(0).unwrap(), intid);
        assert_eq!(gic.icc(0).unwrap().active_depth(), (depth + 1) as usize);
        assert_eq!(gic.icc(0).unwrap().running_priority(), prio);
        nested_ids.push((intid, prio));
    }
    // Unwind one out-of-order entry from inline portion while overflow is non-empty,
    // then unwind the rest in LIFO order.
    let mid_id = nested_ids.remove(4).0;
    gic.write_eoir1(0, mid_id).unwrap();
    assert_eq!(gic.icc(0).unwrap().active_depth(), 23);

    while let Some((id, _)) = nested_ids.pop() {
        gic.write_eoir1(0, id).unwrap();
        let expected_rpr = nested_ids.last().map(|x| x.1).unwrap_or(IDLE_PRIORITY);
        assert_eq!(gic.icc(0).unwrap().running_priority(), expected_rpr);
    }
    assert_eq!(gic.icc(0).unwrap().active_depth(), 0);

    // SGI targeted with empty target list delivers 0; invalid CPU/SGI errors preserved.
    let empty_sgi = Sgi1r::targeted(1, 0).unwrap();
    assert_eq!(gic.write_sgi1r(0, empty_sgi).unwrap(), 0);
    assert_eq!(gic.read_iar1(99), Err(GicError::InvalidCpu(99)));
}

#[test]
fn timer_freq_conversions_bit_exact_against_u128_oracle() {
    fn ref_ticks_to_ns(hz: u64, ticks: u64) -> u64 {
        if hz == 0 {
            return if ticks == 0 { 0 } else { u64::MAX };
        }
        let v = ((ticks as u128) * 1_000_000_000u128) / (hz as u128);
        if v > u64::MAX as u128 { u64::MAX } else { v as u64 }
    }
    fn ref_ns_to_ticks(hz: u64, ns: u64) -> u64 {
        let v = ((ns as u128) * (hz as u128)) / 1_000_000_000u128;
        if v > u64::MAX as u128 { u64::MAX } else { v as u64 }
    }
    fn ref_ticks_to_us(hz: u64, ticks: u64) -> u64 {
        if hz == 0 {
            return if ticks == 0 { 0 } else { u64::MAX };
        }
        let v = ((ticks as u128) * 1_000_000u128) / (hz as u128);
        if v > u64::MAX as u128 { u64::MAX } else { v as u64 }
    }
    fn ref_us_to_ticks(hz: u64, us: u64) -> u64 {
        let v = ((us as u128) * (hz as u128)) / 1_000_000u128;
        if v > u64::MAX as u128 { u64::MAX } else { v as u64 }
    }

    let freqs = [
        0u64,
        1,
        24_000_000,
        62_500_000,
        100_000_000,
        19_200_000,
        37_123_457,
        1_000_000_000,
        u64::MAX,
    ];
    let inputs = [
        0u64,
        1,
        2,
        3,
        23,
        24,
        25,
        124,
        125,
        126,
        999,
        1_000,
        4_166,
        1_000_000,
        1_000_000_000,
        u64::MAX / 125,
        u64::MAX / 125 + 1,
        u64::MAX / 24,
        u64::MAX / 16,
        u64::MAX / 10,
        u64::MAX / 3,
        u64::MAX / 3 + 1,
        u64::MAX / 2,
        u64::MAX / 2 + 1,
        u64::MAX - 1,
        u64::MAX,
    ];

    for hz in freqs {
        let f = TimerFreqHz(hz);
        for val in inputs {
            assert_eq!(f.ticks_to_ns(val), ref_ticks_to_ns(hz, val), "t2ns hz={hz} v={val}");
            assert_eq!(f.ns_to_ticks(val), ref_ns_to_ticks(hz, val), "ns2t hz={hz} v={val}");
            assert_eq!(f.ticks_to_us(val), ref_ticks_to_us(hz, val), "t2us hz={hz} v={val}");
            assert_eq!(f.us_to_ticks(val), ref_us_to_ticks(hz, val), "us2t hz={hz} v={val}");
        }
    }
}

// ============================================================================
// 3. Paging / MMU Batched Parity & Canonical/Alignment/Overflow Hardening
// ============================================================================

#[test]
fn mmu_batched_map_translate_unmap_cross_l3_boundary_parity() {
    // 600 pages starting at L3 slot 400 crosses into a second L3 table (400..512 + 0..488).
    let start_va = 0x0000_0000_4019_0000u64; // L3 index = 400
    let start_pa = 0x0000_0000_8000_0000u64;
    let count = 600usize;

    let mut scalar = Aarch64AddressSpace::new(Asid(17));
    let mut batched = Aarch64AddressSpace::new(Asid(17));

    for i in 0..count {
        scalar
            .map_4k(
                start_va + (i as u64) * PAGE_SIZE_4K,
                start_pa + (i as u64) * PAGE_SIZE_4K,
                MapFlags::user_data(),
            )
            .unwrap();
    }
    assert_eq!(
        batched
            .map_4k_range(start_va, start_pa, count, MapFlags::user_data())
            .unwrap(),
        count
    );
    assert_eq!(
        batched.allocated_table_count(),
        scalar.allocated_table_count()
    );

    // Compare translate_4k_range (with intra-page offset 0x345) against scalar translate
    let mut out = vec![None; count + 4];
    let hit = batched.translate_4k_range(start_va + 0x345, &mut out);
    assert_eq!(hit, count);
    for i in 0..count + 4 {
        let va = start_va + 0x345 + (i as u64) * PAGE_SIZE_4K;
        assert_eq!(out[i], scalar.translate(va));
    }

    // Mix in a 2 MiB block in kernel half and verify translate_4k_range across it
    let k_va = 0xFFFF_8000_0020_0000u64;
    let k_pa = 0x0000_0000_9020_0000u64;
    batched
        .map_2m_block(k_va, k_pa, MapFlags::kernel_data())
        .unwrap();
    let mut k_out = [None; 8];
    assert_eq!(batched.translate_4k_range(k_va + 0x77, &mut k_out), 8);
    for (i, slot) in k_out.iter().enumerate() {
        assert_eq!(
            *slot,
            Some((k_pa + (i as u64) * PAGE_SIZE_4K + 0x77, AccessPerms::KernelRw))
        );
    }

    // Batched unmap + TLBI coalescing parity
    for i in 0..count {
        scalar
            .unmap_4k(start_va + (i as u64) * PAGE_SIZE_4K)
            .unwrap();
    }
    assert_eq!(batched.unmap_4k_range(start_va, count).unwrap(), count);
    assert_eq!(batched.take_pending_tlbi_plan(), scalar.take_pending_tlbi_plan());
    assert_eq!(batched.translate(start_va), None);
    assert_eq!(
        batched.translate(start_va + ((count - 1) as u64) * PAGE_SIZE_4K),
        None
    );

    // MAIR_EL1 encoding parity
    let mut mair = MairEl1Config::standard();
    for slot in 0..8u8 {
        assert!(mair.set_slot(slot, 0x11u8.wrapping_mul(slot + 1)));
    }
    assert_eq!(mair.encode(), 0x8877_6655_4433_2211);
}

#[test]
fn mmu_adversarial_overflow_alignment_atomic_rollback() {
    let mut space = Aarch64AddressSpace::new(Asid(21));

    // Crossing TTBR0_MAX_VA into non-canonical hole rejected cleanly
    assert_eq!(
        space.map_4k_range(TTBR0_MAX_VA & !0xFFF, 0x8000_0000, 2, MapFlags::user_data()),
        Err(MapError::NonCanonicalAddress)
    );
    // Wraparound past u64::MAX in TTBR1 rejected cleanly
    assert_eq!(
        space.map_4k_range(0xFFFF_FFFF_FFFF_F000, 0x8000_0000, 2, MapFlags::kernel_data()),
        Err(MapError::NonCanonicalAddress)
    );
    // Huge page_count overflow rejected cleanly
    assert_eq!(
        space.map_4k_range(0x1000, 0x8000_0000, usize::MAX, MapFlags::user_data()),
        Err(MapError::NonCanonicalAddress)
    );
    // PA crossing MAX_PA_48BIT rejected cleanly
    assert_eq!(
        space.map_4k_range(
            0x1000,
            MAX_PA_48BIT - PAGE_SIZE_4K,
            2,
            MapFlags::user_data()
        ),
        Err(MapError::PhysicalAddressOutOfRange)
    );
    // Misaligned VA/PA rejected
    assert_eq!(
        space.map_4k_range(0x1001, 0x8000_0000, 4, MapFlags::user_data()),
        Err(MapError::MisalignedAddress)
    );
    assert_eq!(
        space.unmap_4k_range(0x1001, 4),
        Err(MapError::MisalignedAddress)
    );
    // User mapping in kernel half rejected
    assert_eq!(
        space.map_4k_range(TTBR1_MIN_VA, 0x8000_0000, 4, MapFlags::user_data()),
        Err(MapError::UserMappingInKernelHalf)
    );
    // W^X rejected
    let rwx = MapFlags::new(
        AccessPerms::UserRw,
        true,
        MemoryAttrIdx::NormalWriteBack,
        Shareability::InnerShareable,
    );
    assert_eq!(
        space.map_4k_range(0x10_0000, 0x8000_0000, 4, rwx),
        Err(MapError::WxViolation)
    );

    // Atomic conflict check: map page 2 first, then try map_4k_range(0..4) -> must fail
    // and leave pages 0, 1, 3 UNMAPPED!
    let base = 0x0000_0000_0040_0000u64;
    space
        .map_4k(base + 2 * PAGE_SIZE_4K, 0x8000_2000, MapFlags::user_data())
        .unwrap();
    assert_eq!(
        space.map_4k_range(base, 0x8000_0000, 4, MapFlags::user_data()),
        Err(MapError::AlreadyMapped)
    );
    assert_eq!(space.translate(base), None);
    assert_eq!(space.translate(base + PAGE_SIZE_4K), None);
    assert_eq!(
        space.translate(base + 2 * PAGE_SIZE_4K),
        Some((0x8000_2000, AccessPerms::UserRw))
    );
    assert_eq!(space.translate(base + 3 * PAGE_SIZE_4K), None);

    // Atomic unmap check: unmap_4k_range(0..4) when only page 2 is mapped -> fails & leaves page 2 mapped!
    assert_eq!(space.unmap_4k_range(base, 4), Err(MapError::NotMapped));
    assert_eq!(
        space.translate(base + 2 * PAGE_SIZE_4K),
        Some((0x8000_2000, AccessPerms::UserRw))
    );

    // Kernel global TLBI coalescing via unmap_4k_range -> VmAllE1Is
    space
        .map_4k_range(TTBR1_MIN_VA, 0x8000_0000, 20, MapFlags::kernel_data())
        .unwrap();
    space.unmap_4k_range(TTBR1_MIN_VA, 20).unwrap();
    assert_eq!(
        space.take_pending_tlbi_plan().ops(),
        &[TlbiOp::VmAllE1Is]
    );

    // Pool PA near 48-bit limit safely returns PhysicalAddressOutOfRange without panicking
    let mut near_top = Aarch64AddressSpace::with_config(
        Asid(1),
        TcrEl1Config::standard_48bit_4k(),
        MairEl1Config::standard(),
        MAX_PA_48BIT - 2 * PAGE_SIZE_4K,
    );
    assert_eq!(
        near_top.map_4k(0x1000, 0x8000_0000, MapFlags::user_data()),
        Err(MapError::PhysicalAddressOutOfRange)
    );
}

// ============================================================================
// 4. VirtIO SplitVirtqueue Zero-Alloc Lifecycle, Long Chains & Fault Injection
// ============================================================================

#[test]
fn virtio_long_chains_batch_pop_and_adversarial_fault_injection() {
    // Test chain lengths 1, 2, 3, 4, 8, 17, 65 across both small (<=64) and large (256) queues
    for qsize in [32u16, 64, 256] {
        let mut vq = SplitVirtqueue::new(qsize).unwrap();
        for chain_len in [1usize, 2, 3, 4, 8, 17] {
            if chain_len > qsize as usize {
                continue;
            }
            let bufs: Vec<VirtqBuffer> = (0..chain_len)
                .map(|i| VirtqBuffer {
                    addr: 0x4000_0000 + (i as u64) * 0x1000,
                    len: 512,
                    device_writable: i + 1 == chain_len,
                })
                .collect();
            let head = vq.submit_chain(&bufs).unwrap();
            assert_eq!(vq.validate_chain(head).unwrap(), chain_len);
            vq.complete_chain(head, 512).unwrap();

            let mut out = [VirtqUsedElem::default(); 4];
            assert_eq!(vq.pop_used_batch(&mut out).unwrap(), 1);
            assert_eq!(out[0], VirtqUsedElem { id: head as u32, len: 512 });
            assert_eq!(vq.num_free(), qsize);

            // Recycled head is immediately at front of free-list!
            let next_head = vq.submit_chain(&bufs[..1]).unwrap();
            assert_eq!(next_head, head);
            vq.complete_chain(next_head, 16).unwrap();
            assert_eq!(vq.pop_used().unwrap().unwrap().id, head as u32);
        }
    }

    // Adversarial cycle detection at lengths 1, 2, 3, 4 on both qsize=32 and qsize=256
    for qsize in [32u16, 256] {
        for chain_len in [1usize, 2, 3, 4, 6] {
            let mut vq = SplitVirtqueue::new(qsize).unwrap();
            let bufs = vec![
                VirtqBuffer {
                    addr: 0x5000_0000,
                    len: 64,
                    device_writable: false,
                };
                chain_len
            ];
            let head = vq.submit_chain(&bufs).unwrap();
            let tail = head + (chain_len as u16) - 1;
            {
                let d = vq.desc_mut(tail).unwrap();
                d.flags |= VRING_DESC_F_NEXT;
                d.next = head;
            }
            assert_eq!(
                vq.validate_chain(head),
                Err(VirtioError::DescriptorCycleDetected(head))
            );
        }
    }

    // Indirect descriptor, zero-len, addr+len overflow, OOB u32::MAX used ID
    let mut vq = SplitVirtqueue::new(16).unwrap();
    assert_eq!(
        vq.submit_chain(&[VirtqBuffer {
            addr: u64::MAX - 7,
            len: 16,
            device_writable: false,
        }]),
        Err(VirtioError::InvalidBufferBounds)
    );
    let head = vq
        .submit_chain(&[VirtqBuffer {
            addr: 0x6000_0000,
            len: 64,
            device_writable: false,
        }])
        .unwrap();
    vq.desc_mut(head).unwrap().flags |= VRING_DESC_F_INDIRECT;
    assert_eq!(
        vq.validate_chain(head),
        Err(VirtioError::UnsupportedIndirectDescriptor(head))
    );
    vq.desc_mut(head).unwrap().flags = 0;
    vq.push_raw_used_elem(VirtqUsedElem {
        id: u32::MAX,
        len: 0,
    })
    .unwrap();
    assert_eq!(
        vq.pop_used(),
        Err(VirtioError::DescriptorOutOfBounds(u16::MAX))
    );
}

// ============================================================================
// 5. Release `black_box` Hot-Path Benchmarks
// ============================================================================

#[test]
fn bench_aarch64_hot_paths_release() {
    let scale: u64 = if cfg!(debug_assertions) { 100 } else { 1 };

    fn run<F: FnMut()>(name: &str, iters: u64, mut f: F) {
        let iters = iters.max(10);
        for _ in 0..(iters / 10).max(1) {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let dt = t0.elapsed();
        let ns_per_op = dt.as_nanos() as f64 / iters as f64;
        eprintln!("[bench] {:<38} {:>9.2} ns/op ({} iters)", name, ns_per_op, iters);
    }

    // 1. GICv3 idle / PPI / SPI / 8-IRQ arbitration
    let mut gic = GicV3::new(4);
    gic.enable_irq(0, INTID_NON_SECURE_PHYS_TIMER).unwrap();
    gic.route_spi(64, 0).unwrap();
    gic.enable_irq(0, 64).unwrap();
    run("gicv3_idle_read_iar1", 500_000 / scale, || {
        black_box(gic.read_iar1(black_box(0)).unwrap());
    });
    run("gicv3_ppi_dispatch_eoi", 500_000 / scale, || {
        gic.set_pending(0, INTID_NON_SECURE_PHYS_TIMER).unwrap();
        let id = gic.read_iar1(0).unwrap();
        black_box(id);
        gic.write_eoir1(0, id).unwrap();
    });
    run("gicv3_spi_dispatch_eoi", 500_000 / scale, || {
        gic.set_pending(0, 64).unwrap();
        let id = gic.read_iar1(0).unwrap();
        black_box(id);
        gic.write_eoir1(0, id).unwrap();
    });

    let mut gic_m = GicV3::new(4);
    let irqs = [5u32, 27, 30, 48, 64, 128, 512, 999];
    for (i, &irq) in irqs.iter().enumerate() {
        if irq >= 32 {
            gic_m.route_spi(irq, 0).unwrap();
        }
        gic_m.enable_irq(0, irq).unwrap();
        gic_m.set_priority(0, irq, 0x20 + (i as u8) * 0x10).unwrap();
    }
    run("gicv3_8irq_arb_drain", 100_000 / scale, || {
        for &irq in &irqs {
            gic_m.set_pending(0, irq).unwrap();
        }
        for _ in 0..8 {
            let id = gic_m.read_iar1(0).unwrap();
            black_box(id);
            gic_m.write_eoir1(0, id).unwrap();
        }
    });

    // 2. Timer conversions
    let f24 = TimerFreqHz::APPLE_SILICON_24MHZ;
    let f62 = TimerFreqHz::QEMU_VIRT_62_5MHZ;
    let mut ticks = 123_456_789u64;
    run("timer_conv_4x_24_62mhz", 1_000_000 / scale, || {
        ticks = ticks.wrapping_add(13);
        let a = f24.ticks_to_ns(black_box(ticks));
        let b = f24.ns_to_ticks(black_box(a));
        let c = f62.ticks_to_us(black_box(b));
        let d = f62.us_to_ticks(black_box(c));
        black_box(d);
    });

    // 3. MMU scalar + batched 4K walk / map / unmap + 2M block walk
    let mut space = Aarch64AddressSpace::new(Asid(7));
    let base_va = 0x0000_0000_4000_0000u64;
    let base_pa = 0x0000_0000_8000_0000u64;
    space
        .map_4k_range(base_va, base_pa, 512, MapFlags::user_data())
        .unwrap();
    let mut idx = 0u64;
    run("mmu_translate_4k_walk", 2_000_000 / scale, || {
        let va = base_va + ((idx & 511) * PAGE_SIZE_4K) + 0x123;
        idx = idx.wrapping_add(17);
        black_box(space.translate(black_box(va)));
    });
    let mut trans_out = [None; 256];
    run("mmu_translate_4k_range_256p", 200_000 / scale, || {
        black_box(space.translate_4k_range(black_box(base_va + 0x123), &mut trans_out));
        black_box(trans_out[0]);
    });
    let mut reusable = Aarch64AddressSpace::new(Asid(11));
    // Warm L0/L1/L2/L3 tables once
    reusable
        .map_4k_range(base_va, base_pa, 256, MapFlags::user_data())
        .unwrap();
    reusable.unmap_4k_range(base_va, 256).unwrap();
    let _ = reusable.take_pending_tlbi_plan();
    run("mmu_map_unmap_256x4k_batched", 50_000 / scale, || {
        black_box(
            reusable
                .map_4k_range(base_va, base_pa, 256, MapFlags::user_data())
                .unwrap(),
        );
        black_box(reusable.unmap_4k_range(base_va, 256).unwrap());
        black_box(reusable.take_pending_tlbi_plan());
    });

    let mut space2m = Aarch64AddressSpace::new(Asid(2));
    space2m
        .map_2m_block(0xFFFF_8000_0020_0000, 0x8020_0000, MapFlags::kernel_data())
        .unwrap();
    run("mmu_translate_2m_block", 2_000_000 / scale, || {
        black_box(space2m.translate(black_box(0xFFFF_8000_0020_0000 + (BLOCK_SIZE_2M / 2))));
    });

    // 4. DTB streaming boot info & zero-alloc FdtView property lookup
    let dtb = build_rich_qemu_virt_dtb();
    run("dtb_boot_info_from_dtb", 20_000 / scale, || {
        black_box(Aarch64BootInfo::from_dtb(black_box(&dtb)).unwrap());
    });
    run("dtb_view_zero_alloc_prop", 100_000 / scale, || {
        let view = FdtView::parse(black_box(&dtb)).unwrap();
        black_box(view.find_prop_by_path("/chosen", "bootargs").unwrap());
    });

    // 5. VirtIO Blk 3-desc & Net 64x 2-desc burst (scalar + batch pop)
    let mut vq = SplitVirtqueue::new(256).unwrap();
    let blk = VirtioBlkRequest::build_read(0x8000_0000, 0x8000_1000, 42, 8, 0x8000_5000).unwrap();
    run("virtio_blk_3desc_roundtrip", 1_000_000 / scale, || {
        let h = vq.submit_chain(black_box(&blk.buffers)).unwrap();
        vq.complete_chain(h, 4097).unwrap();
        black_box(vq.pop_used().unwrap());
    });

    let mut vq_net = SplitVirtqueue::new(256).unwrap();
    let tx = VirtioNetHdr::build_tx_chain(0x9000_0000, 0x9000_0100, 1514).unwrap();
    let mut heads = [0u16; 64];
    let mut popped = [VirtqUsedElem::default(); 64];
    run("virtio_net_64x_2desc_burst", 20_000 / scale, || {
        for slot in &mut heads {
            *slot = vq_net.submit_chain(black_box(&tx)).unwrap();
        }
        for &h in &heads {
            vq_net.complete_chain(h, 0).unwrap();
        }
        black_box(vq_net.pop_used_batch(&mut popped).unwrap());
    });
}
