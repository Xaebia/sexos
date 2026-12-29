// SPDX-License-Identifier: GPL-3.0-only
use sex_crossdress::cell::{Access, Cell, PAGE};
use sex_crossdress::files::matches;
use sex_crossdress::pe::Image;
use sex_crossdress::winevulkan::{HandleKind, HandleMap};
use drag_vmm::memory::Ram;

#[test]
fn files_matches_handles_adversarial_wildcards_linearly() {
    let pat = "*a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*b";
    let name = "a".repeat(60);
    assert!(!matches(pat, &name));
    assert!(matches("*a*a*b", "xxaxxxaxxb"));
    assert!(matches("*.*", "no_extension"));
    assert!(matches("foo?.txt", "FOO1.TXT"));
    assert!(!matches("foo?.txt", "foo12.txt"));
}

#[test]
fn cell_unmap_rejects_lent_overlap_and_skips_unmapped_page_tables() {
    let ram = Ram::new(2 * 1024 * 1024).unwrap();
    let mut cell = Cell::new(ram).unwrap();
    let free_before = cell.free_bytes();
    // Unmapping a large unmapped range must NOT allocate PT/PD/PDPT pages.
    cell.unmap(0x0000_0001_0000_0000, 1024).unwrap();
    assert_eq!(cell.free_bytes(), free_before);

    // find_free_va / in_reservation must handle u64::MAX without panic or wrap.
    assert!(!cell.in_reservation(u64::MAX - 0xFFF, 0x2000));
    assert_eq!(cell.find_free_va(0x1_0000_0000, u64::MAX), None);

    // Normal map + unmap works cleanly.
    cell.map(0x0000_0000_2000_0000, 2, Access::USER_RW).unwrap();
    cell.unmap(0x0000_0000_2000_0000, 1).unwrap();
    assert!(cell.is_mapped(0x0000_0000_2000_0000 + PAGE, PAGE));
    assert!(!cell.is_mapped(0x0000_0000_2000_0000, PAGE));

    // Lent region overlap must be rejected by unmap().
    let lent_va = cell.lend(0x1000, 1, true).unwrap();
    assert!(cell.unmap(lent_va, 1).is_err());

    // find_free_va_aligned honors 64 KiB granularity after an unaligned 4 KiB mapping.
    cell.map(0x0000_0001_8000_0000, 1, Access::USER_RW).unwrap();
    let aligned = cell.find_free_va_aligned(0x0000_0001_8000_0000, PAGE, 0x1_0000).unwrap();
    assert_eq!(aligned % 0x1_0000, 0);
}

#[test]
fn handle_map_rejects_cross_kind_removal() {
    let mut hm = HandleMap::default();
    let buf = hm.alloc_non_dispatchable(HandleKind::Buffer, 101);
    let mem = hm.alloc_non_dispatchable(HandleKind::DeviceMemory, 202);
    // Attempting to free a Buffer as DeviceMemory must return None and preserve both handles.
    assert_eq!(hm.remove_non_dispatchable(buf, HandleKind::DeviceMemory), None);
    assert_eq!(hm.get_non_dispatchable(buf, HandleKind::Buffer), Some(101));
    assert_eq!(hm.remove_non_dispatchable(mem, HandleKind::DeviceMemory), Some(202));
    assert_eq!(hm.remove_non_dispatchable(buf, HandleKind::Buffer), Some(101));
}

#[test]
fn pe_exports_checks_num_functions_and_skips_forwarders() {
    // Minimal synthetic PE32+ image with export dir size >= 40, num_functions = 1,
    // one out-of-bounds ordinal (index = 5) must fail cleanly instead of reading OOB.
    let mut img_bytes = vec![0u8; 0x1000];
    img_bytes[0..2].copy_from_slice(b"MZ");
    img_bytes[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    img_bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
    img_bytes[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    img_bytes[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // 1 section
    img_bytes[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
    let opt = 0x98;
    img_bytes[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes()); // PE32+
    img_bytes[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    img_bytes[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    img_bytes[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes()); // SizeOfHeaders
    img_bytes[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // Export dir at RVA 0x1000, size 0x100
    img_bytes[opt + 112..opt + 116].copy_from_slice(&0x1000u32.to_le_bytes());
    img_bytes[opt + 116..opt + 120].copy_from_slice(&0x100u32.to_le_bytes());
    let sec = opt + 0xF0;
    img_bytes[sec..sec + 8].copy_from_slice(b".text\0\0\0");
    img_bytes[sec + 8..sec + 12].copy_from_slice(&0x1000u32.to_le_bytes());
    img_bytes[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    img_bytes[sec + 16..sec + 20].copy_from_slice(&0x400u32.to_le_bytes());
    img_bytes[sec + 20..sec + 24].copy_from_slice(&0x400u32.to_le_bytes());
    let img = Image::parse(&img_bytes).unwrap();
    let mut mem = vec![0u8; 0x2000];
    let d = 0x1000;
    mem[d + 20..d + 24].copy_from_slice(&1u32.to_le_bytes()); // NumberOfFunctions = 1
    mem[d + 24..d + 28].copy_from_slice(&1u32.to_le_bytes()); // NumberOfNames = 1
    mem[d + 28..d + 32].copy_from_slice(&0x1040u32.to_le_bytes()); // EAT
    mem[d + 32..d + 36].copy_from_slice(&0x1050u32.to_le_bytes()); // names
    mem[d + 36..d + 40].copy_from_slice(&0x1060u32.to_le_bytes()); // ordinals
    mem[0x1040..0x1044].copy_from_slice(&0x1080u32.to_le_bytes());
    mem[0x1050..0x1054].copy_from_slice(&0x1070u32.to_le_bytes());
    mem[0x1060..0x1062].copy_from_slice(&5u16.to_le_bytes()); // OOB ordinal 5 >= 1!
    mem[0x1070..0x1074].copy_from_slice(b"foo\0");
    assert!(img.exports(&mem).is_err());

    // Valid ordinal pointing inside [d, d + dir.size) is a forwarder and must be skipped.
    mem[0x1060..0x1062].copy_from_slice(&0u16.to_le_bytes());
    assert!(img.exports(&mem).unwrap().is_empty());
}
