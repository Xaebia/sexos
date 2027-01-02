// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Pure-Rust Devicetree Spec v0.4 Flattened Device Tree (FDT/DTB) Parser,
//! Synthetic DTB Builder, and `aarch64` [`Aarch64BootInfo`] Extractor.
//!
//! Designed for `#![no_std]` + `alloc` environments with zero external crate
//! dependencies, pure integer arithmetic, and strict bounds checking so
//! truncated or malformed blobs never panic.

#[cfg(test)]
extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// Devicetree Spec v0.4 header magic (`0xD00D_FEED`, big-endian).
pub const FDT_MAGIC: u32 = 0xD00D_FEED;
/// Size of the fixed big-endian FDT header in bytes (10 `u32` words).
pub const FDT_HEADER_SIZE: usize = 40;
/// Minimum supported FDT format version.
pub const FDT_MIN_VERSION: u32 = 16;
/// Current FDT format version emitted by [`FdtBuilder`].
pub const FDT_CURRENT_VERSION: u32 = 17;
/// Last compatible FDT format version emitted by [`FdtBuilder`].
pub const FDT_LAST_COMP_VERSION: u32 = 16;

/// Structure block token: begin a new node.
pub const FDT_BEGIN_NODE: u32 = 0x0000_0001;
/// Structure block token: end the current node.
pub const FDT_END_NODE: u32 = 0x0000_0002;
/// Structure block token: property entry.
pub const FDT_PROP: u32 = 0x0000_0003;
/// Structure block token: no-op padding.
pub const FDT_NOP: u32 = 0x0000_0004;
/// Structure block token: end of structure block.
pub const FDT_END: u32 = 0x0000_0009;

/// Maximum permitted node nesting depth (inclusive of root at depth 1).
pub const MAX_FDT_DEPTH: usize = 32;
/// Defensive upper bound on total parsed nodes in a single DTB.
pub const MAX_FDT_NODES: usize = 4096;
/// Defensive upper bound on properties per node.
pub const MAX_FDT_PROPS_PER_NODE: usize = 512;
/// Defensive upper bound on memory reservation entries.
pub const MAX_MEM_RSV_ENTRIES: usize = 256;

/// Errors returned while parsing or validating an FDT blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FdtError {
    /// Input buffer is shorter than [`FDT_HEADER_SIZE`].
    TruncatedHeader,
    /// Header `magic` did not equal [`FDT_MAGIC`].
    InvalidMagic(u32),
    /// `totalsize` is smaller than the header or exceeds the input slice length.
    InvalidTotalSize { totalsize: u32, blob_len: usize },
    /// `version` is below [`FDT_MIN_VERSION`] or inconsistent with `last_comp_version`.
    UnsupportedVersion {
        version: u32,
        last_comp_version: u32,
    },
    /// A section offset failed required alignment (8 bytes for rsvmap, 4 bytes for struct).
    UnalignedOffset {
        section: &'static str,
        offset: u32,
    },
    /// A section offset/size falls before the header end or past `totalsize`.
    InvalidSectionBounds(&'static str),
    /// Two FDT sections (`mem_rsvmap`, `dt_struct`, `dt_strings`) overlap.
    OverlappingSections,
    /// Memory reservation block ended before a `(0, 0)` terminator or exceeded entry cap.
    InvalidMemRsvMap,
    /// Structure block ended unexpectedly while reading a token, node name, or property.
    TruncatedStructBlock,
    /// Encountered an unknown structure block token.
    UnknownToken(u32),
    /// Node nesting exceeded [`MAX_FDT_DEPTH`].
    DepthLimitExceeded { max_depth: usize },
    /// Total node count exceeded [`MAX_FDT_NODES`].
    TooManyNodes,
    /// Property count on a single node exceeded [`MAX_FDT_PROPS_PER_NODE`].
    TooManyProperties,
    /// A string in `dt_struct` or `dt_strings` lacked a NUL terminator or was invalid UTF-8.
    UnterminatedOrInvalidString,
    /// Property `nameoff` fell outside the `dt_strings` section.
    StringOffsetOutOfBounds(u32),
    /// Encountered `FDT_PROP` outside of any open node.
    PropertyOutsideNode,
    /// Encountered `FDT_END_NODE` with no open node on the stack.
    UnexpectedEndNode,
    /// Encountered a second root node after the root node closed.
    MultipleRootNodes,
    /// Encountered `FDT_END` while nodes were still open.
    UnclosedNodesAtEnd,
    /// Structure block ended without an `FDT_END` token.
    MissingEndToken,
    /// Structure block contained no root node.
    MissingRootNode,
    /// A `reg` property had invalid cell dimensions or length not divisible by cell stride.
    InvalidRegProperty,
}

impl fmt::Display for FdtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// Parsed big-endian Devicetree Spec v0.4 header (40 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdtHeader {
    pub magic: u32,
    pub totalsize: u32,
    pub off_dt_struct: u32,
    pub off_dt_strings: u32,
    pub off_mem_rsvmap: u32,
    pub version: u32,
    pub last_comp_version: u32,
    pub boot_cpuid_phys: u32,
    pub size_dt_strings: u32,
    pub size_dt_struct: u32,
}

impl FdtHeader {
    /// Parses and validates an FDT header from `blob`.
    pub fn parse(blob: &[u8]) -> Result<Self, FdtError> {
        if blob.len() < FDT_HEADER_SIZE {
            return Err(FdtError::TruncatedHeader);
        }

        let magic = read_be_u32(blob, 0)?;
        if magic != FDT_MAGIC {
            return Err(FdtError::InvalidMagic(magic));
        }

        let totalsize = read_be_u32(blob, 4)?;
        let off_dt_struct = read_be_u32(blob, 8)?;
        let off_dt_strings = read_be_u32(blob, 12)?;
        let off_mem_rsvmap = read_be_u32(blob, 16)?;
        let version = read_be_u32(blob, 20)?;
        let last_comp_version = read_be_u32(blob, 24)?;
        let boot_cpuid_phys = read_be_u32(blob, 28)?;
        let size_dt_strings = read_be_u32(blob, 32)?;
        let size_dt_struct = read_be_u32(blob, 36)?;

        if (totalsize as usize) < FDT_HEADER_SIZE || (totalsize as usize) > blob.len() {
            return Err(FdtError::InvalidTotalSize {
                totalsize,
                blob_len: blob.len(),
            });
        }

        if version < FDT_MIN_VERSION
            || last_comp_version > version
            || last_comp_version > FDT_CURRENT_VERSION
        {
            return Err(FdtError::UnsupportedVersion {
                version,
                last_comp_version,
            });
        }

        if off_mem_rsvmap % 8 != 0 {
            return Err(FdtError::UnalignedOffset {
                section: "mem_rsvmap",
                offset: off_mem_rsvmap,
            });
        }
        if off_dt_struct % 4 != 0 {
            return Err(FdtError::UnalignedOffset {
                section: "dt_struct",
                offset: off_dt_struct,
            });
        }

        let hdr_end = FDT_HEADER_SIZE as u32;

        if off_mem_rsvmap < hdr_end || off_mem_rsvmap >= totalsize {
            return Err(FdtError::InvalidSectionBounds("mem_rsvmap"));
        }

        let struct_end = off_dt_struct
            .checked_add(size_dt_struct)
            .ok_or(FdtError::InvalidSectionBounds("dt_struct"))?;
        if off_dt_struct < hdr_end || size_dt_struct == 0 || struct_end > totalsize {
            return Err(FdtError::InvalidSectionBounds("dt_struct"));
        }

        let strings_end = off_dt_strings
            .checked_add(size_dt_strings)
            .ok_or(FdtError::InvalidSectionBounds("dt_strings"))?;
        if off_dt_strings < hdr_end || strings_end > totalsize {
            return Err(FdtError::InvalidSectionBounds("dt_strings"));
        }

        // Check overlap between dt_struct and dt_strings.
        if ranges_overlap(off_dt_struct, struct_end, off_dt_strings, strings_end) {
            return Err(FdtError::OverlappingSections);
        }

        // Minimum 16-byte terminator for mem_rsvmap must fit and not overlap struct/strings.
        let min_rsv_end = off_mem_rsvmap
            .checked_add(16)
            .ok_or(FdtError::InvalidSectionBounds("mem_rsvmap"))?;
        if min_rsv_end > totalsize {
            return Err(FdtError::InvalidMemRsvMap);
        }
        if ranges_overlap(off_mem_rsvmap, min_rsv_end, off_dt_struct, struct_end)
            || ranges_overlap(off_mem_rsvmap, min_rsv_end, off_dt_strings, strings_end)
        {
            return Err(FdtError::OverlappingSections);
        }

        Ok(Self {
            magic,
            totalsize,
            off_dt_struct,
            off_dt_strings,
            off_mem_rsvmap,
            version,
            last_comp_version,
            boot_cpuid_phys,
            size_dt_strings,
            size_dt_struct,
        })
    }
}

/// A physical memory reservation entry from the FDT memory reservation block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemReserveEntry {
    pub address: u64,
    pub size: u64,
}

/// A `(base, size)` physical address range parsed from a `reg` property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegRange {
    pub base: u64,
    pub size: u64,
}

/// A parsed devicetree property.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdtProp {
    pub name: String,
    pub value: Vec<u8>,
}

impl FdtProp {
    /// Decodes a 4-byte big-endian `u32` property.
    pub fn as_u32(&self) -> Option<u32> {
        if self.value.len() != 4 {
            return None;
        }
        Some(u32::from_be_bytes([
            self.value[0],
            self.value[1],
            self.value[2],
            self.value[3],
        ]))
    }

    /// Decodes an 8-byte big-endian `u64` property.
    pub fn as_u64(&self) -> Option<u64> {
        if self.value.len() != 8 {
            return None;
        }
        Some(u64::from_be_bytes([
            self.value[0],
            self.value[1],
            self.value[2],
            self.value[3],
            self.value[4],
            self.value[5],
            self.value[6],
            self.value[7],
        ]))
    }

    /// Decodes a NUL-terminated UTF-8 string property.
    pub fn as_str(&self) -> Option<&str> {
        let bytes = match self.value.iter().position(|&b| b == 0) {
            Some(pos) => &self.value[..pos],
            None => &self.value[..],
        };
        core::str::from_utf8(bytes).ok()
    }

    /// Decodes a NUL-separated string list (such as `compatible`).
    pub fn as_str_list(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for part in self.value.split(|&b| b == 0) {
            if !part.is_empty() {
                if let Ok(s) = core::str::from_utf8(part) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Decodes the property value as a sequence of big-endian `u32` cells.
    pub fn as_u32_cells(&self) -> Option<Vec<u32>> {
        if self.value.len() % 4 != 0 {
            return None;
        }
        let count = self.value.len() / 4;
        let mut cells = Vec::with_capacity(count);
        let mut idx = 0;
        while idx < self.value.len() {
            cells.push(u32::from_be_bytes([
                self.value[idx],
                self.value[idx + 1],
                self.value[idx + 2],
                self.value[idx + 3],
            ]));
            idx += 4;
        }
        Some(cells)
    }
}

/// A parsed devicetree node with its properties and child nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdtNode {
    pub name: String,
    pub path: String,
    pub properties: Vec<FdtProp>,
    pub children: Vec<FdtNode>,
}

impl FdtNode {
    /// Looks up a property by exact name.
    pub fn prop(&self, name: &str) -> Option<&FdtProp> {
        self.properties.iter().find(|p| p.name == name)
    }

    /// Looks up a `u32` property by name.
    pub fn prop_u32(&self, name: &str) -> Option<u32> {
        self.prop(name).and_then(FdtProp::as_u32)
    }

    /// Looks up a string property by name.
    pub fn prop_str(&self, name: &str) -> Option<&str> {
        self.prop(name).and_then(FdtProp::as_str)
    }

    /// Returns all strings in the `compatible` property.
    pub fn compatible(&self) -> Vec<&str> {
        self.prop("compatible")
            .map(FdtProp::as_str_list)
            .unwrap_or_default()
    }

    /// Returns `true` if `compatible` contains `target`.
    #[inline]
    pub fn is_compatible(&self, target: &str) -> bool {
        self.prop("compatible")
            .map(|p| slice_str_list_contains(&p.value, target))
            .unwrap_or(false)
    }

    /// Returns `true` if the node has `status = "disabled"` or `"fail*"`.
    #[inline]
    pub fn is_disabled(&self) -> bool {
        match self.prop_str("status") {
            Some("disabled") => true,
            Some(s) if s.starts_with("fail") => true,
            _ => false,
        }
    }

    /// Returns `#address-cells` for children of this node (defaults to `2` per spec).
    #[inline]
    pub fn address_cells(&self) -> u32 {
        self.prop_u32("#address-cells").unwrap_or(2)
    }

    /// Returns `#size-cells` for children of this node (defaults to `1` per spec).
    #[inline]
    pub fn size_cells(&self) -> u32 {
        self.prop_u32("#size-cells").unwrap_or(1)
    }

    /// Parses this node's `reg` property using the parent node's cell counts.
    pub fn parse_reg_pairs(
        &self,
        parent_addr_cells: u32,
        parent_size_cells: u32,
    ) -> Result<Vec<RegRange>, FdtError> {
        let Some(prop) = self.prop("reg") else {
            return Ok(Vec::new());
        };
        parse_reg_bytes(&prop.value, parent_addr_cells, parent_size_cells)
    }

    /// Finds a descendant node by canonical absolute path (e.g. `"/chosen"`).
    pub fn find_by_path(&self, path: &str) -> Option<&FdtNode> {
        if self.path == path {
            return Some(self);
        }
        for child in &self.children {
            if let Some(found) = child.find_by_path(path) {
                return Some(found);
            }
        }
        None
    }

    fn collect_compatible<'a>(
        &'a self,
        compat: &str,
        parent_addr_cells: u32,
        parent_size_cells: u32,
        out: &mut Vec<(&'a FdtNode, u32, u32)>,
    ) {
        if self.is_compatible(compat) {
            out.push((self, parent_addr_cells, parent_size_cells));
        }
        let my_addr = self.address_cells();
        let my_size = self.size_cells();
        for child in &self.children {
            child.collect_compatible(compat, my_addr, my_size, out);
        }
    }
}

/// Complete parsed Flattened Device Tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdtTree {
    pub header: FdtHeader,
    pub mem_reservations: Vec<MemReserveEntry>,
    pub root: FdtNode,
}

impl FdtTree {
    /// Parses a complete Devicetree Spec v0.4 blob into an [`FdtTree`].
    pub fn parse(blob: &[u8]) -> Result<Self, FdtError> {
        let header = FdtHeader::parse(blob)?;
        let total = header.totalsize as usize;
        let bounded = &blob[..total];

        let mem_reservations = parse_mem_rsvmap(bounded, &header)?;

        let struct_start = header.off_dt_struct as usize;
        let struct_end = struct_start + header.size_dt_struct as usize;
        let strings_start = header.off_dt_strings as usize;
        let strings_end = strings_start + header.size_dt_strings as usize;

        let struct_slice = &bounded[struct_start..struct_end];
        let strings_slice = &bounded[strings_start..strings_end];

        let root = parse_struct_block(struct_slice, strings_slice)?;

        Ok(Self {
            header,
            mem_reservations,
            root,
        })
    }

    /// Finds a node by canonical path (e.g. `"/"`, `"/cpus"`, `"/chosen"`).
    pub fn find_node(&self, path: &str) -> Option<&FdtNode> {
        self.root.find_by_path(path)
    }

    /// Finds all nodes matching `compat`, returning `(node, parent_addr_cells, parent_size_cells)`.
    pub fn find_compatible(&self, compat: &str) -> Vec<(&FdtNode, u32, u32)> {
        let mut out = Vec::new();
        self.root.collect_compatible(compat, 2, 1, &mut out);
        out
    }
}

/// Discovered `aarch64` CPU entry from `/cpus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuInfo {
    pub mpidr: u64,
    pub enable_method: Option<String>,
    pub compatible: Option<String>,
}

/// Discovered ARM GICv3 distributor and redistributor MMIO windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GicV3Info {
    pub gicd_base: u64,
    pub gicd_size: u64,
    pub gicr_base: u64,
    pub gicr_size: u64,
}

/// Discovered ARM PL011 UART MMIO window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UartPl011Info {
    pub base: u64,
    pub size: u64,
    pub node_path: String,
}

/// Discovered `virtio,mmio` transport slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioMmioDevice {
    pub base: u64,
    pub size: u64,
    pub irq: Option<u32>,
    pub node_path: String,
}

/// Aggregated `aarch64` early-boot hardware description extracted from an FDT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aarch64BootInfo {
    pub boot_cpuid_phys: u32,
    pub memory_regions: Vec<RegRange>,
    pub total_memory_bytes: u64,
    pub mem_reservations: Vec<MemReserveEntry>,
    pub cpus: Vec<CpuInfo>,
    pub cpu_count: usize,
    pub bootargs: Option<String>,
    pub stdout_path: Option<String>,
    pub gicv3: Option<GicV3Info>,
    pub pl011_uart: Option<UartPl011Info>,
    pub virtio_mmio: Vec<VirtioMmioDevice>,
}

/// Zero-allocation iterator over FDT memory reservation entries.
#[derive(Debug, Clone, Copy)]
pub struct MemReserveIter<'a> {
    blob: &'a [u8],
    offset: usize,
    remaining: usize,
}

impl<'a> Iterator for MemReserveIter<'a> {
    type Item = MemReserveEntry;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let address = read_be_u64(self.blob, self.offset).ok()?;
        let size = read_be_u64(self.blob, self.offset + 8).ok()?;
        self.offset += 16;
        self.remaining -= 1;
        Some(MemReserveEntry { address, size })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a> ExactSizeIterator for MemReserveIter<'a> {}

/// Zero-allocation borrowed view of a validated Devicetree Spec v0.4 blob.
///
/// Validates header geometry, alignment, section non-overlap, and the memory
/// reservation map on construction without heap allocation, enabling single-pass
/// streaming extraction of [`Aarch64BootInfo`].
#[derive(Debug, Clone, Copy)]
pub struct FdtView<'a> {
    bounded: &'a [u8],
    header: FdtHeader,
    rsv_count: usize,
}

impl<'a> FdtView<'a> {
    /// Validates header and memory reservation block without allocating.
    pub fn parse(blob: &'a [u8]) -> Result<Self, FdtError> {
        let header = FdtHeader::parse(blob)?;
        let bounded = &blob[..header.totalsize as usize];
        let rsv_count = validate_mem_rsvmap(bounded, &header)?;
        Ok(Self {
            bounded,
            header,
            rsv_count,
        })
    }

    /// Returns the validated [`FdtHeader`].
    #[inline]
    pub const fn header(&self) -> FdtHeader {
        self.header
    }

    /// Returns the number of memory reservation entries (excluding the `(0, 0)` terminator).
    #[inline]
    pub const fn mem_reservation_count(&self) -> usize {
        self.rsv_count
    }

    /// Returns a zero-allocation iterator over the memory reservation entries.
    #[inline]
    pub fn iter_mem_reservations(&self) -> MemReserveIter<'a> {
        MemReserveIter {
            blob: self.bounded,
            offset: self.header.off_mem_rsvmap as usize,
            remaining: self.rsv_count,
        }
    }

    /// Extracts [`Aarch64BootInfo`] in a single streaming pass over `dt_struct`,
    /// avoiding intermediate [`FdtTree`] AST allocations while enforcing 100%
    /// identical structural validation and error semantics.
    pub fn extract_boot_info(&self) -> Result<Aarch64BootInfo, FdtError> {
        let struct_start = self.header.off_dt_struct as usize;
        let struct_end = struct_start + self.header.size_dt_struct as usize;
        let strings_start = self.header.off_dt_strings as usize;
        let strings_end = strings_start + self.header.size_dt_strings as usize;

        let struct_slice = &self.bounded[struct_start..struct_end];
        let strings_slice = &self.bounded[strings_start..strings_end];

        extract_boot_info_streaming(self, struct_slice, strings_slice)
    }

    /// Zero-allocation property lookup by canonical absolute node path (e.g. `"/chosen"`)
    /// and exact property name (e.g. `"bootargs"`). Returns the borrowed raw property bytes
    /// without constructing an [`FdtTree`] or allocating on the heap.
    pub fn find_prop_by_path(&self, target_path: &str, prop_name: &str) -> Result<Option<&'a [u8]>, FdtError> {
        let struct_start = self.header.off_dt_struct as usize;
        let struct_end = struct_start + self.header.size_dt_struct as usize;
        let strings_start = self.header.off_dt_strings as usize;
        let strings_end = strings_start + self.header.size_dt_strings as usize;
        let struct_slice = &self.bounded[struct_start..struct_end];
        let strings_slice = &self.bounded[strings_start..strings_end];

        let target = target_path.as_bytes();
        let wanted = prop_name.as_bytes();

        let mut cursor = 0usize;
        let mut depth = 0usize;
        // Track prefix match length in `target` at each depth (`usize::MAX` = mismatch).
        let mut match_pos = [usize::MAX; MAX_FDT_DEPTH];
        let mut seen_root = false;
        let mut total_nodes = 0usize;
        let mut prop_counts = [0usize; MAX_FDT_DEPTH];
        let mut found: Option<&'a [u8]> = None;

        while cursor < struct_slice.len() {
            let token = read_be_u32(struct_slice, cursor)?;
            cursor += 4;
            match token {
                FDT_NOP => {}
                FDT_BEGIN_NODE => {
                    if depth == 0 && seen_root {
                        return Err(FdtError::MultipleRootNodes);
                    }
                    if depth >= MAX_FDT_DEPTH {
                        return Err(FdtError::DepthLimitExceeded {
                            max_depth: MAX_FDT_DEPTH,
                        });
                    }
                    total_nodes += 1;
                    if total_nodes > MAX_FDT_NODES {
                        return Err(FdtError::TooManyNodes);
                    }
                    let (raw_name, after_nul) = read_nul_bytes_validated(struct_slice, cursor)?;
                    cursor = align_up_4(after_nul).ok_or(FdtError::TruncatedStructBlock)?;
                    if cursor > struct_slice.len() {
                        return Err(FdtError::TruncatedStructBlock);
                    }

                    let pos = if depth == 0 {
                        if target.first() == Some(&b'/') { 1 } else { usize::MAX }
                    } else {
                        let parent_pos = match_pos[depth - 1];
                        if parent_pos == usize::MAX {
                            usize::MAX
                        } else if parent_pos == 1 {
                            // Parent path is "/"
                            if target.len() >= 1 + raw_name.len()
                                && &target[1..1 + raw_name.len()] == raw_name
                            {
                                1 + raw_name.len()
                            } else {
                                usize::MAX
                            }
                        } else if target.len() >= parent_pos + 1 + raw_name.len()
                            && target[parent_pos] == b'/'
                            && &target[parent_pos + 1..parent_pos + 1 + raw_name.len()] == raw_name
                        {
                            parent_pos + 1 + raw_name.len()
                        } else {
                            usize::MAX
                        }
                    };
                    match_pos[depth] = pos;
                    prop_counts[depth] = 0;
                    depth += 1;
                }
                FDT_PROP => {
                    if depth == 0 {
                        return Err(FdtError::PropertyOutsideNode);
                    }
                    if prop_counts[depth - 1] >= MAX_FDT_PROPS_PER_NODE {
                        return Err(FdtError::TooManyProperties);
                    }
                    prop_counts[depth - 1] += 1;

                    let val_len = read_be_u32(struct_slice, cursor)? as usize;
                    let nameoff = read_be_u32(struct_slice, cursor + 4)?;
                    cursor += 8;

                    if (nameoff as usize) >= strings_slice.len() {
                        return Err(FdtError::StringOffsetOutOfBounds(nameoff));
                    }
                    let (pname, _) = read_nul_bytes_validated(strings_slice, nameoff as usize)?;
                    let val_end = cursor
                        .checked_add(val_len)
                        .ok_or(FdtError::TruncatedStructBlock)?;
                    let val_slice = struct_slice
                        .get(cursor..val_end)
                        .ok_or(FdtError::TruncatedStructBlock)?;
                    let next_cursor = align_up_4(val_end).ok_or(FdtError::TruncatedStructBlock)?;
                    if next_cursor > struct_slice.len() {
                        return Err(FdtError::TruncatedStructBlock);
                    }
                    cursor = next_cursor;

                    if found.is_none()
                        && match_pos[depth - 1] == target.len()
                        && pname == wanted
                    {
                        found = Some(val_slice);
                    }
                }
                FDT_END_NODE => {
                    if depth == 0 {
                        return Err(FdtError::UnexpectedEndNode);
                    }
                    if depth == 1 {
                        seen_root = true;
                    }
                    depth -= 1;
                }
                FDT_END => {
                    if depth != 0 {
                        return Err(FdtError::UnclosedNodesAtEnd);
                    }
                    if !seen_root {
                        return Err(FdtError::MissingRootNode);
                    }
                    return Ok(found);
                }
                other => return Err(FdtError::UnknownToken(other)),
            }
        }
        Err(FdtError::MissingEndToken)
    }
}

impl Aarch64BootInfo {
    /// Parses a raw DTB blob and extracts [`Aarch64BootInfo`] via single-pass
    /// streaming scan (zero intermediate AST allocations).
    pub fn from_dtb(blob: &[u8]) -> Result<Self, FdtError> {
        FdtView::parse(blob)?.extract_boot_info()
    }

    /// Extracts [`Aarch64BootInfo`] from an already-parsed [`FdtTree`].
    pub fn from_fdt(tree: &FdtTree) -> Result<Self, FdtError> {
        let root_addr_cells = tree.root.address_cells();
        let root_size_cells = tree.root.size_cells();

        // 1. /memory* nodes
        let mut memory_regions = Vec::new();
        let mut total_memory_bytes: u64 = 0;
        for child in &tree.root.children {
            let is_memory = child.prop_str("device_type") == Some("memory")
                || child.name == "memory"
                || child.name.starts_with("memory@");
            if is_memory && !child.is_disabled() {
                let regs = child.parse_reg_pairs(root_addr_cells, root_size_cells)?;
                for reg in regs {
                    if reg.size > 0 {
                        total_memory_bytes = total_memory_bytes.saturating_add(reg.size);
                        memory_regions.push(reg);
                    }
                }
            }
        }

        // 2. /cpus
        let mut cpus = Vec::new();
        if let Some(cpus_node) = tree.find_node("/cpus") {
            let cpu_addr_cells = cpus_node.address_cells();
            let cpu_size_cells = cpus_node.prop_u32("#size-cells").unwrap_or(0);
            for child in &cpus_node.children {
                let is_cpu = child.prop_str("device_type") == Some("cpu")
                    || child.name == "cpu"
                    || child.name.starts_with("cpu@");
                if is_cpu && !child.is_disabled() {
                    let regs = child.parse_reg_pairs(cpu_addr_cells, cpu_size_cells)?;
                    if let Some(first) = regs.first() {
                        let enable_method = child.prop_str("enable-method").map(String::from);
                        let compatible = child.compatible().into_iter().next().map(String::from);
                        cpus.push(CpuInfo {
                            mpidr: first.base,
                            enable_method,
                            compatible,
                        });
                    }
                }
            }
        }
        let cpu_count = cpus.len();

        // 3. /chosen
        let (bootargs, stdout_path) = match tree.find_node("/chosen") {
            Some(chosen) => (
                chosen.prop_str("bootargs").map(String::from),
                chosen.prop_str("stdout-path").map(String::from),
            ),
            None => (None, None),
        };

        // 4. arm,gic-v3 (GICD = reg[0], GICR = reg[1])
        let mut gicv3 = None;
        for (node, p_addr, p_size) in tree.find_compatible("arm,gic-v3") {
            if node.is_disabled() {
                continue;
            }
            let regs = node.parse_reg_pairs(p_addr, p_size)?;
            if regs.len() >= 2 {
                gicv3 = Some(GicV3Info {
                    gicd_base: regs[0].base,
                    gicd_size: regs[0].size,
                    gicr_base: regs[1].base,
                    gicr_size: regs[1].size,
                });
                break;
            }
        }

        // 5. arm,pl011 (prefer stdout-path match if present)
        let stdout_node_path = stdout_path
            .as_deref()
            .map(|p| p.split(':').next().unwrap_or(p));
        let mut pl011_uart: Option<UartPl011Info> = None;
        for (node, p_addr, p_size) in tree.find_compatible("arm,pl011") {
            if node.is_disabled() {
                continue;
            }
            let regs = node.parse_reg_pairs(p_addr, p_size)?;
            if let Some(first) = regs.first() {
                let candidate = UartPl011Info {
                    base: first.base,
                    size: first.size,
                    node_path: node.path.clone(),
                };
                if stdout_node_path == Some(node.path.as_str()) {
                    pl011_uart = Some(candidate);
                    break;
                }
                if pl011_uart.is_none() {
                    pl011_uart = Some(candidate);
                }
            }
        }

        // 6. virtio,mmio devices
        let mut virtio_mmio = Vec::new();
        for (node, p_addr, p_size) in tree.find_compatible("virtio,mmio") {
            if node.is_disabled() {
                continue;
            }
            let regs = node.parse_reg_pairs(p_addr, p_size)?;
            if let Some(first) = regs.first() {
                let irq = decode_gic_irq(node.prop("interrupts"));
                virtio_mmio.push(VirtioMmioDevice {
                    base: first.base,
                    size: first.size,
                    irq,
                    node_path: node.path.clone(),
                });
            }
        }

        Ok(Self {
            boot_cpuid_phys: tree.header.boot_cpuid_phys,
            memory_regions,
            total_memory_bytes,
            mem_reservations: tree.mem_reservations.clone(),
            cpus,
            cpu_count,
            bootargs,
            stdout_path,
            gicv3,
            pl011_uart,
            virtio_mmio,
        })
    }
}

/// Synthetic Devicetree Spec v0.4 binary builder for deterministic testing
/// and virtual platform DTB synthesis.
#[derive(Debug, Clone)]
pub struct FdtBuilder {
    boot_cpuid_phys: u32,
    mem_reservations: Vec<MemReserveEntry>,
    struct_buf: Vec<u8>,
    strings_buf: Vec<u8>,
    string_offsets: Vec<(String, u32)>,
}

impl Default for FdtBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl FdtBuilder {
    /// Creates an empty FDT builder.
    pub fn new() -> Self {
        Self {
            boot_cpuid_phys: 0,
            mem_reservations: Vec::new(),
            struct_buf: Vec::new(),
            strings_buf: Vec::new(),
            string_offsets: Vec::new(),
        }
    }

    /// Sets the `boot_cpuid_phys` header field.
    pub fn boot_cpuid_phys(&mut self, cpuid: u32) -> &mut Self {
        self.boot_cpuid_phys = cpuid;
        self
    }

    /// Appends a `(address, size)` entry to the memory reservation block.
    pub fn add_mem_reservation(&mut self, address: u64, size: u64) -> &mut Self {
        self.mem_reservations
            .push(MemReserveEntry { address, size });
        self
    }

    /// Emits an `FDT_BEGIN_NODE` token with the given unit name (`""` for root).
    pub fn begin_node(&mut self, name: &str) -> &mut Self {
        push_be_u32(&mut self.struct_buf, FDT_BEGIN_NODE);
        self.struct_buf.extend_from_slice(name.as_bytes());
        self.struct_buf.push(0);
        pad_to_4(&mut self.struct_buf);
        self
    }

    /// Emits an `FDT_END_NODE` token.
    pub fn end_node(&mut self) -> &mut Self {
        push_be_u32(&mut self.struct_buf, FDT_END_NODE);
        self
    }

    /// Emits an `FDT_NOP` token.
    pub fn nop(&mut self) -> &mut Self {
        push_be_u32(&mut self.struct_buf, FDT_NOP);
        self
    }

    /// Emits an `FDT_PROP` with arbitrary raw bytes.
    pub fn prop_bytes(&mut self, name: &str, value: &[u8]) -> &mut Self {
        let nameoff = self.intern_string(name);
        push_be_u32(&mut self.struct_buf, FDT_PROP);
        push_be_u32(&mut self.struct_buf, value.len() as u32);
        push_be_u32(&mut self.struct_buf, nameoff);
        self.struct_buf.extend_from_slice(value);
        pad_to_4(&mut self.struct_buf);
        self
    }

    /// Emits an empty (0-length) boolean property.
    pub fn prop_empty(&mut self, name: &str) -> &mut Self {
        self.prop_bytes(name, &[])
    }

    /// Emits a big-endian `u32` property.
    pub fn prop_u32(&mut self, name: &str, value: u32) -> &mut Self {
        self.prop_bytes(name, &value.to_be_bytes())
    }

    /// Emits a big-endian `u64` property.
    pub fn prop_u64(&mut self, name: &str, value: u64) -> &mut Self {
        self.prop_bytes(name, &value.to_be_bytes())
    }

    /// Emits a list of big-endian `u32` cells.
    pub fn prop_u32_list(&mut self, name: &str, values: &[u32]) -> &mut Self {
        let nameoff = self.intern_string(name);
        let byte_len = values.len() * 4;
        self.struct_buf.reserve(12 + byte_len);
        push_be_u32(&mut self.struct_buf, FDT_PROP);
        push_be_u32(&mut self.struct_buf, byte_len as u32);
        push_be_u32(&mut self.struct_buf, nameoff);
        for &v in values {
            self.struct_buf.extend_from_slice(&v.to_be_bytes());
        }
        self
    }

    /// Emits a NUL-terminated UTF-8 string property.
    pub fn prop_str(&mut self, name: &str, value: &str) -> &mut Self {
        let nameoff = self.intern_string(name);
        let byte_len = value.len() + 1;
        self.struct_buf.reserve(12 + byte_len + 3);
        push_be_u32(&mut self.struct_buf, FDT_PROP);
        push_be_u32(&mut self.struct_buf, byte_len as u32);
        push_be_u32(&mut self.struct_buf, nameoff);
        self.struct_buf.extend_from_slice(value.as_bytes());
        self.struct_buf.push(0);
        pad_to_4(&mut self.struct_buf);
        self
    }

    /// Emits a NUL-separated list of UTF-8 strings (e.g. `compatible`).
    pub fn prop_str_list(&mut self, name: &str, values: &[&str]) -> &mut Self {
        let nameoff = self.intern_string(name);
        let total_len: usize = values.iter().map(|s| s.len() + 1).sum();
        self.struct_buf.reserve(12 + total_len + 3);
        push_be_u32(&mut self.struct_buf, FDT_PROP);
        push_be_u32(&mut self.struct_buf, total_len as u32);
        push_be_u32(&mut self.struct_buf, nameoff);
        for s in values {
            self.struct_buf.extend_from_slice(s.as_bytes());
            self.struct_buf.push(0);
        }
        pad_to_4(&mut self.struct_buf);
        self
    }

    /// Emits a `reg` property encoded with `addr_cells` and `size_cells` (each 0..=2).
    pub fn prop_reg(
        &mut self,
        pairs: &[(u64, u64)],
        addr_cells: u32,
        size_cells: u32,
    ) -> &mut Self {
        let cells_per_pair = (if addr_cells <= 2 { addr_cells } else { 0 })
            + (if size_cells <= 2 { size_cells } else { 0 });
        let byte_len = pairs.len() * (cells_per_pair as usize) * 4;
        let nameoff = self.intern_string("reg");
        self.struct_buf.reserve(12 + byte_len);
        push_be_u32(&mut self.struct_buf, FDT_PROP);
        push_be_u32(&mut self.struct_buf, byte_len as u32);
        push_be_u32(&mut self.struct_buf, nameoff);
        for &(base, size) in pairs {
            push_cells_u64_be(&mut self.struct_buf, base, addr_cells);
            push_cells_u64_be(&mut self.struct_buf, size, size_cells);
        }
        self
    }

    /// Finalizes the structure block (`FDT_END`) and assembles the complete DTB blob.
    pub fn finish(mut self) -> Vec<u8> {
        push_be_u32(&mut self.struct_buf, FDT_END);

        // Header (40 bytes) -> align to 8 bytes (already 40 % 8 == 0).
        let off_mem_rsvmap = FDT_HEADER_SIZE as u32;
        let rsv_count = self.mem_reservations.len() + 1; // +1 for (0, 0) terminator
        let rsv_size = (rsv_count * 16) as u32;

        let off_dt_struct = off_mem_rsvmap + rsv_size;
        let size_dt_struct = self.struct_buf.len() as u32;

        let off_dt_strings = off_dt_struct + size_dt_struct;
        let size_dt_strings = self.strings_buf.len() as u32;

        let totalsize = off_dt_strings + size_dt_strings;

        let mut out = Vec::with_capacity(totalsize as usize);
        push_be_u32(&mut out, FDT_MAGIC);
        push_be_u32(&mut out, totalsize);
        push_be_u32(&mut out, off_dt_struct);
        push_be_u32(&mut out, off_dt_strings);
        push_be_u32(&mut out, off_mem_rsvmap);
        push_be_u32(&mut out, FDT_CURRENT_VERSION);
        push_be_u32(&mut out, FDT_LAST_COMP_VERSION);
        push_be_u32(&mut out, self.boot_cpuid_phys);
        push_be_u32(&mut out, size_dt_strings);
        push_be_u32(&mut out, size_dt_struct);

        for entry in &self.mem_reservations {
            out.extend_from_slice(&entry.address.to_be_bytes());
            out.extend_from_slice(&entry.size.to_be_bytes());
        }
        out.extend_from_slice(&0u64.to_be_bytes());
        out.extend_from_slice(&0u64.to_be_bytes());

        out.extend_from_slice(&self.struct_buf);
        out.extend_from_slice(&self.strings_buf);

        out
    }

    fn intern_string(&mut self, s: &str) -> u32 {
        for (existing, off) in &self.string_offsets {
            if existing == s {
                return *off;
            }
        }
        let off = self.strings_buf.len() as u32;
        self.strings_buf.extend_from_slice(s.as_bytes());
        self.strings_buf.push(0);
        self.string_offsets.push((s.to_string(), off));
        off
    }
}

// ---------------------------------------------------------------------------
// Internal parsing & encoding helpers (pure integer math, zero panics)
// ---------------------------------------------------------------------------

#[inline(always)]
fn read_be_u32(buf: &[u8], offset: usize) -> Result<u32, FdtError> {
    let end = offset.checked_add(4).ok_or(FdtError::TruncatedStructBlock)?;
    let slice = buf.get(offset..end).ok_or(FdtError::TruncatedStructBlock)?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline(always)]
fn read_be_u64(buf: &[u8], offset: usize) -> Result<u64, FdtError> {
    let end = offset.checked_add(8).ok_or(FdtError::InvalidMemRsvMap)?;
    let slice = buf.get(offset..end).ok_or(FdtError::InvalidMemRsvMap)?;
    Ok(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline(always)]
fn push_be_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_be_bytes());
}

#[inline(always)]
fn pad_to_4(buf: &mut Vec<u8>) {
    let rem = buf.len() & 3;
    if rem != 0 {
        let zeros = [0u8; 3];
        buf.extend_from_slice(&zeros[..4 - rem]);
    }
}

#[inline(always)]
fn align_up_4(val: usize) -> Option<usize> {
    val.checked_add(3).map(|v| v & !3usize)
}

#[inline(always)]
fn ranges_overlap(a_start: u32, a_end: u32, b_start: u32, b_end: u32) -> bool {
    if a_start == a_end || b_start == b_end {
        return false;
    }
    a_start < b_end && b_start < a_end
}

#[inline(always)]
fn slice_as_u32(val: &[u8]) -> Option<u32> {
    if val.len() == 4 {
        Some(u32::from_be_bytes([val[0], val[1], val[2], val[3]]))
    } else {
        None
    }
}

#[inline(always)]
fn slice_as_str(val: &[u8]) -> Option<&str> {
    let bytes = match val.iter().position(|&b| b == 0) {
        Some(pos) => &val[..pos],
        None => val,
    };
    core::str::from_utf8(bytes).ok()
}

#[inline]
fn slice_first_str_list(val: &[u8]) -> Option<&str> {
    for part in val.split(|&b| b == 0) {
        if !part.is_empty() {
            if let Ok(s) = core::str::from_utf8(part) {
                return Some(s);
            }
        }
    }
    None
}

#[inline]
fn slice_str_list_contains(val: &[u8], target: &str) -> bool {
    let tb = target.as_bytes();
    if tb.is_empty() {
        return false;
    }
    val.split(|&b| b == 0).any(|part| part == tb)
}

#[inline]
fn slice_is_disabled(status: Option<&[u8]>) -> bool {
    match status.and_then(slice_as_str) {
        Some("disabled") => true,
        Some(s) if s.starts_with("fail") => true,
        _ => false,
    }
}

#[inline(always)]
fn decode_cells_bytes_u64(bytes: &[u8], cells: u32) -> Result<u64, FdtError> {
    match cells {
        0 => Ok(0),
        1 => Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64),
        2 => Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
        _ => Err(FdtError::InvalidRegProperty),
    }
}

fn parse_reg_bytes(
    bytes: &[u8],
    parent_addr_cells: u32,
    parent_size_cells: u32,
) -> Result<Vec<RegRange>, FdtError> {
    if parent_addr_cells == 0 || parent_addr_cells > 2 || parent_size_cells > 2 {
        return Err(FdtError::InvalidRegProperty);
    }
    let addr_bytes = (parent_addr_cells as usize) * 4;
    let size_bytes = (parent_size_cells as usize) * 4;
    let stride = addr_bytes + size_bytes;
    if stride == 0 || bytes.len() % stride != 0 {
        return Err(FdtError::InvalidRegProperty);
    }
    let mut ranges = Vec::with_capacity(bytes.len() / stride);
    let mut idx = 0;
    while idx < bytes.len() {
        let base = decode_cells_bytes_u64(&bytes[idx..idx + addr_bytes], parent_addr_cells)?;
        let size = if parent_size_cells == 0 {
            0
        } else {
            decode_cells_bytes_u64(
                &bytes[idx + addr_bytes..idx + stride],
                parent_size_cells,
            )?
        };
        ranges.push(RegRange { base, size });
        idx += stride;
    }
    Ok(ranges)
}

#[inline]
fn parse_first_reg_bytes(
    bytes: &[u8],
    parent_addr_cells: u32,
    parent_size_cells: u32,
) -> Result<Option<RegRange>, FdtError> {
    if parent_addr_cells == 0 || parent_addr_cells > 2 || parent_size_cells > 2 {
        return Err(FdtError::InvalidRegProperty);
    }
    let addr_bytes = (parent_addr_cells as usize) * 4;
    let size_bytes = (parent_size_cells as usize) * 4;
    let stride = addr_bytes + size_bytes;
    if stride == 0 || bytes.len() % stride != 0 {
        return Err(FdtError::InvalidRegProperty);
    }
    if bytes.is_empty() {
        return Ok(None);
    }
    let base = decode_cells_bytes_u64(&bytes[..addr_bytes], parent_addr_cells)?;
    let size = if parent_size_cells == 0 {
        0
    } else {
        decode_cells_bytes_u64(&bytes[addr_bytes..stride], parent_size_cells)?
    };
    Ok(Some(RegRange { base, size }))
}

#[inline]
fn push_cells_u64_be(out: &mut Vec<u8>, value: u64, cells: u32) {
    match cells {
        0 => {}
        1 => out.extend_from_slice(&(value as u32).to_be_bytes()),
        2 => out.extend_from_slice(&value.to_be_bytes()),
        _ => {}
    }
}

#[inline(always)]
fn read_nul_bytes_validated(buf: &[u8], offset: usize) -> Result<(&[u8], usize), FdtError> {
    let tail = buf
        .get(offset..)
        .ok_or(FdtError::UnterminatedOrInvalidString)?;
    let mut i = 0usize;
    let mut or_all = 0u8;
    while i < tail.len() {
        let b = tail[i];
        if b == 0 {
            let slice = &tail[..i];
            if (or_all & 0x80) != 0 && core::str::from_utf8(slice).is_err() {
                return Err(FdtError::UnterminatedOrInvalidString);
            }
            return Ok((slice, offset + i + 1));
        }
        or_all |= b;
        i += 1;
    }
    Err(FdtError::UnterminatedOrInvalidString)
}

#[inline]
fn read_nul_str(buf: &[u8], offset: usize) -> Result<(&str, usize), FdtError> {
    let tail = buf
        .get(offset..)
        .ok_or(FdtError::UnterminatedOrInvalidString)?;
    let nul_rel = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or(FdtError::UnterminatedOrInvalidString)?;
    let s = core::str::from_utf8(&tail[..nul_rel])
        .map_err(|_| FdtError::UnterminatedOrInvalidString)?;
    Ok((s, offset + nul_rel + 1))
}

fn validate_mem_rsvmap(blob: &[u8], header: &FdtHeader) -> Result<usize, FdtError> {
    let mut count = 0usize;
    let mut offset = header.off_mem_rsvmap as usize;
    let struct_start = header.off_dt_struct;
    let struct_end = header.off_dt_struct + header.size_dt_struct;
    let strings_start = header.off_dt_strings;
    let strings_end = header.off_dt_strings + header.size_dt_strings;

    loop {
        let entry_end = offset.checked_add(16).ok_or(FdtError::InvalidMemRsvMap)?;
        if entry_end > blob.len() {
            return Err(FdtError::InvalidMemRsvMap);
        }

        let entry_start_u32 = offset as u32;
        let entry_end_u32 = entry_end as u32;
        if ranges_overlap(entry_start_u32, entry_end_u32, struct_start, struct_end)
            || ranges_overlap(entry_start_u32, entry_end_u32, strings_start, strings_end)
        {
            return Err(FdtError::OverlappingSections);
        }

        let address = read_be_u64(blob, offset)?;
        let size = read_be_u64(blob, offset + 8)?;
        offset = entry_end;

        if address == 0 && size == 0 {
            break;
        }
        if count >= MAX_MEM_RSV_ENTRIES {
            return Err(FdtError::InvalidMemRsvMap);
        }
        count += 1;
    }

    Ok(count)
}

fn parse_mem_rsvmap(blob: &[u8], header: &FdtHeader) -> Result<Vec<MemReserveEntry>, FdtError> {
    let count = validate_mem_rsvmap(blob, header)?;
    let mut entries = Vec::with_capacity(count);
    let mut offset = header.off_mem_rsvmap as usize;
    for _ in 0..count {
        let address = read_be_u64(blob, offset)?;
        let size = read_be_u64(blob, offset + 8)?;
        offset += 16;
        entries.push(MemReserveEntry { address, size });
    }
    Ok(entries)
}

fn parse_struct_block(struct_slice: &[u8], strings_slice: &[u8]) -> Result<FdtNode, FdtError> {
    let mut cursor: usize = 0;
    let mut stack: Vec<FdtNode> = Vec::with_capacity(8);
    let mut root: Option<FdtNode> = None;
    let mut total_nodes: usize = 0;

    while cursor < struct_slice.len() {
        let token = read_be_u32(struct_slice, cursor)?;
        cursor += 4;

        match token {
            FDT_NOP => {}
            FDT_BEGIN_NODE => {
                if stack.is_empty() && root.is_some() {
                    return Err(FdtError::MultipleRootNodes);
                }
                if stack.len() >= MAX_FDT_DEPTH {
                    return Err(FdtError::DepthLimitExceeded {
                        max_depth: MAX_FDT_DEPTH,
                    });
                }
                total_nodes += 1;
                if total_nodes > MAX_FDT_NODES {
                    return Err(FdtError::TooManyNodes);
                }

                let (raw_name, after_nul) = read_nul_str(struct_slice, cursor)?;
                cursor = align_up_4(after_nul).ok_or(FdtError::TruncatedStructBlock)?;
                if cursor > struct_slice.len() {
                    return Err(FdtError::TruncatedStructBlock);
                }

                let path = match stack.last() {
                    None => String::from("/"),
                    Some(parent) => {
                        if parent.path == "/" {
                            let mut p = String::with_capacity(1 + raw_name.len());
                            p.push('/');
                            p.push_str(raw_name);
                            p
                        } else {
                            let mut p =
                                String::with_capacity(parent.path.len() + 1 + raw_name.len());
                            p.push_str(&parent.path);
                            p.push('/');
                            p.push_str(raw_name);
                            p
                        }
                    }
                };

                stack.push(FdtNode {
                    name: String::from(raw_name),
                    path,
                    properties: Vec::new(),
                    children: Vec::new(),
                });
            }
            FDT_PROP => {
                let current = stack.last_mut().ok_or(FdtError::PropertyOutsideNode)?;
                if current.properties.len() >= MAX_FDT_PROPS_PER_NODE {
                    return Err(FdtError::TooManyProperties);
                }

                let val_len = read_be_u32(struct_slice, cursor)? as usize;
                let nameoff = read_be_u32(struct_slice, cursor + 4)?;
                cursor += 8;

                if (nameoff as usize) >= strings_slice.len() {
                    return Err(FdtError::StringOffsetOutOfBounds(nameoff));
                }
                let (prop_name, _) = read_nul_str(strings_slice, nameoff as usize)?;

                let val_end = cursor
                    .checked_add(val_len)
                    .ok_or(FdtError::TruncatedStructBlock)?;
                let val_slice = struct_slice
                    .get(cursor..val_end)
                    .ok_or(FdtError::TruncatedStructBlock)?;

                let next_cursor = align_up_4(val_end).ok_or(FdtError::TruncatedStructBlock)?;
                if next_cursor > struct_slice.len() {
                    return Err(FdtError::TruncatedStructBlock);
                }
                cursor = next_cursor;

                current.properties.push(FdtProp {
                    name: String::from(prop_name),
                    value: val_slice.to_vec(),
                });
            }
            FDT_END_NODE => {
                let finished = stack.pop().ok_or(FdtError::UnexpectedEndNode)?;
                match stack.last_mut() {
                    Some(parent) => parent.children.push(finished),
                    None => root = Some(finished),
                }
            }
            FDT_END => {
                if !stack.is_empty() {
                    return Err(FdtError::UnclosedNodesAtEnd);
                }
                return root.ok_or(FdtError::MissingRootNode);
            }
            other => return Err(FdtError::UnknownToken(other)),
        }
    }

    Err(FdtError::MissingEndToken)
}

const INLINE_STREAM_DEPTH: usize = 6;

#[derive(Clone, Copy)]
struct StreamFrame<'a> {
    name: &'a [u8],
    preorder_id: usize,
    prop_count: usize,
    has_children: bool,
    is_first_cpus: bool,
    addr_cells: Option<&'a [u8]>,
    size_cells: Option<&'a [u8]>,
    device_type: Option<&'a [u8]>,
    status: Option<&'a [u8]>,
    compatible: Option<&'a [u8]>,
    reg: Option<&'a [u8]>,
    interrupts: Option<&'a [u8]>,
    enable_method: Option<&'a [u8]>,
    bootargs: Option<&'a [u8]>,
    stdout_path: Option<&'a [u8]>,
}

impl<'a> StreamFrame<'a> {
    const EMPTY: Self = Self {
        name: &[],
        preorder_id: 0,
        prop_count: 0,
        has_children: false,
        is_first_cpus: false,
        addr_cells: None,
        size_cells: None,
        device_type: None,
        status: None,
        compatible: None,
        reg: None,
        interrupts: None,
        enable_method: None,
        bootargs: None,
        stdout_path: None,
    };

    #[inline(always)]
    fn resolved_addr_cells(&self) -> u32 {
        self.addr_cells.and_then(slice_as_u32).unwrap_or(2)
    }

    #[inline(always)]
    fn resolved_size_cells(&self) -> u32 {
        self.size_cells.and_then(slice_as_u32).unwrap_or(1)
    }
}

struct StreamStack<'a> {
    inline: [StreamFrame<'a>; INLINE_STREAM_DEPTH],
    overflow: Vec<StreamFrame<'a>>,
    depth: usize,
}

impl<'a> StreamStack<'a> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            inline: [StreamFrame::EMPTY; INLINE_STREAM_DEPTH],
            overflow: Vec::new(),
            depth: 0,
        }
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> &StreamFrame<'a> {
        if idx < INLINE_STREAM_DEPTH {
            &self.inline[idx]
        } else {
            &self.overflow[idx - INLINE_STREAM_DEPTH]
        }
    }

    #[inline(always)]
    fn get_mut(&mut self, idx: usize) -> &mut StreamFrame<'a> {
        if idx < INLINE_STREAM_DEPTH {
            &mut self.inline[idx]
        } else {
            &mut self.overflow[idx - INLINE_STREAM_DEPTH]
        }
    }

    #[inline(always)]
    fn push(&mut self, name: &'a [u8], preorder_id: usize) {
        let mut frame = StreamFrame::EMPTY;
        frame.name = name;
        frame.preorder_id = preorder_id;
        if self.depth < INLINE_STREAM_DEPTH {
            self.inline[self.depth] = frame;
        } else {
            let ov_idx = self.depth - INLINE_STREAM_DEPTH;
            if ov_idx < self.overflow.len() {
                self.overflow[ov_idx] = frame;
            } else {
                self.overflow.push(frame);
            }
        }
        self.depth += 1;
    }
}

#[inline(always)]
fn is_top_level_named(stack: &StreamStack<'_>, target: &[u8]) -> bool {
    let depth = stack.depth;
    if depth < 2 || stack.get(depth - 1).name != target {
        return false;
    }
    let mut i = 1;
    while i + 1 < depth {
        if !stack.get(i).name.is_empty() {
            return false;
        }
        i += 1;
    }
    true
}

fn build_path_from_stack(stack: &StreamStack<'_>) -> String {
    let depth = stack.depth;
    if depth <= 1 {
        return String::from("/");
    }
    let mut cap = 1usize;
    for i in 1..depth {
        cap += stack.get(i).name.len() + 1;
    }
    let mut path = String::with_capacity(cap);
    path.push('/');
    for i in 1..depth {
        if path.len() > 1 {
            path.push('/');
        }
        if let Ok(seg) = core::str::from_utf8(stack.get(i).name) {
            path.push_str(seg);
        }
    }
    path
}

struct RawCpuCandidate<'a> {
    reg: Option<&'a [u8]>,
    enable_method: Option<&'a [u8]>,
    compatible: Option<&'a [u8]>,
}

struct RawCompatCandidate<'a> {
    preorder_id: usize,
    parent_addr_cells: u32,
    parent_size_cells: u32,
    reg: Option<&'a [u8]>,
    interrupts: Option<&'a [u8]>,
    node_path: String,
}

fn extract_boot_info_streaming<'a>(
    view: &FdtView<'a>,
    struct_slice: &'a [u8],
    strings_slice: &'a [u8],
) -> Result<Aarch64BootInfo, FdtError> {
    let mut cursor: usize = 0;
    let mut stack = StreamStack::new();
    let mut seen_root = false;
    let mut total_nodes: usize = 0;
    let mut late_cell_prop = false;

    let mut root_addr_cells: u32 = 2;
    let mut root_size_cells: u32 = 1;

    let mut mem_candidates: Vec<Option<&'a [u8]>> = Vec::new();
    let mut found_cpus = false;
    let mut cpus_addr_cells: u32 = 2;
    let mut cpus_size_cells: u32 = 0;
    let mut cpu_candidates: Vec<RawCpuCandidate<'a>> = Vec::new();

    let mut found_chosen = false;
    let mut bootargs: Option<&'a [u8]> = None;
    let mut stdout_path_raw: Option<&'a [u8]> = None;

    let mut gicv3_candidates: Vec<(usize, u32, u32, Option<&'a [u8]>)> = Vec::new();
    let mut pl011_candidates: Vec<RawCompatCandidate<'a>> = Vec::new();
    let mut virtio_candidates: Vec<RawCompatCandidate<'a>> = Vec::new();

    let mut saw_end = false;

    while cursor < struct_slice.len() {
        let token = read_be_u32(struct_slice, cursor)?;
        cursor += 4;

        match token {
            FDT_NOP => {}
            FDT_BEGIN_NODE => {
                if stack.depth == 0 && seen_root {
                    return Err(FdtError::MultipleRootNodes);
                }
                if stack.depth >= MAX_FDT_DEPTH {
                    return Err(FdtError::DepthLimitExceeded {
                        max_depth: MAX_FDT_DEPTH,
                    });
                }
                total_nodes += 1;
                if total_nodes > MAX_FDT_NODES {
                    return Err(FdtError::TooManyNodes);
                }

                let (raw_name, after_nul) = read_nul_bytes_validated(struct_slice, cursor)?;
                cursor = align_up_4(after_nul).ok_or(FdtError::TruncatedStructBlock)?;
                if cursor > struct_slice.len() {
                    return Err(FdtError::TruncatedStructBlock);
                }

                if stack.depth > 0 {
                    stack.get_mut(stack.depth - 1).has_children = true;
                }
                stack.push(raw_name, total_nodes);

                if !found_cpus && is_top_level_named(&stack, b"cpus") {
                    found_cpus = true;
                    stack.get_mut(stack.depth - 1).is_first_cpus = true;
                }
            }
            FDT_PROP => {
                if stack.depth == 0 {
                    return Err(FdtError::PropertyOutsideNode);
                }
                let frame = stack.get_mut(stack.depth - 1);
                if frame.prop_count >= MAX_FDT_PROPS_PER_NODE {
                    return Err(FdtError::TooManyProperties);
                }
                frame.prop_count += 1;

                let val_len = read_be_u32(struct_slice, cursor)? as usize;
                let nameoff = read_be_u32(struct_slice, cursor + 4)?;
                cursor += 8;

                if (nameoff as usize) >= strings_slice.len() {
                    return Err(FdtError::StringOffsetOutOfBounds(nameoff));
                }
                let (prop_name, _) = read_nul_bytes_validated(strings_slice, nameoff as usize)?;

                let val_end = cursor
                    .checked_add(val_len)
                    .ok_or(FdtError::TruncatedStructBlock)?;
                let val_slice = struct_slice
                    .get(cursor..val_end)
                    .ok_or(FdtError::TruncatedStructBlock)?;

                let next_cursor = align_up_4(val_end).ok_or(FdtError::TruncatedStructBlock)?;
                if next_cursor > struct_slice.len() {
                    return Err(FdtError::TruncatedStructBlock);
                }
                cursor = next_cursor;

                // Length-filtered dispatch skips non-boot properties in 1 branch.
                match prop_name.len() {
                    3 => {
                        if prop_name == b"reg" && frame.reg.is_none() {
                            frame.reg = Some(val_slice);
                        }
                    }
                    6 => {
                        if prop_name == b"status" && frame.status.is_none() {
                            frame.status = Some(val_slice);
                        }
                    }
                    8 => {
                        if prop_name == b"bootargs" && frame.bootargs.is_none() {
                            frame.bootargs = Some(val_slice);
                        }
                    }
                    10 => {
                        if prop_name == b"compatible" {
                            if frame.compatible.is_none() {
                                frame.compatible = Some(val_slice);
                            }
                        } else if prop_name == b"interrupts" && frame.interrupts.is_none() {
                            frame.interrupts = Some(val_slice);
                        }
                    }
                    11 => {
                        if prop_name == b"device_type" {
                            if frame.device_type.is_none() {
                                frame.device_type = Some(val_slice);
                            }
                        } else if prop_name == b"stdout-path" {
                            if frame.stdout_path.is_none() {
                                frame.stdout_path = Some(val_slice);
                            }
                        } else if prop_name == b"#size-cells" && frame.size_cells.is_none() {
                            frame.size_cells = Some(val_slice);
                            if frame.has_children {
                                late_cell_prop = true;
                            }
                        }
                    }
                    13 => {
                        if prop_name == b"enable-method" && frame.enable_method.is_none() {
                            frame.enable_method = Some(val_slice);
                        }
                    }
                    14 => {
                        if prop_name == b"#address-cells" && frame.addr_cells.is_none() {
                            frame.addr_cells = Some(val_slice);
                            if frame.has_children {
                                late_cell_prop = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            FDT_END_NODE => {
                if stack.depth == 0 {
                    return Err(FdtError::UnexpectedEndNode);
                }
                let node_depth = stack.depth;
                let (
                    name,
                    preorder_id,
                    is_first_cpus,
                    addr_cells,
                    size_cells,
                    device_type,
                    status,
                    compatible,
                    reg,
                    interrupts,
                    enable_method,
                    f_bootargs,
                    f_stdout_path,
                ) = {
                    let f = stack.get(node_depth - 1);
                    (
                        f.name,
                        f.preorder_id,
                        f.is_first_cpus,
                        f.addr_cells,
                        f.size_cells,
                        f.device_type,
                        f.status,
                        f.compatible,
                        f.reg,
                        f.interrupts,
                        f.enable_method,
                        f.bootargs,
                        f.stdout_path,
                    )
                };
                let disabled = slice_is_disabled(status);

                if node_depth == 1 {
                    root_addr_cells = addr_cells.and_then(slice_as_u32).unwrap_or(2);
                    root_size_cells = size_cells.and_then(slice_as_u32).unwrap_or(1);
                    seen_root = true;
                } else {
                    if is_first_cpus {
                        cpus_addr_cells = addr_cells.and_then(slice_as_u32).unwrap_or(2);
                        cpus_size_cells = size_cells.and_then(slice_as_u32).unwrap_or(0);
                    }
                    if !found_chosen && is_top_level_named(&stack, b"chosen") {
                        found_chosen = true;
                        bootargs = f_bootargs;
                        stdout_path_raw = f_stdout_path;
                    }
                    // Direct children of root: /memory*
                    if node_depth == 2 && !disabled {
                        let is_memory = device_type.and_then(slice_as_str) == Some("memory")
                            || name == b"memory"
                            || name.starts_with(b"memory@");
                        if is_memory {
                            mem_candidates.push(reg);
                        }
                    }
                    // Direct children of first /cpus node
                    if stack.get(node_depth - 2).is_first_cpus && !disabled {
                        let is_cpu = device_type.and_then(slice_as_str) == Some("cpu")
                            || name == b"cpu"
                            || name.starts_with(b"cpu@");
                        if is_cpu {
                            cpu_candidates.push(RawCpuCandidate {
                                reg,
                                enable_method,
                                compatible,
                            });
                        }
                    }
                }

                // Recursive compatible matches (gicv3, pl011, virtio,mmio) at any depth
                // Classified in a single pass over the NUL-separated compatible list.
                if !disabled {
                    if let Some(compat) = compatible {
                        let mut is_gic = false;
                        let mut is_pl011 = false;
                        let mut is_virtio = false;
                        for part in compat.split(|&b| b == 0) {
                            match part.len() {
                                9 if part == b"arm,pl011" => is_pl011 = true,
                                10 if part == b"arm,gic-v3" => is_gic = true,
                                11 if part == b"virtio,mmio" => is_virtio = true,
                                _ => {}
                            }
                        }
                        if is_gic || is_pl011 || is_virtio {
                            let (p_addr, p_size) = if node_depth == 1 {
                                (2, 1)
                            } else {
                                let parent = stack.get(node_depth - 2);
                                (parent.resolved_addr_cells(), parent.resolved_size_cells())
                            };
                            if is_gic {
                                gicv3_candidates.push((preorder_id, p_addr, p_size, reg));
                            }
                            if is_pl011 {
                                pl011_candidates.push(RawCompatCandidate {
                                    preorder_id,
                                    parent_addr_cells: p_addr,
                                    parent_size_cells: p_size,
                                    reg,
                                    interrupts: None,
                                    node_path: build_path_from_stack(&stack),
                                });
                            }
                            if is_virtio {
                                virtio_candidates.push(RawCompatCandidate {
                                    preorder_id,
                                    parent_addr_cells: p_addr,
                                    parent_size_cells: p_size,
                                    reg,
                                    interrupts,
                                    node_path: build_path_from_stack(&stack),
                                });
                            }
                        }
                    }
                }

                stack.depth -= 1;
            }
            FDT_END => {
                if stack.depth != 0 {
                    return Err(FdtError::UnclosedNodesAtEnd);
                }
                if !seen_root {
                    return Err(FdtError::MissingRootNode);
                }
                saw_end = true;
                break;
            }
            other => return Err(FdtError::UnknownToken(other)),
        }
    }

    if !saw_end {
        return Err(FdtError::MissingEndToken);
    }

    // Rare non-spec DTB where a parent declared #address-cells/#size-cells after child nodes:
    // fall back to full AST parse for 100% bit-exact parity.
    if late_cell_prop {
        let tree = FdtTree::parse(view.bounded)?;
        return Aarch64BootInfo::from_fdt(&tree);
    }

    // 1. /memory*
    let mut memory_regions = Vec::with_capacity(mem_candidates.len());
    let mut total_memory_bytes: u64 = 0;
    for reg_opt in mem_candidates {
        if let Some(reg_bytes) = reg_opt {
            let regs = parse_reg_bytes(reg_bytes, root_addr_cells, root_size_cells)?;
            for reg in regs {
                if reg.size > 0 {
                    total_memory_bytes = total_memory_bytes.saturating_add(reg.size);
                    memory_regions.push(reg);
                }
            }
        }
    }

    // 2. /cpus
    let mut cpus = Vec::with_capacity(cpu_candidates.len());
    for cand in cpu_candidates {
        if let Some(reg_bytes) = cand.reg {
            if let Some(first) = parse_first_reg_bytes(reg_bytes, cpus_addr_cells, cpus_size_cells)?
            {
                let enable_method = cand.enable_method.and_then(slice_as_str).map(String::from);
                let compatible = cand
                    .compatible
                    .and_then(slice_first_str_list)
                    .map(String::from);
                cpus.push(CpuInfo {
                    mpidr: first.base,
                    enable_method,
                    compatible,
                });
            }
        }
    }
    let cpu_count = cpus.len();

    // 3. /chosen
    let bootargs = bootargs.and_then(slice_as_str).map(String::from);
    let stdout_path = stdout_path_raw.and_then(slice_as_str).map(String::from);

    // 4. arm,gic-v3 (preserve pre-order traversal order)
    if gicv3_candidates.len() > 1 {
        gicv3_candidates.sort_by_key(|c| c.0);
    }
    let mut gicv3 = None;
    for (_, p_addr, p_size, reg_opt) in gicv3_candidates {
        let Some(reg_bytes) = reg_opt else {
            continue;
        };
        let regs = parse_reg_bytes(reg_bytes, p_addr, p_size)?;
        if regs.len() >= 2 {
            gicv3 = Some(GicV3Info {
                gicd_base: regs[0].base,
                gicd_size: regs[0].size,
                gicr_base: regs[1].base,
                gicr_size: regs[1].size,
            });
            break;
        }
    }

    // 5. arm,pl011 (prefer stdout-path match if present, in pre-order)
    if pl011_candidates.len() > 1 {
        pl011_candidates.sort_by_key(|c| c.preorder_id);
    }
    let stdout_node_path = stdout_path
        .as_deref()
        .map(|p| p.split(':').next().unwrap_or(p));
    let mut pl011_uart: Option<UartPl011Info> = None;
    for cand in pl011_candidates {
        let Some(reg_bytes) = cand.reg else {
            continue;
        };
        if let Some(first) =
            parse_first_reg_bytes(reg_bytes, cand.parent_addr_cells, cand.parent_size_cells)?
        {
            let is_stdout = stdout_node_path == Some(cand.node_path.as_str());
            let candidate = UartPl011Info {
                base: first.base,
                size: first.size,
                node_path: cand.node_path,
            };
            if is_stdout {
                pl011_uart = Some(candidate);
                break;
            }
            if pl011_uart.is_none() {
                pl011_uart = Some(candidate);
            }
        }
    }

    // 6. virtio,mmio devices (in pre-order)
    if virtio_candidates.len() > 1 {
        virtio_candidates.sort_by_key(|c| c.preorder_id);
    }
    let mut virtio_mmio = Vec::with_capacity(virtio_candidates.len());
    for cand in virtio_candidates {
        let Some(reg_bytes) = cand.reg else {
            continue;
        };
        if let Some(first) =
            parse_first_reg_bytes(reg_bytes, cand.parent_addr_cells, cand.parent_size_cells)?
        {
            let irq = decode_gic_irq_bytes(cand.interrupts);
            virtio_mmio.push(VirtioMmioDevice {
                base: first.base,
                size: first.size,
                irq,
                node_path: cand.node_path,
            });
        }
    }

    let mem_reservations: Vec<MemReserveEntry> = view.iter_mem_reservations().collect();

    Ok(Aarch64BootInfo {
        boot_cpuid_phys: view.header.boot_cpuid_phys,
        memory_regions,
        total_memory_bytes,
        mem_reservations,
        cpus,
        cpu_count,
        bootargs,
        stdout_path,
        gicv3,
        pl011_uart,
        virtio_mmio,
    })
}

/// Decodes a GIC 3-cell interrupt specifier `(type, irq_num, flags)` into a
/// GIC INTID (`SPI: irq_num + 32`, `PPI: irq_num + 16`), or a single-cell IRQ,
/// directly from big-endian property bytes without heap allocation.
#[inline]
fn decode_gic_irq_bytes(bytes: Option<&[u8]>) -> Option<u32> {
    let bytes = bytes?;
    if bytes.len() % 4 != 0 {
        return None;
    }
    match bytes.len() {
        4 => Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        n if n >= 12 => {
            let irq_type = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let irq_num = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            match irq_type {
                0 => irq_num.checked_add(32),
                1 => irq_num.checked_add(16),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Decodes a GIC 3-cell interrupt specifier `(type, irq_num, flags)` into a
/// GIC INTID (`SPI: irq_num + 32`, `PPI: irq_num + 16`), or a single-cell IRQ.
#[inline]
fn decode_gic_irq(prop: Option<&FdtProp>) -> Option<u32> {
    decode_gic_irq_bytes(prop.map(|p| p.value.as_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn build_qemu_virt_dtb() -> Vec<u8> {
        let mut b = FdtBuilder::new();
        b.boot_cpuid_phys(0);
        b.add_mem_reservation(0x4000_0000, 0x0001_0000);
        b.add_mem_reservation(0x4800_0000, 0x0020_0000);

        b.begin_node("")
            .prop_str("compatible", "linux,dummy-virt")
            .prop_u32("#address-cells", 2)
            .prop_u32("#size-cells", 2);

        // /chosen
        b.begin_node("chosen")
            .prop_str("bootargs", "console=ttyAMA0 earlycon=pl011,0x09000000")
            .prop_str("stdout-path", "/pl011@9000000")
            .end_node();

        // /memory@40000000 (2 GiB)
        b.begin_node("memory@40000000")
            .prop_str("device_type", "memory")
            .prop_reg(&[(0x4000_0000, 0x8000_0000)], 2, 2)
            .end_node();

        // /cpus (4x Cortex-A72)
        b.begin_node("cpus")
            .prop_u32("#address-cells", 1)
            .prop_u32("#size-cells", 0);
        for id in 0u32..4 {
            let name = alloc::format!("cpu@{}", id);
            b.begin_node(&name)
                .prop_str("device_type", "cpu")
                .prop_str("compatible", "arm,cortex-a72")
                .prop_str("enable-method", "psci")
                .prop_u32("reg", id)
                .end_node();
        }
        b.end_node(); // /cpus

        // /intc@8000000 (GICv3)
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

        // /pl011@9000000
        b.begin_node("pl011@9000000")
            .prop_str_list("compatible", &["arm,pl011", "arm,primecell"])
            .prop_reg(&[(0x0900_0000, 0x0000_1000)], 2, 2)
            .prop_u32_list("interrupts", &[0, 1, 4])
            .end_node();

        // 3x /virtio_mmio slots
        for slot in 0u64..3 {
            let base = 0x0A00_0000 + slot * 0x200;
            let name = alloc::format!("virtio_mmio@{:x}", base);
            b.begin_node(&name)
                .prop_str("compatible", "virtio,mmio")
                .prop_reg(&[(base, 0x200)], 2, 2)
                .prop_u32_list("interrupts", &[0, 16 + (slot as u32), 1])
                .end_node();
        }

        b.end_node(); // root
        b.finish()
    }

    #[test]
    fn test_qemu_virt_dtb_roundtrip_and_boot_info() {
        let dtb = build_qemu_virt_dtb();
        let tree = FdtTree::parse(&dtb).expect("valid QEMU virt DTB must parse");

        assert_eq!(tree.header.magic, FDT_MAGIC);
        assert_eq!(tree.header.version, FDT_CURRENT_VERSION);
        assert_eq!(tree.header.last_comp_version, FDT_LAST_COMP_VERSION);
        assert_eq!(tree.header.totalsize as usize, dtb.len());
        assert_eq!(tree.mem_reservations.len(), 2);

        let info = Aarch64BootInfo::from_fdt(&tree).expect("boot info extraction must succeed");
        assert_eq!(info.boot_cpuid_phys, 0);
        assert_eq!(
            info.memory_regions,
            vec![RegRange {
                base: 0x4000_0000,
                size: 0x8000_0000
            }]
        );
        assert_eq!(info.total_memory_bytes, 0x8000_0000);
        assert_eq!(info.cpu_count, 4);
        let mpidrs: Vec<u64> = info.cpus.iter().map(|c| c.mpidr).collect();
        assert_eq!(mpidrs, vec![0, 1, 2, 3]);
        assert_eq!(info.cpus[0].enable_method.as_deref(), Some("psci"));
        assert_eq!(info.cpus[0].compatible.as_deref(), Some("arm,cortex-a72"));
        assert_eq!(
            info.bootargs.as_deref(),
            Some("console=ttyAMA0 earlycon=pl011,0x09000000")
        );
        assert_eq!(info.stdout_path.as_deref(), Some("/pl011@9000000"));
        assert_eq!(
            info.gicv3,
            Some(GicV3Info {
                gicd_base: 0x0800_0000,
                gicd_size: 0x0001_0000,
                gicr_base: 0x080A_0000,
                gicr_size: 0x00F6_0000,
            })
        );
        assert_eq!(
            info.pl011_uart,
            Some(UartPl011Info {
                base: 0x0900_0000,
                size: 0x0000_1000,
                node_path: String::from("/pl011@9000000"),
            })
        );
        assert_eq!(info.virtio_mmio.len(), 3);
        assert_eq!(info.virtio_mmio[0].base, 0x0A00_0000);
        assert_eq!(info.virtio_mmio[0].irq, Some(48)); // SPI 16 + 32
        assert_eq!(info.virtio_mmio[2].base, 0x0A00_0400);
        assert_eq!(info.virtio_mmio[2].irq, Some(50)); // SPI 18 + 32
    }

    #[test]
    fn test_reject_bad_magic() {
        let mut dtb = build_qemu_virt_dtb();
        dtb[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
        assert_eq!(FdtTree::parse(&dtb), Err(FdtError::InvalidMagic(0xDEAD_BEEF)));
    }

    #[test]
    fn test_reject_truncated_header_and_blob() {
        assert_eq!(FdtTree::parse(&[]), Err(FdtError::TruncatedHeader));
        assert_eq!(FdtTree::parse(&[0u8; 39]), Err(FdtError::TruncatedHeader));

        let dtb = build_qemu_virt_dtb();
        let truncated = &dtb[..dtb.len() - 1];
        assert_eq!(
            FdtTree::parse(truncated),
            Err(FdtError::InvalidTotalSize {
                totalsize: dtb.len() as u32,
                blob_len: dtb.len() - 1,
            })
        );
    }

    #[test]
    fn test_reject_unsupported_version() {
        let mut dtb = build_qemu_virt_dtb();
        // version is at byte offset 20
        dtb[20..24].copy_from_slice(&15u32.to_be_bytes());
        dtb[24..28].copy_from_slice(&15u32.to_be_bytes());
        assert_eq!(
            FdtTree::parse(&dtb),
            Err(FdtError::UnsupportedVersion {
                version: 15,
                last_comp_version: 15,
            })
        );
    }

    #[test]
    fn test_reject_overlapping_sections() {
        // Case 1: dt_strings overlaps dt_struct
        let mut dtb = build_qemu_virt_dtb();
        let off_struct = read_be_u32(&dtb, 8).unwrap();
        dtb[12..16].copy_from_slice(&off_struct.to_be_bytes());
        assert_eq!(FdtTree::parse(&dtb), Err(FdtError::OverlappingSections));

        // Case 2: mem_rsvmap overlaps dt_struct
        let mut dtb2 = build_qemu_virt_dtb();
        let off_rsv = read_be_u32(&dtb2, 16).unwrap();
        dtb2[8..12].copy_from_slice(&off_rsv.to_be_bytes());
        assert_eq!(FdtTree::parse(&dtb2), Err(FdtError::OverlappingSections));
    }

    #[test]
    fn test_reject_unaligned_offsets() {
        let mut dtb = build_qemu_virt_dtb();
        // off_mem_rsvmap must be 8-byte aligned
        dtb[16..20].copy_from_slice(&44u32.to_be_bytes());
        assert_eq!(
            FdtTree::parse(&dtb),
            Err(FdtError::UnalignedOffset {
                section: "mem_rsvmap",
                offset: 44,
            })
        );

        let mut dtb2 = build_qemu_virt_dtb();
        // off_dt_struct must be 4-byte aligned
        dtb2[8..12].copy_from_slice(&58u32.to_be_bytes());
        assert_eq!(
            FdtTree::parse(&dtb2),
            Err(FdtError::UnalignedOffset {
                section: "dt_struct",
                offset: 58,
            })
        );
    }

    #[test]
    fn test_depth_limit_enforced() {
        // Exactly MAX_FDT_DEPTH levels (root + 31 children) must succeed.
        let mut ok_builder = FdtBuilder::new();
        ok_builder.begin_node("");
        for i in 1..MAX_FDT_DEPTH {
            ok_builder.begin_node(&alloc::format!("n{}", i));
        }
        for _ in 0..MAX_FDT_DEPTH {
            ok_builder.end_node();
        }
        let ok_dtb = ok_builder.finish();
        assert!(FdtTree::parse(&ok_dtb).is_ok());

        // MAX_FDT_DEPTH + 1 levels must be rejected cleanly.
        let mut deep_builder = FdtBuilder::new();
        deep_builder.begin_node("");
        for i in 1..=MAX_FDT_DEPTH {
            deep_builder.begin_node(&alloc::format!("n{}", i));
        }
        for _ in 0..=MAX_FDT_DEPTH {
            deep_builder.end_node();
        }
        let deep_dtb = deep_builder.finish();
        assert_eq!(
            FdtTree::parse(&deep_dtb),
            Err(FdtError::DepthLimitExceeded {
                max_depth: MAX_FDT_DEPTH,
            })
        );
    }

    #[test]
    fn test_reject_unterminated_string_and_oob_nameoff() {
        // Remove all NUL bytes from dt_strings -> must return UnterminatedOrInvalidString.
        let mut dtb = build_qemu_virt_dtb();
        let off_strings = read_be_u32(&dtb, 12).unwrap() as usize;
        let size_strings = read_be_u32(&dtb, 32).unwrap() as usize;
        for byte in &mut dtb[off_strings..off_strings + size_strings] {
            if *byte == 0 {
                *byte = b'x';
            }
        }
        assert_eq!(
            FdtTree::parse(&dtb),
            Err(FdtError::UnterminatedOrInvalidString)
        );

        // Corrupt first FDT_PROP nameoff to point past size_dt_strings.
        let mut dtb2 = build_qemu_virt_dtb();
        let off_struct = read_be_u32(&dtb2, 8).unwrap() as usize;
        // Root BEGIN_NODE (4) + "" NUL padded (4) = +8 -> first FDT_PROP token at +8,
        // len at +12, nameoff at +16.
        let bad_off = (size_strings as u32) + 100;
        dtb2[off_struct + 16..off_struct + 20].copy_from_slice(&bad_off.to_be_bytes());
        assert_eq!(
            FdtTree::parse(&dtb2),
            Err(FdtError::StringOffsetOutOfBounds(bad_off))
        );
    }

    #[test]
    fn test_memory_reservation_map_parsing_and_truncation() {
        let mut b = FdtBuilder::new();
        b.add_mem_reservation(0x4000_0000, 0x2000)
            .add_mem_reservation(0x5000_0000, 0x4000)
            .add_mem_reservation(0x6000_0000, 0x8000);
        b.begin_node("").end_node();
        let dtb = b.finish();

        let tree = FdtTree::parse(&dtb).expect("valid rsvmap");
        assert_eq!(
            tree.mem_reservations,
            vec![
                MemReserveEntry {
                    address: 0x4000_0000,
                    size: 0x2000
                },
                MemReserveEntry {
                    address: 0x5000_0000,
                    size: 0x4000
                },
                MemReserveEntry {
                    address: 0x6000_0000,
                    size: 0x8000
                },
            ]
        );

        // Overwrite the (0, 0) terminator so rsvmap runs into dt_struct -> OverlappingSections.
        let mut bad = dtb.clone();
        let term_off = FDT_HEADER_SIZE + 3 * 16;
        bad[term_off..term_off + 8].copy_from_slice(&0x7000_0000u64.to_be_bytes());
        bad[term_off + 8..term_off + 16].copy_from_slice(&0x1000u64.to_be_bytes());
        assert_eq!(FdtTree::parse(&bad), Err(FdtError::OverlappingSections));
    }

    #[test]
    fn test_memory_cell_variants_and_multi_range() {
        let mut b = FdtBuilder::new();
        b.begin_node("")
            .prop_u32("#address-cells", 1)
            .prop_u32("#size-cells", 1);
        b.begin_node("memory@10000000")
            .prop_str("device_type", "memory")
            .prop_reg(&[(0x1000_0000, 0x0400_0000), (0x2000_0000, 0x0800_0000)], 1, 1)
            .end_node();
        b.begin_node("memory@30000000")
            .prop_str("device_type", "memory")
            .prop_str("status", "disabled")
            .prop_reg(&[(0x3000_0000, 0x1000_0000)], 1, 1)
            .end_node();
        b.end_node();

        let info = Aarch64BootInfo::from_dtb(&b.finish()).expect("1-cell memory must parse");
        assert_eq!(info.memory_regions.len(), 2);
        assert_eq!(info.memory_regions[0].base, 0x1000_0000);
        assert_eq!(info.memory_regions[1].base, 0x2000_0000);
        assert_eq!(info.total_memory_bytes, 0x0C00_0000);
    }

    #[test]
    fn test_stdout_path_selects_matching_pl011_with_options() {
        let mut b = FdtBuilder::new();
        b.begin_node("")
            .prop_u32("#address-cells", 2)
            .prop_u32("#size-cells", 2);
        b.begin_node("chosen")
            .prop_str("stdout-path", "/pl011@9010000:115200n8")
            .end_node();
        b.begin_node("pl011@9000000")
            .prop_str("compatible", "arm,pl011")
            .prop_reg(&[(0x0900_0000, 0x1000)], 2, 2)
            .end_node();
        b.begin_node("pl011@9010000")
            .prop_str("compatible", "arm,pl011")
            .prop_reg(&[(0x0901_0000, 0x1000)], 2, 2)
            .end_node();
        b.end_node();

        let info = Aarch64BootInfo::from_dtb(&b.finish()).expect("must parse");
        assert_eq!(
            info.pl011_uart,
            Some(UartPl011Info {
                base: 0x0901_0000,
                size: 0x1000,
                node_path: String::from("/pl011@9010000"),
            })
        );
    }

    #[test]
    fn test_disabled_devices_and_cpus_skipped() {
        let mut b = FdtBuilder::new();
        b.begin_node("")
            .prop_u32("#address-cells", 2)
            .prop_u32("#size-cells", 2);
        b.begin_node("cpus")
            .prop_u32("#address-cells", 1)
            .prop_u32("#size-cells", 0);
        b.begin_node("cpu@0")
            .prop_str("device_type", "cpu")
            .prop_u32("reg", 0)
            .end_node();
        b.begin_node("cpu@1")
            .prop_str("device_type", "cpu")
            .prop_str("status", "disabled")
            .prop_u32("reg", 1)
            .end_node();
        b.end_node();
        b.begin_node("virtio_mmio@a000000")
            .prop_str("compatible", "virtio,mmio")
            .prop_str("status", "disabled")
            .prop_reg(&[(0x0A00_0000, 0x200)], 2, 2)
            .end_node();
        b.begin_node("virtio_mmio@a000200")
            .prop_str("compatible", "virtio,mmio")
            .prop_str("status", "okay")
            .prop_reg(&[(0x0A00_0200, 0x200)], 2, 2)
            .end_node();
        b.end_node();

        let info = Aarch64BootInfo::from_dtb(&b.finish()).expect("must parse");
        assert_eq!(info.cpu_count, 1);
        assert_eq!(info.cpus[0].mpidr, 0);
        assert_eq!(info.virtio_mmio.len(), 1);
        assert_eq!(info.virtio_mmio[0].base, 0x0A00_0200);
    }

    #[test]
    fn test_nop_tokens_and_truncated_struct_block() {
        let mut b = FdtBuilder::new();
        b.nop()
            .begin_node("")
            .nop()
            .prop_str("model", "sexos-aarch64-virt")
            .nop()
            .end_node()
            .nop();
        let dtb = b.finish();
        let tree = FdtTree::parse(&dtb).expect("NOP tokens must be ignored");
        assert_eq!(tree.root.prop_str("model"), Some("sexos-aarch64-virt"));

        // Truncate size_dt_struct by 4 bytes so FDT_END is missing.
        let mut bad = dtb.clone();
        let old_size = read_be_u32(&bad, 36).unwrap();
        bad[36..40].copy_from_slice(&(old_size - 4).to_be_bytes());
        assert_eq!(FdtTree::parse(&bad), Err(FdtError::MissingEndToken));
    }

    #[test]
    fn test_64bit_mpidr_and_boot_cpuid_phys() {
        let mut b = FdtBuilder::new();
        b.boot_cpuid_phys(2);
        b.begin_node("")
            .prop_u32("#address-cells", 2)
            .prop_u32("#size-cells", 2);
        b.begin_node("cpus")
            .prop_u32("#address-cells", 2)
            .prop_u32("#size-cells", 0);
        b.begin_node("cpu@100000100")
            .prop_str("device_type", "cpu")
            .prop_u64("reg", 0x0000_0001_0000_0100)
            .end_node();
        b.end_node();
        b.end_node();

        let info = Aarch64BootInfo::from_dtb(&b.finish()).expect("64-bit MPIDR must parse");
        assert_eq!(info.boot_cpuid_phys, 2);
        assert_eq!(info.cpu_count, 1);
        assert_eq!(info.cpus[0].mpidr, 0x0000_0001_0000_0100);
    }
}
