// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` W3C WebAssembly JavaScript Interface, `SharedArrayBuffer`, and `Atomics`.
//!
//! Implements the core browser WebAssembly/JS bridge required by WebAssembly-heavy web
//! applications (Figma, Google Meet, Photoshop Web, Discord):
//! - **Binary Magic & Section Validator ([`WasmModule`])**: Validates `\0asm` magic, version `1`,
//!   LEB128 section headers (`Custom`, `Type`, `Import`, `Function`, `Table`, `Memory`, `Global`,
//!   `Export`, `Start`, `Element`, `Code`, `Data`, `DataCount`), strict section ordering, index
//!   space bounds, and exposes `WebAssembly.validate`, `WebAssembly.compile`,
//!   `WebAssembly.Module.exports`, and `WebAssembly.Module.imports`.
//! - **[`WasmMemory`] (`WebAssembly.Memory`)**: 64 KiB page-backed linear memory with `initial`,
//!   optional `maximum`, `shared` flag, capped `grow(delta)`, and bounds-checked LE read/write.
//! - **[`WasmTable`] (`WebAssembly.Table`)**: `funcref`/`externref` table with `get`/`set`/`grow`.
//! - **[`WasmGlobal`] (`WebAssembly.Global`)**: Typed (`i32`/`i64`/`f32`/`f64`) mutable/immutable
//!   global enforcing `TypeError` on writes to immutable globals.
//! - **[`WasmInstance`] (`WebAssembly.Instance`, `instantiate`, `instantiate_streaming`)**:
//!   Validates imports against module descriptors (`LinkError` on missing/mismatched imports),
//!   binds host callbacks and module definitions, initializes active data segments, runs the
//!   optional `start` function, and executes exported functions (`call_export`).
//! - **[`SharedArrayBuffer`] & [`Atomics`]**: COOP/COEP `CrossOriginIsolated` creation gate plus
//!   `load`, `store`, `add`, `sub`, `and`, `or`, `xor`, `exchange`, `compare_exchange`,
//!   `is_lock_free`, and deterministic FIFO waiter-list `wait`/`notify`.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt;
use core::num::NonZeroU64;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// WebAssembly binary magic header (`\0asm`).
pub const WASM_MAGIC: [u8; 4] = *b"\0asm";

/// WebAssembly binary format version 1.
pub const WASM_VERSION: u32 = 1;

/// Size of one WebAssembly linear memory page (64 KiB).
pub const PAGE_SIZE: usize = 65_536;

/// Hard cap on wasm32 linear memory pages (65,536 pages = 4 GiB address space).
pub const MAX_WASM_PAGES: u32 = 65_536;

/// Hard cap on `WebAssembly.Table` elements.
pub const MAX_TABLE_ELEMENTS: u32 = 10_000_000;

/// Hard cap on `SharedArrayBuffer` byte length (1 GiB).
pub const MAX_SAB_BYTE_LENGTH: usize = 1024 * 1024 * 1024;

// Internal parser & execution safety caps matching standard browser engines.
const MAX_WASM_NAME_LEN: usize = 100_000;
const MAX_WASM_TYPES: usize = 1_000_000;
const MAX_WASM_FUNC_PARAMS: usize = 1_000;
const MAX_WASM_FUNC_RESULTS: usize = 1_000;
const MAX_WASM_IMPORTS: usize = 100_000;
const MAX_WASM_FUNCTIONS: usize = 1_000_000;
const MAX_WASM_TABLES: usize = 1_000;
const MAX_WASM_MEMORIES: usize = 64;
const MAX_INSTANCE_MEMORY_PAGES: u64 = 4_096; // 256 MiB aggregate across defined memories
const MAX_INSTANCE_TABLE_ELEMENTS: u64 = 1_000_000; // aggregate across defined tables
const MAX_WASM_GLOBALS: usize = 1_000_000;
const MAX_WASM_EXPORTS: usize = 1_000_000;
const MAX_WASM_ELEMENT_SEGMENTS: usize = 100_000;
const MAX_WASM_DATA_SEGMENTS: usize = 100_000;
const MAX_WASM_LOCALS: usize = 50_000;
const MAX_WASM_ACTIVE_LOCALS: usize = 200_000;
const MAX_WASM_OPERAND_STACK: usize = 10_000;
const MAX_WASM_CALL_DEPTH: usize = 1_024;
const MAX_WASM_INSTRUCTIONS: u64 = 10_000_000;

// ---------------------------------------------------------------------------
// Fast Safe-Rust Hashing & Zero-Tombstone Open-Addressing Tables (no_std)
// ---------------------------------------------------------------------------

const HASH_MULT: u64 = 0x517C_C1B7_2722_0A95;
const FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
fn hash_str(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut h: u64 = HASH_MULT;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = (h.rotate_left(5) ^ word).wrapping_mul(HASH_MULT);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail ^ (rem.len() as u64)).wrapping_mul(HASH_MULT);
    }
    h ^ (h >> 32)
}

#[inline]
fn hash_str_pair(a: &str, b: &str) -> u64 {
    let ha = hash_str(a);
    let hb = hash_str(b);
    let mix = ha.rotate_left(17) ^ hb.wrapping_mul(FIB_MULT);
    mix ^ (mix >> 32)
}

#[inline]
fn flat_u64_bucket(key: u64, shift: u32) -> usize {
    (key.wrapping_mul(FIB_MULT) >> shift) as usize
}

/// Zero-copy `&'a str` hash set for duplicate export name checks without `String` cloning.
struct FlatStrSet<'a> {
    buckets: Vec<Option<(u64, &'a str)>>,
    len: usize,
}

impl<'a> FlatStrSet<'a> {
    fn with_capacity(expected: usize) -> Self {
        if expected == 0 {
            return Self {
                buckets: Vec::new(),
                len: 0,
            };
        }
        let needed = expected.saturating_mul(10) / 7 + 1;
        let cap = needed.next_power_of_two().max(16);
        Self {
            buckets: vec![None; cap],
            len: 0,
        }
    }

    #[inline]
    fn insert(&mut self, s: &'a str) -> bool {
        if (self.len + 1) * 10 > self.buckets.len() * 7 {
            self.grow();
        }
        let h = hash_str(s);
        let mask = self.buckets.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            match self.buckets[idx] {
                Some((bh, bs)) if bh == h && bs == s => return false,
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    self.buckets[idx] = Some((h, s));
                    self.len += 1;
                    return true;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            16
        } else {
            self.buckets.len() * 2
        };
        let mask = new_cap - 1;
        let mut new_buckets = vec![None; new_cap];
        for entry in self.buckets.drain(..) {
            if let Some((h, s)) = entry {
                let mut idx = (h as usize) & mask;
                while new_buckets[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_buckets[idx] = Some((h, s));
            }
        }
        self.buckets = new_buckets;
    }
}

/// Zero-tombstone open-addressing `u64 -> V` map supporting the full `u64` domain.
#[derive(Debug)]
struct FlatU64Map<V> {
    zero: Option<V>,
    buckets: Vec<Option<(NonZeroU64, V)>>,
    len_nonzero: usize,
    shift: u32,
}

impl<V> Default for FlatU64Map<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> FlatU64Map<V> {
    #[inline]
    const fn new() -> Self {
        Self {
            zero: None,
            buckets: Vec::new(),
            len_nonzero: 0,
            shift: 0,
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<&V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.as_ref();
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = flat_u64_bucket(key, self.shift);
        loop {
            match &self.buckets[idx] {
                Some((k, v)) if *k == nz => return Some(v),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.as_mut();
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = flat_u64_bucket(key, self.shift);
        loop {
            match &self.buckets[idx] {
                Some((k, _)) if *k == nz => {
                    return self.buckets[idx].as_mut().map(|(_, v)| v);
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn insert(&mut self, key: u64, value: V) -> Option<V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.replace(value);
        };
        if (self.len_nonzero + 1) * 10 > self.buckets.len() * 7 {
            self.grow();
        }
        let mask = self.buckets.len() - 1;
        let mut idx = flat_u64_bucket(key, self.shift);
        loop {
            match &mut self.buckets[idx] {
                Some((k, v)) if *k == nz => return Some(core::mem::replace(v, value)),
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((nz, value));
                    self.len_nonzero += 1;
                    return None;
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) -> Option<V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.take();
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = flat_u64_bucket(key, self.shift);
        loop {
            match &self.buckets[idx] {
                Some((k, _)) if *k == nz => {
                    let (_, val) = self.buckets[idx].take().unwrap();
                    self.len_nonzero -= 1;
                    let mut hole = idx;
                    let mut cur = (hole + 1) & mask;
                    while let Some((ck, _)) = &self.buckets[cur] {
                        let ideal = flat_u64_bucket(ck.get(), self.shift);
                        if hole.wrapping_sub(ideal) & mask < cur.wrapping_sub(ideal) & mask {
                            self.buckets[hole] = self.buckets[cur].take();
                            hole = cur;
                        }
                        cur = (cur + 1) & mask;
                    }
                    return Some(val);
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            16
        } else {
            self.buckets.len() * 2
        };
        let new_shift = 64 - new_cap.trailing_zeros();
        let mask = new_cap - 1;
        let mut new_buckets: Vec<Option<(NonZeroU64, V)>> = Vec::with_capacity(new_cap);
        new_buckets.resize_with(new_cap, || None);
        for entry in self.buckets.drain(..) {
            if let Some((k, v)) = entry {
                let mut idx = flat_u64_bucket(k.get(), new_shift);
                while new_buckets[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_buckets[idx] = Some((k, v));
            }
        }
        self.buckets = new_buckets;
        self.shift = new_shift;
    }
}

// ---------------------------------------------------------------------------
// Error Types
// ---------------------------------------------------------------------------

/// Errors raised by the WebAssembly JavaScript Interface, `SharedArrayBuffer`, and `Atomics`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WasmError {
    /// `WebAssembly.CompileError`: invalid binary magic, version, section layout, or encoding.
    CompileError(String),
    /// `WebAssembly.LinkError`: missing or incompatible import during instantiation.
    LinkError(String),
    /// `WebAssembly.RuntimeError`: trap, out-of-bounds access, or execution fault.
    RuntimeError(String),
    /// JavaScript `TypeError`: wrong value type, immutable global write, or invalid MIME type.
    TypeError(String),
    /// JavaScript `RangeError`: growth cap exceeded or out-of-range index/length.
    RangeError(String),
    /// `SecurityError`: `SharedArrayBuffer` blocked because context is not cross-origin isolated.
    SecurityError(String),
}

impl fmt::Display for WasmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CompileError(msg) => write!(f, "CompileError: {msg}"),
            Self::LinkError(msg) => write!(f, "LinkError: {msg}"),
            Self::RuntimeError(msg) => write!(f, "RuntimeError: {msg}"),
            Self::TypeError(msg) => write!(f, "TypeError: {msg}"),
            Self::RangeError(msg) => write!(f, "RangeError: {msg}"),
            Self::SecurityError(msg) => write!(f, "SecurityError: {msg}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Core WebAssembly Value & Type Model
// ---------------------------------------------------------------------------

/// WebAssembly value types supported by the JS interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WasmValType {
    I32,
    I64,
    F32,
    F64,
    FuncRef,
    ExternRef,
}

impl WasmValType {
    fn from_byte(b: u8) -> Result<Self, WasmError> {
        match b {
            0x7F => Ok(Self::I32),
            0x7E => Ok(Self::I64),
            0x7D => Ok(Self::F32),
            0x7C => Ok(Self::F64),
            0x70 => Ok(Self::FuncRef),
            0x6F => Ok(Self::ExternRef),
            other => Err(WasmError::CompileError(format!(
                "invalid WebAssembly value type byte 0x{other:02X}"
            ))),
        }
    }
}

/// Runtime WebAssembly value exchanged across the JS boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WasmValue {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    FuncRef(Option<u32>),
    ExternRef(Option<u64>),
}

impl WasmValue {
    /// Returns the static WebAssembly value type of this value.
    pub fn val_type(&self) -> WasmValType {
        match self {
            Self::I32(_) => WasmValType::I32,
            Self::I64(_) => WasmValType::I64,
            Self::F32(_) => WasmValType::F32,
            Self::F64(_) => WasmValType::F64,
            Self::FuncRef(_) => WasmValType::FuncRef,
            Self::ExternRef(_) => WasmValType::ExternRef,
        }
    }

    /// Default zero/null value for a given [`WasmValType`].
    pub fn default_for(ty: WasmValType) -> Self {
        match ty {
            WasmValType::I32 => Self::I32(0),
            WasmValType::I64 => Self::I64(0),
            WasmValType::F32 => Self::F32(0.0),
            WasmValType::F64 => Self::F64(0.0),
            WasmValType::FuncRef => Self::FuncRef(None),
            WasmValType::ExternRef => Self::ExternRef(None),
        }
    }
}

/// Function signature (`params -> results`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncType {
    pub params: Vec<WasmValType>,
    pub results: Vec<WasmValType>,
}

/// Resizable limits used by memories and tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub initial: u32,
    pub maximum: Option<u32>,
    pub shared: bool,
}

impl Limits {
    fn validate(&self, hard_cap: u32, kind: &str) -> Result<(), WasmError> {
        if self.initial > hard_cap {
            return Err(WasmError::CompileError(format!(
                "{kind} initial size {} exceeds hard cap {hard_cap}",
                self.initial
            )));
        }
        if let Some(max) = self.maximum {
            if max > hard_cap {
                return Err(WasmError::CompileError(format!(
                    "{kind} maximum size {max} exceeds hard cap {hard_cap}"
                )));
            }
            if self.initial > max {
                return Err(WasmError::CompileError(format!(
                    "{kind} initial size {} exceeds maximum {max}",
                    self.initial
                )));
            }
        } else if self.shared {
            return Err(WasmError::CompileError(format!(
                "shared {kind} must declare a maximum limit"
            )));
        }
        Ok(())
    }
}

/// Element reference type for `WebAssembly.Table`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TableElementType {
    FuncRef,
    ExternRef,
}

impl TableElementType {
    fn from_byte(b: u8) -> Result<Self, WasmError> {
        match b {
            0x70 => Ok(Self::FuncRef),
            0x6F => Ok(Self::ExternRef),
            other => Err(WasmError::CompileError(format!(
                "invalid table element type byte 0x{other:02X}"
            ))),
        }
    }

    fn val_type(self) -> WasmValType {
        match self {
            Self::FuncRef => WasmValType::FuncRef,
            Self::ExternRef => WasmValType::ExternRef,
        }
    }

    fn null_value(self) -> WasmValue {
        match self {
            Self::FuncRef => WasmValue::FuncRef(None),
            Self::ExternRef => WasmValue::ExternRef(None),
        }
    }
}

/// Static type descriptor for a WebAssembly table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableType {
    pub element: TableElementType,
    pub limits: Limits,
}

/// Static type descriptor for a WebAssembly linear memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryType {
    pub limits: Limits,
}

/// Static type descriptor for a WebAssembly global.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalType {
    pub val_type: WasmValType,
    pub mutable: bool,
}

/// Kind of imported or exported entity (`function`, `table`, `memory`, `global`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternKind {
    Function,
    Table,
    Memory,
    Global,
}

impl ExternKind {
    fn from_byte(b: u8) -> Result<Self, WasmError> {
        match b {
            0x00 => Ok(Self::Function),
            0x01 => Ok(Self::Table),
            0x02 => Ok(Self::Memory),
            0x03 => Ok(Self::Global),
            other => Err(WasmError::CompileError(format!(
                "invalid extern kind byte 0x{other:02X}"
            ))),
        }
    }
}

/// Detailed type requirement carried by an [`ImportDescriptor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportTypeDesc {
    Function(FuncType),
    Table(TableType),
    Memory(MemoryType),
    Global(GlobalType),
}

/// Entry returned by `WebAssembly.Module.imports(module)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportDescriptor {
    pub module: String,
    pub name: String,
    pub kind: ExternKind,
    pub type_desc: ImportTypeDesc,
}

/// Entry returned by `WebAssembly.Module.exports(module)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportDescriptor {
    pub name: String,
    pub kind: ExternKind,
    pub index: u32,
}

// ---------------------------------------------------------------------------
// Section IDs & Binary Decoder
// ---------------------------------------------------------------------------

/// WebAssembly binary section identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionId {
    Custom = 0,
    Type = 1,
    Import = 2,
    Function = 3,
    Table = 4,
    Memory = 5,
    Global = 6,
    Export = 7,
    Start = 8,
    Element = 9,
    Code = 10,
    Data = 11,
    DataCount = 12,
}

impl SectionId {
    fn from_byte(b: u8) -> Result<Self, WasmError> {
        match b {
            0 => Ok(Self::Custom),
            1 => Ok(Self::Type),
            2 => Ok(Self::Import),
            3 => Ok(Self::Function),
            4 => Ok(Self::Table),
            5 => Ok(Self::Memory),
            6 => Ok(Self::Global),
            7 => Ok(Self::Export),
            8 => Ok(Self::Start),
            9 => Ok(Self::Element),
            10 => Ok(Self::Code),
            11 => Ok(Self::Data),
            12 => Ok(Self::DataCount),
            other => Err(WasmError::CompileError(format!(
                "unknown WebAssembly section id {other}"
            ))),
        }
    }

    /// Canonical order rank per the WebAssembly binary specification
    /// (`DataCount` (12) sits between `Element` (9) and `Code` (10)).
    fn order_rank(self) -> u8 {
        match self {
            Self::Custom => 0,
            Self::Type => 1,
            Self::Import => 2,
            Self::Function => 3,
            Self::Table => 4,
            Self::Memory => 5,
            Self::Global => 6,
            Self::Export => 7,
            Self::Start => 8,
            Self::Element => 9,
            Self::DataCount => 10,
            Self::Code => 11,
            Self::Data => 12,
        }
    }
}

/// Parsed metadata for a section present in a `.wasm` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionSummary {
    pub id: SectionId,
    pub offset: usize,
    pub size: usize,
    pub custom_name: Option<String>,
}

/// Constant initializer expression for globals and active data segments.
#[derive(Clone, Copy, Debug, PartialEq)]
enum InitExpr {
    Const(WasmValue),
    GlobalGet(u32),
}

/// Defined global in a [`WasmModule`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct DefinedGlobal {
    ty: GlobalType,
    init: InitExpr,
}

/// Defined function body in a [`WasmModule`], with run-length encoded locals.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DefinedFunction {
    type_index: u32,
    locals: Rc<[(u32, WasmValType)]>,
    declared_local_count: usize,
    body: Rc<[u8]>,
}

/// Active data segment in a [`WasmModule`].
#[derive(Clone, Debug, PartialEq)]
struct ActiveDataSegment {
    memory_index: u32,
    offset: InitExpr,
    bytes: Rc<[u8]>,
}

/// Cursor for bounds-checked decoding of WebAssembly binary streams.
struct BinaryReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinaryReader<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn read_byte(&mut self) -> Result<u8, WasmError> {
        if self.pos >= self.bytes.len() {
            return Err(WasmError::CompileError(
                "unexpected end of WebAssembly binary".to_string(),
            ));
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], WasmError> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            WasmError::CompileError("section/payload length overflow".to_string())
        })?;
        if end > self.bytes.len() {
            return Err(WasmError::CompileError(format!(
                "truncated WebAssembly binary: need {len} bytes at offset {}, only {} left",
                self.pos,
                self.remaining()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u32_leb128(&mut self) -> Result<u32, WasmError> {
        let first = self.read_byte()?;
        if (first & 0x80) == 0 {
            return Ok(first as u32);
        }
        self.read_u32_leb128_slow(first)
    }

    #[cold]
    fn read_u32_leb128_slow(&mut self, first: u8) -> Result<u32, WasmError> {
        let mut result: u32 = (first & 0x7F) as u32;
        let mut shift: u32 = 7;
        for _ in 1..5 {
            let byte = self.read_byte()?;
            let low = (byte & 0x7F) as u32;
            if shift == 28 && (byte & 0xF0) != 0 {
                return Err(WasmError::CompileError(
                    if (byte & 0x80) != 0 {
                        "u32 LEB128 representation too long"
                    } else {
                        "u32 LEB128 integer overflow"
                    }
                    .to_string(),
                ));
            }
            result |= low << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(WasmError::CompileError(
            "u32 LEB128 representation too long".to_string(),
        ))
    }

    #[inline]
    fn read_i32_leb128(&mut self) -> Result<i32, WasmError> {
        let first = self.read_byte()?;
        if (first & 0x80) == 0 {
            return Ok(((first as i32) << 25) >> 25);
        }
        self.read_i32_leb128_slow(first)
    }

    #[cold]
    fn read_i32_leb128_slow(&mut self, first: u8) -> Result<i32, WasmError> {
        let mut result: i64 = (first & 0x7F) as i64;
        let mut shift: u32 = 7;
        for _ in 1..5 {
            let byte = self.read_byte()?;
            result |= ((byte & 0x7F) as i64) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 32 && (byte & 0x40) != 0 {
                    result |= !0i64 << shift;
                }
                if shift == 35 {
                    let sign_and_unused = byte & 0x78;
                    if sign_and_unused != 0x00 && sign_and_unused != 0x78 {
                        return Err(WasmError::CompileError(
                            "i32 LEB128 signed overflow".to_string(),
                        ));
                    }
                    if (byte & 0x08) != 0 {
                        result |= !0i64 << 32;
                    } else {
                        result &= 0xFFFF_FFFF;
                    }
                }
                return Ok(result as i32);
            }
        }
        Err(WasmError::CompileError(
            "i32 LEB128 representation too long".to_string(),
        ))
    }

    #[inline]
    fn read_i64_leb128(&mut self) -> Result<i64, WasmError> {
        let first = self.read_byte()?;
        if (first & 0x80) == 0 {
            return Ok(((first as i64) << 57) >> 57);
        }
        self.read_i64_leb128_slow(first)
    }

    #[cold]
    fn read_i64_leb128_slow(&mut self, first: u8) -> Result<i64, WasmError> {
        let mut result: i64 = (first & 0x7F) as i64;
        let mut shift: u32 = 7;
        for _ in 1..10 {
            let byte = self.read_byte()?;
            if shift == 63 {
                if (byte & 0x80) != 0 {
                    return Err(WasmError::CompileError(
                        "i64 LEB128 representation too long".to_string(),
                    ));
                }
                let sign_and_unused = byte & 0x7F;
                if sign_and_unused != 0x00 && sign_and_unused != 0x7F {
                    return Err(WasmError::CompileError(
                        "i64 LEB128 signed overflow".to_string(),
                    ));
                }
                result |= ((byte & 0x01) as i64) << 63;
                return Ok(result);
            }
            result |= ((byte & 0x7F) as i64) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 64 && (byte & 0x40) != 0 {
                    result |= !0i64 << shift;
                }
                return Ok(result);
            }
        }
        Err(WasmError::CompileError(
            "i64 LEB128 representation too long".to_string(),
        ))
    }

    #[inline]
    fn read_vec_count(
        &mut self,
        min_elem_bytes: usize,
        max_count: usize,
        kind: &str,
    ) -> Result<usize, WasmError> {
        let count = self.read_u32_leb128()? as usize;
        if count > max_count {
            return Err(WasmError::CompileError(format!(
                "{kind} count {count} exceeds maximum {max_count}"
            )));
        }
        let min_bytes = count.checked_mul(min_elem_bytes).ok_or_else(|| {
            WasmError::CompileError(format!("{kind} count {count} overflows byte size"))
        })?;
        if min_bytes > self.remaining() {
            return Err(WasmError::CompileError(format!(
                "{kind} count {count} requires at least {min_bytes} bytes, only {} left",
                self.remaining()
            )));
        }
        Ok(count)
    }

    #[inline]
    fn read_f32_le(&mut self) -> Result<f32, WasmError> {
        let bytes = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    #[inline]
    fn read_f64_le(&mut self) -> Result<f64, WasmError> {
        let bytes = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    #[inline]
    fn read_name_str(&mut self) -> Result<&'a str, WasmError> {
        let len = self.read_vec_count(1, MAX_WASM_NAME_LEN, "name length")?;
        let raw = self.read_bytes(len)?;
        core::str::from_utf8(raw).map_err(|_| {
            WasmError::CompileError("invalid UTF-8 in WebAssembly name".to_string())
        })
    }

    fn read_limits(&mut self, allow_shared: bool) -> Result<Limits, WasmError> {
        let flags = self.read_byte()?;
        let (has_max, shared) = match flags {
            0x00 => (false, false),
            0x01 => (true, false),
            0x03 if allow_shared => (true, true),
            0x02 if allow_shared => {
                return Err(WasmError::CompileError(
                    "shared memory limits must specify a maximum".to_string(),
                ));
            }
            other => {
                return Err(WasmError::CompileError(format!(
                    "invalid limits flag byte 0x{other:02X}"
                )));
            }
        };
        let initial = self.read_u32_leb128()?;
        let maximum = if has_max {
            Some(self.read_u32_leb128()?)
        } else {
            None
        };
        Ok(Limits {
            initial,
            maximum,
            shared,
        })
    }

    fn read_table_type(&mut self) -> Result<TableType, WasmError> {
        let element = TableElementType::from_byte(self.read_byte()?)?;
        let limits = self.read_limits(false)?;
        limits.validate(MAX_TABLE_ELEMENTS, "table")?;
        Ok(TableType { element, limits })
    }

    fn read_memory_type(&mut self) -> Result<MemoryType, WasmError> {
        let limits = self.read_limits(true)?;
        limits.validate(MAX_WASM_PAGES, "memory")?;
        Ok(MemoryType { limits })
    }

    fn read_global_type(&mut self) -> Result<GlobalType, WasmError> {
        let val_type = WasmValType::from_byte(self.read_byte()?)?;
        let mutable = match self.read_byte()? {
            0x00 => false,
            0x01 => true,
            other => {
                return Err(WasmError::CompileError(format!(
                    "invalid global mutability byte 0x{other:02X}"
                )));
            }
        };
        Ok(GlobalType { val_type, mutable })
    }

    fn read_init_expr(&mut self) -> Result<InitExpr, WasmError> {
        let opcode = self.read_byte()?;
        let expr = match opcode {
            0x41 => InitExpr::Const(WasmValue::I32(self.read_i32_leb128()?)),
            0x42 => InitExpr::Const(WasmValue::I64(self.read_i64_leb128()?)),
            0x43 => InitExpr::Const(WasmValue::F32(self.read_f32_le()?)),
            0x44 => InitExpr::Const(WasmValue::F64(self.read_f64_le()?)),
            0x23 => InitExpr::GlobalGet(self.read_u32_leb128()?),
            0xD0 => {
                let refty = TableElementType::from_byte(self.read_byte()?)?;
                InitExpr::Const(refty.null_value())
            }
            other => {
                return Err(WasmError::CompileError(format!(
                    "unsupported constant initializer opcode 0x{other:02X}"
                )));
            }
        };
        let end = self.read_byte()?;
        if end != 0x0B {
            return Err(WasmError::CompileError(format!(
                "expected 0x0B end opcode after init expression, got 0x{end:02X}"
            )));
        }
        Ok(expr)
    }

    fn validate_elem_expr(
        &mut self,
        total_funcs: u32,
        total_globals: u32,
    ) -> Result<(), WasmError> {
        let opcode = self.read_byte()?;
        match opcode {
            0xD0 => {
                let _refty = TableElementType::from_byte(self.read_byte()?)?;
            }
            0xD2 => {
                let func_idx = self.read_u32_leb128()?;
                if func_idx >= total_funcs {
                    return Err(WasmError::CompileError(format!(
                        "element expression references out-of-bounds function index {func_idx}"
                    )));
                }
            }
            0x23 => {
                let global_idx = self.read_u32_leb128()?;
                if global_idx >= total_globals {
                    return Err(WasmError::CompileError(format!(
                        "element expression global.get references out-of-bounds index {global_idx}"
                    )));
                }
            }
            other => {
                return Err(WasmError::CompileError(format!(
                    "unsupported element initializer opcode 0x{other:02X}"
                )));
            }
        }
        let end = self.read_byte()?;
        if end != 0x0B {
            return Err(WasmError::CompileError(format!(
                "expected 0x0B end opcode after element expression, got 0x{end:02X}"
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// WasmModule (WebAssembly.Module)
// ---------------------------------------------------------------------------

/// Validated, compiled WebAssembly module descriptor (`WebAssembly.Module`).
#[derive(Clone, Debug)]
pub struct WasmModule {
    sections: Vec<SectionSummary>,
    types: Vec<FuncType>,
    types_rc: Vec<Rc<FuncType>>,
    imports: Vec<ImportDescriptor>,
    imported_func_type_indices: Vec<u32>,
    defined_func_type_indices: Vec<u32>,
    defined_tables: Vec<TableType>,
    defined_memories: Vec<MemoryType>,
    defined_globals: Vec<DefinedGlobal>,
    exports: Vec<ExportDescriptor>,
    start_function: Option<u32>,
    defined_functions: Vec<DefinedFunction>,
    data_segments: Vec<ActiveDataSegment>,
}

impl WasmModule {
    /// Parses and validates a WebAssembly binary (`WebAssembly.compile`).
    pub fn compile(bytes: &[u8]) -> Result<Self, WasmError> {
        Self::parse_module::<false>(bytes).map(|m| m.unwrap())
    }

    /// Zero-copy binary validator powering `WebAssembly.validate`.
    fn validate(bytes: &[u8]) -> bool {
        Self::parse_module::<true>(bytes).is_ok()
    }

    fn parse_module<const VALIDATE_ONLY: bool>(bytes: &[u8]) -> Result<Option<Self>, WasmError> {
        if bytes.len() < 8 {
            return Err(WasmError::CompileError(
                "WebAssembly binary shorter than 8-byte header".to_string(),
            ));
        }
        if bytes[0..4] != WASM_MAGIC {
            return Err(WasmError::CompileError(
                "invalid WebAssembly magic header (expected \\0asm)".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != WASM_VERSION {
            return Err(WasmError::CompileError(format!(
                "unsupported WebAssembly binary version {version} (expected {WASM_VERSION})"
            )));
        }

        let mut reader = BinaryReader::new(&bytes[8..]);
        let mut sections = Vec::new();
        let mut last_order_rank: u8 = 0;

        let mut types: Vec<FuncType> = Vec::new();
        let mut types_rc: Vec<Rc<FuncType>> = Vec::new();
        let mut type_is_empty_sig: Vec<bool> = Vec::new();
        let mut type_count: usize = 0;

        let mut imports: Vec<ImportDescriptor> = Vec::new();
        let mut imported_func_type_indices: Vec<u32> = Vec::new();
        let mut imported_func_count: u32 = 0;
        let mut imported_table_count: u32 = 0;
        let mut imported_memory_count: u32 = 0;
        let mut imported_global_count: u32 = 0;

        let mut defined_func_type_indices: Vec<u32> = Vec::new();
        let mut defined_tables: Vec<TableType> = Vec::new();
        let mut defined_table_count: usize = 0;
        let mut defined_memories: Vec<MemoryType> = Vec::new();
        let mut defined_memory_count: usize = 0;
        let mut defined_globals: Vec<DefinedGlobal> = Vec::new();
        let mut defined_global_count: usize = 0;
        let mut exports: Vec<ExportDescriptor> = Vec::new();
        let mut start_function: Option<u32> = None;
        let mut defined_functions: Vec<DefinedFunction> = Vec::new();
        let mut code_body_count: usize = 0;
        let mut data_segments: Vec<ActiveDataSegment> = Vec::new();
        let mut expected_data_count: Option<u32> = None;
        let mut saw_data_section = false;

        while !reader.is_eof() {
            let section_offset = 8 + reader.pos;
            let raw_id = reader.read_byte()?;
            let id = SectionId::from_byte(raw_id)?;
            let size = reader.read_u32_leb128()? as usize;
            let payload = reader.read_bytes(size)?;

            if id != SectionId::Custom {
                let rank = id.order_rank();
                if rank <= last_order_rank {
                    return Err(WasmError::CompileError(format!(
                        "section {:?} (id {}) is out of order or duplicated",
                        id, raw_id
                    )));
                }
                last_order_rank = rank;
            }

            let mut sec = BinaryReader::new(payload);
            let mut custom_name = None;

            match id {
                SectionId::Custom => {
                    let name_str = sec.read_name_str()?;
                    if !VALIDATE_ONLY {
                        custom_name = Some(name_str.to_string());
                    }
                }
                SectionId::Type => {
                    let count = sec.read_vec_count(3, MAX_WASM_TYPES, "type")?;
                    if VALIDATE_ONLY {
                        type_is_empty_sig.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate type section".to_string())
                        })?;
                    } else {
                        types.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate type section".to_string())
                        })?;
                        types_rc.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate type section".to_string())
                        })?;
                    }
                    for _ in 0..count {
                        let tag = sec.read_byte()?;
                        if tag != 0x60 {
                            return Err(WasmError::CompileError(format!(
                                "expected 0x60 functype tag, got 0x{tag:02X}"
                            )));
                        }
                        let param_count =
                            sec.read_vec_count(1, MAX_WASM_FUNC_PARAMS, "function parameter")?;
                        if VALIDATE_ONLY {
                            for _ in 0..param_count {
                                let _ = WasmValType::from_byte(sec.read_byte()?)?;
                            }
                            let result_count =
                                sec.read_vec_count(1, MAX_WASM_FUNC_RESULTS, "function result")?;
                            for _ in 0..result_count {
                                let _ = WasmValType::from_byte(sec.read_byte()?)?;
                            }
                            type_is_empty_sig.push(param_count == 0 && result_count == 0);
                        } else {
                            let mut params = Vec::with_capacity(param_count);
                            for _ in 0..param_count {
                                params.push(WasmValType::from_byte(sec.read_byte()?)?);
                            }
                            let result_count =
                                sec.read_vec_count(1, MAX_WASM_FUNC_RESULTS, "function result")?;
                            let mut results = Vec::with_capacity(result_count);
                            for _ in 0..result_count {
                                results.push(WasmValType::from_byte(sec.read_byte()?)?);
                            }
                            let ft = FuncType { params, results };
                            types_rc.push(Rc::new(ft.clone()));
                            types.push(ft);
                        }
                    }
                    type_count = count;
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Import => {
                    let count = sec.read_vec_count(4, MAX_WASM_IMPORTS, "import")?;
                    if !VALIDATE_ONLY {
                        imports.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate import section".to_string())
                        })?;
                    }
                    for _ in 0..count {
                        let module_str = sec.read_name_str()?;
                        let name_str = sec.read_name_str()?;
                        let kind = ExternKind::from_byte(sec.read_byte()?)?;
                        match kind {
                            ExternKind::Function => {
                                let type_idx = sec.read_u32_leb128()?;
                                if (type_idx as usize) >= type_count {
                                    return Err(WasmError::CompileError(format!(
                                        "import function references invalid type index {type_idx}"
                                    )));
                                }
                                imported_func_count =
                                    checked_inc(imported_func_count, MAX_WASM_FUNCTIONS, "function")?;
                                imported_func_type_indices.push(type_idx);
                                if !VALIDATE_ONLY {
                                    let ft = types[type_idx as usize].clone();
                                    imports.push(ImportDescriptor {
                                        module: module_str.to_string(),
                                        name: name_str.to_string(),
                                        kind,
                                        type_desc: ImportTypeDesc::Function(ft),
                                    });
                                }
                            }
                            ExternKind::Table => {
                                imported_table_count =
                                    checked_inc(imported_table_count, MAX_WASM_TABLES, "table")?;
                                let tt = sec.read_table_type()?;
                                if !VALIDATE_ONLY {
                                    imports.push(ImportDescriptor {
                                        module: module_str.to_string(),
                                        name: name_str.to_string(),
                                        kind,
                                        type_desc: ImportTypeDesc::Table(tt),
                                    });
                                }
                            }
                            ExternKind::Memory => {
                                imported_memory_count =
                                    checked_inc(imported_memory_count, MAX_WASM_MEMORIES, "memory")?;
                                let mt = sec.read_memory_type()?;
                                if !VALIDATE_ONLY {
                                    imports.push(ImportDescriptor {
                                        module: module_str.to_string(),
                                        name: name_str.to_string(),
                                        kind,
                                        type_desc: ImportTypeDesc::Memory(mt),
                                    });
                                }
                            }
                            ExternKind::Global => {
                                imported_global_count =
                                    checked_inc(imported_global_count, MAX_WASM_GLOBALS, "global")?;
                                let gt = sec.read_global_type()?;
                                if !VALIDATE_ONLY {
                                    imports.push(ImportDescriptor {
                                        module: module_str.to_string(),
                                        name: name_str.to_string(),
                                        kind,
                                        type_desc: ImportTypeDesc::Global(gt),
                                    });
                                }
                            }
                        }
                    }
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Function => {
                    let count = sec.read_vec_count(1, MAX_WASM_FUNCTIONS, "function")?;
                    let _ = total_count(imported_func_count, count, "function", MAX_WASM_FUNCTIONS)?;
                    defined_func_type_indices.try_reserve(count).map_err(|_| {
                        WasmError::CompileError("unable to allocate function section".to_string())
                    })?;
                    for _ in 0..count {
                        let type_idx = sec.read_u32_leb128()?;
                        if (type_idx as usize) >= type_count {
                            return Err(WasmError::CompileError(format!(
                                "function references invalid type index {type_idx}"
                            )));
                        }
                        defined_func_type_indices.push(type_idx);
                    }
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Table => {
                    let count = sec.read_vec_count(3, MAX_WASM_TABLES, "table")?;
                    let _ = total_count(imported_table_count, count, "table", MAX_WASM_TABLES)?;
                    if !VALIDATE_ONLY {
                        defined_tables.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate table section".to_string())
                        })?;
                    }
                    let mut total_elems: u64 = 0;
                    for _ in 0..count {
                        let tab = sec.read_table_type()?;
                        total_elems = total_elems
                            .checked_add(tab.limits.initial as u64)
                            .ok_or_else(|| {
                                WasmError::CompileError(
                                    "aggregate table elements overflow".to_string(),
                                )
                            })?;
                        if total_elems > MAX_INSTANCE_TABLE_ELEMENTS {
                            return Err(WasmError::CompileError(format!(
                                "aggregate table initial elements {total_elems} exceeds maximum {MAX_INSTANCE_TABLE_ELEMENTS}"
                            )));
                        }
                        if !VALIDATE_ONLY {
                            defined_tables.push(tab);
                        }
                    }
                    defined_table_count = count;
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Memory => {
                    let count = sec.read_vec_count(2, MAX_WASM_MEMORIES, "memory")?;
                    let _ = total_count(imported_memory_count, count, "memory", MAX_WASM_MEMORIES)?;
                    if !VALIDATE_ONLY {
                        defined_memories.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate memory section".to_string())
                        })?;
                    }
                    let mut total_pages: u64 = 0;
                    for _ in 0..count {
                        let mem = sec.read_memory_type()?;
                        total_pages = total_pages
                            .checked_add(mem.limits.initial as u64)
                            .ok_or_else(|| {
                                WasmError::CompileError(
                                    "aggregate memory pages overflow".to_string(),
                                )
                            })?;
                        if total_pages > MAX_INSTANCE_MEMORY_PAGES {
                            return Err(WasmError::CompileError(format!(
                                "aggregate memory initial pages {total_pages} exceeds maximum {MAX_INSTANCE_MEMORY_PAGES}"
                            )));
                        }
                        if !VALIDATE_ONLY {
                            defined_memories.push(mem);
                        }
                    }
                    defined_memory_count = count;
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Global => {
                    let count = sec.read_vec_count(4, MAX_WASM_GLOBALS, "global")?;
                    let _ = total_count(imported_global_count, count, "global", MAX_WASM_GLOBALS)?;
                    if !VALIDATE_ONLY {
                        defined_globals.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate global section".to_string())
                        })?;
                    }
                    for _ in 0..count {
                        let ty = sec.read_global_type()?;
                        let init = sec.read_init_expr()?;
                        if let InitExpr::Const(v) = init {
                            if v.val_type() != ty.val_type {
                                return Err(WasmError::CompileError(format!(
                                    "global initializer type {:?} does not match declared {:?}",
                                    v.val_type(),
                                    ty.val_type
                                )));
                            }
                        }
                        if !VALIDATE_ONLY {
                            defined_globals.push(DefinedGlobal { ty, init });
                        }
                    }
                    defined_global_count = count;
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Export => {
                    let count = sec.read_vec_count(3, MAX_WASM_EXPORTS, "export")?;
                    if !VALIDATE_ONLY {
                        exports.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate export section".to_string())
                        })?;
                    }
                    let mut seen_names = FlatStrSet::with_capacity(count);
                    let total_funcs = total_count(
                        imported_func_count,
                        defined_func_type_indices.len(),
                        "function",
                        MAX_WASM_FUNCTIONS,
                    )?;
                    let total_tables = total_count(
                        imported_table_count,
                        defined_table_count,
                        "table",
                        MAX_WASM_TABLES,
                    )?;
                    let total_mems = total_count(
                        imported_memory_count,
                        defined_memory_count,
                        "memory",
                        MAX_WASM_MEMORIES,
                    )?;
                    let total_globals = total_count(
                        imported_global_count,
                        defined_global_count,
                        "global",
                        MAX_WASM_GLOBALS,
                    )?;

                    for _ in 0..count {
                        let name_str = sec.read_name_str()?;
                        if !seen_names.insert(name_str) {
                            return Err(WasmError::CompileError(format!(
                                "duplicate export name '{name_str}'"
                            )));
                        }
                        let kind = ExternKind::from_byte(sec.read_byte()?)?;
                        let index = sec.read_u32_leb128()?;
                        let limit = match kind {
                            ExternKind::Function => total_funcs,
                            ExternKind::Table => total_tables,
                            ExternKind::Memory => total_mems,
                            ExternKind::Global => total_globals,
                        };
                        if index >= limit {
                            return Err(WasmError::CompileError(format!(
                                "export '{name_str}' references out-of-bounds {:?} index {index} (count {limit})",
                                kind
                            )));
                        }
                        if !VALIDATE_ONLY {
                            exports.push(ExportDescriptor {
                                name: name_str.to_string(),
                                kind,
                                index,
                            });
                        }
                    }
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Start => {
                    let func_idx = sec.read_u32_leb128()?;
                    let total_funcs = total_count(
                        imported_func_count,
                        defined_func_type_indices.len(),
                        "function",
                        MAX_WASM_FUNCTIONS,
                    )?;
                    if func_idx >= total_funcs {
                        return Err(WasmError::CompileError(format!(
                            "start section references out-of-bounds function index {func_idx}"
                        )));
                    }
                    let type_idx = if (func_idx as usize) < imported_func_type_indices.len() {
                        imported_func_type_indices[func_idx as usize] as usize
                    } else {
                        let local_idx = (func_idx - imported_func_count) as usize;
                        defined_func_type_indices[local_idx] as usize
                    };
                    let is_empty_sig = if VALIDATE_ONLY {
                        *type_is_empty_sig.get(type_idx).ok_or_else(|| {
                            WasmError::CompileError(format!("invalid type index {type_idx}"))
                        })?
                    } else {
                        let sig = types.get(type_idx).ok_or_else(|| {
                            WasmError::CompileError(format!("invalid type index {type_idx}"))
                        })?;
                        sig.params.is_empty() && sig.results.is_empty()
                    };
                    if !is_empty_sig {
                        return Err(WasmError::CompileError(
                            "start function must have empty signature () -> ()".to_string(),
                        ));
                    }
                    start_function = Some(func_idx);
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Element => {
                    let count =
                        sec.read_vec_count(3, MAX_WASM_ELEMENT_SEGMENTS, "element segment")?;
                    let total_funcs = total_count(
                        imported_func_count,
                        defined_func_type_indices.len(),
                        "function",
                        MAX_WASM_FUNCTIONS,
                    )?;
                    let total_tables = total_count(
                        imported_table_count,
                        defined_table_count,
                        "table",
                        MAX_WASM_TABLES,
                    )?;
                    let total_globals = total_count(
                        imported_global_count,
                        defined_global_count,
                        "global",
                        MAX_WASM_GLOBALS,
                    )?;
                    for _ in 0..count {
                        let flags = sec.read_u32_leb128()?;
                        if flags > 7 {
                            return Err(WasmError::CompileError(format!(
                                "invalid element segment flags {flags}"
                            )));
                        }
                        let is_passive_or_decl = (flags & 0x01) != 0;
                        let has_table_idx = (flags & 0x02) != 0 && !is_passive_or_decl;
                        let uses_exprs = (flags & 0x04) != 0;

                        if !is_passive_or_decl {
                            let table_idx = if has_table_idx {
                                sec.read_u32_leb128()?
                            } else {
                                0
                            };
                            if table_idx >= total_tables {
                                return Err(WasmError::CompileError(format!(
                                    "active element segment references invalid table {table_idx}"
                                )));
                            }
                            let _offset = sec.read_init_expr()?;
                        }
                        if flags != 0 && flags != 4 {
                            if uses_exprs {
                                let _refty = TableElementType::from_byte(sec.read_byte()?)?;
                            } else {
                                let elemkind = sec.read_byte()?;
                                if elemkind != 0x00 {
                                    return Err(WasmError::CompileError(format!(
                                        "invalid element kind byte 0x{elemkind:02X}"
                                    )));
                                }
                            }
                        }
                        if uses_exprs {
                            let n = sec.read_vec_count(
                                3,
                                MAX_TABLE_ELEMENTS as usize,
                                "element expression",
                            )?;
                            for _ in 0..n {
                                sec.validate_elem_expr(total_funcs, total_globals)?;
                            }
                        } else {
                            let n = sec.read_vec_count(
                                1,
                                MAX_TABLE_ELEMENTS as usize,
                                "element index",
                            )?;
                            for _ in 0..n {
                                let func_idx = sec.read_u32_leb128()?;
                                if func_idx >= total_funcs {
                                    return Err(WasmError::CompileError(format!(
                                        "element segment references out-of-bounds function index {func_idx}"
                                    )));
                                }
                            }
                        }
                    }
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::DataCount => {
                    let count = sec.read_u32_leb128()?;
                    if (count as usize) > MAX_WASM_DATA_SEGMENTS {
                        return Err(WasmError::CompileError(format!(
                            "datacount {count} exceeds maximum {MAX_WASM_DATA_SEGMENTS}"
                        )));
                    }
                    expected_data_count = Some(count);
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Code => {
                    let count = sec.read_vec_count(3, MAX_WASM_FUNCTIONS, "code body")?;
                    if count != defined_func_type_indices.len() {
                        return Err(WasmError::CompileError(format!(
                            "code section count ({count}) does not match function section count ({})",
                            defined_func_type_indices.len()
                        )));
                    }
                    if !VALIDATE_ONLY {
                        defined_functions.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate code section".to_string())
                        })?;
                    }
                    for &type_index in &defined_func_type_indices {
                        let body_size = sec.read_u32_leb128()? as usize;
                        let body_bytes = sec.read_bytes(body_size)?;
                        let mut br = BinaryReader::new(body_bytes);
                        let local_decl_count =
                            br.read_vec_count(2, MAX_WASM_LOCALS, "local declaration")?;
                        let mut total_locals: usize = 0;
                        let mut locals = if VALIDATE_ONLY {
                            Vec::new()
                        } else {
                            Vec::with_capacity(local_decl_count)
                        };
                        for _ in 0..local_decl_count {
                            let n = br.read_u32_leb128()?;
                            let ty = WasmValType::from_byte(br.read_byte()?)?;
                            total_locals = total_locals.checked_add(n as usize).ok_or_else(|| {
                                WasmError::CompileError("function local count overflow".to_string())
                            })?;
                            if total_locals > MAX_WASM_LOCALS {
                                return Err(WasmError::CompileError(format!(
                                    "function local count {total_locals} exceeds maximum {MAX_WASM_LOCALS}"
                                )));
                            }
                            if !VALIDATE_ONLY && n > 0 {
                                locals.push((n, ty));
                            }
                        }
                        let expr_bytes = br.read_bytes(br.remaining())?;
                        if expr_bytes.last().copied() != Some(0x0B) {
                            return Err(WasmError::CompileError(
                                "function body must end with 0x0B (end)".to_string(),
                            ));
                        }
                        if !VALIDATE_ONLY {
                            defined_functions.push(DefinedFunction {
                                type_index,
                                locals: Rc::from(locals),
                                declared_local_count: total_locals,
                                body: Rc::from(expr_bytes),
                            });
                        }
                    }
                    code_body_count = count;
                    ensure_section_consumed(&sec, id)?;
                }
                SectionId::Data => {
                    saw_data_section = true;
                    let count = sec.read_vec_count(2, MAX_WASM_DATA_SEGMENTS, "data segment")?;
                    if let Some(expected) = expected_data_count {
                        if (expected as usize) != count {
                            return Err(WasmError::CompileError(format!(
                                "data section count ({count}) does not match datacount ({expected})"
                            )));
                        }
                    }
                    let total_mems = total_count(
                        imported_memory_count,
                        defined_memory_count,
                        "memory",
                        MAX_WASM_MEMORIES,
                    )?;
                    if !VALIDATE_ONLY {
                        data_segments.try_reserve(count).map_err(|_| {
                            WasmError::CompileError("unable to allocate data section".to_string())
                        })?;
                    }
                    for _ in 0..count {
                        let mode = sec.read_u32_leb128()?;
                        match mode {
                            0 => {
                                if total_mems == 0 {
                                    return Err(WasmError::CompileError(
                                        "active data segment requires at least one memory"
                                            .to_string(),
                                    ));
                                }
                                let offset = sec.read_init_expr()?;
                                let len = sec.read_u32_leb128()? as usize;
                                let data = sec.read_bytes(len)?;
                                if !VALIDATE_ONLY {
                                    data_segments.push(ActiveDataSegment {
                                        memory_index: 0,
                                        offset,
                                        bytes: Rc::from(data),
                                    });
                                }
                            }
                            1 => {
                                // Passive segment
                                let len = sec.read_u32_leb128()? as usize;
                                let _ = sec.read_bytes(len)?;
                            }
                            2 => {
                                let memory_index = sec.read_u32_leb128()?;
                                if memory_index >= total_mems {
                                    return Err(WasmError::CompileError(format!(
                                        "active data segment references invalid memory {memory_index}"
                                    )));
                                }
                                let offset = sec.read_init_expr()?;
                                let len = sec.read_u32_leb128()? as usize;
                                let data = sec.read_bytes(len)?;
                                if !VALIDATE_ONLY {
                                    data_segments.push(ActiveDataSegment {
                                        memory_index,
                                        offset,
                                        bytes: Rc::from(data),
                                    });
                                }
                            }
                            other => {
                                return Err(WasmError::CompileError(format!(
                                    "invalid data segment mode {other}"
                                )));
                            }
                        }
                    }
                    ensure_section_consumed(&sec, id)?;
                }
            }

            if !VALIDATE_ONLY {
                sections.push(SectionSummary {
                    id,
                    offset: section_offset,
                    size,
                    custom_name,
                });
            }
        }

        if let Some(expected) = expected_data_count {
            if expected > 0 && !saw_data_section {
                return Err(WasmError::CompileError(format!(
                    "datacount ({expected}) declared but data section is missing"
                )));
            }
        }

        if code_body_count != defined_func_type_indices.len() {
            return Err(WasmError::CompileError(format!(
                "function section declares {} functions but code section provides {}",
                defined_func_type_indices.len(),
                code_body_count
            )));
        }

        if VALIDATE_ONLY {
            return Ok(None);
        }

        Ok(Some(Self {
            sections,
            types,
            types_rc,
            imports,
            imported_func_type_indices,
            defined_func_type_indices,
            defined_tables,
            defined_memories,
            defined_globals,
            exports,
            start_function,
            defined_functions,
            data_segments,
        }))
    }

    /// Returns the module's export descriptors (`WebAssembly.Module.exports`).
    pub fn exports(&self) -> &[ExportDescriptor] {
        &self.exports
    }

    /// Returns the module's import descriptors (`WebAssembly.Module.imports`).
    pub fn imports(&self) -> &[ImportDescriptor] {
        &self.imports
    }

    /// Returns parsed section metadata in binary order.
    pub fn sections(&self) -> &[SectionSummary] {
        &self.sections
    }

    /// Returns the module's declared function types.
    pub fn types(&self) -> &[FuncType] {
        &self.types
    }

    /// Returns the optional start function index.
    pub fn start_function(&self) -> Option<u32> {
        self.start_function
    }

    #[inline]
    fn func_type_for_index(&self, func_idx: u32) -> Result<&FuncType, WasmError> {
        let imported = self.imported_func_type_indices.len();
        let type_idx = if (func_idx as usize) < imported {
            self.imported_func_type_indices[func_idx as usize]
        } else {
            let local_idx = (func_idx as usize) - imported;
            *self
                .defined_func_type_indices
                .get(local_idx)
                .ok_or_else(|| WasmError::RuntimeError(format!("invalid function index {func_idx}")))?
        };
        self.types
            .get(type_idx as usize)
            .ok_or_else(|| WasmError::RuntimeError(format!("invalid function index {func_idx}")))
    }
}

fn checked_inc(current: u32, max_count: usize, kind: &str) -> Result<u32, WasmError> {
    let next = current.checked_add(1).ok_or_else(|| {
        WasmError::CompileError(format!("{kind} count overflow"))
    })?;
    if (next as usize) > max_count {
        return Err(WasmError::CompileError(format!(
            "{kind} count {next} exceeds maximum {max_count}"
        )));
    }
    Ok(next)
}

fn total_count(
    imported: u32,
    defined: usize,
    kind: &str,
    max_count: usize,
) -> Result<u32, WasmError> {
    let defined_u32 = u32::try_from(defined).map_err(|_| {
        WasmError::CompileError(format!("defined {kind} count {defined} overflows u32"))
    })?;
    let total = imported.checked_add(defined_u32).ok_or_else(|| {
        WasmError::CompileError(format!("total {kind} count overflow"))
    })?;
    if (total as usize) > max_count {
        return Err(WasmError::CompileError(format!(
            "total {kind} count {total} exceeds maximum {max_count}"
        )));
    }
    Ok(total)
}

#[inline]
fn ensure_section_consumed(sec: &BinaryReader<'_>, id: SectionId) -> Result<(), WasmError> {
    if !sec.is_eof() {
        return Err(WasmError::CompileError(format!(
            "trailing {} bytes in {:?} section",
            sec.remaining(),
            id
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WebAssembly.Memory
// ---------------------------------------------------------------------------

/// Descriptor for creating a [`WasmMemory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryDescriptor {
    pub initial: u32,
    pub maximum: Option<u32>,
    pub shared: bool,
}

/// WebAssembly linear memory backed by 64 KiB pages (`WebAssembly.Memory`).
#[derive(Clone, Debug)]
pub struct WasmMemory {
    data: Vec<u8>,
    pages: u32,
    maximum: Option<u32>,
    shared: bool,
}

impl WasmMemory {
    /// Creates a new linear memory with `descriptor.initial` zero-initialized 64 KiB pages.
    pub fn new(descriptor: MemoryDescriptor) -> Result<Self, WasmError> {
        if descriptor.initial > MAX_WASM_PAGES {
            return Err(WasmError::RangeError(format!(
                "initial memory pages {} exceeds MAX_WASM_PAGES ({MAX_WASM_PAGES})",
                descriptor.initial
            )));
        }
        if let Some(max) = descriptor.maximum {
            if max > MAX_WASM_PAGES {
                return Err(WasmError::RangeError(format!(
                    "maximum memory pages {max} exceeds MAX_WASM_PAGES ({MAX_WASM_PAGES})"
                )));
            }
            if descriptor.initial > max {
                return Err(WasmError::RangeError(format!(
                    "initial memory pages {} exceeds maximum ({max})",
                    descriptor.initial
                )));
            }
        } else if descriptor.shared {
            return Err(WasmError::TypeError(
                "shared WebAssembly.Memory requires a maximum page limit".to_string(),
            ));
        }

        let byte_len = (descriptor.initial as usize)
            .checked_mul(PAGE_SIZE)
            .ok_or_else(|| WasmError::RangeError("memory byte size overflow".to_string()))?;
        let mut data = Vec::new();
        data.try_reserve_exact(byte_len).map_err(|_| {
            WasmError::RangeError(format!("unable to allocate {byte_len} bytes for WasmMemory"))
        })?;
        data.resize(byte_len, 0);

        Ok(Self {
            data,
            pages: descriptor.initial,
            maximum: descriptor.maximum,
            shared: descriptor.shared,
        })
    }

    /// Current size in 64 KiB pages.
    #[inline]
    pub fn pages(&self) -> u32 {
        self.pages
    }

    /// Current size in bytes (`pages() * PAGE_SIZE`).
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    /// Optional declared maximum page count.
    #[inline]
    pub fn maximum(&self) -> Option<u32> {
        self.maximum
    }

    /// Whether this memory is backed by shared memory semantics.
    #[inline]
    pub fn is_shared(&self) -> bool {
        self.shared
    }

    /// Grows linear memory by `delta` 64 KiB pages, returning the previous page count.
    ///
    /// Enforces both the declared `maximum` (if any) and [`MAX_WASM_PAGES`].
    pub fn grow(&mut self, delta: u32) -> Result<u32, WasmError> {
        let prev = self.pages;
        let new_pages = prev.checked_add(delta).ok_or_else(|| {
            WasmError::RangeError("WebAssembly.Memory.grow page count overflow".to_string())
        })?;
        if new_pages > MAX_WASM_PAGES {
            return Err(WasmError::RangeError(format!(
                "WebAssembly.Memory.grow({delta}) would exceed MAX_WASM_PAGES ({MAX_WASM_PAGES})"
            )));
        }
        if let Some(max) = self.maximum {
            if new_pages > max {
                return Err(WasmError::RangeError(format!(
                    "WebAssembly.Memory.grow({delta}) would exceed maximum ({max} pages)"
                )));
            }
        }

        let new_byte_len = (new_pages as usize)
            .checked_mul(PAGE_SIZE)
            .ok_or_else(|| WasmError::RangeError("memory byte length overflow".to_string()))?;
        let extra = new_byte_len - self.data.len();
        self.data.try_reserve(extra).map_err(|_| {
            WasmError::RangeError("allocation failed during WebAssembly.Memory.grow".to_string())
        })?;
        self.data.resize(new_byte_len, 0);
        self.pages = new_pages;
        Ok(prev)
    }

    #[cold]
    #[inline(never)]
    fn oob_read_err(offset: usize, end: Option<usize>, len: usize) -> WasmError {
        match end {
            Some(e) => WasmError::RuntimeError(format!(
                "out-of-bounds memory read: {offset}..{e} (len {len})"
            )),
            None => WasmError::RuntimeError("memory read offset overflow".to_string()),
        }
    }

    #[cold]
    #[inline(never)]
    fn oob_write_err(offset: usize, end: Option<usize>, len: usize) -> WasmError {
        match end {
            Some(e) => WasmError::RuntimeError(format!(
                "out-of-bounds memory write: {offset}..{e} (len {len})"
            )),
            None => WasmError::RuntimeError("memory write offset overflow".to_string()),
        }
    }

    /// Bounds-checked slice read from linear memory.
    #[inline]
    pub fn read_bytes(&self, offset: usize, len: usize) -> Result<&[u8], WasmError> {
        let Some(end) = offset.checked_add(len) else {
            return Err(Self::oob_read_err(offset, None, self.data.len()));
        };
        if end > self.data.len() {
            return Err(Self::oob_read_err(offset, Some(end), self.data.len()));
        }
        Ok(&self.data[offset..end])
    }

    /// Bounds-checked slice write into linear memory.
    #[inline]
    pub fn write_bytes(&mut self, offset: usize, src: &[u8]) -> Result<(), WasmError> {
        let Some(end) = offset.checked_add(src.len()) else {
            return Err(Self::oob_write_err(offset, None, self.data.len()));
        };
        if end > self.data.len() {
            return Err(Self::oob_write_err(offset, Some(end), self.data.len()));
        }
        self.data[offset..end].copy_from_slice(src);
        Ok(())
    }

    /// Bounds-checked little-endian `u32` load.
    #[inline]
    pub fn read_u32_le(&self, offset: usize) -> Result<u32, WasmError> {
        let b = self.read_bytes(offset, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Bounds-checked little-endian `u32` store.
    #[inline]
    pub fn write_u32_le(&mut self, offset: usize, value: u32) -> Result<(), WasmError> {
        self.write_bytes(offset, &value.to_le_bytes())
    }
}

// ---------------------------------------------------------------------------
// WebAssembly.Table
// ---------------------------------------------------------------------------

/// Descriptor for creating a [`WasmTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableDescriptor {
    pub element: TableElementType,
    pub initial: u32,
    pub maximum: Option<u32>,
}

/// WebAssembly reference table (`WebAssembly.Table`) supporting `funcref` and `externref`.
#[derive(Clone, Debug)]
pub struct WasmTable {
    element: TableElementType,
    maximum: Option<u32>,
    entries: Vec<WasmValue>,
}

impl WasmTable {
    /// Creates a new table initialized with `initial` null references.
    pub fn new(descriptor: TableDescriptor) -> Result<Self, WasmError> {
        if descriptor.initial > MAX_TABLE_ELEMENTS {
            return Err(WasmError::RangeError(format!(
                "initial table size {} exceeds MAX_TABLE_ELEMENTS ({MAX_TABLE_ELEMENTS})",
                descriptor.initial
            )));
        }
        if let Some(max) = descriptor.maximum {
            if max > MAX_TABLE_ELEMENTS {
                return Err(WasmError::RangeError(format!(
                    "maximum table size {max} exceeds MAX_TABLE_ELEMENTS ({MAX_TABLE_ELEMENTS})"
                )));
            }
            if descriptor.initial > max {
                return Err(WasmError::RangeError(format!(
                    "initial table size {} exceeds maximum ({max})",
                    descriptor.initial
                )));
            }
        }
        let null_val = descriptor.element.null_value();
        let initial = descriptor.initial as usize;
        let mut entries = Vec::new();
        entries.try_reserve_exact(initial).map_err(|_| {
            WasmError::RangeError(format!(
                "unable to allocate {initial} entries for WasmTable"
            ))
        })?;
        entries.resize(initial, null_val);
        Ok(Self {
            element: descriptor.element,
            maximum: descriptor.maximum,
            entries,
        })
    }

    /// Element type (`FuncRef` or `ExternRef`).
    pub fn element(&self) -> TableElementType {
        self.element
    }

    /// Current table length.
    pub fn length(&self) -> u32 {
        self.entries.len() as u32
    }

    /// Optional maximum table length.
    pub fn maximum(&self) -> Option<u32> {
        self.maximum
    }

    /// Retrieves the reference at `index`.
    pub fn get(&self, index: u32) -> Result<WasmValue, WasmError> {
        self.entries.get(index as usize).copied().ok_or_else(|| {
            WasmError::RangeError(format!(
                "WebAssembly.Table.get index {index} out of bounds (length {})",
                self.entries.len()
            ))
        })
    }

    /// Stores `value` at `index`, validating bounds and reference type.
    pub fn set(&mut self, index: u32, value: WasmValue) -> Result<(), WasmError> {
        if value.val_type() != self.element.val_type() {
            return Err(WasmError::TypeError(format!(
                "WebAssembly.Table.set expected {:?}, got {:?}",
                self.element.val_type(),
                value.val_type()
            )));
        }
        let len = self.entries.len();
        let slot = self.entries.get_mut(index as usize).ok_or_else(|| {
            WasmError::RangeError(format!(
                "WebAssembly.Table.set index {index} out of bounds (length {len})"
            ))
        })?;
        *slot = value;
        Ok(())
    }

    /// Grows the table by `delta` entries filled with `fill` (or null), returning previous length.
    pub fn grow(&mut self, delta: u32, fill: Option<WasmValue>) -> Result<u32, WasmError> {
        let fill_val = fill.unwrap_or_else(|| self.element.null_value());
        if fill_val.val_type() != self.element.val_type() {
            return Err(WasmError::TypeError(format!(
                "WebAssembly.Table.grow fill value expected {:?}, got {:?}",
                self.element.val_type(),
                fill_val.val_type()
            )));
        }
        let prev = self.length();
        let new_len = prev.checked_add(delta).ok_or_else(|| {
            WasmError::RangeError("WebAssembly.Table.grow length overflow".to_string())
        })?;
        if new_len > MAX_TABLE_ELEMENTS {
            return Err(WasmError::RangeError(format!(
                "WebAssembly.Table.grow({delta}) exceeds MAX_TABLE_ELEMENTS ({MAX_TABLE_ELEMENTS})"
            )));
        }
        if let Some(max) = self.maximum {
            if new_len > max {
                return Err(WasmError::RangeError(format!(
                    "WebAssembly.Table.grow({delta}) exceeds maximum ({max})"
                )));
            }
        }
        self.entries.try_reserve(delta as usize).map_err(|_| {
            WasmError::RangeError("allocation failed during WebAssembly.Table.grow".to_string())
        })?;
        self.entries.resize(new_len as usize, fill_val);
        Ok(prev)
    }
}

// ---------------------------------------------------------------------------
// WebAssembly.Global
// ---------------------------------------------------------------------------

/// Descriptor for creating a [`WasmGlobal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalDescriptor {
    pub val_type: WasmValType,
    pub mutable: bool,
}

/// Typed mutable/immutable WebAssembly global (`WebAssembly.Global`).
#[derive(Clone, Debug, PartialEq)]
pub struct WasmGlobal {
    val_type: WasmValType,
    mutable: bool,
    value: WasmValue,
}

impl WasmGlobal {
    /// Creates a new global enforcing exact initial value type compatibility.
    pub fn new(descriptor: GlobalDescriptor, value: WasmValue) -> Result<Self, WasmError> {
        if value.val_type() != descriptor.val_type {
            return Err(WasmError::TypeError(format!(
                "WebAssembly.Global initial value {:?} does not match {:?}",
                value.val_type(),
                descriptor.val_type
            )));
        }
        Ok(Self {
            val_type: descriptor.val_type,
            mutable: descriptor.mutable,
            value,
        })
    }

    /// Returns the declared [`WasmValType`].
    pub fn val_type(&self) -> WasmValType {
        self.val_type
    }

    /// Returns whether this global is mutable.
    pub fn is_mutable(&self) -> bool {
        self.mutable
    }

    /// Returns the current value.
    pub fn value(&self) -> WasmValue {
        self.value
    }

    /// Updates the global's value; fails with [`WasmError::TypeError`] if immutable or wrong type.
    pub fn set_value(&mut self, value: WasmValue) -> Result<(), WasmError> {
        if !self.mutable {
            return Err(WasmError::TypeError(
                "cannot set value of immutable WebAssembly.Global".to_string(),
            ));
        }
        if value.val_type() != self.val_type {
            return Err(WasmError::TypeError(format!(
                "WebAssembly.Global expected {:?}, got {:?}",
                self.val_type,
                value.val_type()
            )));
        }
        self.value = value;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ImportObject & Host Callbacks
// ---------------------------------------------------------------------------

/// Host callback invoked when Wasm or JS calls an imported host function.
pub type HostCallback = Rc<dyn Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError>>;

/// Typed host function suitable for `ImportObject`.
#[derive(Clone)]
pub struct HostFunction {
    pub signature: FuncType,
    pub callback: HostCallback,
}

impl HostFunction {
    /// Wraps a closure with an explicit WebAssembly [`FuncType`].
    pub fn new<F>(signature: FuncType, callback: F) -> Self
    where
        F: Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError> + 'static,
    {
        Self {
            signature,
            callback: Rc::new(callback),
        }
    }
}

impl fmt::Debug for HostFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostFunction")
            .field("signature", &self.signature)
            .finish()
    }
}

/// An external WebAssembly value passed in an [`ImportObject`].
#[derive(Clone, Debug)]
pub enum ExternValue {
    Function(HostFunction),
    Memory(Rc<RefCell<WasmMemory>>),
    Table(Rc<RefCell<WasmTable>>),
    Global(Rc<RefCell<WasmGlobal>>),
}

impl ExternValue {
    /// Returns the [`ExternKind`] of this external value.
    pub fn kind(&self) -> ExternKind {
        match self {
            Self::Function(_) => ExternKind::Function,
            Self::Memory(_) => ExternKind::Memory,
            Self::Table(_) => ExternKind::Table,
            Self::Global(_) => ExternKind::Global,
        }
    }
}

#[derive(Clone, Debug)]
struct ImportEntry {
    hash: u64,
    module: String,
    name: String,
    value: ExternValue,
}

/// Two-level namespace (`module -> name -> ExternValue`) passed to `WebAssembly.instantiate`.
/// Backed by a single O(1) flat open-addressing hash table keyed by `(module, name)`.
#[derive(Clone, Debug, Default)]
pub struct ImportObject {
    buckets: Vec<Option<ImportEntry>>,
    len: usize,
}

impl ImportObject {
    /// Creates an empty import object.
    pub fn new() -> Self {
        Self::default()
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            16
        } else {
            self.buckets.len() * 2
        };
        let mask = new_cap - 1;
        let mut new_buckets: Vec<Option<ImportEntry>> = Vec::with_capacity(new_cap);
        new_buckets.resize_with(new_cap, || None);
        for entry in self.buckets.drain(..) {
            if let Some(e) = entry {
                let mut idx = (e.hash as usize) & mask;
                while new_buckets[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_buckets[idx] = Some(e);
            }
        }
        self.buckets = new_buckets;
    }

    /// Inserts an [`ExternValue`] under `(module, name)`.
    pub fn insert(&mut self, module: &str, name: &str, value: ExternValue) {
        if (self.len + 1) * 10 > self.buckets.len() * 7 {
            self.grow();
        }
        let hash = hash_str_pair(module, name);
        let mask = self.buckets.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &mut self.buckets[idx] {
                Some(entry)
                    if entry.hash == hash && entry.module == module && entry.name == name =>
                {
                    entry.value = value;
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some(ImportEntry {
                        hash,
                        module: module.to_string(),
                        name: name.to_string(),
                        value,
                    });
                    self.len += 1;
                    return;
                }
            }
        }
    }

    /// Registers a typed host callback under `(module, name)`.
    pub fn add_function<F>(&mut self, module: &str, name: &str, signature: FuncType, callback: F)
    where
        F: Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError> + 'static,
    {
        self.insert(
            module,
            name,
            ExternValue::Function(HostFunction::new(signature, callback)),
        );
    }

    /// Registers a shared handle to a [`WasmMemory`] under `(module, name)`.
    pub fn add_memory(&mut self, module: &str, name: &str, memory: Rc<RefCell<WasmMemory>>) {
        self.insert(module, name, ExternValue::Memory(memory));
    }

    /// Registers a shared handle to a [`WasmTable`] under `(module, name)`.
    pub fn add_table(&mut self, module: &str, name: &str, table: Rc<RefCell<WasmTable>>) {
        self.insert(module, name, ExternValue::Table(table));
    }

    /// Registers a shared handle to a [`WasmGlobal`] under `(module, name)`.
    pub fn add_global(&mut self, module: &str, name: &str, global: Rc<RefCell<WasmGlobal>>) {
        self.insert(module, name, ExternValue::Global(global));
    }

    /// Looks up `(module, name)` in the import object in O(1).
    #[inline]
    pub fn get(&self, module: &str, name: &str) -> Option<&ExternValue> {
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let hash = hash_str_pair(module, name);
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &self.buckets[idx] {
                Some(entry)
                    if entry.hash == hash && entry.module == module && entry.name == name =>
                {
                    return Some(&entry.value);
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WebAssembly.Instance & Compact Pre-Decoded Bytecode VM
// ---------------------------------------------------------------------------

/// Pre-decoded instruction word eliminating per-call LEB128 decoding in hot loops.
#[derive(Clone, Copy, Debug)]
enum WasmOp {
    Unreachable,
    Nop,
    Return,
    Call(u32),
    Drop,
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet(u32),
    GlobalSet(u32),
    I32Load(u32),
    I32Store(u32),
    I32Const(i32),
    I64Const(i64),
    F32Const(f32),
    F64Const(f64),
    I32Add,
    I32Sub,
    I32Mul,
    I32DivS,
    I32And,
    I32Or,
    I32Xor,
    I64Add,
    I64Sub,
    I64Mul,
    Unsupported(u8),
    /// Byte offset where raw decoding failed; replayed on execution for exact error fidelity.
    DecodeError(usize),
}

fn decode_function_body(body: &[u8]) -> Rc<[WasmOp]> {
    let mut ops = Vec::with_capacity((body.len() / 2).max(4));
    let mut reader = BinaryReader::new(body);
    while !reader.is_eof() {
        let op_pos = reader.pos;
        let Ok(op) = reader.read_byte() else {
            ops.push(WasmOp::DecodeError(op_pos));
            break;
        };
        let decoded = match op {
            0x00 => {
                ops.push(WasmOp::Unreachable);
                break;
            }
            0x01 => WasmOp::Nop,
            0x0B | 0x0F => {
                ops.push(WasmOp::Return);
                break;
            }
            0x10 => match reader.read_u32_leb128() {
                Ok(callee) => WasmOp::Call(callee),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x1A => WasmOp::Drop,
            0x20 => match reader.read_u32_leb128() {
                Ok(idx) => WasmOp::LocalGet(idx),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x21 => match reader.read_u32_leb128() {
                Ok(idx) => WasmOp::LocalSet(idx),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x22 => match reader.read_u32_leb128() {
                Ok(idx) => WasmOp::LocalTee(idx),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x23 => match reader.read_u32_leb128() {
                Ok(idx) => WasmOp::GlobalGet(idx),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x24 => match reader.read_u32_leb128() {
                Ok(idx) => WasmOp::GlobalSet(idx),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x28 => match reader
                .read_u32_leb128()
                .and_then(|_| reader.read_u32_leb128())
            {
                Ok(offset) => WasmOp::I32Load(offset),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x36 => match reader
                .read_u32_leb128()
                .and_then(|_| reader.read_u32_leb128())
            {
                Ok(offset) => WasmOp::I32Store(offset),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x41 => match reader.read_i32_leb128() {
                Ok(v) => WasmOp::I32Const(v),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x42 => match reader.read_i64_leb128() {
                Ok(v) => WasmOp::I64Const(v),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x43 => match reader.read_f32_le() {
                Ok(v) => WasmOp::F32Const(v),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x44 => match reader.read_f64_le() {
                Ok(v) => WasmOp::F64Const(v),
                Err(_) => {
                    ops.push(WasmOp::DecodeError(op_pos));
                    break;
                }
            },
            0x6A => WasmOp::I32Add,
            0x6B => WasmOp::I32Sub,
            0x6C => WasmOp::I32Mul,
            0x6D => WasmOp::I32DivS,
            0x71 => WasmOp::I32And,
            0x72 => WasmOp::I32Or,
            0x73 => WasmOp::I32Xor,
            0x7C => WasmOp::I64Add,
            0x7D => WasmOp::I64Sub,
            0x7E => WasmOp::I64Mul,
            other => {
                ops.push(WasmOp::Unsupported(other));
                break;
            }
        };
        ops.push(decoded);
    }
    Rc::from(ops)
}

#[cold]
#[inline(never)]
fn replay_decode_error(body: &[u8], pos: usize) -> WasmError {
    let mut reader = BinaryReader { bytes: body, pos };
    let op = match reader.read_byte() {
        Ok(b) => b,
        Err(e) => return e,
    };
    let res: Result<(), WasmError> = match op {
        0x10 | 0x20 | 0x21 | 0x22 | 0x23 | 0x24 => reader.read_u32_leb128().map(|_| ()),
        0x28 | 0x36 => reader
            .read_u32_leb128()
            .and_then(|_| reader.read_u32_leb128())
            .map(|_| ()),
        0x41 => reader.read_i32_leb128().map(|_| ()),
        0x42 => reader.read_i64_leb128().map(|_| ()),
        0x43 => reader.read_f32_le().map(|_| ()),
        0x44 => reader.read_f64_le().map(|_| ()),
        other => Err(WasmError::RuntimeError(format!(
            "unsupported wasm opcode 0x{other:02X}"
        ))),
    };
    match res {
        Err(e) => e,
        Ok(()) => WasmError::CompileError("unexpected decode replay state".to_string()),
    }
}

/// Internal function table entry inside an instantiated module.
#[derive(Clone)]
enum InstanceFunction {
    Imported(HostFunction),
    Defined {
        signature: Rc<FuncType>,
        locals: Rc<[(u32, WasmValType)]>,
        declared_local_count: usize,
        body: Rc<[u8]>,
        decoded: Option<Rc<[WasmOp]>>,
    },
}

#[derive(Clone, Copy)]
struct CallFrame {
    func_idx: u32,
    locals_base: usize,
    locals_len: usize,
    stack_base: usize,
    ip: usize,
}

impl InstanceFunction {
    #[inline]
    fn signature(&self) -> &FuncType {
        match self {
            Self::Imported(hf) => &hf.signature,
            Self::Defined { signature, .. } => signature,
        }
    }
}

/// Exported binding exposed by [`WasmInstance`].
#[derive(Clone, Debug)]
pub enum ExportedValue {
    Function { index: u32, signature: FuncType },
    Memory(Rc<RefCell<WasmMemory>>),
    Table(Rc<RefCell<WasmTable>>),
    Global(Rc<RefCell<WasmGlobal>>),
}

const EXPORT_EMPTY: u32 = u32::MAX;

/// Live WebAssembly instance (`WebAssembly.Instance`).
pub struct WasmInstance {
    functions: Vec<InstanceFunction>,
    memories: Vec<Rc<RefCell<WasmMemory>>>,
    globals: Vec<Rc<RefCell<WasmGlobal>>>,
    /// Lexicographically sorted exports preserving deterministic `export_names()` order.
    exports_sorted: Vec<(String, u64, ExportedValue)>,
    /// O(1) open-addressing hash index into `exports_sorted`.
    export_index: Vec<u32>,
    /// Reusable unified operand stack, locals stack, and frame stack (zero alloc steady-state).
    operand_stack: Vec<WasmValue>,
    locals_stack: Vec<WasmValue>,
    frames: Vec<CallFrame>,
}

impl WasmInstance {
    /// Instantiates a validated [`WasmModule`] against `imports`, checking every import
    /// descriptor and running active data segments + optional `start` function.
    pub fn new(module: &WasmModule, imports: &ImportObject) -> Result<Self, WasmError> {
        let mut functions =
            Vec::with_capacity(module.imported_func_type_indices.len() + module.defined_functions.len());
        let mut memories = Vec::with_capacity(module.defined_memories.len());
        let mut tables = Vec::with_capacity(module.defined_tables.len());
        let mut globals = Vec::with_capacity(module.defined_globals.len());

        // 1. Validate and bind all imports.
        for imp in &module.imports {
            let provided = imports.get(&imp.module, &imp.name).ok_or_else(|| {
                WasmError::LinkError(format!(
                    "missing import '{}.{}' (expected {:?})",
                    imp.module, imp.name, imp.kind
                ))
            })?;

            if provided.kind() != imp.kind {
                return Err(WasmError::LinkError(format!(
                    "import '{}.{}' kind mismatch: expected {:?}, got {:?}",
                    imp.module,
                    imp.name,
                    imp.kind,
                    provided.kind()
                )));
            }

            match (&imp.type_desc, provided) {
                (ImportTypeDesc::Function(expected_sig), ExternValue::Function(hf)) => {
                    if &hf.signature != expected_sig {
                        return Err(WasmError::LinkError(format!(
                            "import function '{}.{}' signature mismatch: expected {:?}, got {:?}",
                            imp.module, imp.name, expected_sig, hf.signature
                        )));
                    }
                    functions.push(InstanceFunction::Imported(hf.clone()));
                }
                (ImportTypeDesc::Memory(expected_mem), ExternValue::Memory(mem_rc)) => {
                    let mem = mem_rc.borrow();
                    if mem.is_shared() != expected_mem.limits.shared {
                        return Err(WasmError::LinkError(format!(
                            "import memory '{}.{}' shared flag mismatch",
                            imp.module, imp.name
                        )));
                    }
                    if mem.pages() < expected_mem.limits.initial {
                        return Err(WasmError::LinkError(format!(
                            "import memory '{}.{}' initial pages {} < required {}",
                            imp.module,
                            imp.name,
                            mem.pages(),
                            expected_mem.limits.initial
                        )));
                    }
                    if let Some(req_max) = expected_mem.limits.maximum {
                        match mem.maximum() {
                            Some(prov_max) if prov_max <= req_max => {}
                            _ => {
                                return Err(WasmError::LinkError(format!(
                                    "import memory '{}.{}' maximum incompatible with required {req_max}",
                                    imp.module, imp.name
                                )));
                            }
                        }
                    }
                    memories.push(Rc::clone(mem_rc));
                }
                (ImportTypeDesc::Table(expected_tab), ExternValue::Table(tab_rc)) => {
                    let tab = tab_rc.borrow();
                    if tab.element() != expected_tab.element {
                        return Err(WasmError::LinkError(format!(
                            "import table '{}.{}' element type mismatch",
                            imp.module, imp.name
                        )));
                    }
                    if tab.length() < expected_tab.limits.initial {
                        return Err(WasmError::LinkError(format!(
                            "import table '{}.{}' initial length {} < required {}",
                            imp.module,
                            imp.name,
                            tab.length(),
                            expected_tab.limits.initial
                        )));
                    }
                    if let Some(req_max) = expected_tab.limits.maximum {
                        match tab.maximum() {
                            Some(prov_max) if prov_max <= req_max => {}
                            _ => {
                                return Err(WasmError::LinkError(format!(
                                    "import table '{}.{}' maximum incompatible with required {req_max}",
                                    imp.module, imp.name
                                )));
                            }
                        }
                    }
                    tables.push(Rc::clone(tab_rc));
                }
                (ImportTypeDesc::Global(expected_glob), ExternValue::Global(glob_rc)) => {
                    let glob = glob_rc.borrow();
                    if glob.val_type() != expected_glob.val_type
                        || glob.is_mutable() != expected_glob.mutable
                    {
                        return Err(WasmError::LinkError(format!(
                            "import global '{}.{}' type/mutability mismatch",
                            imp.module, imp.name
                        )));
                    }
                    globals.push(Rc::clone(glob_rc));
                }
                _ => {
                    return Err(WasmError::LinkError(format!(
                        "import '{}.{}' descriptor mismatch",
                        imp.module, imp.name
                    )));
                }
            }
        }

        // 2. Allocate defined functions, tables, memories, globals.
        for def_fn in &module.defined_functions {
            let signature = module
                .types_rc
                .get(def_fn.type_index as usize)
                .map(Rc::clone)
                .ok_or_else(|| WasmError::CompileError("invalid function type index".to_string()))?;
            functions.push(InstanceFunction::Defined {
                signature,
                locals: Rc::clone(&def_fn.locals),
                declared_local_count: def_fn.declared_local_count,
                body: Rc::clone(&def_fn.body),
                decoded: None,
            });
        }

        // Enforce aggregate defined table & memory budgets before allocating any resource.
        let mut total_defined_table_elems: u64 = 0;
        for def_tab in &module.defined_tables {
            total_defined_table_elems = total_defined_table_elems
                .checked_add(def_tab.limits.initial as u64)
                .ok_or_else(|| WasmError::RangeError("aggregate table elements overflow".to_string()))?;
            if total_defined_table_elems > MAX_INSTANCE_TABLE_ELEMENTS {
                return Err(WasmError::RangeError(format!(
                    "aggregate table initial elements {total_defined_table_elems} exceeds MAX_INSTANCE_TABLE_ELEMENTS ({MAX_INSTANCE_TABLE_ELEMENTS})"
                )));
            }
        }
        let mut total_defined_mem_pages: u64 = 0;
        for def_mem in &module.defined_memories {
            total_defined_mem_pages = total_defined_mem_pages
                .checked_add(def_mem.limits.initial as u64)
                .ok_or_else(|| WasmError::RangeError("aggregate memory pages overflow".to_string()))?;
            if total_defined_mem_pages > MAX_INSTANCE_MEMORY_PAGES {
                return Err(WasmError::RangeError(format!(
                    "aggregate memory initial pages {total_defined_mem_pages} exceeds MAX_INSTANCE_MEMORY_PAGES ({MAX_INSTANCE_MEMORY_PAGES})"
                )));
            }
        }

        for def_tab in &module.defined_tables {
            let tab = WasmTable::new(TableDescriptor {
                element: def_tab.element,
                initial: def_tab.limits.initial,
                maximum: def_tab.limits.maximum,
            })?;
            tables.push(Rc::new(RefCell::new(tab)));
        }

        for def_mem in &module.defined_memories {
            let mem = WasmMemory::new(MemoryDescriptor {
                initial: def_mem.limits.initial,
                maximum: def_mem.limits.maximum,
                shared: def_mem.limits.shared,
            })?;
            memories.push(Rc::new(RefCell::new(mem)));
        }

        for def_glob in &module.defined_globals {
            let init_val = eval_init_expr(def_glob.init, &globals)?;
            let glob = WasmGlobal::new(
                GlobalDescriptor {
                    val_type: def_glob.ty.val_type,
                    mutable: def_glob.ty.mutable,
                },
                init_val,
            )?;
            globals.push(Rc::new(RefCell::new(glob)));
        }

        // 3. Apply active data segments.
        for seg in &module.data_segments {
            let offset_val = eval_init_expr(seg.offset, &globals)?;
            let offset = match offset_val {
                WasmValue::I32(v) if v >= 0 => v as usize,
                _ => {
                    return Err(WasmError::RuntimeError(
                        "active data segment offset must evaluate to non-negative i32".to_string(),
                    ));
                }
            };
            let mem_rc = memories.get(seg.memory_index as usize).ok_or_else(|| {
                WasmError::RuntimeError(format!(
                    "data segment references missing memory {}",
                    seg.memory_index
                ))
            })?;
            mem_rc.borrow_mut().write_bytes(offset, &seg.bytes)?;
        }

        // 4. Populate sorted exports + O(1) flat hash index.
        let mut exports_sorted = Vec::with_capacity(module.exports.len());
        for exp in &module.exports {
            let val = match exp.kind {
                ExternKind::Function => ExportedValue::Function {
                    index: exp.index,
                    signature: module.func_type_for_index(exp.index)?.clone(),
                },
                ExternKind::Memory => ExportedValue::Memory(Rc::clone(
                    memories.get(exp.index as usize).ok_or_else(|| {
                        WasmError::CompileError(format!(
                            "export '{}' references out-of-bounds memory index {}",
                            exp.name, exp.index
                        ))
                    })?,
                )),
                ExternKind::Table => ExportedValue::Table(Rc::clone(
                    tables.get(exp.index as usize).ok_or_else(|| {
                        WasmError::CompileError(format!(
                            "export '{}' references out-of-bounds table index {}",
                            exp.name, exp.index
                        ))
                    })?,
                )),
                ExternKind::Global => ExportedValue::Global(Rc::clone(
                    globals.get(exp.index as usize).ok_or_else(|| {
                        WasmError::CompileError(format!(
                            "export '{}' references out-of-bounds global index {}",
                            exp.name, exp.index
                        ))
                    })?,
                )),
            };
            let h = hash_str(&exp.name);
            exports_sorted.push((exp.name.clone(), h, val));
        }
        exports_sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let export_index = if exports_sorted.is_empty() {
            Vec::new()
        } else {
            let cap = (exports_sorted.len() * 10 / 7 + 1)
                .next_power_of_two()
                .max(8);
            let mask = cap - 1;
            let mut index = vec![EXPORT_EMPTY; cap];
            for (slot_i, (_, h, _)) in exports_sorted.iter().enumerate() {
                let mut b = (*h as usize) & mask;
                while index[b] != EXPORT_EMPTY {
                    b = (b + 1) & mask;
                }
                index[b] = slot_i as u32;
            }
            index
        };

        let mut instance = Self {
            functions,
            memories,
            globals,
            exports_sorted,
            export_index,
            operand_stack: Vec::new(),
            locals_stack: Vec::new(),
            frames: Vec::new(),
        };

        // 5. Execute start function if declared.
        if let Some(start_idx) = module.start_function {
            instance.call_func_index(start_idx, &[])?;
        }

        Ok(instance)
    }

    /// Lists all export names bound on this instance.
    pub fn export_names(&self) -> Vec<&str> {
        self.exports_sorted
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect()
    }

    /// Returns an exported binding by name in O(1).
    #[inline]
    pub fn get_export(&self, name: &str) -> Option<&ExportedValue> {
        let cap = self.export_index.len();
        if cap == 0 {
            return None;
        }
        let h = hash_str(name);
        let mask = cap - 1;
        let mut b = (h as usize) & mask;
        loop {
            let slot = self.export_index[b];
            if slot == EXPORT_EMPTY {
                return None;
            }
            let entry = &self.exports_sorted[slot as usize];
            if entry.1 == h && entry.0 == name {
                return Some(&entry.2);
            }
            b = (b + 1) & mask;
        }
    }

    /// Returns an exported [`WasmMemory`] handle by name.
    pub fn exported_memory(&self, name: &str) -> Option<Rc<RefCell<WasmMemory>>> {
        match self.get_export(name) {
            Some(ExportedValue::Memory(m)) => Some(Rc::clone(m)),
            _ => None,
        }
    }

    /// Returns an exported [`WasmTable`] handle by name.
    pub fn exported_table(&self, name: &str) -> Option<Rc<RefCell<WasmTable>>> {
        match self.get_export(name) {
            Some(ExportedValue::Table(t)) => Some(Rc::clone(t)),
            _ => None,
        }
    }

    /// Returns an exported [`WasmGlobal`] handle by name.
    pub fn exported_global(&self, name: &str) -> Option<Rc<RefCell<WasmGlobal>>> {
        match self.get_export(name) {
            Some(ExportedValue::Global(g)) => Some(Rc::clone(g)),
            _ => None,
        }
    }

    /// Invokes an exported function by name with typed arguments.
    pub fn call_export(
        &mut self,
        name: &str,
        args: &[WasmValue],
    ) -> Result<Vec<WasmValue>, WasmError> {
        let func_idx = match self.get_export(name) {
            Some(ExportedValue::Function { index, .. }) => *index,
            Some(_) => {
                return Err(WasmError::TypeError(format!(
                    "export '{name}' is not a function"
                )));
            }
            None => {
                return Err(WasmError::RuntimeError(format!(
                    "export '{name}' does not exist"
                )));
            }
        };
        self.call_func_index(func_idx, args)
    }

    fn call_func_index(
        &mut self,
        func_idx: u32,
        args: &[WasmValue],
    ) -> Result<Vec<WasmValue>, WasmError> {
        self.frames.clear();
        self.operand_stack.clear();
        self.locals_stack.clear();
        let res = self.exec_func_index(func_idx, args);
        self.frames.clear();
        self.operand_stack.clear();
        self.locals_stack.clear();
        if self.locals_stack.capacity() > 16_384 {
            self.locals_stack.shrink_to(1024);
        }
        if self.operand_stack.capacity() > 16_384 {
            self.operand_stack.shrink_to(1024);
        }
        res
    }

    fn ensure_decoded(&mut self, func_idx: u32) {
        if let Some(InstanceFunction::Defined { body, decoded, .. }) =
            self.functions.get_mut(func_idx as usize)
        {
            if decoded.is_none() {
                *decoded = Some(decode_function_body(body));
            }
        }
    }

    fn exec_func_index(
        &mut self,
        func_idx: u32,
        args: &[WasmValue],
    ) -> Result<Vec<WasmValue>, WasmError> {
        let mut remaining_steps = MAX_WASM_INSTRUCTIONS;

        let func = self.functions.get(func_idx as usize).ok_or_else(|| {
            WasmError::RuntimeError(format!("function index {func_idx} out of bounds"))
        })?;
        validate_args(args, func.signature())?;

        match func {
            InstanceFunction::Imported(hf) => {
                let step_cost = 1u64.saturating_add(args.len() as u64);
                remaining_steps = remaining_steps.checked_sub(step_cost).ok_or_else(|| {
                    WasmError::RuntimeError("wasm trap: instruction budget exceeded".to_string())
                })?;
                let _ = remaining_steps;
                let results = (hf.callback)(args)?;
                validate_results(&results, &hf.signature)?;
                Ok(results)
            }
            InstanceFunction::Defined {
                locals: declared_locals,
                declared_local_count,
                ..
            } => {
                let declared_count = *declared_local_count;
                let frame_locals = args.len().checked_add(declared_count).ok_or_else(|| {
                    WasmError::RuntimeError("frame local count overflow".to_string())
                })?;
                if frame_locals > MAX_WASM_ACTIVE_LOCALS {
                    return Err(WasmError::RuntimeError(
                        "wasm trap: local memory budget exhausted".to_string(),
                    ));
                }
                let step_cost = 1u64.saturating_add(frame_locals as u64);
                remaining_steps = remaining_steps.checked_sub(step_cost).ok_or_else(|| {
                    WasmError::RuntimeError("wasm trap: instruction budget exceeded".to_string())
                })?;

                if self.locals_stack.capacity() - self.locals_stack.len() < frame_locals {
                    self.locals_stack.try_reserve(frame_locals).map_err(|_| {
                        WasmError::RuntimeError("unable to allocate function locals".to_string())
                    })?;
                }
                self.locals_stack.extend_from_slice(args);
                if declared_count > 0 {
                    for &(n, ty) in declared_locals.iter() {
                        let new_len = self.locals_stack.len() + n as usize;
                        self.locals_stack
                            .resize(new_len, WasmValue::default_for(ty));
                    }
                }
                self.ensure_decoded(func_idx);
                self.frames.push(CallFrame {
                    func_idx,
                    locals_base: 0,
                    locals_len: frame_locals,
                    stack_base: 0,
                    ip: 0,
                });
                self.run_frames(&mut remaining_steps)
            }
        }
    }

    fn run_frames(&mut self, remaining_steps: &mut u64) -> Result<Vec<WasmValue>, WasmError> {
        loop {
            let Some(&cur_frame) = self.frames.last() else {
                return Err(WasmError::RuntimeError("empty call stack".to_string()));
            };

            let WasmInstance {
                functions,
                memories,
                globals,
                operand_stack,
                locals_stack,
                frames,
                ..
            } = self;

            let (ops, raw_body) = match &functions[cur_frame.func_idx as usize] {
                InstanceFunction::Defined {
                    decoded: Some(ops),
                    body,
                    ..
                } => (&ops[..], &body[..]),
                _ => {
                    return Err(WasmError::RuntimeError(
                        "internal error: non-defined frame on call stack".to_string(),
                    ));
                }
            };

            let locals_base = cur_frame.locals_base;
            let locals_len = cur_frame.locals_len;
            let stack_base = cur_frame.stack_base;
            let mut ip = cur_frame.ip;
            let mut next_call: Option<u32> = None;

            while ip < ops.len() {
                if *remaining_steps == 0 {
                    return Err(WasmError::RuntimeError(
                        "wasm trap: instruction budget exceeded".to_string(),
                    ));
                }
                *remaining_steps -= 1;

                let op = ops[ip];
                ip += 1;

                match op {
                    WasmOp::Unreachable => {
                        return Err(WasmError::RuntimeError("wasm trap: unreachable".to_string()));
                    }
                    WasmOp::Nop => {}
                    WasmOp::Return => break,
                    WasmOp::Call(callee) => {
                        frames.last_mut().unwrap().ip = ip;
                        next_call = Some(callee);
                        break;
                    }
                    WasmOp::Drop => {
                        pop_val(operand_stack, stack_base, "operand stack underflow on drop")?;
                    }
                    WasmOp::LocalGet(idx) => {
                        let idx = idx as usize;
                        if idx >= locals_len {
                            return Err(WasmError::RuntimeError(format!(
                                "local.get index {idx} out of bounds"
                            )));
                        }
                        push_stack(operand_stack, stack_base, locals_stack[locals_base + idx])?;
                    }
                    WasmOp::LocalSet(idx) => {
                        let idx = idx as usize;
                        let v = pop_val(
                            operand_stack,
                            stack_base,
                            "operand stack underflow on local.set",
                        )?;
                        if idx >= locals_len {
                            return Err(WasmError::RuntimeError(format!(
                                "local.set index {idx} out of bounds"
                            )));
                        }
                        locals_stack[locals_base + idx] = v;
                    }
                    WasmOp::LocalTee(idx) => {
                        let idx = idx as usize;
                        if operand_stack.len() <= stack_base {
                            return Err(WasmError::RuntimeError(
                                "operand stack underflow on local.tee".to_string(),
                            ));
                        }
                        let v = *operand_stack.last().unwrap();
                        if idx >= locals_len {
                            return Err(WasmError::RuntimeError(format!(
                                "local.tee index {idx} out of bounds"
                            )));
                        }
                        locals_stack[locals_base + idx] = v;
                    }
                    WasmOp::GlobalGet(idx) => {
                        let idx = idx as usize;
                        let g = globals.get(idx).ok_or_else(|| {
                            WasmError::RuntimeError(format!("global.get index {idx} out of bounds"))
                        })?;
                        push_stack(operand_stack, stack_base, g.borrow().value())?;
                    }
                    WasmOp::GlobalSet(idx) => {
                        let idx = idx as usize;
                        let v = pop_val(
                            operand_stack,
                            stack_base,
                            "operand stack underflow on global.set",
                        )?;
                        let g = globals.get(idx).ok_or_else(|| {
                            WasmError::RuntimeError(format!("global.set index {idx} out of bounds"))
                        })?;
                        g.borrow_mut().set_value(v)?;
                    }
                    WasmOp::I32Load(offset) => {
                        let base = pop_i32(operand_stack, stack_base)? as u32 as usize;
                        let addr = base.checked_add(offset as usize).ok_or_else(|| {
                            WasmError::RuntimeError("i32.load address overflow".to_string())
                        })?;
                        let mem = memories.first().ok_or_else(|| {
                            WasmError::RuntimeError("i32.load without linear memory".to_string())
                        })?;
                        let val = mem.borrow().read_u32_le(addr)? as i32;
                        push_stack(operand_stack, stack_base, WasmValue::I32(val))?;
                    }
                    WasmOp::I32Store(offset) => {
                        let val = pop_i32(operand_stack, stack_base)? as u32;
                        let base = pop_i32(operand_stack, stack_base)? as u32 as usize;
                        let addr = base.checked_add(offset as usize).ok_or_else(|| {
                            WasmError::RuntimeError("i32.store address overflow".to_string())
                        })?;
                        let mem = memories.first().ok_or_else(|| {
                            WasmError::RuntimeError("i32.store without linear memory".to_string())
                        })?;
                        mem.borrow_mut().write_u32_le(addr, val)?;
                    }
                    WasmOp::I32Const(v) => {
                        push_stack(operand_stack, stack_base, WasmValue::I32(v))?;
                    }
                    WasmOp::I64Const(v) => {
                        push_stack(operand_stack, stack_base, WasmValue::I64(v))?;
                    }
                    WasmOp::F32Const(v) => {
                        push_stack(operand_stack, stack_base, WasmValue::F32(v))?;
                    }
                    WasmOp::F64Const(v) => {
                        push_stack(operand_stack, stack_base, WasmValue::F64(v))?;
                    }
                    WasmOp::I32Add => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I32(a.wrapping_add(b)))?;
                    }
                    WasmOp::I32Sub => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I32(a.wrapping_sub(b)))?;
                    }
                    WasmOp::I32Mul => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I32(a.wrapping_mul(b)))?;
                    }
                    WasmOp::I32DivS => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        if b == 0 {
                            return Err(WasmError::RuntimeError(
                                "wasm trap: integer divide by zero".to_string(),
                            ));
                        }
                        if a == i32::MIN && b == -1 {
                            return Err(WasmError::RuntimeError(
                                "wasm trap: integer overflow".to_string(),
                            ));
                        }
                        push_stack(operand_stack, stack_base, WasmValue::I32(a / b))?;
                    }
                    WasmOp::I32And => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I32(a & b))?;
                    }
                    WasmOp::I32Or => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I32(a | b))?;
                    }
                    WasmOp::I32Xor => {
                        let b = pop_i32(operand_stack, stack_base)?;
                        let a = pop_i32(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I32(a ^ b))?;
                    }
                    WasmOp::I64Add => {
                        let b = pop_i64(operand_stack, stack_base)?;
                        let a = pop_i64(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I64(a.wrapping_add(b)))?;
                    }
                    WasmOp::I64Sub => {
                        let b = pop_i64(operand_stack, stack_base)?;
                        let a = pop_i64(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I64(a.wrapping_sub(b)))?;
                    }
                    WasmOp::I64Mul => {
                        let b = pop_i64(operand_stack, stack_base)?;
                        let a = pop_i64(operand_stack, stack_base)?;
                        push_stack(operand_stack, stack_base, WasmValue::I64(a.wrapping_mul(b)))?;
                    }
                    WasmOp::Unsupported(other) => {
                        return Err(WasmError::RuntimeError(format!(
                            "unsupported wasm opcode 0x{other:02X}"
                        )));
                    }
                    WasmOp::DecodeError(err_pos) => {
                        return Err(replay_decode_error(raw_body, err_pos));
                    }
                }
            }

            if let Some(callee) = next_call {
                let n_params = self
                    .functions
                    .get(callee as usize)
                    .ok_or_else(|| {
                        WasmError::RuntimeError(format!("call to invalid function {callee}"))
                    })?
                    .signature()
                    .params
                    .len();
                if self.operand_stack.len() - stack_base < n_params {
                    return Err(WasmError::RuntimeError(
                        "operand stack underflow on call".to_string(),
                    ));
                }
                if self.frames.len() >= MAX_WASM_CALL_DEPTH {
                    return Err(WasmError::RuntimeError(
                        "wasm trap: call stack exhausted".to_string(),
                    ));
                }
                let split_at = self.operand_stack.len() - n_params;

                // Validate argument types directly on the operand stack slice (zero Vec alloc).
                let callee_fn = &self.functions[callee as usize];
                validate_args(&self.operand_stack[split_at..], callee_fn.signature())?;

                match callee_fn {
                    InstanceFunction::Imported(hf) => {
                        let step_cost = 1u64.saturating_add(n_params as u64);
                        *remaining_steps =
                            remaining_steps.checked_sub(step_cost).ok_or_else(|| {
                                WasmError::RuntimeError(
                                    "wasm trap: instruction budget exceeded".to_string(),
                                )
                            })?;
                        let results = (hf.callback)(&self.operand_stack[split_at..])?;
                        validate_results(&results, &hf.signature)?;
                        self.operand_stack.truncate(split_at);
                        for v in results {
                            push_stack(&mut self.operand_stack, stack_base, v)?;
                        }
                    }
                    InstanceFunction::Defined {
                        locals: declared_locals,
                        declared_local_count,
                        ..
                    } => {
                        let declared_count = *declared_local_count;
                        let frame_locals = n_params.checked_add(declared_count).ok_or_else(|| {
                            WasmError::RuntimeError("frame local count overflow".to_string())
                        })?;
                        let next_active_locals = self
                            .locals_stack
                            .len()
                            .checked_add(frame_locals)
                            .ok_or_else(|| {
                                WasmError::RuntimeError("active local count overflow".to_string())
                            })?;
                        if next_active_locals > MAX_WASM_ACTIVE_LOCALS {
                            return Err(WasmError::RuntimeError(
                                "wasm trap: local memory budget exhausted".to_string(),
                            ));
                        }
                        let step_cost = 1u64.saturating_add(frame_locals as u64);
                        *remaining_steps =
                            remaining_steps.checked_sub(step_cost).ok_or_else(|| {
                                WasmError::RuntimeError(
                                    "wasm trap: instruction budget exceeded".to_string(),
                                )
                            })?;

                        let new_locals_base = self.locals_stack.len();
                        if self.locals_stack.capacity() - new_locals_base < frame_locals {
                            self.locals_stack.try_reserve(frame_locals).map_err(|_| {
                                WasmError::RuntimeError(
                                    "unable to allocate function locals".to_string(),
                                )
                            })?;
                        }
                        self.locals_stack
                            .extend_from_slice(&self.operand_stack[split_at..]);
                        if declared_count > 0 {
                            for &(n, ty) in declared_locals.iter() {
                                let new_len = self.locals_stack.len() + n as usize;
                                self.locals_stack
                                    .resize(new_len, WasmValue::default_for(ty));
                            }
                        }
                        self.operand_stack.truncate(split_at);
                        self.ensure_decoded(callee);
                        self.frames.push(CallFrame {
                            func_idx: callee,
                            locals_base: new_locals_base,
                            locals_len: frame_locals,
                            stack_base: split_at,
                            ip: 0,
                        });
                    }
                }
                continue;
            }

            // Frame returned.
            let finished = self.frames.pop().ok_or_else(|| {
                WasmError::RuntimeError("empty call stack on return".to_string())
            })?;
            self.locals_stack.truncate(finished.locals_base);

            let sig = self.functions[finished.func_idx as usize].signature();
            let n_res = sig.results.len();
            if self.operand_stack.len() - finished.stack_base < n_res {
                return Err(WasmError::RuntimeError(
                    "function exited with insufficient values on stack".to_string(),
                ));
            }
            let res_start = self.operand_stack.len() - n_res;
            validate_results(&self.operand_stack[res_start..], sig)?;

            if let Some(&caller) = self.frames.last() {
                let caller_after = (finished.stack_base - caller.stack_base) + n_res;
                if caller_after > MAX_WASM_OPERAND_STACK {
                    return Err(WasmError::RuntimeError(
                        "wasm trap: operand stack exhausted".to_string(),
                    ));
                }
                if res_start != finished.stack_base && n_res > 0 {
                    self.operand_stack
                        .copy_within(res_start.., finished.stack_base);
                }
                self.operand_stack.truncate(finished.stack_base + n_res);
            } else {
                let results = if n_res == 0 {
                    Vec::new()
                } else {
                    self.operand_stack[res_start..].to_vec()
                };
                return Ok(results);
            }
        }
    }
}

#[inline]
fn validate_args(args: &[WasmValue], sig: &FuncType) -> Result<(), WasmError> {
    if args.len() != sig.params.len() {
        return Err(WasmError::TypeError(format!(
            "expected {} arguments, got {}",
            sig.params.len(),
            args.len()
        )));
    }
    for (i, (arg, expected)) in args.iter().zip(sig.params.iter()).enumerate() {
        if arg.val_type() != *expected {
            return Err(WasmError::TypeError(format!(
                "argument {i} type mismatch: expected {:?}, got {:?}",
                expected,
                arg.val_type()
            )));
        }
    }
    Ok(())
}

#[inline]
fn validate_results(results: &[WasmValue], sig: &FuncType) -> Result<(), WasmError> {
    if results.len() != sig.results.len() {
        return Err(WasmError::RuntimeError(format!(
            "function returned {} values, expected {}",
            results.len(),
            sig.results.len()
        )));
    }
    for (res, expected) in results.iter().zip(sig.results.iter()) {
        if res.val_type() != *expected {
            return Err(WasmError::RuntimeError(format!(
                "function return type mismatch: expected {:?}, got {:?}",
                expected,
                res.val_type()
            )));
        }
    }
    Ok(())
}

#[inline(always)]
fn push_stack(
    stack: &mut Vec<WasmValue>,
    stack_base: usize,
    value: WasmValue,
) -> Result<(), WasmError> {
    if stack.len() - stack_base >= MAX_WASM_OPERAND_STACK {
        return Err(WasmError::RuntimeError(
            "wasm trap: operand stack exhausted".to_string(),
        ));
    }
    stack.push(value);
    Ok(())
}

#[inline(always)]
fn pop_val(
    stack: &mut Vec<WasmValue>,
    stack_base: usize,
    underflow_msg: &str,
) -> Result<WasmValue, WasmError> {
    if stack.len() <= stack_base {
        return Err(WasmError::RuntimeError(underflow_msg.to_string()));
    }
    Ok(stack.pop().unwrap())
}

fn eval_init_expr(
    expr: InitExpr,
    globals: &[Rc<RefCell<WasmGlobal>>],
) -> Result<WasmValue, WasmError> {
    match expr {
        InitExpr::Const(v) => Ok(v),
        InitExpr::GlobalGet(idx) => globals
            .get(idx as usize)
            .map(|g| g.borrow().value())
            .ok_or_else(|| {
                WasmError::CompileError(format!(
                    "init expression global.get references out-of-bounds index {idx}"
                ))
            }),
    }
}

#[inline(always)]
fn pop_i32(stack: &mut Vec<WasmValue>, stack_base: usize) -> Result<i32, WasmError> {
    if stack.len() <= stack_base {
        return Err(WasmError::RuntimeError(
            "operand stack underflow expecting i32".to_string(),
        ));
    }
    match stack.pop().unwrap() {
        WasmValue::I32(v) => Ok(v),
        other => Err(WasmError::RuntimeError(format!(
            "expected i32 on operand stack, got {:?}",
            other.val_type()
        ))),
    }
}

#[inline(always)]
fn pop_i64(stack: &mut Vec<WasmValue>, stack_base: usize) -> Result<i64, WasmError> {
    if stack.len() <= stack_base {
        return Err(WasmError::RuntimeError(
            "operand stack underflow expecting i64".to_string(),
        ));
    }
    match stack.pop().unwrap() {
        WasmValue::I64(v) => Ok(v),
        other => Err(WasmError::RuntimeError(format!(
            "expected i64 on operand stack, got {:?}",
            other.val_type()
        ))),
    }
}

// ---------------------------------------------------------------------------
// WebAssembly Namespace Entry Points
// ---------------------------------------------------------------------------

/// Result of `WebAssembly.instantiate(bytes, imports)` and `instantiate_streaming(...)`.
pub struct InstantiatedSource {
    pub module: WasmModule,
    pub instance: WasmInstance,
}

/// Top-level `WebAssembly` JavaScript namespace facade.
pub struct WebAssembly;

impl WebAssembly {
    /// `WebAssembly.validate(bytes)`: returns `true` iff `bytes` is a valid `.wasm` module.
    pub fn validate(bytes: &[u8]) -> bool {
        WasmModule::validate(bytes)
    }

    /// `WebAssembly.compile(bytes)`: validates and compiles `bytes` into a [`WasmModule`].
    pub fn compile(bytes: &[u8]) -> Result<WasmModule, WasmError> {
        WasmModule::compile(bytes)
    }

    /// `WebAssembly.Module.exports(module)`.
    pub fn module_exports(module: &WasmModule) -> &[ExportDescriptor] {
        module.exports()
    }

    /// `WebAssembly.Module.imports(module)`.
    pub fn module_imports(module: &WasmModule) -> &[ImportDescriptor] {
        module.imports()
    }

    /// `WebAssembly.instantiate(bytes, importObject)`.
    pub fn instantiate(
        bytes: &[u8],
        imports: &ImportObject,
    ) -> Result<InstantiatedSource, WasmError> {
        let module = Self::compile(bytes)?;
        let instance = WasmInstance::new(&module, imports)?;
        Ok(InstantiatedSource { module, instance })
    }

    /// `WebAssembly.instantiate(module, importObject)`.
    pub fn instantiate_module(
        module: &WasmModule,
        imports: &ImportObject,
    ) -> Result<WasmInstance, WasmError> {
        WasmInstance::new(module, imports)
    }

    /// `WebAssembly.instantiateStreaming(response, importObject)`:
    /// validates the `application/wasm` MIME type per the W3C WebAssembly Web API spec,
    /// assembles streamed chunks, compiles, and instantiates.
    pub fn instantiate_streaming(
        mime_type: &str,
        chunks: &[&[u8]],
        imports: &ImportObject,
    ) -> Result<InstantiatedSource, WasmError> {
        let essence = mime_type.split(';').next().unwrap_or("").trim();
        if !essence.eq_ignore_ascii_case("application/wasm") {
            return Err(WasmError::TypeError(format!(
                "WebAssembly.instantiateStreaming requires MIME type 'application/wasm', got '{mime_type}'"
            )));
        }
        if chunks.len() == 1 {
            return Self::instantiate(chunks[0], imports);
        }
        let total_len: usize = chunks
            .iter()
            .try_fold(0usize, |acc, c| acc.checked_add(c.len()))
            .ok_or_else(|| WasmError::RangeError("streaming wasm size overflow".to_string()))?;
        let mut assembled = Vec::new();
        assembled.try_reserve_exact(total_len).map_err(|_| {
            WasmError::RangeError("unable to allocate streaming wasm buffer".to_string())
        })?;
        for chunk in chunks {
            assembled.extend_from_slice(chunk);
        }
        Self::instantiate(&assembled, imports)
    }
}

// ---------------------------------------------------------------------------
// SharedArrayBuffer & Cross-Origin Isolation Gate (COOP/COEP)
// ---------------------------------------------------------------------------

/// Browser cross-origin isolation policy controlling `SharedArrayBuffer` availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossOriginIsolationPolicy {
    pub cross_origin_isolated: bool,
}

impl CrossOriginIsolationPolicy {
    /// Creates an explicit isolation policy.
    pub const fn new(cross_origin_isolated: bool) -> Self {
        Self {
            cross_origin_isolated,
        }
    }

    /// Derives `crossOriginIsolated` from HTTP `Cross-Origin-Opener-Policy` and
    /// `Cross-Origin-Embedder-Policy` response headers.
    pub fn from_headers(coop: Option<&str>, coep: Option<&str>) -> Self {
        let coop_ok = coop
            .map(|v| v.trim().eq_ignore_ascii_case("same-origin"))
            .unwrap_or(false);
        let coep_ok = coep
            .map(|v| {
                let t = v.trim();
                t.eq_ignore_ascii_case("require-corp") || t.eq_ignore_ascii_case("credentialless")
            })
            .unwrap_or(false);
        Self {
            cross_origin_isolated: coop_ok && coep_ok,
        }
    }

    /// Returns whether `self.crossOriginIsolated` is `true`.
    pub const fn is_cross_origin_isolated(&self) -> bool {
        self.cross_origin_isolated
    }
}

const WAITER_NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaiterStatus {
    Waiting,
    Notified,
}

#[derive(Clone, Copy, Debug)]
struct WaiterNode {
    byte_offset: usize,
    status: WaiterStatus,
    prev: u32,
    next: u32,
}

#[derive(Clone, Copy, Debug)]
struct WaitQueue {
    head: u32,
    tail: u32,
    len: usize,
}

#[derive(Debug)]
struct SharedBufferInner {
    bytes: Vec<u8>,
    next_waiter_id: u64,
    /// Intrusive FIFO doubly-linked waiter list per byte offset (O(1) enqueue, notify, timeout).
    waiter_nodes: Vec<WaiterNode>,
    free_waiter_nodes: Vec<u32>,
    wait_queues: FlatU64Map<WaitQueue>,
    waiter_index: FlatU64Map<u32>,
}

impl SharedBufferInner {
    #[inline]
    fn alloc_waiter_node(&mut self, node: WaiterNode) -> u32 {
        if let Some(slot) = self.free_waiter_nodes.pop() {
            self.waiter_nodes[slot as usize] = node;
            slot
        } else {
            let slot = self.waiter_nodes.len() as u32;
            self.waiter_nodes.push(node);
            slot
        }
    }

    #[inline]
    fn unlink_waiter_node(&mut self, slot: u32) {
        let node = self.waiter_nodes[slot as usize];
        let off_key = node.byte_offset as u64;
        if let Some(q) = self.wait_queues.get_mut(off_key) {
            if node.prev != WAITER_NONE {
                self.waiter_nodes[node.prev as usize].next = node.next;
            } else {
                q.head = node.next;
            }
            if node.next != WAITER_NONE {
                self.waiter_nodes[node.next as usize].prev = node.prev;
            } else {
                q.tail = node.prev;
            }
            q.len = q.len.saturating_sub(1);
            let empty = q.len == 0;
            if empty {
                self.wait_queues.remove(off_key);
            }
        }
        self.waiter_nodes[slot as usize].prev = WAITER_NONE;
        self.waiter_nodes[slot as usize].next = WAITER_NONE;
    }
}

/// ES2022 `SharedArrayBuffer` gated by [`CrossOriginIsolationPolicy`].
///
/// Cloning a `SharedArrayBuffer` produces another handle to the exact same backing store
/// and `Atomics` waiter list (modeling structured clone / postMessage transfer across workers).
#[derive(Clone, Debug)]
pub struct SharedArrayBuffer {
    inner: Rc<RefCell<SharedBufferInner>>,
}

impl SharedArrayBuffer {
    /// Constructs a zero-initialized `SharedArrayBuffer` if `policy.cross_origin_isolated` is `true`.
    pub fn new(
        byte_length: usize,
        policy: CrossOriginIsolationPolicy,
    ) -> Result<Self, WasmError> {
        if !policy.is_cross_origin_isolated() {
            return Err(WasmError::SecurityError(
                "SharedArrayBuffer requires crossOriginIsolated (COOP: same-origin + COEP: require-corp/credentialless)".to_string(),
            ));
        }
        if byte_length > MAX_SAB_BYTE_LENGTH {
            return Err(WasmError::RangeError(format!(
                "SharedArrayBuffer byte_length {byte_length} exceeds MAX_SAB_BYTE_LENGTH ({MAX_SAB_BYTE_LENGTH})"
            )));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_length).map_err(|_| {
            WasmError::RangeError("unable to allocate SharedArrayBuffer".to_string())
        })?;
        bytes.resize(byte_length, 0);

        Ok(Self {
            inner: Rc::new(RefCell::new(SharedBufferInner {
                bytes,
                next_waiter_id: 1,
                waiter_nodes: Vec::new(),
                free_waiter_nodes: Vec::new(),
                wait_queues: FlatU64Map::new(),
                waiter_index: FlatU64Map::new(),
            })),
        })
    }

    /// Returns the buffer length in bytes (`SharedArrayBuffer.prototype.byteLength`).
    #[inline]
    pub fn byte_length(&self) -> usize {
        self.inner.borrow().bytes.len()
    }

    /// Returns a copy of bytes in `offset..offset + len`.
    pub fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, WasmError> {
        let inner = self.inner.borrow();
        let end = offset.checked_add(len).ok_or_else(|| {
            WasmError::RangeError("SharedArrayBuffer read offset overflow".to_string())
        })?;
        if end > inner.bytes.len() {
            return Err(WasmError::RangeError(format!(
                "SharedArrayBuffer read {offset}..{end} out of bounds (len {})",
                inner.bytes.len()
            )));
        }
        Ok(inner.bytes[offset..end].to_vec())
    }

    /// Copies `src` into the buffer starting at `offset`.
    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> Result<(), WasmError> {
        let mut inner = self.inner.borrow_mut();
        let end = offset.checked_add(src.len()).ok_or_else(|| {
            WasmError::RangeError("SharedArrayBuffer write offset overflow".to_string())
        })?;
        if end > inner.bytes.len() {
            return Err(WasmError::RangeError(format!(
                "SharedArrayBuffer write {offset}..{end} out of bounds (len {})",
                inner.bytes.len()
            )));
        }
        inner.bytes[offset..end].copy_from_slice(src);
        Ok(())
    }

    /// Creates a new `SharedArrayBuffer` copied from `begin..end` (also COOP/COEP gated).
    pub fn slice(
        &self,
        begin: usize,
        end: usize,
        policy: CrossOriginIsolationPolicy,
    ) -> Result<Self, WasmError> {
        if !policy.is_cross_origin_isolated() {
            return Err(WasmError::SecurityError(
                "SharedArrayBuffer requires crossOriginIsolated (COOP: same-origin + COEP: require-corp/credentialless)".to_string(),
            ));
        }
        let inner = self.inner.borrow();
        let len = inner.bytes.len();
        let clamped_begin = begin.min(len);
        let clamped_end = end.min(len);
        let slice_len = clamped_end.saturating_sub(clamped_begin);
        if slice_len > MAX_SAB_BYTE_LENGTH {
            return Err(WasmError::RangeError(format!(
                "SharedArrayBuffer byte_length {slice_len} exceeds MAX_SAB_BYTE_LENGTH ({MAX_SAB_BYTE_LENGTH})"
            )));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(slice_len).map_err(|_| {
            WasmError::RangeError("unable to allocate SharedArrayBuffer".to_string())
        })?;
        if slice_len > 0 {
            bytes.extend_from_slice(&inner.bytes[clamped_begin..clamped_end]);
        }
        Ok(Self {
            inner: Rc::new(RefCell::new(SharedBufferInner {
                bytes,
                next_waiter_id: 1,
                waiter_nodes: Vec::new(),
                free_waiter_nodes: Vec::new(),
                wait_queues: FlatU64Map::new(),
                waiter_index: FlatU64Map::new(),
            })),
        })
    }
}

// ---------------------------------------------------------------------------
// Atomics (ES2022 §25.4)
// ---------------------------------------------------------------------------

/// Result of `Atomics.wait`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitResult {
    /// Woken by `Atomics.notify`.
    Ok,
    /// Value at index did not equal `expected`.
    NotEqual,
    /// Wait timed out before notification.
    TimedOut,
}

/// Handle returned by [`Atomics::wait_enqueue`] for cooperative waiter-queue scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitTicket {
    /// Value did not match `expected`; caller was not enqueued.
    NotEqual,
    /// Caller was enqueued on the waiter list with this unique waiter ID.
    Waiting(u64),
}

/// ECMAScript `Atomics` operations over `Int32Array` indices on a [`SharedArrayBuffer`].
pub struct Atomics;

impl Atomics {
    /// `Atomics.isLockFree(size)`: returns `true` for 1-, 2-, 4-, and 8-byte integer elements.
    pub const fn is_lock_free(byte_size: usize) -> bool {
        matches!(byte_size, 1 | 2 | 4 | 8)
    }

    #[cold]
    #[inline(never)]
    fn oob_i32_err(index: usize, byte_offset: Option<usize>, end: Option<usize>, len: usize) -> WasmError {
        match (byte_offset, end) {
            (Some(bo), Some(e)) => WasmError::RangeError(format!(
                "Atomics i32 index {index} (bytes {bo}..{e}) out of bounds (len {len})"
            )),
            (Some(_), None) => WasmError::RangeError("Atomics byte offset overflow".to_string()),
            _ => WasmError::RangeError("Atomics index overflow".to_string()),
        }
    }

    #[inline]
    fn i32_offset(inner: &SharedBufferInner, index: usize) -> Result<usize, WasmError> {
        let Some(byte_offset) = index.checked_mul(4) else {
            return Err(Self::oob_i32_err(index, None, None, inner.bytes.len()));
        };
        let Some(end) = byte_offset.checked_add(4) else {
            return Err(Self::oob_i32_err(index, Some(byte_offset), None, inner.bytes.len()));
        };
        if end > inner.bytes.len() {
            return Err(Self::oob_i32_err(
                index,
                Some(byte_offset),
                Some(end),
                inner.bytes.len(),
            ));
        }
        Ok(byte_offset)
    }

    #[inline(always)]
    fn read_i32_at(inner: &SharedBufferInner, byte_offset: usize) -> i32 {
        i32::from_le_bytes([
            inner.bytes[byte_offset],
            inner.bytes[byte_offset + 1],
            inner.bytes[byte_offset + 2],
            inner.bytes[byte_offset + 3],
        ])
    }

    #[inline(always)]
    fn write_i32_at(inner: &mut SharedBufferInner, byte_offset: usize, value: i32) {
        inner.bytes[byte_offset..byte_offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// `Atomics.load(typedArray, index)`.
    #[inline]
    pub fn load(sab: &SharedArrayBuffer, index: usize) -> Result<i32, WasmError> {
        let inner = sab.inner.borrow();
        let off = Self::i32_offset(&inner, index)?;
        Ok(Self::read_i32_at(&inner, off))
    }

    /// `Atomics.store(typedArray, index, value)` — returns `value`.
    #[inline]
    pub fn store(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        Self::write_i32_at(&mut inner, off, value);
        Ok(value)
    }

    /// `Atomics.add(typedArray, index, value)` — returns the previous value.
    #[inline]
    pub fn add(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        Self::write_i32_at(&mut inner, off, old.wrapping_add(value));
        Ok(old)
    }

    /// `Atomics.sub(typedArray, index, value)` — returns the previous value.
    #[inline]
    pub fn sub(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        Self::write_i32_at(&mut inner, off, old.wrapping_sub(value));
        Ok(old)
    }

    /// `Atomics.and(typedArray, index, value)` — returns the previous value.
    #[inline]
    pub fn and(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        Self::write_i32_at(&mut inner, off, old & value);
        Ok(old)
    }

    /// `Atomics.or(typedArray, index, value)` — returns the previous value.
    #[inline]
    pub fn or(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        Self::write_i32_at(&mut inner, off, old | value);
        Ok(old)
    }

    /// `Atomics.xor(typedArray, index, value)` — returns the previous value.
    #[inline]
    pub fn xor(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        Self::write_i32_at(&mut inner, off, old ^ value);
        Ok(old)
    }

    /// `Atomics.exchange(typedArray, index, value)` — returns the previous value.
    #[inline]
    pub fn exchange(sab: &SharedArrayBuffer, index: usize, value: i32) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        Self::write_i32_at(&mut inner, off, value);
        Ok(old)
    }

    /// `Atomics.compareExchange(typedArray, index, expectedValue, replacementValue)` —
    /// stores `replacement` iff current equals `expected`; always returns the previous value.
    #[inline]
    pub fn compare_exchange(
        sab: &SharedArrayBuffer,
        index: usize,
        expected: i32,
        replacement: i32,
    ) -> Result<i32, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let old = Self::read_i32_at(&inner, off);
        if old == expected {
            Self::write_i32_at(&mut inner, off, replacement);
        }
        Ok(old)
    }

    /// Enqueues a cooperative waiter on `index`'s FIFO waiter list if `load(index) == expected`.
    pub fn wait_enqueue(
        sab: &SharedArrayBuffer,
        index: usize,
        expected: i32,
    ) -> Result<WaitTicket, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let current = Self::read_i32_at(&inner, off);
        if current != expected {
            return Ok(WaitTicket::NotEqual);
        }
        let id = inner.next_waiter_id;
        inner.next_waiter_id = id.checked_add(1).ok_or_else(|| {
            WasmError::RangeError("Atomics waiter ID overflow".to_string())
        })?;
        let slot = inner.alloc_waiter_node(WaiterNode {
            byte_offset: off,
            status: WaiterStatus::Waiting,
            prev: WAITER_NONE,
            next: WAITER_NONE,
        });
        inner.waiter_index.insert(id, slot);
        let off_key = off as u64;
        if let Some(q) = inner.wait_queues.get_mut(off_key) {
            let old_tail = q.tail;
            q.tail = slot;
            q.len += 1;
            if old_tail != WAITER_NONE {
                inner.waiter_nodes[old_tail as usize].next = slot;
                inner.waiter_nodes[slot as usize].prev = old_tail;
            } else {
                q.head = slot;
            }
        } else {
            inner.wait_queues.insert(
                off_key,
                WaitQueue {
                    head: slot,
                    tail: slot,
                    len: 1,
                },
            );
        }
        Ok(WaitTicket::Waiting(id))
    }

    /// Polls a previously enqueued waiter, applying an optional timeout against `elapsed_ms`.
    pub fn poll_wait(
        sab: &SharedArrayBuffer,
        index: usize,
        waiter_id: u64,
        elapsed_ms: u64,
        timeout_ms: Option<u64>,
    ) -> Result<Option<WaitResult>, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let _off = Self::i32_offset(&inner, index)?;
        let Some(&slot) = inner.waiter_index.get(waiter_id) else {
            return Ok(Some(WaitResult::TimedOut));
        };
        match inner.waiter_nodes[slot as usize].status {
            WaiterStatus::Notified => {
                inner.waiter_index.remove(waiter_id);
                inner.free_waiter_nodes.push(slot);
                Ok(Some(WaitResult::Ok))
            }
            WaiterStatus::Waiting => {
                if timeout_ms.is_some_and(|limit| elapsed_ms >= limit) {
                    inner.unlink_waiter_node(slot);
                    inner.waiter_index.remove(waiter_id);
                    inner.free_waiter_nodes.push(slot);
                    Ok(Some(WaitResult::TimedOut))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Synchronous `Atomics.wait(typedArray, index, value, timeout)`:
    /// returns `NotEqual` immediately if the current value differs from `expected`,
    /// or `TimedOut` if no notifier wakes the wait within `timeout_ms`.
    pub fn wait(
        sab: &SharedArrayBuffer,
        index: usize,
        expected: i32,
        _timeout_ms: Option<u64>,
    ) -> Result<WaitResult, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let current = Self::read_i32_at(&inner, off);
        if current != expected {
            return Ok(WaitResult::NotEqual);
        }
        inner.next_waiter_id = inner.next_waiter_id.checked_add(1).ok_or_else(|| {
            WasmError::RangeError("Atomics waiter ID overflow".to_string())
        })?;
        Ok(WaitResult::TimedOut)
    }

    /// `Atomics.notify(typedArray, index, count)`: wakes up to `count` (or all if `None`)
    /// queued waiters on `index` in FIFO order, returning the number of woken waiters.
    pub fn notify(
        sab: &SharedArrayBuffer,
        index: usize,
        count: Option<usize>,
    ) -> Result<usize, WasmError> {
        let mut inner = sab.inner.borrow_mut();
        let off = Self::i32_offset(&inner, index)?;
        let limit = count.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(0);
        }
        let off_key = off as u64;
        let SharedBufferInner {
            waiter_nodes,
            wait_queues,
            ..
        } = &mut *inner;

        let mut woken = 0usize;
        let mut became_empty = false;
        if let Some(q) = wait_queues.get_mut(off_key) {
            while woken < limit && q.head != WAITER_NONE {
                let slot = q.head;
                let next = waiter_nodes[slot as usize].next;
                waiter_nodes[slot as usize].prev = WAITER_NONE;
                waiter_nodes[slot as usize].next = WAITER_NONE;
                waiter_nodes[slot as usize].status = WaiterStatus::Notified;
                q.head = next;
                if next != WAITER_NONE {
                    waiter_nodes[next as usize].prev = WAITER_NONE;
                } else {
                    q.tail = WAITER_NONE;
                }
                q.len -= 1;
                woken += 1;
            }
            became_empty = q.len == 0;
        }
        if became_empty {
            wait_queues.remove(off_key);
        }
        Ok(woken)
    }

    /// Returns the number of currently sleeping waiters at `index`.
    #[inline]
    pub fn waiter_count(sab: &SharedArrayBuffer, index: usize) -> Result<usize, WasmError> {
        let inner = sab.inner.borrow();
        let off = Self::i32_offset(&inner, index)?;
        Ok(inner.wait_queues.get(off as u64).map_or(0, |q| q.len))
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    // -- Helpers for building spec-compliant minimal .wasm binaries --

    fn push_leb_u32(out: &mut Vec<u8>, mut v: u32) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn push_name(out: &mut Vec<u8>, s: &str) {
        push_leb_u32(out, s.len() as u32);
        out.extend_from_slice(s.as_bytes());
    }

    fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
        wasm.push(id);
        push_leb_u32(wasm, payload.len() as u32);
        wasm.extend_from_slice(payload);
    }

    fn empty_wasm_header() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&WASM_MAGIC);
        b.extend_from_slice(&WASM_VERSION.to_le_bytes());
        b
    }

    /// Builds a valid `.wasm` module with:
    /// - Type 0: `(i32, i32) -> i32`
    /// - Import 0: `env.host_mul : (i32, i32) -> i32`
    /// - Func 1 (defined): `add(a, b) = a + b`
    /// - Func 2 (defined): `mul_plus_one(a, b) = host_mul(a, b) + 1`
    /// - Memory 0: initial 1, max 4
    /// - Global 0: mutable i32 = 42
    /// - Exports: `add` (func 1), `mul_plus_one` (func 2), `mem` (memory 0), `counter` (global 0)
    /// - Active Data segment: writes `b"WASM"` at offset 16 in memory 0
    fn build_rich_sample_wasm() -> Vec<u8> {
        let mut wasm = empty_wasm_header();

        // Type section (1): 1 functype (i32, i32) -> i32
        let mut type_sec = Vec::new();
        push_leb_u32(&mut type_sec, 1);
        type_sec.push(0x60);
        push_leb_u32(&mut type_sec, 2);
        type_sec.extend_from_slice(&[0x7F, 0x7F]);
        push_leb_u32(&mut type_sec, 1);
        type_sec.push(0x7F);
        push_section(&mut wasm, 1, &type_sec);

        // Import section (2): env.host_mul (func type 0)
        let mut import_sec = Vec::new();
        push_leb_u32(&mut import_sec, 1);
        push_name(&mut import_sec, "env");
        push_name(&mut import_sec, "host_mul");
        import_sec.push(0x00); // func
        push_leb_u32(&mut import_sec, 0); // typeidx 0
        push_section(&mut wasm, 2, &import_sec);

        // Function section (3): 2 defined functions both type 0
        let mut func_sec = Vec::new();
        push_leb_u32(&mut func_sec, 2);
        push_leb_u32(&mut func_sec, 0);
        push_leb_u32(&mut func_sec, 0);
        push_section(&mut wasm, 3, &func_sec);

        // Memory section (5): 1 memory, initial=1, max=4
        let mut mem_sec = Vec::new();
        push_leb_u32(&mut mem_sec, 1);
        mem_sec.push(0x01); // has_max
        push_leb_u32(&mut mem_sec, 1);
        push_leb_u32(&mut mem_sec, 4);
        push_section(&mut wasm, 5, &mem_sec);

        // Global section (6): 1 mutable i32 = 42
        let mut glob_sec = Vec::new();
        push_leb_u32(&mut glob_sec, 1);
        glob_sec.push(0x7F); // i32
        glob_sec.push(0x01); // mutable
        glob_sec.push(0x41); // i32.const
        glob_sec.push(42);   // 42 in signed LEB128
        glob_sec.push(0x0B); // end
        push_section(&mut wasm, 6, &glob_sec);

        // Export section (7)
        let mut exp_sec = Vec::new();
        push_leb_u32(&mut exp_sec, 4);
        push_name(&mut exp_sec, "add");
        exp_sec.push(0x00);
        push_leb_u32(&mut exp_sec, 1); // func 1
        push_name(&mut exp_sec, "mul_plus_one");
        exp_sec.push(0x00);
        push_leb_u32(&mut exp_sec, 2); // func 2
        push_name(&mut exp_sec, "mem");
        exp_sec.push(0x02);
        push_leb_u32(&mut exp_sec, 0); // memory 0
        push_name(&mut exp_sec, "counter");
        exp_sec.push(0x03);
        push_leb_u32(&mut exp_sec, 0); // global 0
        push_section(&mut wasm, 7, &exp_sec);

        // Code section (10)
        let mut code_sec = Vec::new();
        push_leb_u32(&mut code_sec, 2);
        // Body 0: local.get 0; local.get 1; i32.add; end
        let body0: &[u8] = &[0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B];
        push_leb_u32(&mut code_sec, body0.len() as u32);
        code_sec.extend_from_slice(body0);
        // Body 1: local.get 0; local.get 1; call 0; i32.const 1; i32.add; end
        let body1: &[u8] = &[0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x41, 0x01, 0x6A, 0x0B];
        push_leb_u32(&mut code_sec, body1.len() as u32);
        code_sec.extend_from_slice(body1);
        push_section(&mut wasm, 10, &code_sec);

        // Data section (11): active segment at offset 16 writing b"WASM"
        let mut data_sec = Vec::new();
        push_leb_u32(&mut data_sec, 1);
        push_leb_u32(&mut data_sec, 0); // active, mem 0
        data_sec.push(0x41); // i32.const 16
        data_sec.push(16);
        data_sec.push(0x0B); // end
        push_leb_u32(&mut data_sec, 4);
        data_sec.extend_from_slice(b"WASM");
        push_section(&mut wasm, 11, &data_sec);

        wasm
    }

    #[test]
    fn test_wasm_binary_validation_valid_and_invalid() {
        let valid_empty = empty_wasm_header();
        assert!(WebAssembly::validate(&valid_empty));

        let rich = build_rich_sample_wasm();
        assert!(WebAssembly::validate(&rich));

        // Bad magic
        let mut bad_magic = valid_empty.clone();
        bad_magic[0] = b'X';
        assert!(!WebAssembly::validate(&bad_magic));
        assert!(matches!(
            WebAssembly::compile(&bad_magic),
            Err(WasmError::CompileError(_))
        ));

        // Bad version
        let mut bad_ver = valid_empty.clone();
        bad_ver[4] = 2;
        assert!(!WebAssembly::validate(&bad_ver));

        // Truncated header
        assert!(!WebAssembly::validate(&[0x00, 0x61, 0x73]));

        // Out-of-order sections (Export before Type)
        let mut out_of_order = empty_wasm_header();
        push_section(&mut out_of_order, 7, &[0x00]); // Export
        push_section(&mut out_of_order, 1, &[0x00]); // Type
        assert!(!WebAssembly::validate(&out_of_order));

        // Section length exceeds binary bounds
        let mut truncated_sec = empty_wasm_header();
        truncated_sec.push(1); // Type section
        truncated_sec.push(50); // claims 50 bytes
        truncated_sec.extend_from_slice(&[0x00, 0x01]);
        assert!(!WebAssembly::validate(&truncated_sec));
    }

    #[test]
    fn test_module_import_export_introspection() {
        let wasm = build_rich_sample_wasm();
        let module = WebAssembly::compile(&wasm).expect("rich sample should compile");

        let imports = WebAssembly::module_imports(&module);
        assert_eq!(imports.len(), 1);
        assert_eq!(imports[0].module, "env");
        assert_eq!(imports[0].name, "host_mul");
        assert_eq!(imports[0].kind, ExternKind::Function);

        let exports = WebAssembly::module_exports(&module);
        assert_eq!(exports.len(), 4);
        assert_eq!(exports[0].name, "add");
        assert_eq!(exports[0].kind, ExternKind::Function);
        assert_eq!(exports[1].name, "mul_plus_one");
        assert_eq!(exports[2].name, "mem");
        assert_eq!(exports[2].kind, ExternKind::Memory);
        assert_eq!(exports[3].name, "counter");
        assert_eq!(exports[3].kind, ExternKind::Global);
    }

    #[test]
    fn test_link_error_on_missing_and_mismatched_imports() {
        let wasm = build_rich_sample_wasm();

        // Missing import -> LinkError
        let empty_imports = ImportObject::new();
        let err = WebAssembly::instantiate(&wasm, &empty_imports)
            .err()
            .expect("missing import must fail");
        assert!(matches!(err, WasmError::LinkError(_)));

        // Kind mismatch (Memory instead of Function) -> LinkError
        let mut wrong_kind = ImportObject::new();
        let mem = Rc::new(RefCell::new(
            WasmMemory::new(MemoryDescriptor {
                initial: 1,
                maximum: Some(2),
                shared: false,
            })
            .unwrap(),
        ));
        wrong_kind.add_memory("env", "host_mul", mem);
        let err = WebAssembly::instantiate(&wasm, &wrong_kind)
            .err()
            .expect("kind mismatch must fail");
        assert!(matches!(err, WasmError::LinkError(_)));

        // Signature mismatch ((i32) -> i32 instead of (i32, i32) -> i32) -> LinkError
        let mut wrong_sig = ImportObject::new();
        wrong_sig.add_function(
            "env",
            "host_mul",
            FuncType {
                params: vec![WasmValType::I32],
                results: vec![WasmValType::I32],
            },
            |args| Ok(vec![args[0]]),
        );
        let err = WebAssembly::instantiate(&wasm, &wrong_sig)
            .err()
            .expect("signature mismatch must fail");
        assert!(matches!(err, WasmError::LinkError(_)));
    }

    #[test]
    fn test_instantiate_call_export_and_streaming() {
        let wasm = build_rich_sample_wasm();
        let mut imports = ImportObject::new();
        imports.add_function(
            "env",
            "host_mul",
            FuncType {
                params: vec![WasmValType::I32, WasmValType::I32],
                results: vec![WasmValType::I32],
            },
            |args| match (args[0], args[1]) {
                (WasmValue::I32(a), WasmValue::I32(b)) => Ok(vec![WasmValue::I32(a * b)]),
                _ => Err(WasmError::TypeError("bad args".to_string())),
            },
        );

        // Streaming rejects non-application/wasm MIME types
        assert!(matches!(
            WebAssembly::instantiate_streaming("application/octet-stream", &[&wasm], &imports),
            Err(WasmError::TypeError(_))
        ));

        // Streaming succeeds across split chunks with MIME parameter
        let mid = wasm.len() / 2;
        let mut src = WebAssembly::instantiate_streaming(
            "application/wasm; charset=utf-8",
            &[&wasm[..mid], &wasm[mid..]],
            &imports,
        )
        .expect("streaming instantiation should succeed");

        assert_eq!(
            src.instance
                .call_export("add", &[WasmValue::I32(19), WasmValue::I32(23)])
                .unwrap(),
            vec![WasmValue::I32(42)]
        );
        assert_eq!(
            src.instance
                .call_export("mul_plus_one", &[WasmValue::I32(6), WasmValue::I32(7)])
                .unwrap(),
            vec![WasmValue::I32(43)]
        );

        // Verify active data segment initialized memory at offset 16
        let mem = src.instance.exported_memory("mem").unwrap();
        assert_eq!(mem.borrow().read_bytes(16, 4).unwrap(), b"WASM");

        // Verify exported global initial value
        let counter = src.instance.exported_global("counter").unwrap();
        assert_eq!(counter.borrow().value(), WasmValue::I32(42));
    }

    #[test]
    fn test_memory_grow_caps_and_bounds_checked_io() {
        let mut mem = WasmMemory::new(MemoryDescriptor {
            initial: 1,
            maximum: Some(3),
            shared: false,
        })
        .unwrap();
        assert_eq!(mem.pages(), 1);
        assert_eq!(mem.byte_len(), PAGE_SIZE);

        mem.write_u32_le(1024, 0xDEAD_BEEF).unwrap();
        assert_eq!(mem.read_u32_le(1024).unwrap(), 0xDEAD_BEEF);

        // Out-of-bounds read/write fails with RuntimeError
        assert!(matches!(
            mem.read_u32_le(PAGE_SIZE - 2),
            Err(WasmError::RuntimeError(_))
        ));
        assert!(matches!(
            mem.write_bytes(PAGE_SIZE, &[1]),
            Err(WasmError::RuntimeError(_))
        ));

        // Grow within maximum returns previous page count
        assert_eq!(mem.grow(2).unwrap(), 1);
        assert_eq!(mem.pages(), 3);
        assert_eq!(mem.byte_len(), 3 * PAGE_SIZE);

        // Growing past maximum returns RangeError without mutating state
        assert!(matches!(mem.grow(1), Err(WasmError::RangeError(_))));
        assert_eq!(mem.pages(), 3);

        // Shared memory without maximum is rejected
        assert!(matches!(
            WasmMemory::new(MemoryDescriptor {
                initial: 1,
                maximum: None,
                shared: true,
            }),
            Err(WasmError::TypeError(_))
        ));

        // Exceeding MAX_WASM_PAGES is rejected
        assert!(matches!(
            WasmMemory::new(MemoryDescriptor {
                initial: MAX_WASM_PAGES + 1,
                maximum: None,
                shared: false,
            }),
            Err(WasmError::RangeError(_))
        ));
    }

    #[test]
    fn test_table_get_set_grow_and_type_checks() {
        let mut table = WasmTable::new(TableDescriptor {
            element: TableElementType::FuncRef,
            initial: 2,
            maximum: Some(4),
        })
        .unwrap();

        assert_eq!(table.length(), 2);
        assert_eq!(table.get(0).unwrap(), WasmValue::FuncRef(None));

        table.set(1, WasmValue::FuncRef(Some(7))).unwrap();
        assert_eq!(table.get(1).unwrap(), WasmValue::FuncRef(Some(7)));

        // Wrong reference type -> TypeError
        assert!(matches!(
            table.set(0, WasmValue::ExternRef(Some(99))),
            Err(WasmError::TypeError(_))
        ));

        // Out-of-bounds -> RangeError
        assert!(matches!(table.get(2), Err(WasmError::RangeError(_))));

        // Grow within maximum
        assert_eq!(
            table.grow(2, Some(WasmValue::FuncRef(Some(3)))).unwrap(),
            2
        );
        assert_eq!(table.length(), 4);
        assert_eq!(table.get(3).unwrap(), WasmValue::FuncRef(Some(3)));

        // Grow beyond maximum -> RangeError
        assert!(matches!(table.grow(1, None), Err(WasmError::RangeError(_))));
    }

    #[test]
    fn test_global_mutable_and_immutable_type_error() {
        let mut immut = WasmGlobal::new(
            GlobalDescriptor {
                val_type: WasmValType::I32,
                mutable: false,
            },
            WasmValue::I32(100),
        )
        .unwrap();
        assert_eq!(immut.value(), WasmValue::I32(100));
        assert!(matches!(
            immut.set_value(WasmValue::I32(200)),
            Err(WasmError::TypeError(_))
        ));
        assert_eq!(immut.value(), WasmValue::I32(100));

        let mut mutable = WasmGlobal::new(
            GlobalDescriptor {
                val_type: WasmValType::F64,
                mutable: true,
            },
            WasmValue::F64(3.5),
        )
        .unwrap();
        mutable.set_value(WasmValue::F64(7.25)).unwrap();
        assert_eq!(mutable.value(), WasmValue::F64(7.25));
        assert!(matches!(
            mutable.set_value(WasmValue::I32(1)),
            Err(WasmError::TypeError(_))
        ));
    }

    #[test]
    fn test_shared_array_buffer_coop_coep_gate() {
        let unisolated = CrossOriginIsolationPolicy::new(false);
        assert!(matches!(
            SharedArrayBuffer::new(64, unisolated),
            Err(WasmError::SecurityError(_))
        ));

        // Partial headers (missing COEP) must still deny SharedArrayBuffer
        let partial = CrossOriginIsolationPolicy::from_headers(Some("same-origin"), None);
        assert!(!partial.is_cross_origin_isolated());
        assert!(matches!(
            SharedArrayBuffer::new(64, partial),
            Err(WasmError::SecurityError(_))
        ));

        // Full COOP + COEP enables SharedArrayBuffer
        let isolated = CrossOriginIsolationPolicy::from_headers(
            Some("same-origin"),
            Some("require-corp"),
        );
        assert!(isolated.is_cross_origin_isolated());
        let sab = SharedArrayBuffer::new(64, isolated).unwrap();
        assert_eq!(sab.byte_length(), 64);

        // Cloned handle shares backing memory
        let sab_clone = sab.clone();
        sab.write_bytes(0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(sab_clone.read_bytes(0, 4).unwrap(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_atomics_rmw_and_cas_operations() {
        let isolated = CrossOriginIsolationPolicy::new(true);
        let sab = SharedArrayBuffer::new(16, isolated).unwrap();

        assert!(Atomics::is_lock_free(1));
        assert!(Atomics::is_lock_free(2));
        assert!(Atomics::is_lock_free(4));
        assert!(Atomics::is_lock_free(8));
        assert!(!Atomics::is_lock_free(3));
        assert!(!Atomics::is_lock_free(16));

        assert_eq!(Atomics::store(&sab, 0, 10).unwrap(), 10);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 10);

        assert_eq!(Atomics::add(&sab, 0, 5).unwrap(), 10);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 15);

        assert_eq!(Atomics::sub(&sab, 0, 3).unwrap(), 15);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 12); // 0b1100

        assert_eq!(Atomics::and(&sab, 0, 0b1010).unwrap(), 0b1100);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 0b1000);

        assert_eq!(Atomics::or(&sab, 0, 0b0011).unwrap(), 0b1000);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 0b1011);

        assert_eq!(Atomics::xor(&sab, 0, 0b1111).unwrap(), 0b1011);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 0b0100);

        assert_eq!(Atomics::exchange(&sab, 0, 99).unwrap(), 4);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 99);

        // CAS mismatch leaves value untouched and returns old value
        assert_eq!(Atomics::compare_exchange(&sab, 0, 50, 77).unwrap(), 99);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 99);

        // CAS match swaps value and returns old value
        assert_eq!(Atomics::compare_exchange(&sab, 0, 99, 77).unwrap(), 99);
        assert_eq!(Atomics::load(&sab, 0).unwrap(), 77);

        // Out-of-bounds index -> RangeError
        assert!(matches!(Atomics::load(&sab, 4), Err(WasmError::RangeError(_))));
    }

    #[test]
    fn test_atomics_wait_notify_fifo_and_timeout() {
        let isolated = CrossOriginIsolationPolicy::new(true);
        let sab = SharedArrayBuffer::new(16, isolated).unwrap();
        Atomics::store(&sab, 1, 7).unwrap();

        // NotEqual when expected != current
        assert_eq!(
            Atomics::wait(&sab, 1, 99, Some(10)).unwrap(),
            WaitResult::NotEqual
        );
        assert_eq!(
            Atomics::wait_enqueue(&sab, 1, 99).unwrap(),
            WaitTicket::NotEqual
        );

        // Enqueue 3 waiters in FIFO order
        let w1 = match Atomics::wait_enqueue(&sab, 1, 7).unwrap() {
            WaitTicket::Waiting(id) => id,
            _ => panic!("expected Waiting"),
        };
        let w2 = match Atomics::wait_enqueue(&sab, 1, 7).unwrap() {
            WaitTicket::Waiting(id) => id,
            _ => panic!("expected Waiting"),
        };
        let w3 = match Atomics::wait_enqueue(&sab, 1, 7).unwrap() {
            WaitTicket::Waiting(id) => id,
            _ => panic!("expected Waiting"),
        };
        assert_eq!(Atomics::waiter_count(&sab, 1).unwrap(), 3);

        // Notify 2 -> wakes w1 and w2; w3 remains waiting
        assert_eq!(Atomics::notify(&sab, 1, Some(2)).unwrap(), 2);
        assert_eq!(Atomics::waiter_count(&sab, 1).unwrap(), 1);
        assert_eq!(
            Atomics::poll_wait(&sab, 1, w1, 0, Some(100)).unwrap(),
            Some(WaitResult::Ok)
        );
        assert_eq!(
            Atomics::poll_wait(&sab, 1, w2, 0, Some(100)).unwrap(),
            Some(WaitResult::Ok)
        );
        // w3 still waiting before timeout, then times out at elapsed == timeout
        assert_eq!(
            Atomics::poll_wait(&sab, 1, w3, 50, Some(100)).unwrap(),
            None
        );
        assert_eq!(
            Atomics::poll_wait(&sab, 1, w3, 100, Some(100)).unwrap(),
            Some(WaitResult::TimedOut)
        );
        assert_eq!(Atomics::waiter_count(&sab, 1).unwrap(), 0);
    }

    #[test]
    fn test_start_section_executes_on_instantiation() {
        let mut wasm = empty_wasm_header();

        // Type 0: () -> ()
        let mut type_sec = Vec::new();
        push_leb_u32(&mut type_sec, 1);
        type_sec.push(0x60);
        push_leb_u32(&mut type_sec, 0);
        push_leb_u32(&mut type_sec, 0);
        push_section(&mut wasm, 1, &type_sec);

        // Function 0: type 0
        let mut func_sec = Vec::new();
        push_leb_u32(&mut func_sec, 1);
        push_leb_u32(&mut func_sec, 0);
        push_section(&mut wasm, 3, &func_sec);

        // Global 0: mutable i32 = 0
        let mut glob_sec = Vec::new();
        push_leb_u32(&mut glob_sec, 1);
        glob_sec.extend_from_slice(&[0x7F, 0x01, 0x41, 0x00, 0x0B]);
        push_section(&mut wasm, 6, &glob_sec);

        // Export "flag" -> global 0
        let mut exp_sec = Vec::new();
        push_leb_u32(&mut exp_sec, 1);
        push_name(&mut exp_sec, "flag");
        exp_sec.push(0x03);
        push_leb_u32(&mut exp_sec, 0);
        push_section(&mut wasm, 7, &exp_sec);

        // Start section (8): func 0
        let mut start_sec = Vec::new();
        push_leb_u32(&mut start_sec, 0);
        push_section(&mut wasm, 8, &start_sec);

        // Code section (10): i32.const 1; global.set 0; end
        let mut code_sec = Vec::new();
        push_leb_u32(&mut code_sec, 1);
        let body: &[u8] = &[0x00, 0x41, 0x01, 0x24, 0x00, 0x0B];
        push_leb_u32(&mut code_sec, body.len() as u32);
        code_sec.extend_from_slice(body);
        push_section(&mut wasm, 10, &code_sec);

        let src = WebAssembly::instantiate(&wasm, &ImportObject::new()).unwrap();
        let flag = src.instance.exported_global("flag").unwrap();
        assert_eq!(flag.borrow().value(), WasmValue::I32(1));
    }
}
