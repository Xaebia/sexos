// SPDX-License-Identifier: GPL-3.0-only
//! The shapes of the generated tables (`tables.rs`, written by gen/make_vk_thunks.py).

/// One Vulkan structure: its size and where the pointers in it are.
pub struct StructInfo { pub name: &'static str, pub size: u32, pub stype: u32, pub fixups: &'static [Fixup] }

/// One pointer inside a structure, at byte `off`.
pub struct Fixup {
    pub off: u32,
    pub kind: Kind,
    pub len: Len,
    /// The driver writes through this pointer (it is not `const`).
    pub out: bool,
    /// The pointer only counts when another member has one of these values.
    pub cond: Option<Cond>,
}

pub struct Cond { pub off: u32, pub size: u8, pub values: &'static [u32] }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// The `pNext` chain: the structure it points at is found by its sType.
    PNext,
    /// Structures of this index in `STRUCTS`.
    Struct(u16),
    /// Plain data in elements of this many bytes.
    Data(u32),
    /// A NUL-terminated string.
    Str,
    /// An array of pointers to NUL-terminated strings.
    StrArray,
}

/// How many elements a pointer points at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Len {
    One,
    Nul,
    Const(u32),
    /// `(member + add) / div`, the member at byte `off` of the same structure.
    Field { off: u32, size: u8, add: u32, div: u32 },
    /// `(argument + add) / div`.
    Param { param: u8, add: u32, div: u32 },
    /// The value another argument points at (a count the caller passes by address).
    ParamDeref { param: u8, size: u8 },
    /// A member of the structure another argument points at.
    ParamMember { param: u8, off: u32, size: u8 },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Carried by the tables alone.
    Plain,
    /// Served by code in this crate.
    Special,
    /// Not offered to the Windows program.
    Unsupported,
    /// Answered inside the guest DLL.
    Guest,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PKind {
    /// An integer, enum or handle.
    Val,
    F32,
    /// `pAllocator`: always passed as NULL (the driver allocates with the host's heap).
    Null,
    Str,
    InStruct(u16),
    IoStruct(u16),
    InData(u32),
    IoData(u32),
}

pub struct Param { pub kind: PKind, pub len: Len }

/// One command; `name` ends in a NUL so it can go to vkGetInstanceProcAddr as it is.
pub struct Command { pub name: &'static str, pub mode: Mode, pub params: &'static [Param] }
