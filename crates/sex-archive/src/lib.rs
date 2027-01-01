//! Archive browsing, extraction and creation for SexOS programs.
//!
//! `#![no_std]` + `alloc`. Reads zip (stored, deflate, zstd, xz, lzma;
//! zip64; UTF-8 and CP437 names), tar (ustar, GNU long names, pax), tar
//! wrapped in gzip / zstd / xz, single-file `.gz` / `.zst` / `.xz` and 7z
//! (copy, LZMA, LZMA2 and deflate folders, including compressed headers).
//! Writes zip (deflate), tar, tar.gz and tar.zst.
//!
//! An [`Archive`] reads through a random-access [`ByteSource`], so a file
//! manager can back it with its file handle without loading the archive.
//! Archives inside a compressed stream (tar.gz and friends) cannot be
//! seeked: opening scans the stream once, and each [`Archive::extract`]
//! decompresses from the start again. Use [`Archive::extract_all`] to pull
//! many members out in one pass.

#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod codec;
mod io;
mod path;
mod sevenz;
mod tar;
pub mod tar_ustar_pax;
mod write;
mod xz;
mod zip;
pub mod zip_safe;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use codec::{GzDecoder, ZstdDecoder};
use xz::XzDecoder;
pub use io::{ByteSource, IoError, ItemReader, NullSink, Sink, SourceReader, VecReader};
#[cfg(feature = "std")]
pub use io::{StdItem, StdSink, StdSource};
use io::{Input, SrcReader, Take};
pub use path::{sanitize_path, DirItem};
pub use write::{ArchiveBuilder, OutputFormat};

/// Everything that can go wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The byte source or an item reader failed.
    Source(IoError),
    /// The sink failed.
    Sink(IoError),
    /// The bytes are not an archive format this crate knows.
    UnknownFormat,
    /// A known format or feature this crate does not implement.
    Unsupported(&'static str),
    /// The archive is damaged.
    Corrupt(&'static str),
    /// A checksum or length check failed after decompression.
    Checksum,
    /// The member is encrypted.
    Encrypted,
    /// The member's path would escape the extraction folder.
    UnsafePath(String),
    /// No member at that index or path.
    NoSuchEntry,
    /// The member is not a regular file (folder, symlink, device...).
    NotAFile,
    /// `list_dir` was given a path that is a file.
    NotADirectory,
    /// A size or count does not fit (e.g. memory limit of a decoder).
    TooLarge,
    /// An item reader produced a different number of bytes than declared.
    SizeMismatch,
    /// A name cannot be stored in the chosen format.
    InvalidName(String),
    /// The progress callback asked to stop.
    Cancelled,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Source(e) => write!(f, "read failed: {}", e.0),
            Error::Sink(e) => write!(f, "write failed: {}", e.0),
            Error::UnknownFormat => f.write_str("not a recognised archive"),
            Error::Unsupported(w) => write!(f, "unsupported: {w}"),
            Error::Corrupt(w) => write!(f, "damaged archive: {w}"),
            Error::Checksum => f.write_str("checksum mismatch"),
            Error::Encrypted => f.write_str("member is encrypted"),
            Error::UnsafePath(p) => write!(f, "unsafe path: {p}"),
            Error::NoSuchEntry => f.write_str("no such member"),
            Error::NotAFile => f.write_str("member is not a regular file"),
            Error::NotADirectory => f.write_str("not a folder"),
            Error::TooLarge => f.write_str("too large"),
            Error::SizeMismatch => f.write_str("item size does not match"),
            Error::InvalidName(n) => write!(f, "name cannot be stored: {n}"),
            Error::Cancelled => f.write_str("cancelled"),
        }
    }
}

pub type Result<T> = core::result::Result<T, Error>;

/// Progress report: bytes of member data done out of `total` (0 when the
/// total is not known).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

/// What the progress callback wants next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Continue,
    /// Stop as soon as possible; the operation returns [`Error::Cancelled`].
    /// Whatever was already written to the sink stays written.
    Cancel,
}

/// Progress callback type. Called at least once per 64 KiB.
pub type ProgressFn<'a> = &'a mut dyn FnMut(Progress) -> Flow;

/// A progress callback that never cancels.
pub fn no_progress(_: Progress) -> Flow {
    Flow::Continue
}

/// Container formats this crate can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Zip,
    Tar,
    TarGz,
    TarZst,
    TarXz,
    /// A single gzip-compressed file.
    Gz,
    Zst,
    Xz,
    SevenZ,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compression {
    None,
    Gzip,
    Zstd,
    Xz,
}

/// Kind of member.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    File,
    Dir,
    Symlink,
    Hardlink,
    /// Devices, FIFOs and other special members; listed, never extracted.
    Other,
}

/// Where a member's data lives (format specific).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Loc {
    None,
    Zip { local_offset: u64, method: u16, csize: u64, crc: u32 },
    /// Offset of the data in the (decompressed) tar stream.
    Tar { offset: u64 },
    /// The whole decompressed stream.
    Single,
    SevenZ { folder: usize, offset: u64, crc: Option<u32> },
}

/// One archive member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Normalised path: `/` separated, no leading `./`, no trailing `/`.
    /// For an unsafe member (see `safe`) this is the raw name.
    pub path: String,
    /// The name exactly as stored (after charset decoding).
    pub raw_path: String,
    pub kind: EntryKind,
    /// Uncompressed size. Exact unless `size_known` is false: for single-file
    /// `.gz` / `.zst` streams it is then a hint from the stream (gzip ISIZE
    /// of the last member, zstd first-frame content size) or 0.
    pub size: u64,
    pub size_known: bool,
    /// Compressed size when the format records it per member.
    pub compressed_size: Option<u64>,
    /// Modification time, seconds since 1970-01-01 UTC.
    pub mtime: Option<i64>,
    /// Unix permission bits when recorded.
    pub mode: Option<u32>,
    /// Target of a symlink or hardlink (tar). Zip symlinks keep their
    /// target as file data: extracting them yields the target text.
    pub link_target: Option<String>,
    pub encrypted: bool,
    /// False when the name contains `..`, is absolute or has a drive
    /// prefix. Unsafe members are listed by `entries()` but hidden from
    /// `list_dir` and refused by `extract`.
    pub safe: bool,
    pub(crate) loc: Loc,
}

impl Entry {
    pub fn is_dir(&self) -> bool {
        self.kind == EntryKind::Dir
    }

    pub(crate) fn new(raw: String, kind: EntryKind, size: u64, loc: Loc) -> Self {
        let (path, safe) = path::normalize(&raw);
        let safe = safe && (kind == EntryKind::Dir || !path.is_empty());
        Entry {
            path,
            raw_path: raw,
            kind,
            size,
            size_known: true,
            compressed_size: None,
            mtime: None,
            mode: None,
            link_target: None,
            encrypted: false,
            safe,
            loc,
        }
    }
}

/// What [`Archive::extract`] reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extracted {
    /// Sanitised relative path to create the file at.
    pub path: String,
    pub bytes: u64,
}

/// Receiver for [`Archive::extract_all`].
pub trait ExtractVisitor {
    /// Called for each extractable member, in archive order, with its
    /// sanitised path. Return true to receive its data.
    fn begin(&mut self, entry: &Entry, path: &str) -> bool;
    /// Data of the member most recently accepted by `begin`.
    fn data(&mut self, bytes: &[u8]) -> core::result::Result<(), IoError>;
    /// The accepted member is complete.
    fn end(&mut self, entry: &Entry) -> core::result::Result<(), IoError>;
    /// A member that was skipped because its path is unsafe.
    fn rejected(&mut self, _entry: &Entry) {}
}

pub(crate) enum Inner {
    Zip,
    Tar(Compression),
    Single(Compression),
    SevenZ(sevenz::Info),
}

/// Compact open-addressed O(1) path index (`last safe entry wins`), built
/// without cloning any path strings. Empty for archives with `< 32` entries.
#[derive(Default)]
struct PathIndex {
    /// Stores `entry_index + 1` (0 = empty slot).
    slots: Vec<u32>,
}

impl PathIndex {
    const MIN_ENTRIES: usize = 32;

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in chunks.remainder() {
            h = (h ^ b as u64).wrapping_mul(0x1000_0000_01b3);
        }
        h ^ (h >> 33)
    }

    fn build(entries: &[Entry]) -> Self {
        if entries.len() < Self::MIN_ENTRIES || entries.len() >= u32::MAX as usize {
            return Self { slots: Vec::new() };
        }
        let cap = (entries.len().saturating_mul(2)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![0u32; cap];
        for (i, e) in entries.iter().enumerate() {
            if !e.safe || e.path.is_empty() {
                continue;
            }
            let mut pos = (Self::hash_bytes(e.path.as_bytes()) as usize) & mask;
            loop {
                let cur = slots[pos];
                if cur == 0 {
                    slots[pos] = (i as u32) + 1;
                    break;
                }
                if entries[(cur - 1) as usize].path == e.path {
                    // Duplicate safe path: last entry wins.
                    slots[pos] = (i as u32) + 1;
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        Self { slots }
    }

    fn get(&self, entries: &[Entry], path: &str) -> Option<usize> {
        if self.slots.is_empty() {
            return entries.iter().rposition(|e| e.safe && e.path == path);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (Self::hash_bytes(path.as_bytes()) as usize) & mask;
        loop {
            let cur = self.slots[pos];
            if cur == 0 {
                return None;
            }
            let idx = (cur - 1) as usize;
            if entries[idx].path == path {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// An opened archive.
pub struct Archive<S: ByteSource> {
    src: S,
    format: Format,
    entries: Vec<Entry>,
    path_index: PathIndex,
    inner: Inner,
}

pub(crate) const CHUNK: usize = 64 * 1024;

/// Replays an already-read prefix before reading from an underlying `Input`,
/// avoiding double decompression when sniffing compressed tar streams.
struct PrefixInput<I> {
    buf: [u8; 512],
    pos: usize,
    len: usize,
    rest: I,
}

impl<I: Input> Input for PrefixInput<I> {
    fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        if self.pos < self.len {
            let n = (self.len - self.pos).min(out.len());
            out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.rest.read(out)
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        let avail = (self.len - self.pos) as u64;
        if n <= avail {
            self.pos += n as usize;
            return Ok(());
        }
        self.pos = self.len;
        self.rest.skip(n - avail)
    }
}

fn decompressor<'a, S: ByteSource + ?Sized>(src: &'a S, c: Compression) -> Box<dyn Input + 'a> {
    match c {
        Compression::None => Box::new(SrcReader::new(src, 0, src.len())),
        // Gzip, Zstd and Xz all wrap their input in `BufIn`, so use an
        // unbuffered `SrcReader` to avoid 64 KiB double-buffering & memcpy.
        Compression::Gzip => Box::new(GzDecoder::new(SrcReader::unbuffered(src, 0, src.len()))),
        Compression::Zstd => Box::new(ZstdDecoder::new(SrcReader::unbuffered(src, 0, src.len()))),
        Compression::Xz => Box::new(XzDecoder::new(SrcReader::unbuffered(src, 0, src.len()))),
    }
}

fn starts(h: &[u8], magic: &[u8]) -> bool {
    h.len() >= magic.len() && &h[..magic.len()] == magic
}

impl<S: ByteSource> Archive<S> {
    /// Open an archive, detecting its format from its contents.
    pub fn open(src: S) -> Result<Self> {
        Self::open_named(src, None)
    }

    /// Like [`Archive::open`]; `file_name` (the archive's own name) is used
    /// to name the member of a single-file `.gz`/`.zst`/`.xz` stream when
    /// the stream itself does not.
    pub fn open_named(src: S, file_name: Option<&str>) -> Result<Self> {
        let len = src.len();
        let head_len = len.min(512) as usize;
        let mut head_buf = [0u8; 512];
        io::read_exact_at(&src, 0, &mut head_buf[..head_len])?;
        let head = &head_buf[..head_len];

        if starts(head, &sevenz::MAGIC) {
            let (entries, info) = sevenz::open(&src)?;
            let path_index = PathIndex::build(&entries);
            return Ok(Self { src, format: Format::SevenZ, entries, path_index, inner: Inner::SevenZ(info) });
        }
        if starts(head, b"PK\x03\x04") || starts(head, b"PK\x05\x06") || starts(head, b"PK\x07\x08") {
            let entries = zip::open(&src)?;
            let path_index = PathIndex::build(&entries);
            return Ok(Self { src, format: Format::Zip, entries, path_index, inner: Inner::Zip });
        }
        let comp = if starts(head, &[0x1f, 0x8b]) {
            Some(Compression::Gzip)
        } else if starts(head, &[0x28, 0xb5, 0x2f, 0xfd]) {
            Some(Compression::Zstd)
        } else if starts(head, &[0xfd, b'7', b'z', b'X', b'Z', 0]) {
            Some(Compression::Xz)
        } else {
            None
        };
        if let Some(c) = comp {
            let mut first = [0u8; 512];
            let mut decomp = decompressor(&src, c);
            let n = decomp.read_full(&mut first)?;
            if n == 512 && tar::is_header(&first) {
                let mut prefixed = PrefixInput { buf: first, pos: 0, len: n, rest: decomp };
                let entries = tar::scan(&mut prefixed)?;
                drop(prefixed);
                let path_index = PathIndex::build(&entries);
                let format = match c {
                    Compression::Gzip => Format::TarGz,
                    Compression::Zstd => Format::TarZst,
                    _ => Format::TarXz,
                };
                return Ok(Self { src, format, entries, path_index, inner: Inner::Tar(c) });
            }
            drop(decomp);
            let entry = single_entry(&src, c, file_name)?;
            let format = match c {
                Compression::Gzip => Format::Gz,
                Compression::Zstd => Format::Zst,
                _ => Format::Xz,
            };
            return Ok(Self { src, format, entries: vec![entry], path_index: PathIndex::default(), inner: Inner::Single(c) });
        }
        if starts(head, b"BZh") {
            return Err(Error::Unsupported("bzip2"));
        }
        if starts(head, b"Rar!") {
            return Err(Error::Unsupported("rar"));
        }
        if head.len() == 512 && (tar::is_header(head) || tar::is_empty_tar(&src)?) {
            let entries = tar::scan(&mut SrcReader::new(&src, 0, len))?;
            let path_index = PathIndex::build(&entries);
            return Ok(Self { src, format: Format::Tar, entries, path_index, inner: Inner::Tar(Compression::None) });
        }
        // Zip with a prefix (self-extracting) or an unusual first record.
        if let Ok(entries) = zip::open(&src) {
            let path_index = PathIndex::build(&entries);
            return Ok(Self { src, format: Format::Zip, entries, path_index, inner: Inner::Zip });
        }
        Err(Error::UnknownFormat)
    }

    pub fn format(&self) -> Format {
        self.format
    }

    /// All members in archive order.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The underlying byte source.
    pub fn source(&self) -> &S {
        &self.src
    }

    /// Index of the last member whose normalised path is `path`.
    pub fn find(&self, path: &str) -> Option<usize> {
        let p = path::trim_dir(path);
        if p.is_empty() {
            return None;
        }
        self.path_index.get(&self.entries, p)
    }

    /// Children of folder `dir` ("" or "/" is the root), including folders
    /// that exist only because deeper paths imply them.
    pub fn list_dir(&self, dir: &str) -> Result<Vec<DirItem>> {
        path::list_dir(&self.entries, dir)
    }

    /// Stream member `index` into `sink`. Returns the sanitised path the
    /// member should be written to. Errors: [`Error::UnsafePath`] for
    /// traversal names (nothing is written), [`Error::NotAFile`] for
    /// folders/symlinks in tar/devices, [`Error::Cancelled`] when `progress`
    /// asks to stop.
    pub fn extract(&self, index: usize, sink: &mut dyn Sink, progress: ProgressFn<'_>) -> Result<Extracted> {
        let e = self.entries.get(index).ok_or(Error::NoSuchEntry)?;
        let path = self.check_extractable(e)?;
        let (data_entry, total) = self.resolve(index)?;
        let mut done = 0u64;
        let mut out = |b: &[u8]| sink.write_all(b);
        self.copy_member(data_entry, &mut out, &mut done, total, progress)?;
        Ok(Extracted { path, bytes: done })
    }

    /// Extract many members in one pass over the archive (one decompression
    /// pass for tar.gz/tar.zst/tar.xz and solid 7z). Progress totals are the
    /// sum of accepted member sizes known when the member is accepted.
    pub fn extract_all(&self, visitor: &mut dyn ExtractVisitor, progress: ProgressFn<'_>) -> Result<()> {
        let total: u64 = self
            .entries
            .iter()
            .filter(|e| e.safe && e.kind == EntryKind::File && !e.path.is_empty())
            .fold(0u64, |acc, e| acc.saturating_add(e.size));
        let mut done = 0u64;
        match &self.inner {
            Inner::Tar(c) if *c != Compression::None => {
                let mut input = Counted { inner: decompressor(&self.src, *c), pos: 0 };
                let mut pump_buf = vec![0u8; CHUNK];
                let has_hardlinks = self.entries.iter().any(|e| e.kind == EntryKind::Hardlink);
                let mut last_by_path: BTreeMap<&str, usize> = BTreeMap::new();
                for (i, e) in self.entries.iter().enumerate() {
                    let res = self.resolve_and_begin_indexed(
                        visitor,
                        i,
                        if has_hardlinks { Some(&last_by_path) } else { None },
                    )?;
                    if has_hardlinks {
                        last_by_path.insert(e.path.as_str(), i);
                    }
                    let Some(data_entry) = res else { continue };
                    let d = &self.entries[data_entry];
                    let Loc::Tar { offset } = d.loc else { return Err(Error::Corrupt("bad tar member")) };
                    if offset < input.pos {
                        // Hardlink to earlier data: restart the stream.
                        input = Counted { inner: decompressor(&self.src, *c), pos: 0 };
                    }
                    let skip = offset - input.pos;
                    if skip > 0 {
                        input.skip(skip)?;
                    }
                    let mut out = |b: &[u8]| visitor.data(b);
                    pump_with_buf(
                        &mut Take { inner: &mut input, left: d.size },
                        d.size,
                        &mut out,
                        &mut done,
                        total,
                        progress,
                        None,
                        &mut pump_buf,
                    )?;
                    visitor.end(e).map_err(Error::Sink)?;
                }
                Ok(())
            }
            Inner::Tar(Compression::None) => {
                let mut pump_buf = vec![0u8; CHUNK];
                let has_hardlinks = self.entries.iter().any(|e| e.kind == EntryKind::Hardlink);
                let mut last_by_path: BTreeMap<&str, usize> = BTreeMap::new();
                for (i, e) in self.entries.iter().enumerate() {
                    let res = self.resolve_and_begin_indexed(
                        visitor,
                        i,
                        if has_hardlinks { Some(&last_by_path) } else { None },
                    )?;
                    if has_hardlinks {
                        last_by_path.insert(e.path.as_str(), i);
                    }
                    let Some(data_entry) = res else { continue };
                    let d = &self.entries[data_entry];
                    let Loc::Tar { offset } = d.loc else { return Err(Error::Corrupt("bad tar member")) };
                    let end = offset.checked_add(d.size).ok_or(Error::Corrupt("tar member offset overflow"))?;
                    if end > self.src.len() {
                        return Err(Error::Corrupt("archive is truncated"));
                    }
                    let mut r = SrcReader::unbuffered(&self.src, offset, end);
                    let mut out = |b: &[u8]| visitor.data(b);
                    pump_with_buf(&mut r, d.size, &mut out, &mut done, total, progress, None, &mut pump_buf)?;
                    visitor.end(e).map_err(Error::Sink)?;
                }
                Ok(())
            }
            Inner::Zip => {
                let mut scratch = zip::ZipExtractScratch::new();
                for (i, e) in self.entries.iter().enumerate() {
                    let Some(data_entry) = self.resolve_and_begin_indexed(visitor, i, None)? else { continue };
                    let mut out = |b: &[u8]| visitor.data(b);
                    zip::extract_with_scratch(&self.src, &self.entries[data_entry], &mut out, &mut done, total, progress, &mut scratch)?;
                    visitor.end(e).map_err(Error::Sink)?;
                }
                Ok(())
            }
            Inner::SevenZ(info) => sevenz::extract_all(self, info, visitor, &mut done, total, progress),
            _ => {
                for (i, e) in self.entries.iter().enumerate() {
                    let Some(data_entry) = self.resolve_and_begin_indexed(visitor, i, None)? else { continue };
                    let mut out = |b: &[u8]| visitor.data(b);
                    self.copy_member(data_entry, &mut out, &mut done, total, progress)?;
                    visitor.end(e).map_err(Error::Sink)?;
                }
                Ok(())
            }
        }
    }

    /// Whether `extract_all` would offer this member to a visitor.
    pub(crate) fn visit_begin_peek(&self, e: &Entry) -> bool {
        e.safe
            && !e.path.is_empty()
            && !e.encrypted
            && (matches!(e.kind, EntryKind::File | EntryKind::Hardlink)
                || (e.kind == EntryKind::Symlink && matches!(e.loc, Loc::Zip { .. })))
    }

    /// Returns Some(sanitised path) when the visitor accepted the member.
    pub(crate) fn visit_begin(&self, visitor: &mut dyn ExtractVisitor, e: &Entry) -> Result<Option<String>> {
        if !e.safe || (e.kind != EntryKind::Dir && e.path.is_empty()) {
            visitor.rejected(e);
            return Ok(None);
        }
        if !self.visit_begin_peek(e) {
            return Ok(None);
        }
        let path = e.path.clone();
        if visitor.begin(e, &path) {
            Ok(Some(path))
        } else {
            Ok(None)
        }
    }

    fn check_extractable(&self, e: &Entry) -> Result<String> {
        if !e.safe || e.path.is_empty() {
            return Err(Error::UnsafePath(e.raw_path.clone()));
        }
        let path = e.path.clone();
        match e.kind {
            EntryKind::File | EntryKind::Hardlink => {}
            EntryKind::Symlink if matches!(e.loc, Loc::Zip { .. }) => {}
            _ => return Err(Error::NotAFile),
        }
        if e.encrypted {
            return Err(Error::Encrypted);
        }
        Ok(path)
    }

    /// Resolve hardlinks before invoking `visitor.begin` so unsafe or
    /// unresolvable targets never open an output entry.
    fn resolve_and_begin_indexed(
        &self,
        visitor: &mut dyn ExtractVisitor,
        index: usize,
        last_by_path: Option<&BTreeMap<&str, usize>>,
    ) -> Result<Option<usize>> {
        let e = &self.entries[index];
        if !e.safe || (e.kind != EntryKind::Dir && e.path.is_empty()) {
            visitor.rejected(e);
            return Ok(None);
        }
        if !self.visit_begin_peek(e) {
            return Ok(None);
        }
        let data_entry = if e.kind == EntryKind::Hardlink {
            match self.resolve_with_map(index, last_by_path) {
                Ok((idx, _)) => idx,
                Err(Error::UnsafePath(_)) => {
                    visitor.rejected(e);
                    return Ok(None);
                }
                Err(err) => return Err(err),
            }
        } else {
            index
        };
        if visitor.begin(e, &e.path) {
            Ok(Some(data_entry))
        } else {
            Ok(None)
        }
    }

    /// Follow a tar hardlink to the member holding the data.
    fn resolve(&self, index: usize) -> Result<(usize, u64)> {
        self.resolve_with_map(index, None)
    }

    fn resolve_with_map(
        &self,
        index: usize,
        last_by_path: Option<&BTreeMap<&str, usize>>,
    ) -> Result<(usize, u64)> {
        let e = &self.entries[index];
        if e.kind != EntryKind::Hardlink {
            return Ok((index, e.size));
        }
        let target = e.link_target.as_deref().ok_or(Error::NotAFile)?;
        let t = path::sanitize_path(target)?;
        if t.is_empty() {
            return Err(Error::UnsafePath(String::from(target)));
        }
        let i = match last_by_path {
            Some(map) => map.get(t.as_str()).copied().ok_or(Error::NotAFile)?,
            None => self.entries[..index]
                .iter()
                .rposition(|x| x.path == t)
                .ok_or(Error::NotAFile)?,
        };
        let target_entry = &self.entries[i];
        if !target_entry.safe {
            return Err(Error::UnsafePath(target_entry.raw_path.clone()));
        }
        if target_entry.kind != EntryKind::File {
            return Err(Error::NotAFile);
        }
        Ok((i, target_entry.size))
    }

    fn copy_member(
        &self,
        index: usize,
        out: &mut dyn FnMut(&[u8]) -> core::result::Result<(), IoError>,
        done: &mut u64,
        total: u64,
        progress: ProgressFn<'_>,
    ) -> Result<()> {
        let e = &self.entries[index];
        match (&self.inner, &e.loc) {
            (Inner::Zip, Loc::Zip { .. }) => zip::extract(&self.src, e, out, done, total, progress),
            (Inner::Tar(c), Loc::Tar { offset }) => {
                if *c == Compression::None {
                    let end = offset.checked_add(e.size).ok_or(Error::Corrupt("tar member offset overflow"))?;
                    if end > self.src.len() {
                        return Err(Error::Corrupt("archive is truncated"));
                    }
                    let mut r = SrcReader::unbuffered(&self.src, *offset, end);
                    pump(&mut r, e.size, out, done, total, progress, None)
                } else {
                    let mut d = decompressor(&self.src, *c);
                    d.skip(*offset)?;
                    pump(&mut Take { inner: d, left: e.size }, e.size, out, done, total, progress, None)
                }
            }
            (Inner::Single(c), Loc::Single) => {
                let mut d = decompressor(&self.src, *c);
                // The decoders verify each member/frame/block checksum.
                pump_unsized(&mut *d, out, done, total.max(e.size), progress)?;
                Ok(())
            }
            (Inner::SevenZ(info), _) => sevenz::extract_one(self, info, index, out, done, total, progress),
            _ => Err(Error::NotAFile),
        }
    }
}

/// Input that counts consumed bytes.
pub(crate) struct Counted<I> {
    pub inner: I,
    pub pos: u64,
}

impl<I: Input> Input for Counted<I> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let n = self.inner.read(buf)?;
        self.pos = self.pos.checked_add(n as u64).ok_or(Error::Corrupt("stream offset overflow"))?;
        Ok(n)
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        let next = self.pos.checked_add(n).ok_or(Error::Corrupt("stream offset overflow"))?;
        self.inner.skip(n)?;
        self.pos = next;
        Ok(())
    }
}

fn single_entry<S: ByteSource>(src: &S, c: Compression, file_name: Option<&str>) -> Result<Entry> {
    let mut name: Option<String> = None;
    let mut mtime = None;
    let mut size = None;
    match c {
        Compression::Gzip => {
            let h = codec::peek_gz_header(SrcReader::new(src, 0, src.len()))?;
            name = h.name;
            mtime = h.mtime;
            // ISIZE is the length mod 2^32 of the last member; trust it only
            // for a stream that plausibly is a single small member.
            if src.len() >= 18 {
                let mut t = [0u8; 4];
                io::read_exact_at(src, src.len() - 4, &mut t)?;
                let isize = u32::from_le_bytes(t) as u64;
                if src.len() < (1 << 31) {
                    size = Some(isize);
                }
            }
        }
        Compression::Zstd => {
            let mut d = ZstdDecoder::new(SrcReader::new(src, 0, src.len()));
            size = d.first_frame_size()?;
            // Only exact when the stream is one frame; verified on extract.
        }
        Compression::Xz => size = sevenz::xz_size(src).ok(),
        Compression::None => {}
    }
    let name = name
        .and_then(|n| {
            let base = n.rsplit(['/', '\\']).next().unwrap_or("");
            if base.is_empty() || base == "." || base == ".." {
                None
            } else {
                Some(String::from(base))
            }
        })
        .or_else(|| {
            let f = file_name?;
            let base = f.rsplit(['/', '\\']).next().unwrap_or(f);
            let lower = base.to_ascii_lowercase();
            for ext in [".gz", ".gzip", ".zst", ".zstd", ".xz", ".z"] {
                if lower.ends_with(ext) && base.len() > ext.len() {
                    return Some(String::from(&base[..base.len() - ext.len()]));
                }
            }
            None
        })
        .unwrap_or_else(|| String::from("data"));
    let mut e = Entry::new(name, EntryKind::File, size.unwrap_or(0), Loc::Single);
    // Only the xz index is authoritative; gzip/zstd may hold several
    // members/frames and record only one of them.
    e.size_known = c == Compression::Xz && size.is_some();
    e.compressed_size = Some(src.len());
    e.mtime = mtime;
    Ok(e)
}

/// Copy exactly `size` bytes from `input` to `out`, reporting progress,
/// using a caller-supplied reusable scratch buffer.
pub(crate) fn pump_with_buf(
    input: &mut dyn Input,
    size: u64,
    out: &mut dyn FnMut(&[u8]) -> core::result::Result<(), IoError>,
    done: &mut u64,
    total: u64,
    progress: ProgressFn<'_>,
    mut crc: Option<&mut crc32fast::Hasher>,
    buf: &mut [u8],
) -> Result<()> {
    let mut left = size;
    if progress(Progress { done: *done, total }) == Flow::Cancel {
        return Err(Error::Cancelled);
    }
    while left > 0 {
        let want = left.min(buf.len() as u64) as usize;
        let n = input.read(&mut buf[..want])?;
        if n == 0 {
            return Err(Error::Corrupt("member data is truncated"));
        }
        if let Some(c) = crc.as_deref_mut() {
            c.update(&buf[..n]);
        }
        out(&buf[..n]).map_err(Error::Sink)?;
        left -= n as u64;
        *done = done.saturating_add(n as u64);
        if progress(Progress { done: *done, total }) == Flow::Cancel {
            return Err(Error::Cancelled);
        }
    }
    Ok(())
}

/// Copy exactly `size` bytes from `input` to `out`, reporting progress.
pub(crate) fn pump(
    input: &mut dyn Input,
    size: u64,
    out: &mut dyn FnMut(&[u8]) -> core::result::Result<(), IoError>,
    done: &mut u64,
    total: u64,
    progress: ProgressFn<'_>,
    crc: Option<&mut crc32fast::Hasher>,
) -> Result<()> {
    if size <= 4096 {
        let mut stack_buf = [0u8; 4096];
        pump_with_buf(input, size, out, done, total, progress, crc, &mut stack_buf)
    } else {
        let mut buf = vec![0u8; size.min(CHUNK as u64) as usize];
        pump_with_buf(input, size, out, done, total, progress, crc, &mut buf)
    }
}

/// Copy `input` to its end. Returns the byte count.
pub(crate) fn pump_unsized(
    input: &mut dyn Input,
    out: &mut dyn FnMut(&[u8]) -> core::result::Result<(), IoError>,
    done: &mut u64,
    total: u64,
    progress: ProgressFn<'_>,
) -> Result<u64> {
    let mut buf = vec![0u8; CHUNK];
    let mut n_total = 0u64;
    if progress(Progress { done: *done, total }) == Flow::Cancel {
        return Err(Error::Cancelled);
    }
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            return Ok(n_total);
        }
        out(&buf[..n]).map_err(Error::Sink)?;
        n_total = n_total.checked_add(n as u64).ok_or(Error::TooLarge)?;
        *done = done.saturating_add(n as u64);
        if progress(Progress { done: *done, total }) == Flow::Cancel {
            return Err(Error::Cancelled);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RejectAllVisitor {
        begun: usize,
        rejected: Vec<String>,
    }

    impl ExtractVisitor for RejectAllVisitor {
        fn begin(&mut self, _entry: &Entry, _path: &str) -> bool {
            self.begun += 1;
            true
        }
        fn data(&mut self, _bytes: &[u8]) -> core::result::Result<(), IoError> {
            Ok(())
        }
        fn end(&mut self, _entry: &Entry) -> core::result::Result<(), IoError> {
            Ok(())
        }
        fn rejected(&mut self, entry: &Entry) {
            self.rejected.push(entry.raw_path.clone());
        }
    }

    #[test]
    fn hardlink_rejects_unsafe_resolved_target_entry() {
        let data = b"data";
        let mut safe_target = Entry::new(String::from("secret.txt"), EntryKind::File, 4, Loc::Tar { offset: 0 });
        safe_target.safe = true;
        let mut unsafe_shadow = Entry::new(String::from("secret.txt"), EntryKind::File, 4, Loc::Tar { offset: 0 });
        unsafe_shadow.safe = false;
        let mut link = Entry::new(String::from("innocent.txt"), EntryKind::Hardlink, 0, Loc::Tar { offset: 0 });
        link.link_target = Some(String::from("secret.txt"));

        // Even when an earlier entry shares the path and is safe, an unsafe shadow must fail closed.
        let arch = Archive {
            src: &data[..],
            format: Format::Tar,
            entries: vec![safe_target, unsafe_shadow, link],
            path_index: PathIndex::default(),
            inner: Inner::Tar(Compression::None),
        };
        let mut sink = Vec::new();
        assert_eq!(arch.extract(2, &mut sink, &mut no_progress), Err(Error::UnsafePath(String::from("secret.txt"))));
        assert!(sink.is_empty());

        let mut v = RejectAllVisitor { begun: 0, rejected: Vec::new() };
        arch.extract_all(&mut v, &mut no_progress).unwrap();
        assert_eq!(v.begun, 1);
        assert_eq!(v.rejected, vec![String::from("secret.txt"), String::from("innocent.txt")]);
    }

    #[test]
    fn tar_copy_member_offset_overflow_is_rejected() {
        let data = [0u8; 520];
        let e = Entry::new(String::from("huge.bin"), EntryKind::File, u64::MAX - 10, Loc::Tar { offset: 512 });
        let arch = Archive {
            src: &data[..],
            format: Format::Tar,
            entries: vec![e],
            path_index: PathIndex::default(),
            inner: Inner::Tar(Compression::None),
        };
        let mut sink = Vec::new();
        assert_eq!(
            arch.extract(0, &mut sink, &mut no_progress),
            Err(Error::Corrupt("tar member offset overflow"))
        );
        assert!(sink.is_empty());
    }

    #[test]
    fn tar_copy_member_truncated_past_eof_is_rejected() {
        let data = [0u8; 520];
        let e = Entry::new(String::from("short.bin"), EntryKind::File, 100, Loc::Tar { offset: 512 });
        let arch = Archive {
            src: &data[..],
            format: Format::Tar,
            entries: vec![e],
            path_index: PathIndex::default(),
            inner: Inner::Tar(Compression::None),
        };
        let mut sink = Vec::new();
        assert_eq!(
            arch.extract(0, &mut sink, &mut no_progress),
            Err(Error::Corrupt("archive is truncated"))
        );
        assert!(sink.is_empty());
    }

    struct OneByteInput {
        skips: usize,
    }
    impl Input for OneByteInput {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            buf[0] = 0;
            Ok(1)
        }
        fn skip(&mut self, _n: u64) -> Result<()> {
            self.skips += 1;
            Ok(())
        }
    }

    #[test]
    fn counted_overflow_is_rejected() {
        let mut c = Counted { inner: OneByteInput { skips: 0 }, pos: u64::MAX };
        let mut b = [0u8; 1];
        assert_eq!(c.read(&mut b), Err(Error::Corrupt("stream offset overflow")));
        assert_eq!(c.skip(1), Err(Error::Corrupt("stream offset overflow")));
        assert_eq!(c.inner.skips, 0);
    }
}
