// SexOS: memmap2 on std's Hermit target (SexOS's x86_64-sex-std.json).
//
// SexOS has no demand-paged file maps for programs. A map is the file's bytes copied
// into page-aligned memory of the program's own: reads see the file as it was when it
// was mapped. A writable shared map (`map_mut`) writes its bytes back to the file on
// `flush` and when dropped; copy maps never touch the file. The same idea as
// crates/sex-memmap2, inside memmap2 itself so a workspace patch works for every target.
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

const PAGE: usize = 4096;

pub struct MmapInner {
    ptr: *mut u8,
    len: usize,
    /// The file and where the map starts in it, for a shared writable map.
    back: Option<(File, u64)>,
}

unsafe impl Send for MmapInner {}
unsafe impl Sync for MmapInner {}

impl MmapInner {
    fn alloc(len: usize) -> io::Result<MmapInner> {
        let size = len.max(1).div_ceil(PAGE) * PAGE;
        let layout = Layout::from_size_align(size, PAGE).map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        Ok(MmapInner { ptr, len, back: None })
    }

    fn read_in(len: usize, file: &File, offset: u64) -> io::Result<MmapInner> {
        let m = MmapInner::alloc(len)?;
        let mut f = file.try_clone()?;
        // A clone shares the file's position (as dup does), and a real map leaves it
        // where it was: callers such as gix-index read the same file from the start after
        // mapping it. Put the position back after copying.
        let was = f.stream_position()?;
        f.seek(SeekFrom::Start(offset))?;
        let buf = unsafe { std::slice::from_raw_parts_mut(m.ptr, len) };
        let mut done = 0;
        let copied = loop {
            if done >= len {
                break Ok(());
            }
            match f.read(&mut buf[done..]) {
                Ok(0) => break Ok(()),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => break Err(e),
            }
        };
        f.seek(SeekFrom::Start(was))?;
        copied.map(|()| m)
    }

    pub fn map(len: usize, file: &File, offset: u64, _: bool, _: bool, _: bool) -> io::Result<MmapInner> {
        MmapInner::read_in(len, file, offset)
    }

    pub fn map_exec(_: usize, _: &File, _: u64, _: bool, _: bool, _: bool) -> io::Result<MmapInner> {
        // Executable memory on SexOS is sealed through sex_app::code, not file maps.
        Err(io::ErrorKind::Unsupported.into())
    }

    pub fn map_mut(len: usize, file: &File, offset: u64, _: bool, _: bool, _: bool) -> io::Result<MmapInner> {
        let mut m = MmapInner::read_in(len, file, offset)?;
        m.back = Some((file.try_clone()?, offset));
        Ok(m)
    }

    pub fn map_copy(len: usize, file: &File, offset: u64, _: bool, _: bool, _: bool) -> io::Result<MmapInner> {
        MmapInner::read_in(len, file, offset)
    }

    pub fn map_copy_read_only(len: usize, file: &File, offset: u64, _: bool, _: bool, _: bool) -> io::Result<MmapInner> {
        MmapInner::read_in(len, file, offset)
    }

    pub fn map_anon(len: usize, _: bool, _: bool, _: Option<u8>, _: bool) -> io::Result<MmapInner> {
        MmapInner::alloc(len)
    }

    pub fn flush(&self, offset: usize, len: usize) -> io::Result<()> {
        if let Some((file, start)) = &self.back {
            let end = offset.saturating_add(len).min(self.len);
            if offset < end {
                let mut f = file.try_clone()?;
                let was = f.stream_position()?; // shared with the file: put it back
                f.seek(SeekFrom::Start(start + offset as u64))?;
                let wrote = f.write_all(unsafe { std::slice::from_raw_parts(self.ptr.add(offset), end - offset) });
                f.seek(SeekFrom::Start(was))?;
                wrote?;
                f.flush()?;
            }
        }
        Ok(())
    }

    pub fn flush_async(&self, offset: usize, len: usize) -> io::Result<()> {
        self.flush(offset, len)
    }

    pub fn make_read_only(&mut self) -> io::Result<()> {
        Ok(())
    }

    pub fn make_exec(&mut self) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub fn make_mut(&mut self) -> io::Result<()> {
        Ok(())
    }

    #[inline]
    pub fn ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[allow(clippy::unnecessary_wraps)]
    pub fn check_safe_to_map(_file: &File, _offset: u64, _len: usize) -> Result<(), crate::MapIfSafeError> {
        // A copy is always safe: nobody else can change it.
        Ok(())
    }
}

impl Drop for MmapInner {
    fn drop(&mut self) {
        if self.back.is_some() {
            let _ = self.flush(0, self.len);
        }
        let size = self.len.max(1).div_ceil(PAGE) * PAGE;
        unsafe { dealloc(self.ptr, Layout::from_size_align_unchecked(size, PAGE)) };
    }
}

pub fn file_len(file: &File) -> io::Result<u64> {
    Ok(file.metadata()?.len())
}
