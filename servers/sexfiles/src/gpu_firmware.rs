// SPDX-License-Identifier: GPL-3.0-only
//! The GPU service's firmware read (`fs::GPU_FIRMWARE`): after WAKE, sexgpu-nv reads the
//! GSP pack from the EFI system partition instead of BOOT loading 38 MB on every start
//! (the way Linux's request_firmware works). Only the GPU service domain, only through
//! its own file region, only read ranges of the one fixed ESP path: no path is taken
//! from the caller and nothing is written.
use alloc::boxed::Box;
use sex_disk::fat::{Fat, OpenFile};
use sex_pdx::fs as w;
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};

/// The pack, opened once: (disk sectors, ESP first sector, ESP sectors, file).
static mut OPEN: Option<Box<(u64, u64, u64, OpenFile)>> = None;

fn open() -> Result<&'static (u64, u64, u64, OpenFile), sex_disk::Error> {
    let cached = unsafe { &mut *core::ptr::addr_of_mut!(OPEN) };
    if cached.is_none() {
        let Some((mut disk, sys, _, _)) = crate::updater::installed() else { return Err(sex_disk::Error::NotFound) };
        let path = alloc::format!("{}/{}", sex_disk::install::ESP_FIRMWARE_DIR, sex_pdx::nvidia_gpu::FIRMWARE_MODULE);
        let mut win = sex_disk::Window::new(&mut disk, sys.esp.first, sys.esp.sectors)?;
        let fat = Fat::open(&mut win)?;
        let file = fat.open_file(&mut win, &path)?;
        sex_pdx::serial_record!("[files.gpu_firmware.open] path={} bytes={}", path, file.size);
        *cached = Some(Box::new((disk.sectors, sys.esp.first, sys.esp.sectors, file)));
    }
    Ok(cached.as_deref().unwrap())
}

fn read(offset: u64, out: &mut [u8]) -> Result<(u64, usize), sex_disk::Error> {
    let (sectors, first, count, file) = open()?;
    let mut disk = crate::installer::RawDisk { sectors: *sectors };
    let mut win = sex_disk::Window::new(&mut disk, *first, *count)?;
    let fat = Fat::open(&mut win)?;
    Ok((file.size, fat.read_at(&mut win, file, offset, out)?))
}

/// One request from `caller`, already known to be in `fs::SERVICE_CLIENTS`.
pub fn handle(index: usize, r: w::Request) -> u64 {
    if r.kind != w::GPU_FIRMWARE || r.path_len != 0 || r.length as usize > w::GPU_FIRMWARE_MAX {
        return w::reply(r.seq, w::DENIED, 0);
    }
    let Ok(view) = sex_pdx::memory_region_view(w::PROVIDER_SLOT_BASE + index as u64, 0, w::REGION_BYTES as u64, QUERY_VIEW | READ | WRITE) else {
        return w::reply(r.seq, w::IO, 0);
    };
    // SAFETY: Files' side of this client's own region, REGION_BYTES long.
    let region = unsafe { core::slice::from_raw_parts_mut(view.virtual_address as *mut u8, w::REGION_BYTES) };
    let data = &mut region[w::PATH_BYTES..w::PATH_BYTES + w::GPU_FIRMWARE_HEAD + w::GPU_FIRMWARE_MAX];
    let (head, out) = data.split_at_mut(w::GPU_FIRMWARE_HEAD);
    // Each wake reads from offset 0: open the file again then, so a pack replaced by
    // `firmware nvidia` is never read through the old cluster chain.
    if r.offset == 0 { unsafe { *core::ptr::addr_of_mut!(OPEN) = None; } }
    match read(r.offset, &mut out[..r.length as usize]) {
        Ok((size, n)) => {
            head.copy_from_slice(&size.to_le_bytes());
            if r.offset == 0 || r.offset + n as u64 >= size {
                sex_pdx::serial_record!("[files.gpu_firmware.read] offset={} bytes={} size={}", r.offset, n, size);
            }
            w::reply(r.seq, w::OK, n as u32)
        }
        Err(e) => {
            sex_pdx::serial_record!("[files.gpu_firmware.read] offset={} error={:?}", r.offset, e);
            w::reply(r.seq, if e == sex_disk::Error::NotFound { w::NOT_FOUND } else { w::IO }, 0)
        }
    }
}
