//! SexOS: compiled pipelines are kept in a file between starts of a program.
//!
//! Every pipeline made without a cache of its own goes through one `VkPipelineCache`. It starts
//! from the file that `WGPU_PIPELINE_FILE` names and is written back a few seconds after the last
//! new pipeline. The driver refuses data of another driver build by itself (the UUID in the
//! data's header), so an old file only means that everything is compiled once more.

extern crate std;

use alloc::{format, string::String, vec::Vec};
use ash::vk;
use std::{
    sync::{Mutex, MutexGuard},
    time::Duration,
};

struct Open {
    device: ash::Device,
    cache: vk::PipelineCache,
    path: String,
    /// How many pipelines were asked for, and the bytes in the file.
    asked: usize,
    in_file: usize,
}

static OPEN: Mutex<Option<Open>> = Mutex::new(None);

fn open() -> MutexGuard<'static, Option<Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The cache for a pipeline that brings none; null when no file is named.
pub(super) fn cache_for(device: &ash::Device) -> vk::PipelineCache {
    let mut open = open();
    if let Some(o) = open.as_mut() {
        if o.device.handle() != device.handle() {
            return vk::PipelineCache::null();
        }
        o.asked += 1;
        return o.cache;
    }
    let Ok(path) = std::env::var("WGPU_PIPELINE_FILE") else {
        return vk::PipelineCache::null();
    };
    let data = std::fs::read(&path).unwrap_or_default();
    let make = |data: &[u8]| {
        let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        // SAFETY: the device lives until `close`; the driver checks the data's header.
        unsafe { device.create_pipeline_cache(&info, None) }
    };
    let Ok(cache) = make(&data).or_else(|_| make(&[])) else {
        return vk::PipelineCache::null();
    };
    std::eprintln!("[pipelines] {} bytes from {path}", data.len());
    *open = Some(Open {
        device: device.clone(),
        cache,
        path,
        asked: 1,
        in_file: data.len(),
    });
    let _ = std::thread::Builder::new()
        .name("pipelines".into())
        .spawn(|| {
            let (mut seen, mut kept) = (0, 0);
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let mut open = self::open();
                let Some(o) = open.as_mut() else { return };
                // quiet for a while: write what is new
                if o.asked == seen && o.asked != kept {
                    kept = o.asked;
                    o.save();
                }
                seen = o.asked;
            }
        });
    cache
}

/// Before the device goes.
pub(super) fn close(device: &ash::Device) {
    let mut open = open();
    if open.as_ref().is_some_and(|o| o.device.handle() == device.handle()) {
        if let Some(o) = open.take() {
            // SAFETY: nothing else holds the cache once it is out of `OPEN`.
            unsafe { o.device.destroy_pipeline_cache(o.cache, None) };
        }
    }
}

impl Open {
    fn save(&mut self) {
        // SAFETY: the cache is alive while it is in `OPEN`, and the driver locks it itself.
        let data: Vec<u8> = match unsafe { self.device.get_pipeline_cache_data(self.cache) } {
            Ok(data) => data,
            Err(e) => {
                std::eprintln!("[pipelines] not kept: {e}");
                return;
            }
        };
        if data.len() == self.in_file {
            return;
        }
        // a half-written file must never get the real name
        let new = format!("{}.new", self.path);
        let written = std::path::Path::new(&self.path)
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&new, &data))
            .and_then(|()| std::fs::rename(&new, &self.path));
        match written {
            Ok(()) => {
                std::eprintln!("[pipelines] {} asked for, {} bytes kept", self.asked, data.len());
                self.in_file = data.len();
            }
            Err(e) => std::eprintln!("[pipelines] not kept: {e}"),
        }
    }
}
