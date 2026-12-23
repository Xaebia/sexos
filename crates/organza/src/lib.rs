// SPDX-License-Identifier: GPL-3.0-only
//! Organza: the desktop compositor on the GPU.
//!
//! Display describes a frame as a list of [`scene::Item`]s (fills and layers:
//! wallpaper, windows, SilkBar, cursor), back to front. Organza turns that list
//! into a command stream for the RTX 3070's 2D engine (class `0x902D`, the
//! Fermi "TWOD" engine every NVIDIA GPU since Fermi still carries), which the
//! GPU service runs on the caller's own channel through the NVK v3 ring.
//! [`cpu`] composes the same list on the CPU with the same rules: the
//! reference the x17 checks compare GPU pixels against, and the fallback
//! when there is no GPU.
//!
//! Pixels are 32-bit little-endian A8R8G8B8 words (Display's format), colour
//! premultiplied by alpha. Surfaces are pitch-linear in GPU virtual memory,
//! system memory (pinned) or VRAM alike.
//!
//! Method numbers come from NVIDIA's published class header
//! `open-gpu-doc/classes/twod/cl902d.h`; the GPFIFO method header shape is
//! the Volta+ host class (`clc56f.h`, `NVC56F_DMA_*`), the one `nvkpin`
//! already runs on the x17.
#![no_std]

pub mod cpu;
pub mod defer;
pub mod push;
pub mod scene;
pub mod twod;
pub mod wire;

pub use push::Push;
pub use scene::{Item, Layer};
pub use twod::{Format, Op, Rect, Surface, TwoD};
