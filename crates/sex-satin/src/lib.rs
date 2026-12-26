// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Satin: SexOS's Vulkan compute driver for NVIDIA Ampere (the RTX 3070 Laptop, GA104).
//!
//! It runs as a library inside the program that uses Vulkan, like Mesa's NVK: the
//! program owns its channel's GPFIFO, push buffers and memory through capabilities
//! that the `sexgpu-nv` service hands out after GSP-RM has made the channel. Shaders
//! are compiled by Bobbin (`crates/sex-bobbin`).
//!
//! This crate is the hardware half that does not need a running GPU: QMD launch
//! descriptors, push-buffer encoding, the GPFIFO ring and fences, memory heaps and the
//! root table. Plan: `docs/SATIN_VULKAN_COMPUTE_PLAN_2026_11_29.md`.
#![no_std]

extern crate alloc;

pub mod device;

pub mod dispatch;
pub mod draw;
pub mod draw_check;
pub mod heap;
pub mod image;
pub mod image_check;
pub mod live;
pub mod push;
pub mod qmd;
pub mod radeon;
pub mod rays;
pub mod cores_check;
pub mod place_check;
pub mod rays_check;
pub mod render;
pub mod request_check;
pub mod requests;
pub mod ring;
pub mod root;
pub mod shared_check;
pub mod submission;
pub mod texture_check;
pub mod texels;
pub mod tiled;
pub mod tune;
