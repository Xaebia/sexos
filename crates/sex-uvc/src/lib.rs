// SPDX-License-Identifier: GPL-3.0-only
//! USB Video Class (UVC 1.1 / 1.5) Protocol, Frame Engine & Fixture.
//!
//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]`.
//! Provides descriptor parsing, probe/commit negotiation, packet stream
//! reassembly, and integer BT.601/BT.709 color decoding (YUY2/NV12/MJPEG).
//!
//! Supported hardware USB Video Class (`bInterfaceClass = 0x0E`) webcams & provenance:
//! - Standard USB Video Class 1.0/1.1/1.5 integrated & external cameras (e.g. Chicony/SunplusIT `0x04f2`,
//!   Sonix `0x0c45` including Alienware x17 R1 integrated webcam `0x0c45:0x6d18`, Logitech `0x046d`,
//!   Quanta `0x0408`, AzureWave/ASUS `0x13d3`, Acer/Lenovo `0x5986`, and QEMU synthetic webcam `0x1d6b:0x0002`).
//! - Studied Linux `drivers/media/usb/uvc/` (`uvcvideo`: `uvc_driver.c` VC/VS descriptor parsing,
//!   `uvc_v4l2.c` Probe/Commit negotiation, and `uvc_video.c` payload header `FID`/`EOF`/`ERR` reassembly).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod control;
pub mod descriptors;
pub mod fixture;
pub mod isp_3a;
pub mod photobooth;
pub mod pixel;
pub mod stream;
pub mod uvc15_pipeline;
pub mod virtual_cam;

pub use control::VideoProbeCommitControl;
pub use descriptors::{parse_descriptors, FormatDescriptor, FormatKind, FrameDescriptor, UvcDeviceDescriptors};
pub use fixture::{SyntheticUvcDevice, WireMessage};
pub use isp_3a::{
    ExposureAdvice, Isp3aConfig, Isp3aController, IspError, IspFrameReport, PrivacyShutterMode,
    WhiteBalanceGains,
};
pub use photobooth::{apply_filter, compose_burst_contact_sheet, render_effects_grid, Filter};
pub use pixel::{decode_frame, nv12_to_argb, yuy2_to_argb};
pub use stream::{CompleteFrame, UvcPayloadHeader, UvcStreamAssembler};
pub use uvc15_pipeline::{
    nv12_to_rgba8, yuv_to_rgba8, yuy2_to_rgba8, AssembledFrame, AssemblerStats, ColorMatrix,
    UvcFrameAssembler, UvcPacketHeader, UvcPipelineError, UvcPixelFormat, UvcScr,
};
pub use virtual_cam::{
    rgba_to_argb, rgba_to_nv12, rgba_to_yuy2, VirtualCamError, VirtualCamFormat, VirtualCamHeader,
    VirtualCamRing, VirtualCamSource, VIRTUAL_CAM_NAME,
};
