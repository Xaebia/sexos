// SPDX-License-Identifier: GPL-3.0-only
//! UVC Payload Stream Reassembler.
//!
//! Reassembles incoming USB bulk/isoc packets into complete video frames.
//! Strictly bounds-checked, enforces a hard quota on maximum frame size,
//! handles UVC 1.1/1.5 payload headers (FID toggle, EOF, PTS, SCR, ERR drop).

use alloc::collections::VecDeque;
use alloc::vec::Vec;

const MAX_READY_FRAMES: usize = 8;

pub const HEADER_INFO_FID: u8 = 0x01; // Frame ID
pub const HEADER_INFO_EOF: u8 = 0x02; // End of Frame
pub const HEADER_INFO_PTS: u8 = 0x04; // Presentation Time Stamp
pub const HEADER_INFO_SCR: u8 = 0x08; // Source Clock Reference
pub const HEADER_INFO_RES: u8 = 0x10; // Reserved
pub const HEADER_INFO_STI: u8 = 0x20; // Still Image
pub const HEADER_INFO_ERR: u8 = 0x40; // Error bit
pub const HEADER_INFO_EOH: u8 = 0x80; // End of Header

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    PacketTooShort,
    HeaderLengthInvalid,
    FrameTooLarge,
    CorruptFrame,
    OutOfMemory,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UvcPayloadHeader {
    pub length: u8,
    pub info: u8,
    pub fid: bool,
    pub eof: bool,
    pub pts: Option<u32>,
    pub scr_time: Option<u32>,
    pub scr_sof: Option<u16>,
    pub still_image: bool,
    pub error: bool,
}

impl UvcPayloadHeader {
    #[inline]
    pub fn parse(packet: &[u8]) -> Result<Self, StreamError> {
        if packet.len() < 2 {
            return Err(StreamError::PacketTooShort);
        }
        let length = packet[0];
        if (length as usize) < 2 || (length as usize) > packet.len() {
            return Err(StreamError::HeaderLengthInvalid);
        }
        let info = packet[1];
        let fid = (info & HEADER_INFO_FID) != 0;
        let eof = (info & HEADER_INFO_EOF) != 0;
        let has_pts = (info & HEADER_INFO_PTS) != 0;
        let has_scr = (info & HEADER_INFO_SCR) != 0;
        let still_image = (info & HEADER_INFO_STI) != 0;
        let error = (info & HEADER_INFO_ERR) != 0;

        let mut offset = 2;
        let pts = if has_pts {
            if offset + 4 > length as usize {
                return Err(StreamError::HeaderLengthInvalid);
            }
            let val = u32::from_le_bytes([
                packet[offset],
                packet[offset + 1],
                packet[offset + 2],
                packet[offset + 3],
            ]);
            offset += 4;
            Some(val)
        } else {
            None
        };

        let (scr_time, scr_sof) = if has_scr {
            if offset + 6 > length as usize {
                return Err(StreamError::HeaderLengthInvalid);
            }
            let time = u32::from_le_bytes([
                packet[offset],
                packet[offset + 1],
                packet[offset + 2],
                packet[offset + 3],
            ]);
            let sof = u16::from_le_bytes([packet[offset + 4], packet[offset + 5]]);
            (Some(time), Some(sof))
        } else {
            (None, None)
        };

        Ok(Self {
            length,
            info,
            fid,
            eof,
            pts,
            scr_time,
            scr_sof,
            still_image,
            error,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompleteFrame {
    pub data: Vec<u8>,
    pub pts: Option<u32>,
    pub fid: bool,
    pub still_image: bool,
}

pub struct UvcStreamAssembler {
    max_frame_bytes: usize,
    accumulating: Vec<u8>,
    spare_buffer: Option<Vec<u8>>,
    last_frame_len: usize,
    current_fid: Option<bool>,
    current_pts: Option<u32>,
    current_still: bool,
    corrupted_current: bool,
    ready: VecDeque<CompleteFrame>,

    // Statistics
    pub frames_received: u64,
    pub frames_corrupted: u64,
    pub packets_received: u64,
    pub bytes_received: u64,
}

impl UvcStreamAssembler {
    pub fn new(max_frame_bytes: usize) -> Self {
        Self {
            max_frame_bytes,
            accumulating: Vec::new(),
            spare_buffer: None,
            last_frame_len: 0,
            current_fid: None,
            current_pts: None,
            current_still: false,
            corrupted_current: false,
            ready: VecDeque::new(),
            frames_received: 0,
            frames_corrupted: 0,
            packets_received: 0,
            bytes_received: 0,
        }
    }

    /// Returns a previously completed frame's byte buffer for zero-allocation reuse on the next frame.
    pub fn recycle_buffer(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        if buf.capacity() > 0 && buf.capacity() <= self.max_frame_bytes.saturating_mul(2) {
            if self.accumulating.is_empty() && self.accumulating.capacity() < buf.capacity() {
                self.accumulating = buf;
            } else {
                self.spare_buffer = Some(buf);
            }
        }
    }

    pub fn reset(&mut self) {
        self.reset_current_frame();
        self.ready.clear();
    }

    fn reset_current_frame(&mut self) {
        self.accumulating.clear();
        self.current_fid = None;
        self.current_pts = None;
        self.current_still = false;
        self.corrupted_current = false;
    }

    fn push_ready(&mut self, frame: CompleteFrame) {
        if self.ready.len() >= MAX_READY_FRAMES {
            self.ready.pop_front();
        }
        self.ready.push_back(frame);
    }

    /// Pops any additional completed frame queued when a single packet both
    /// closes the previous frame via `FID` toggle and finishes a new one via `EOF`.
    pub fn pop_frame(&mut self) -> Option<CompleteFrame> {
        self.ready.pop_front()
    }

    /// Feeds one raw UVC packet (starting with the UVC payload header).
    /// Returns `Ok(Some(CompleteFrame))` when a frame is completely reassembled.
    pub fn push_packet(&mut self, packet: &[u8]) -> Result<Option<CompleteFrame>, StreamError> {
        self.packets_received = self.packets_received.wrapping_add(1);
        self.bytes_received = self.bytes_received.wrapping_add(packet.len() as u64);

        let header = UvcPayloadHeader::parse(packet)?;
        let payload = &packet[header.length as usize..];

        // Detect FID toggle before inspecting ERR so a clean prior frame is
        // finalized and frame metadata never leaks across FID boundaries.
        let fid_toggled = match self.current_fid {
            Some(cur) => cur != header.fid,
            None => false,
        };

        if fid_toggled {
            if !self.corrupted_current && !self.accumulating.is_empty() {
                self.frames_received = self.frames_received.wrapping_add(1);
                self.last_frame_len = self.accumulating.len();
                let next_buf = self.spare_buffer.take().unwrap_or_default();
                let frame = CompleteFrame {
                    data: core::mem::replace(&mut self.accumulating, next_buf),
                    pts: self.current_pts,
                    fid: self.current_fid.unwrap_or(!header.fid),
                    still_image: self.current_still,
                };
                self.push_ready(frame);
            } else {
                self.accumulating.clear();
            }
            self.corrupted_current = false;
            self.current_pts = None;
            self.current_still = false;
            self.current_fid = Some(header.fid);
        } else if self.current_fid.is_none() {
            self.current_fid = Some(header.fid);
        }

        // If the hardware marked this packet as having an error, taint and drop
        // the entire current frame (preserving `current_fid` unless EOF is set so
        // trailing packets of the same FID are also discarded cleanly).
        if header.error {
            if !self.corrupted_current {
                self.frames_corrupted = self.frames_corrupted.wrapping_add(1);
            }
            self.accumulating.clear();
            if header.eof {
                self.reset_current_frame();
            } else {
                self.corrupted_current = true;
            }
            return Err(StreamError::CorruptFrame);
        }

        // Drop trailing packets belonging to an already-tainted frame.
        if self.corrupted_current {
            if header.eof {
                self.reset_current_frame();
            }
            return Ok(self.ready.pop_front());
        }

        if header.pts.is_some() {
            self.current_pts = header.pts;
        }
        if header.still_image {
            self.current_still = true;
        }

        if !payload.is_empty() {
            let new_len = self
                .accumulating
                .len()
                .checked_add(payload.len())
                .ok_or(StreamError::FrameTooLarge)?;
            if new_len > self.max_frame_bytes {
                self.frames_corrupted = self.frames_corrupted.wrapping_add(1);
                self.accumulating.clear();
                if header.eof {
                    self.reset_current_frame();
                } else {
                    self.corrupted_current = true;
                }
                return Err(StreamError::FrameTooLarge);
            }
            if self.accumulating.capacity() - self.accumulating.len() < payload.len() {
                if self.accumulating.is_empty()
                    && self.accumulating.capacity() == 0
                    && self.last_frame_len > payload.len()
                {
                    let hint = self.last_frame_len.min(self.max_frame_bytes);
                    if self.accumulating.try_reserve_exact(hint).is_err()
                        && self.accumulating.try_reserve(payload.len()).is_err()
                    {
                        self.frames_corrupted = self.frames_corrupted.wrapping_add(1);
                        self.accumulating.clear();
                        if header.eof {
                            self.reset_current_frame();
                        } else {
                            self.corrupted_current = true;
                        }
                        return Err(StreamError::OutOfMemory);
                    }
                } else if self.accumulating.try_reserve(payload.len()).is_err() {
                    self.frames_corrupted = self.frames_corrupted.wrapping_add(1);
                    self.accumulating.clear();
                    if header.eof {
                        self.reset_current_frame();
                    } else {
                        self.corrupted_current = true;
                    }
                    return Err(StreamError::OutOfMemory);
                }
            }
            self.accumulating.extend_from_slice(payload);
        }

        if header.eof {
            if !self.accumulating.is_empty() {
                self.frames_received = self.frames_received.wrapping_add(1);
                self.last_frame_len = self.accumulating.len();
                let next_buf = self.spare_buffer.take().unwrap_or_default();
                let frame = CompleteFrame {
                    data: core::mem::replace(&mut self.accumulating, next_buf),
                    pts: self.current_pts,
                    fid: header.fid,
                    still_image: self.current_still,
                };
                self.reset_current_frame();
                if self.ready.is_empty() {
                    return Ok(Some(frame));
                }
                self.push_ready(frame);
                return Ok(self.ready.pop_front());
            }
            self.reset_current_frame();
        }

        if self.ready.is_empty() {
            Ok(None)
        } else {
            Ok(self.ready.pop_front())
        }
    }
}
