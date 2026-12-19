// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The root table: constant buffer 0 of every Satin dispatch, laid out as Bobbin's
//! compiled shaders read it (`sex_bobbin::abi`).

use sex_bobbin::abi;

pub const WORDS: usize = abi::ROOT_SIZE as usize / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Binding,
    PushTooLarge,
    /// Storage buffers start on 16 bytes (minStorageBufferOffsetAlignment), which
    /// Bobbin's 16-byte loads rely on.
    Align,
}

pub struct Root(pub [u32; WORDS]);

impl Default for Root {
    fn default() -> Self {
        Root([0; WORDS])
    }
}

impl Root {
    pub fn set_groups(&mut self, g: [u32; 3]) {
        let o = abi::NUM_GROUPS as usize / 4;
        self.0[o..o + 3].copy_from_slice(&g);
    }

    /// `vkCmdBindDescriptorSets` for a storage buffer in set 0.
    pub fn set_buffer(&mut self, binding: u32, address: u64, bytes: u32) -> Result<(), Error> {
        if binding >= abi::MAX_BINDINGS {
            return Err(Error::Binding);
        }
        if address % 16 != 0 {
            return Err(Error::Align);
        }
        let o = (abi::BUFFERS as usize + 8 * binding as usize) / 4;
        self.0[o] = address as u32;
        self.0[o + 1] = (address >> 32) as u32;
        self.0[abi::BUFFER_SIZES as usize / 4 + binding as usize] = bytes;
        Ok(())
    }

    /// `vkCmdPushConstants`.
    pub fn set_push(&mut self, offset: u32, data: &[u32]) -> Result<(), Error> {
        if offset % 4 != 0 || offset as usize + data.len() * 4 > abi::PUSH_MAX as usize {
            return Err(Error::PushTooLarge);
        }
        let o = (abi::PUSH as usize + offset as usize) / 4;
        self.0[o..o + data.len()].copy_from_slice(data);
        Ok(())
    }

    pub fn set_viewport(&mut self, width: f32, height: f32, min_depth: f32, max_depth: f32) {
        let o = abi::VIEWPORT as usize / 4;
        self.0[o] = width.to_bits();
        self.0[o + 1] = height.to_bits();
        self.0[o + 2] = min_depth.to_bits();
        self.0[o + 3] = max_depth.to_bits();
    }

    pub fn set_draw_params(&mut self, base_vertex: u32, base_instance: u32, draw_id: u32) {
        self.0[abi::BASE_VERTEX as usize / 4] = base_vertex;
        self.0[abi::BASE_INSTANCE as usize / 4] = base_instance;
        self.0[abi::DRAW_ID as usize / 4] = draw_id;
    }

    pub fn set_ext_table(&mut self, address: u64) -> Result<(), Error> {
        if address % 16 != 0 {
            return Err(Error::Align);
        }
        let o = abi::EXT_PTR as usize / 4;
        self.0[o] = address as u32;
        self.0[o + 1] = (address >> 32) as u32;
        Ok(())
    }
}

/// Secondary root extension table pointed to by `abi::EXT_PTR` (`0x0a0`) in `Root`,
/// preserving Satin's fixed `0x280`-byte primary root CB0 while supplying multi-set
/// descriptor pointers and sampled/storage image descriptors.
pub const EXT_WORDS: usize = abi::ext::EXT_SIZE as usize / 4;

pub struct ExtRoot(pub [u32; EXT_WORDS]);

impl Default for ExtRoot {
    fn default() -> Self {
        ExtRoot([0; EXT_WORDS])
    }
}

impl ExtRoot {
    pub fn set_descriptor_set(&mut self, set: u32, address: u64) -> Result<(), Error> {
        if set == 0 || set > abi::ext::MAX_SETS {
            return Err(Error::Binding);
        }
        if address % 16 != 0 {
            return Err(Error::Align);
        }
        let o = (abi::ext::SETS as usize + 8 * (set as usize - 1)) / 4;
        self.0[o] = address as u32;
        self.0[o + 1] = (address >> 32) as u32;
        Ok(())
    }

    pub fn set_image(
        &mut self,
        slot: u32,
        address: u64,
        width: u16,
        height: u16,
        pitch: u32,
        format: u8,
    ) -> Result<(), Error> {
        if slot >= abi::ext::MAX_IMAGES {
            return Err(Error::Binding);
        }
        if address % 16 != 0 || pitch > 0x00ff_ffff {
            return Err(Error::Align);
        }
        let o = (abi::ext::IMAGES as usize + 16 * slot as usize) / 4;
        self.0[o] = address as u32;
        self.0[o + 1] = (address >> 32) as u32;
        self.0[o + 2] = (width as u32) | ((height as u32) << 16);
        self.0[o + 3] = (pitch & 0x00ff_ffff) | ((format as u32) << 24);
        Ok(())
    }
}
