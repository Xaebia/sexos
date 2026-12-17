// SPDX-License-Identifier: GPL-3.0-only
//! Vegavis library surface exposing zero-copy RO-sealed PKU scene arenas and
//! content-addressed incremental CoW vector-document journaling.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod vector_arena;

pub use vector_arena::{
    blake3_hash, crc32_ieee, fnv1a_64, AppSceneHeader, ArenaError, CompactionStats,
    ContentDigest, CowSnapshot, CowVectorJournal, GpuCapHandle, JournalError, PkuKey,
    PkuSealDescriptor, RectI32, RecoveryReport, Rgba8, SceneOp, SceneOpKind, SceneReaderLease,
    VectorLayer, VectorLayerDescriptor, VectorNode, VectorNodeKind, VectorSceneArena,
    LAYER_FLAG_OPAQUE, LAYER_FLAG_RO_SEALED, LAYER_FLAG_TILE_BINNED, MAX_PKU_KEY, MAX_SCENE_BYTES,
    MIN_PKU_KEY, MIN_SCENE_BYTES, OP_FLAG_ANTIALIASED, OP_FLAG_OPAQUE, OP_FLAG_PREMULTIPLIED,
    SCENE_OP_SIZE, VECTOR_LAYER_MAGIC, VECTOR_LAYER_VERSION, VECTOR_TILE_SIZE,
};
