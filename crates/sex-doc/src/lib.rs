//! Uniform `no_std + alloc` document primitives shared by SexOS office and
//! creative applications.
//!
//! Provides three small, dependency-free building blocks that apps otherwise
//! re-implement inconsistently:
//! - [`undo`]: bounded command-pattern [`UndoStack`] with cold-history trimming,
//!   command coalescing, clean-point tracking, and byte-level memory accounting.
//! - [`autosave`]: [`DirtyTracker`], [`AutosavePolicy`], [`AutosaveBackend`],
//!   and [`AutosaveCoordinator`] for debounced incremental autosaves.
//! - [`meta`]: common [`DocumentMetadata`], [`DocumentKind`], [`ExportFormat`],
//!   and validated [`ExportTarget`] descriptors.

#![no_std]

extern crate alloc;

pub mod autosave;
pub mod meta;
pub mod undo;

pub use autosave::{
    AutosaveAction, AutosaveBackend, AutosaveCoordinator, AutosaveOutcome, AutosavePolicy,
    DirtyTracker,
};
pub use meta::{
    ColorSpace, DocumentKind, DocumentMetadata, ExportFormat, ExportTarget, ExportValidationError,
};
pub use undo::{Command, TrimStats, UndoLimits, UndoStack};
