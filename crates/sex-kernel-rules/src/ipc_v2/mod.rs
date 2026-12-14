// SPDX-License-Identifier: GPL-3.0-only
//! IPC v2 objects: endpoints, inboxes, one-shot reply capabilities and notifications.
//! Pure state machines over task ids: they decide who runs next and what is
//! delivered, and leave the switch itself to the kernel's syscall layer.

pub mod endpoint;
pub mod inbox;
pub mod notification;
pub mod reply;

/// A task as these objects see it: the kernel passes its `*mut Task` address (tasks
/// are never freed, so a stale one is checked by incarnation, never dangling).
pub type TaskId = u64;
