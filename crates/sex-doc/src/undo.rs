//! Bounded command-pattern undo/redo stack with cold-history trimming and
//! memory accounting.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::mem::size_of_val;

/// Reversible editing command executed against a document `Target`.
pub trait Command {
    /// Document or model mutated by this command.
    type Target;
    /// Error returned when applying or reverting fails.
    type Error;

    /// Apply (or re-apply on redo) this command to `target`.
    fn apply(&mut self, target: &mut Self::Target) -> Result<(), Self::Error>;

    /// Revert this command on `target`, restoring the prior state.
    fn revert(&mut self, target: &mut Self::Target) -> Result<(), Self::Error>;

    /// Short human-readable label for Edit menu items (e.g. `"Insert Text"`).
    fn label(&self) -> &str {
        ""
    }

    /// Approximate heap + inline memory footprint in bytes for budget enforcement.
    fn approx_bytes(&self) -> usize {
        size_of_val(self)
    }

    /// Optionally coalesce `newer` into `self` (e.g., consecutive keystrokes).
    ///
    /// Returns `true` if `newer` was absorbed and should not be pushed as a
    /// separate undo entry.
    fn try_merge(&mut self, _newer: &Self) -> bool {
        false
    }
}

/// Capacity and memory limits for an [`UndoStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UndoLimits {
    /// Maximum number of entries retained on the undo stack.
    pub max_entries: usize,
    /// Maximum aggregate `approx_bytes()` retained across undo + redo stacks.
    pub max_bytes: usize,
    /// Minimum number of recent undo entries preserved during explicit
    /// [`UndoStack::trim_cold`] calls (unless `target_bytes == 0`).
    pub cold_retain_entries: usize,
}

impl Default for UndoLimits {
    fn default() -> Self {
        Self {
            max_entries: 512,
            max_bytes: 16 * 1024 * 1024,
            cold_retain_entries: 64,
        }
    }
}

/// Summary of entries evicted during budget enforcement or cold-history trim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrimStats {
    pub dropped_entries: usize,
    pub freed_bytes: usize,
}

struct Entry<C> {
    cmd: C,
    bytes: usize,
    /// Document revision immediately *after* this command was applied.
    revision_after: u64,
}

/// Bounded command-pattern undo/redo history with clean-point tracking and
/// byte-budgeted cold-history eviction.
pub struct UndoStack<C> {
    undo: VecDeque<Entry<C>>,
    redo: Vec<Entry<C>>,
    limits: UndoLimits,
    undo_bytes: usize,
    redo_bytes: usize,
    /// Current document revision (0 at initial empty state).
    revision: u64,
    /// Next unique revision number to allocate on a fresh edit.
    next_revision: u64,
    /// Revision corresponding to the last explicit save, if still reachable.
    saved_revision: Option<u64>,
}

impl<C: Command> UndoStack<C> {
    /// Create a new undo stack with explicit limits.
    pub fn new(limits: UndoLimits) -> Self {
        Self {
            undo: VecDeque::new(),
            redo: Vec::new(),
            limits,
            undo_bytes: 0,
            redo_bytes: 0,
            revision: 0,
            next_revision: 1,
            saved_revision: Some(0),
        }
    }

    /// Create a new undo stack with [`UndoLimits::default()`].
    pub fn with_default_limits() -> Self {
        Self::new(UndoLimits::default())
    }

    /// Active limits.
    #[inline]
    pub fn limits(&self) -> UndoLimits {
        self.limits
    }

    /// Update limits and immediately enforce them on the undo stack.
    pub fn set_limits(&mut self, limits: UndoLimits) -> TrimStats {
        self.limits = limits;
        self.enforce_limits()
    }

    /// Apply `cmd` to `target` and record it on the undo stack on success.
    ///
    /// If `cmd.apply(target)` returns `Err`, the stack is left untouched.
    pub fn execute(
        &mut self,
        mut cmd: C,
        target: &mut C::Target,
    ) -> Result<TrimStats, C::Error> {
        cmd.apply(target)?;
        Ok(self.push_applied(cmd))
    }

    /// Record a command that has already been applied to the document.
    pub fn push_applied(&mut self, cmd: C) -> TrimStats {
        // Branching history discards redo entries; if the saved revision lived
        // strictly on the discarded redo branch, it is no longer reachable.
        if !self.redo.is_empty() {
            if let Some(saved) = self.saved_revision {
                if self.redo.iter().any(|e| e.revision_after == saved) {
                    self.saved_revision = None;
                }
            }
            self.redo.clear();
            self.redo_bytes = 0;
        }

        // Attempt to coalesce with the top undo entry unless we are sitting on
        // the saved clean point (coalescing across a save point would make it
        // impossible to undo back to the exact saved state).
        let at_saved_point = self.saved_revision == Some(self.revision);
        if !at_saved_point {
            let merged = if let Some(top) = self.undo.back_mut() {
                if top.cmd.try_merge(&cmd) {
                    let new_bytes = top.cmd.approx_bytes();
                    self.undo_bytes = self.undo_bytes.saturating_sub(top.bytes) + new_bytes;
                    top.bytes = new_bytes;
                    let rev = self.next_revision;
                    self.next_revision = self.next_revision.saturating_add(1);
                    top.revision_after = rev;
                    self.revision = rev;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if merged {
                return self.enforce_limits();
            }
        }

        let bytes = cmd.approx_bytes();
        let rev = self.alloc_revision();
        self.revision = rev;
        self.undo.push_back(Entry {
            cmd,
            bytes,
            revision_after: rev,
        });
        self.undo_bytes = self.undo_bytes.saturating_add(bytes);
        self.enforce_limits()
    }

    /// Revert the most recent command and move it to the redo stack.
    ///
    /// Returns `Ok(true)` if a command was undone, `Ok(false)` if the undo
    /// stack was empty. On `Err`, the command remains on the undo stack.
    pub fn undo(&mut self, target: &mut C::Target) -> Result<bool, C::Error> {
        let Some(mut entry) = self.undo.pop_back() else {
            return Ok(false);
        };
        if let Err(err) = entry.cmd.revert(target) {
            self.undo.push_back(entry);
            return Err(err);
        }
        self.undo_bytes = self.undo_bytes.saturating_sub(entry.bytes);
        self.redo_bytes = self.redo_bytes.saturating_add(entry.bytes);
        self.redo.push(entry);
        self.revision = self.undo.back().map_or(0, |e| e.revision_after);
        Ok(true)
    }

    /// Re-apply the most recently undone command and move it back to undo.
    ///
    /// Returns `Ok(true)` if a command was redone, `Ok(false)` if the redo
    /// stack was empty. On `Err`, the command remains on the redo stack.
    pub fn redo(&mut self, target: &mut C::Target) -> Result<bool, C::Error> {
        let Some(mut entry) = self.redo.pop() else {
            return Ok(false);
        };
        if let Err(err) = entry.cmd.apply(target) {
            self.redo.push(entry);
            return Err(err);
        }
        self.redo_bytes = self.redo_bytes.saturating_sub(entry.bytes);
        self.undo_bytes = self.undo_bytes.saturating_add(entry.bytes);
        self.revision = entry.revision_after;
        self.undo.push_back(entry);
        Ok(true)
    }

    /// Explicitly trim oldest (cold) undo entries until `total_bytes() <= target_bytes`,
    /// preserving at least `limits.cold_retain_entries` unless `target_bytes == 0`.
    pub fn trim_cold(&mut self, target_bytes: usize) -> TrimStats {
        let min_keep = if target_bytes == 0 {
            0
        } else {
            self.limits.cold_retain_entries
        };
        let mut stats = TrimStats::default();
        while self.total_bytes() > target_bytes && self.undo.len() > min_keep {
            let Some(oldest) = self.undo.pop_front() else {
                break;
            };
            self.undo_bytes = self.undo_bytes.saturating_sub(oldest.bytes);
            if self.saved_revision == Some(oldest.revision_after)
                || (self.saved_revision == Some(0) && oldest.revision_after > 0)
            {
                // Saved state was at or before the evicted cold entry.
                if self.revision != 0 {
                    self.saved_revision = None;
                }
            }
            stats.dropped_entries += 1;
            stats.freed_bytes = stats.freed_bytes.saturating_add(oldest.bytes);
        }
        stats
    }

    /// Mark the current document revision as cleanly saved.
    #[inline]
    pub fn mark_saved(&mut self) {
        self.saved_revision = Some(self.revision);
    }

    /// Returns `true` if the document differs from the last saved revision.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.saved_revision != Some(self.revision)
    }

    /// Current document revision identifier.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    /// Human-readable label of the next command to undo, if any.
    #[inline]
    pub fn undo_label(&self) -> Option<&str> {
        self.undo.back().map(|e| e.cmd.label())
    }

    /// Human-readable label of the next command to redo, if any.
    #[inline]
    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|e| e.cmd.label())
    }

    /// Accounted memory in bytes across the undo stack.
    #[inline]
    pub fn undo_bytes(&self) -> usize {
        self.undo_bytes
    }

    /// Accounted memory in bytes across the redo stack.
    #[inline]
    pub fn redo_bytes(&self) -> usize {
        self.redo_bytes
    }

    /// Total accounted memory in bytes across undo + redo stacks.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.undo_bytes.saturating_add(self.redo_bytes)
    }

    /// Clear all undo and redo history. Preserves dirty state if dirty.
    pub fn clear(&mut self) {
        let was_dirty = self.is_dirty();
        self.undo.clear();
        self.redo.clear();
        self.undo_bytes = 0;
        self.redo_bytes = 0;
        if was_dirty {
            self.saved_revision = None;
        }
    }

    fn alloc_revision(&mut self) -> u64 {
        let r = self.next_revision;
        self.next_revision = self.next_revision.saturating_add(1);
        r
    }

    fn enforce_limits(&mut self) -> TrimStats {
        let mut stats = TrimStats::default();
        while self.undo.len() > self.limits.max_entries
            || (self.total_bytes() > self.limits.max_bytes && self.undo.len() > 1)
        {
            let Some(oldest) = self.undo.pop_front() else {
                break;
            };
            self.undo_bytes = self.undo_bytes.saturating_sub(oldest.bytes);
            if self.saved_revision == Some(oldest.revision_after)
                || self.saved_revision == Some(0)
            {
                self.saved_revision = None;
            }
            stats.dropped_entries += 1;
            stats.freed_bytes = stats.freed_bytes.saturating_add(oldest.bytes);
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    #[derive(Debug, Clone)]
    struct AppendText {
        text: String,
        mergeable: bool,
    }

    impl AppendText {
        fn new(s: &str, mergeable: bool) -> Self {
            Self {
                text: String::from(s),
                mergeable,
            }
        }
    }

    impl Command for AppendText {
        type Target = String;
        type Error = &'static str;

        fn apply(&mut self, target: &mut String) -> Result<(), &'static str> {
            if self.text == "FAIL" {
                return Err("forced apply failure");
            }
            target.push_str(&self.text);
            Ok(())
        }

        fn revert(&mut self, target: &mut String) -> Result<(), &'static str> {
            if !target.ends_with(&self.text) {
                return Err("buffer mismatch");
            }
            let new_len = target.len() - self.text.len();
            target.truncate(new_len);
            Ok(())
        }

        fn label(&self) -> &str {
            "Insert Text"
        }

        fn approx_bytes(&self) -> usize {
            core::mem::size_of::<Self>() + self.text.len()
        }

        fn try_merge(&mut self, newer: &Self) -> bool {
            if self.mergeable && newer.mergeable {
                self.text.push_str(&newer.text);
                true
            } else {
                false
            }
        }
    }

    #[test]
    fn execute_undo_redo_and_clean_point() {
        let mut doc = String::new();
        let mut stack = UndoStack::with_default_limits();
        assert!(!stack.is_dirty());
        assert!(!stack.can_undo());

        stack.execute(AppendText::new("hello", false), &mut doc).unwrap();
        assert_eq!(doc, "hello");
        assert!(stack.is_dirty());
        assert_eq!(stack.undo_label(), Some("Insert Text"));

        stack.mark_saved();
        assert!(!stack.is_dirty());

        stack.execute(AppendText::new(" world", false), &mut doc).unwrap();
        assert_eq!(doc, "hello world");
        assert!(stack.is_dirty());

        // Undo back to saved point clears dirty flag.
        assert!(stack.undo(&mut doc).unwrap());
        assert_eq!(doc, "hello");
        assert!(!stack.is_dirty());
        assert_eq!(stack.redo_label(), Some("Insert Text"));

        // Redo restores dirty flag.
        assert!(stack.redo(&mut doc).unwrap());
        assert_eq!(doc, "hello world");
        assert!(stack.is_dirty());
    }

    #[test]
    fn coalescing_respects_save_boundary() {
        let mut doc = String::new();
        let mut stack = UndoStack::with_default_limits();

        stack.execute(AppendText::new("a", true), &mut doc).unwrap();
        stack.execute(AppendText::new("b", true), &mut doc).unwrap();
        assert_eq!(doc, "ab");
        assert_eq!(stack.undo_len(), 1);

        stack.mark_saved();
        // Next mergeable edit must NOT merge across the save point.
        stack.execute(AppendText::new("c", true), &mut doc).unwrap();
        assert_eq!(doc, "abc");
        assert_eq!(stack.undo_len(), 2);

        stack.undo(&mut doc).unwrap();
        assert_eq!(doc, "ab");
        assert!(!stack.is_dirty());
    }

    #[test]
    fn failed_apply_does_not_corrupt_stack() {
        let mut doc = String::from("ok");
        let mut stack = UndoStack::with_default_limits();
        let err = stack.execute(AppendText::new("FAIL", false), &mut doc);
        assert!(err.is_err());
        assert_eq!(doc, "ok");
        assert_eq!(stack.undo_len(), 0);
        assert!(!stack.is_dirty());
    }

    #[test]
    fn bounded_entries_and_cold_history_trimming() {
        let mut doc = String::new();
        let limits = UndoLimits {
            max_entries: 4,
            max_bytes: 1024,
            cold_retain_entries: 2,
        };
        let mut stack = UndoStack::new(limits);

        for _ in 0..6 {
            stack
                .execute(AppendText::new("0123456789", false), &mut doc)
                .unwrap();
        }
        assert_eq!(stack.undo_len(), 4);
        let bytes_before = stack.total_bytes();
        assert!(bytes_before > 0);

        // Trim cold history to 1 byte — must keep cold_retain_entries (2).
        let stats = stack.trim_cold(1);
        assert_eq!(stats.dropped_entries, 2);
        assert!(stats.freed_bytes > 0);
        assert_eq!(stack.undo_len(), 2);
        assert_eq!(stack.total_bytes(), bytes_before - stats.freed_bytes);

        // Trim to 0 bytes — drops everything.
        let stats2 = stack.trim_cold(0);
        assert_eq!(stats2.dropped_entries, 2);
        assert_eq!(stack.undo_len(), 0);
        assert_eq!(stack.total_bytes(), 0);
    }

    #[test]
    fn byte_budget_evicts_oldest_entries() {
        let mut doc = String::new();
        let entry_size = AppendText::new("abcdefghij", false).approx_bytes();
        let limits = UndoLimits {
            max_entries: 100,
            max_bytes: entry_size * 2 + 1,
            cold_retain_entries: 1,
        };
        let mut stack = UndoStack::new(limits);

        for _ in 0..5 {
            stack
                .execute(AppendText::new("abcdefghij", false), &mut doc)
                .unwrap();
        }
        assert_eq!(stack.undo_len(), 2);
        assert!(stack.total_bytes() <= limits.max_bytes);
    }
}
