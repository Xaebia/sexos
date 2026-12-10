//! Dirty-state tracking and incremental autosave coordination.

/// Tracks document edit generations and clean/autosaved watermarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyTracker {
    generation: u64,
    saved_generation: u64,
    autosaved_generation: u64,
    first_dirty_ms: Option<u64>,
    last_edit_ms: Option<u64>,
    last_autosave_ms: Option<u64>,
}

impl DirtyTracker {
    /// Create a clean tracker starting at generation 0.
    pub const fn new() -> Self {
        Self {
            generation: 0,
            saved_generation: 0,
            autosaved_generation: 0,
            first_dirty_ms: None,
            last_edit_ms: None,
            last_autosave_ms: None,
        }
    }

    /// Record a document mutation at monotonic timestamp `now_ms`.
    /// Returns the new generation number.
    pub fn mark_dirty(&mut self, now_ms: u64) -> u64 {
        self.generation = self.generation.saturating_add(1);
        if self.first_dirty_ms.is_none() {
            self.first_dirty_ms = Some(now_ms);
        }
        self.last_edit_ms = Some(now_ms);
        self.generation
    }

    /// Record an explicit user save of `generation` (typically `self.generation()`).
    pub fn mark_saved(&mut self, generation: u64) {
        self.saved_generation = generation;
        if generation >= self.autosaved_generation {
            self.autosaved_generation = generation;
        }
        if !self.is_dirty() {
            self.first_dirty_ms = None;
        }
    }

    /// Record a completed autosave of `generation` at `now_ms`.
    pub fn mark_autosaved(&mut self, generation: u64, now_ms: u64) {
        self.autosaved_generation = generation;
        self.last_autosave_ms = Some(now_ms);
        if self.autosaved_generation == self.generation {
            self.first_dirty_ms = None;
        }
    }

    /// Current edit generation.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Generation last explicitly saved by the user.
    #[inline]
    pub const fn saved_generation(&self) -> u64 {
        self.saved_generation
    }

    /// Generation last persisted by either explicit save or autosave.
    #[inline]
    pub const fn autosaved_generation(&self) -> u64 {
        self.autosaved_generation
    }

    /// `true` when unsaved edits exist relative to the last explicit save.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.generation != self.saved_generation
    }

    /// `true` when edits exist that have not yet been autosaved or saved.
    #[inline]
    pub const fn needs_autosave(&self) -> bool {
        self.generation != self.autosaved_generation
    }
}

impl Default for DirtyTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Timing policy for incremental autosave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutosavePolicy {
    /// Wait this many milliseconds after the last edit before autosaving.
    pub idle_debounce_ms: u64,
    /// Force an autosave once edits have been pending this long, even during
    /// continuous editing.
    pub max_dirty_age_ms: u64,
    /// Minimum milliseconds between consecutive autosave writes.
    pub min_interval_ms: u64,
    /// Master enable switch.
    pub enabled: bool,
}

impl Default for AutosavePolicy {
    fn default() -> Self {
        Self {
            idle_debounce_ms: 2_000,
            max_dirty_age_ms: 30_000,
            min_interval_ms: 5_000,
            enabled: true,
        }
    }
}

/// Action recommended by [`AutosaveCoordinator::poll`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutosaveAction {
    /// Nothing to save (clean or disabled).
    Idle,
    /// Pending edits exist; re-check after at most this many milliseconds.
    WaitMs(u64),
    /// Persist edits covering `(from_generation..=to_generation)`.
    SaveNow {
        from_generation: u64,
        to_generation: u64,
    },
}

/// Result of one [`AutosaveCoordinator::tick`] invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutosaveOutcome {
    /// No write was needed on this tick.
    Skipped,
    /// Backend persisted `generation` using `bytes_written` bytes.
    Saved {
        generation: u64,
        bytes_written: usize,
    },
}

/// Storage backend implemented by each document app for incremental autosave.
pub trait AutosaveBackend {
    type Error;

    /// Persist an incremental delta from `from_gen` to `to_gen`.
    /// Returns bytes written.
    fn write_incremental(&mut self, from_gen: u64, to_gen: u64) -> Result<usize, Self::Error>;

    /// Persist a full recovery checkpoint at `gen`.
    /// Returns bytes written.
    fn write_full_checkpoint(&mut self, gen: u64) -> Result<usize, Self::Error>;
}

/// Coordinates dirty-state tracking with debounced incremental autosaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutosaveCoordinator {
    tracker: DirtyTracker,
    policy: AutosavePolicy,
    consecutive_failures: u32,
}

impl AutosaveCoordinator {
    pub const fn new(policy: AutosavePolicy) -> Self {
        Self {
            tracker: DirtyTracker::new(),
            policy,
            consecutive_failures: 0,
        }
    }

    pub fn with_default_policy() -> Self {
        Self::new(AutosavePolicy::default())
    }

    #[inline]
    pub const fn tracker(&self) -> &DirtyTracker {
        &self.tracker
    }

    #[inline]
    pub const fn policy(&self) -> AutosavePolicy {
        self.policy
    }

    #[inline]
    pub fn set_policy(&mut self, policy: AutosavePolicy) {
        self.policy = policy;
    }

    #[inline]
    pub const fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    /// Notify coordinator that the document changed at `now_ms`.
    #[inline]
    pub fn on_edit(&mut self, now_ms: u64) -> u64 {
        self.tracker.mark_dirty(now_ms)
    }

    /// Notify coordinator that the user explicitly saved the current state.
    #[inline]
    pub fn on_manual_save(&mut self) {
        let gen = self.tracker.generation();
        self.tracker.mark_saved(gen);
        self.consecutive_failures = 0;
    }

    /// Evaluate whether an autosave should run at monotonic time `now_ms`.
    pub fn poll(&self, now_ms: u64) -> AutosaveAction {
        if !self.policy.enabled || !self.tracker.needs_autosave() {
            return AutosaveAction::Idle;
        }

        // Enforce minimum interval between consecutive autosaves.
        if let Some(last_save) = self.tracker.last_autosave_ms {
            let since_save = now_ms.saturating_sub(last_save);
            if since_save < self.policy.min_interval_ms {
                return AutosaveAction::WaitMs(self.policy.min_interval_ms - since_save);
            }
        }

        let idle_ms = self
            .tracker
            .last_edit_ms
            .map_or(0, |t| now_ms.saturating_sub(t));
        let dirty_age_ms = self
            .tracker
            .first_dirty_ms
            .map_or(0, |t| now_ms.saturating_sub(t));

        if idle_ms >= self.policy.idle_debounce_ms || dirty_age_ms >= self.policy.max_dirty_age_ms {
            return AutosaveAction::SaveNow {
                from_generation: self.tracker.autosaved_generation(),
                to_generation: self.tracker.generation(),
            };
        }

        let wait_idle = self.policy.idle_debounce_ms - idle_ms;
        let wait_max = self.policy.max_dirty_age_ms - dirty_age_ms;
        AutosaveAction::WaitMs(wait_idle.min(wait_max))
    }

    /// Poll and, if due, execute an incremental or full checkpoint write.
    pub fn tick<B: AutosaveBackend>(
        &mut self,
        now_ms: u64,
        backend: &mut B,
    ) -> Result<AutosaveOutcome, B::Error> {
        let AutosaveAction::SaveNow {
            from_generation,
            to_generation,
        } = self.poll(now_ms)
        else {
            return Ok(AutosaveOutcome::Skipped);
        };

        let result = if from_generation == 0 || self.consecutive_failures > 0 {
            backend.write_full_checkpoint(to_generation)
        } else {
            backend.write_incremental(from_generation, to_generation)
        };

        match result {
            Ok(bytes_written) => {
                self.tracker.mark_autosaved(to_generation, now_ms);
                self.consecutive_failures = 0;
                Ok(AutosaveOutcome::Saved {
                    generation: to_generation,
                    bytes_written,
                })
            }
            Err(err) => {
                self.consecutive_failures = self.consecutive_failures.saturating_add(1);
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        fail_next: bool,
        full_writes: u32,
        inc_writes: u32,
        last_range: Option<(u64, u64)>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                fail_next: false,
                full_writes: 0,
                inc_writes: 0,
                last_range: None,
            }
        }
    }

    impl AutosaveBackend for MockBackend {
        type Error = &'static str;

        fn write_incremental(&mut self, from_gen: u64, to_gen: u64) -> Result<usize, Self::Error> {
            if self.fail_next {
                self.fail_next = false;
                return Err("disk busy");
            }
            self.inc_writes += 1;
            self.last_range = Some((from_gen, to_gen));
            Ok(128)
        }

        fn write_full_checkpoint(&mut self, gen: u64) -> Result<usize, Self::Error> {
            if self.fail_next {
                self.fail_next = false;
                return Err("disk busy");
            }
            self.full_writes += 1;
            self.last_range = Some((0, gen));
            Ok(1024)
        }
    }

    #[test]
    fn debounce_and_incremental_progression() {
        let mut coord = AutosaveCoordinator::new(AutosavePolicy {
            idle_debounce_ms: 1_000,
            max_dirty_age_ms: 10_000,
            min_interval_ms: 2_000,
            enabled: true,
        });
        let mut backend = MockBackend::new();

        assert_eq!(coord.poll(0), AutosaveAction::Idle);

        coord.on_edit(100);
        assert_eq!(coord.poll(500), AutosaveAction::WaitMs(600));
        assert_eq!(coord.tick(500, &mut backend).unwrap(), AutosaveOutcome::Skipped);

        // After 1000ms idle, first autosave writes a full checkpoint (from_gen == 0).
        let out = coord.tick(1_100, &mut backend).unwrap();
        assert_eq!(
            out,
            AutosaveOutcome::Saved {
                generation: 1,
                bytes_written: 1024
            }
        );
        assert_eq!(backend.full_writes, 1);
        assert_eq!(backend.inc_writes, 0);
        assert!(coord.tracker().is_dirty());
        assert!(!coord.tracker().needs_autosave());

        // Second edit within min_interval waits for min_interval.
        coord.on_edit(1_500);
        assert_eq!(coord.poll(2_500), AutosaveAction::WaitMs(600));

        // Once min_interval elapses, writes incremental delta (1 -> 2).
        let out2 = coord.tick(3_100, &mut backend).unwrap();
        assert_eq!(
            out2,
            AutosaveOutcome::Saved {
                generation: 2,
                bytes_written: 128
            }
        );
        assert_eq!(backend.inc_writes, 1);
        assert_eq!(backend.last_range, Some((1, 2)));
    }

    #[test]
    fn max_dirty_age_forces_save_during_continuous_editing() {
        let mut coord = AutosaveCoordinator::new(AutosavePolicy {
            idle_debounce_ms: 2_000,
            max_dirty_age_ms: 5_000,
            min_interval_ms: 1_000,
            enabled: true,
        });
        coord.on_edit(1_000);
        coord.on_edit(2_500);
        coord.on_edit(4_000);
        coord.on_edit(5_500);
        // Only 500ms idle, but dirty_age is 5_000ms -> SaveNow!
        assert_eq!(
            coord.poll(6_000),
            AutosaveAction::SaveNow {
                from_generation: 0,
                to_generation: 4
            }
        );
    }

    #[test]
    fn failure_falls_back_to_full_checkpoint() {
        let mut coord = AutosaveCoordinator::new(AutosavePolicy {
            idle_debounce_ms: 100,
            max_dirty_age_ms: 1_000,
            min_interval_ms: 100,
            enabled: true,
        });
        let mut backend = MockBackend::new();

        coord.on_edit(0);
        coord.tick(200, &mut backend).unwrap();
        assert_eq!(backend.full_writes, 1);

        coord.on_edit(300);
        backend.fail_next = true;
        assert!(coord.tick(500, &mut backend).is_err());
        assert_eq!(coord.consecutive_failures(), 1);

        // Recovery tick uses full checkpoint after a failed incremental write.
        coord.tick(600, &mut backend).unwrap();
        assert_eq!(backend.full_writes, 2);
        assert_eq!(coord.consecutive_failures(), 0);
    }
}
