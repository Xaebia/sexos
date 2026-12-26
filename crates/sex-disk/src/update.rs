// SPDX-License-Identifier: GPL-3.0-only
//! Signed updates into the system slot that is not running, with an automatic
//! pre-Files early-boot attempt counter and post-Files trial gate before the new
//! system becomes the default.
//!
//! A release carries the boot image (or a Patchwork [`DeltaChunkPlan`] against the
//! active slot), a signed index (`version`, `security_epoch`, `bytes`, `sha256`, optional
//! `sha384`/`blake3`, optional `threshold`/`delta_plan_sha256`/`nvgsp_sha256`/`programs_sha256`),
//! and asymmetric signatures (`Ed25519 + ML-DSA-87` with optional `SLH-DSA` offline root
//! delegation and M-of-N quorum, or transitional `Ed25519`).
//!
//! The boot menu carries the slot state in a comment line, rewritten in place:
//!
//! ```text
//! # sexos-state version=7 candidate=8 current=b trial=pending prev=3 attempts=2
//! DEFAULT_ENTRY=1
//! ```
//!
//! `current` is the slot whose entries come first; `prev` is the number of the entry that
//! starts the other slot. After an update the new slot is current with `trial=pending` and
//! `attempts=2` (`DEFAULT_EARLY_ATTEMPTS`), so the next start runs it.
//! - **Pre-Files early boot (`tick_early_boot`)**: NOT WIRED into `sexdrive` yet. That
//!   driver has no heap (its allocator returns null and its panic spins), and this tick's
//!   GPT and menu reads allocate, so wiring it hung the driver on the x17 (v517). Once it
//!   runs alloc-free (or with an arena), early boot decrements `attempts` on disk (`2 -> 1`, then `1 -> 0`). Once
//!   `attempts == 0` while still `trial=pending`, `DEFAULT_ENTRY` immediately reverts to
//!   `prev` so a crash before `sexfiles` starts (e.g. 2 failed early boots) automatically
//!   boots `"SexOS previous system"` on the next restart without manual menu intervention.
//! - **Files startup (`on_start`)**: once `sexfiles` starts in `current`, it marks
//!   `trial=started`, clears `attempts=0`, and sets `DEFAULT_ENTRY=prev` while awaiting
//!   desktop health.
//! - **Desktop / Tether health (`on_healthy` / `confirm_boot_healthy`)**: a trial boot
//!   (`Trial::Pending` or `Trial::Started` in `booted == current`) is marked healthy ONLY
//!   when `sexfiles` observes `/store` (`sexfs`) mounted readable AND receives confirmation
//!   from `Spindle` (`spindle_history`) or an explicit `Tether` confirm (`w::UPDATE`
//!   `"confirm"`). Passing promotes `version` and `epoch` monotonically, sets `trial=none`,
//!   and sets `DEFAULT_ENTRY=1`. If `Tether` never starts:
//!   - On non-trial (`trial=none`) or legacy/upgraded disks (no `epoch`, no `attempts`),
//!     the state machine performs zero writes and consumes zero attempts.
//!   - On an unconfirmed trial (`trial=pending`/`started`) with a fallback slot (`prev != 0`),
//!     missing confirmation reverts `DEFAULT_ENTRY` to `prev` and marks `trial=failed`,
//!     leaving `prev` healthy and bootable across arbitrary subsequent boots without Tether.
//!   - On a single-slot layout (`prev == 0`), attempts are never burned into an unbootable state.
//!
//! `once=N` (written only while set) starts entry N on the next start alone, for a test
//! boot asked for remotely (`boot once TITLE` in Spindle): Files clears it as soon as it
//! starts, so the start after that is the usual one again.
use crate::fat::{self, Fat};
use crate::gpt::{Extent, Gpt, Guid, TYPE_ESP, TYPE_SEXOS_BOOT};
use crate::install::{compose, pad, pad_to, ESP_PATH_PREFIX, LEGACY_MENU_BYTES, MENU_BYTES, MENU_MARK, MENU_PATH};
use crate::{BlockDev, Error, Window, SECTOR};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256, Sha384};

pub const STATE_TAG: &str = "# sexos-state ";
pub const PREVIOUS_TITLE: &str = ":SexOS previous system";
/// Number of pre-Files early boot tries granted to a newly staged candidate slot
/// before `DEFAULT_ENTRY` automatically reverts to `prev`.
pub const DEFAULT_EARLY_ATTEMPTS: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot { A, B }
impl Slot {
    pub fn other(self) -> Self { match self { Slot::A => Slot::B, Slot::B => Slot::A } }
    fn letter(self) -> &'static str { match self { Slot::A => "a", Slot::B => "b" } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trial { None, Pending, Started, Failed }
impl Trial {
    fn word(self) -> &'static str { match self { Trial::None => "none", Trial::Pending => "pending", Trial::Started => "started", Trial::Failed => "failed" } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    /// The version of the last system that passed its trial (0: as installed).
    pub version: u64,
    /// The version being tried, or last tried.
    pub candidate: u64,
    pub current: Slot,
    pub trial: Trial,
    /// The number of the entry that starts the other slot (0: it holds no system).
    pub prev: u32,
    /// The entry to start on the next start only (0: none).
    pub once: u32,
    /// Remaining pre-Files early boot attempts before reverting `DEFAULT_ENTRY` to `prev`.
    pub attempts: u8,
    /// Monotonic anti-rollback security epoch of the last healthy system (0: tracks `version`).
    pub epoch: u64,
    /// Security epoch of the previous slot (`prev`), used to enforce anti-rollback on manual rollback.
    pub prev_epoch: u64,
    /// Staged candidate security epoch (0: tracks `candidate`), latched by `on_healthy` on confirmation.
    pub candidate_epoch: u64,
}

impl State {
    pub fn fresh() -> Self {
        Self {
            version: 0,
            candidate: 0,
            current: Slot::A,
            trial: Trial::None,
            prev: 0,
            once: 0,
            attempts: 0,
            epoch: 0,
            prev_epoch: 0,
            candidate_epoch: 0,
        }
    }

    pub fn effective_epoch(&self) -> u64 {
        self.epoch.max(self.version)
    }

    pub fn line(&self) -> String {
        let once = if self.once != 0 { format!(" once={}", self.once) } else { String::new() };
        let attempts = if self.trial != Trial::None || self.attempts != 0 {
            format!(" attempts={}", self.attempts)
        } else {
            String::new()
        };
        let epoch = if self.epoch != 0 && self.epoch != self.version {
            format!(" epoch={}", self.epoch)
        } else {
            String::new()
        };
        let prev_epoch = if self.prev_epoch != 0 {
            format!(" prev_epoch={}", self.prev_epoch)
        } else {
            String::new()
        };
        let candidate_epoch = if self.candidate_epoch != 0 && self.candidate_epoch != self.candidate {
            format!(" candidate_epoch={}", self.candidate_epoch)
        } else {
            String::new()
        };
        format!(
            "{STATE_TAG}version={} candidate={} current={} trial={} prev={}{}{}{}{}{}\n",
            self.version,
            self.candidate,
            self.current.letter(),
            self.trial.word(),
            self.prev,
            once,
            attempts,
            epoch,
            prev_epoch,
            candidate_epoch
        )
    }

    /// The entry Limine starts unasked.
    ///
    /// During `Trial::Pending`, `DEFAULT_ENTRY` stays on entry 1 while `attempts > 0`,
    /// and automatically reverts to `prev` once `attempts == 0` so pre-Files boot loops
    /// fall back to the previous healthy slot without user intervention.
    pub fn default_entry(&self) -> u32 {
        if self.once != 0 { return self.once; }
        match self.trial {
            Trial::Started | Trial::Failed if self.prev != 0 => self.prev,
            Trial::Pending if self.attempts == 0 && self.prev != 0 => self.prev,
            _ => 1,
        }
    }

    /// Parses `# sexos-state` from `menu`, returning `(state, legacy_pre_state_machine)`.
    ///
    /// Legacy menus written before `epoch=` and `attempts=` existed (`!saw_epoch && !saw_attempts`)
    /// are treated as `"current slot healthy, no trial"` (`Trial::None`, `attempts=0`) so an
    /// upgraded machine never treats pre-existing slot metadata as a failed trial and never
    /// flips `default_entry` on its first boot.
    pub fn parse_with_legacy(menu: &[u8]) -> Result<(Self, bool), Error> {
        if !menu.starts_with(MENU_MARK.as_bytes()) { return Err(Error::NotFound); }
        let text = core::str::from_utf8(menu).map_err(|_| Error::Corrupt)?;
        let line = text.lines().find_map(|l| l.strip_prefix(STATE_TAG)).ok_or(Error::NotFound)?;
        let mut st = State::fresh();
        let (mut cur, mut tri, mut saw_attempts, mut saw_epoch, mut saw_cand_epoch) = (false, false, false, false, false);
        for kv in line.split_ascii_whitespace() {
            let (k, v) = kv.split_once('=').ok_or(Error::Corrupt)?;
            let num = || v.parse::<u64>().map_err(|_| Error::Corrupt);
            match k {
                "version" => st.version = num()?,
                "candidate" => st.candidate = num()?,
                "prev" => st.prev = u32::try_from(num()?).map_err(|_| Error::Corrupt)?,
                "once" => st.once = u32::try_from(num()?).map_err(|_| Error::Corrupt)?,
                "attempts" => { st.attempts = u8::try_from(num()?).map_err(|_| Error::Corrupt)?; saw_attempts = true; }
                "epoch" => { st.epoch = num()?; saw_epoch = true; }
                "prev_epoch" => st.prev_epoch = num()?,
                "candidate_epoch" => { st.candidate_epoch = num()?; saw_cand_epoch = true; }
                "current" => { st.current = match v { "a" => Slot::A, "b" => Slot::B, _ => return Err(Error::Corrupt) }; cur = true; }
                "trial" => { st.trial = match v { "none" => Trial::None, "pending" => Trial::Pending, "started" => Trial::Started, "failed" => Trial::Failed, _ => return Err(Error::Corrupt) }; tri = true; }
                _ => {}
            }
        }
        if !cur || !tri { return Err(Error::Corrupt); }
        if !saw_cand_epoch {
            st.candidate_epoch = st.candidate;
        }
        let legacy = !saw_epoch && !saw_attempts;
        if legacy {
            // A header written by a system before `epoch=`/`attempts=` (master's updater, the
            // one that installs the first update carrying this code). Its trial is kept as
            // written: forcing it to `none` meant an update installed by such a system never
            // started its trial and never became the new version (x17 v523). No pre-Files
            // attempts are counted for it.
            st.epoch = st.version;
            st.attempts = 0;
            return Ok((st, true));
        }
        if !saw_epoch {
            st.epoch = st.version;
        }
        if st.trial == Trial::Pending && !saw_attempts {
            st.attempts = 1;
        }
        Ok((st, false))
    }

    pub fn parse(menu: &[u8]) -> Result<Self, Error> {
        Self::parse_with_legacy(menu).map(|(st, _)| st)
    }

    /// Pre-Files early-boot state transition (invoked by the block driver before `sexfiles` starts).
    ///
    /// - When `trial == Pending`, `prev != 0`, and `booted == current` with `attempts > 0`:
    ///   decrements `attempts`. Once `attempts` reaches `0`, `default_entry()` immediately
    ///   switches to `prev` so any crash before `sexfiles` starts leaves the next boot on
    ///   the healthy fallback slot.
    /// - When `trial == Pending`, `prev != 0`, and `booted != current`: user booted
    ///   `"SexOS previous system"`, marking the trial `Failed`.
    /// - When `trial != Pending` (normal / upgraded / already-failed boot) or `prev == 0`
    ///   (no fallback slot exists): returns `None` and never touches disk or consumes attempts.
    pub fn on_early_boot(&self, booted: Slot) -> Option<State> {
        if self.trial != Trial::Pending || self.prev == 0 {
            return None;
        }
        if booted != self.current {
            return Some(State { trial: Trial::Failed, once: 0, attempts: 0, ..*self });
        }
        if self.attempts == 0 {
            return None;
        }
        Some(State { attempts: self.attempts - 1, ..*self })
    }

    /// What a start in `booted` changes when `sexfiles` starts, if anything.
    /// A one-time entry is used up and pre-Files `attempts` are cleared.
    pub fn on_start(&self, booted: Slot) -> Option<State> {
        let mut next = State { once: 0, attempts: 0, ..*self };
        match self.trial {
            Trial::Pending if booted == self.current => next.trial = Trial::Started,
            Trial::Pending | Trial::Started if booted != self.current && self.prev != 0 => next.trial = Trial::Failed,
            _ if self.once != 0 || self.attempts != 0 => {}
            _ => return None,
        }
        Some(next)
    }

    /// The state that starts `entry` (a number from [`entry_number`]) on the next start only.
    /// Refused during a trial, whose own default must not be overridden.
    pub fn boot_once(&self, entry: u32) -> Option<State> {
        if entry == 0 || matches!(self.trial, Trial::Pending | Trial::Started) { return None; }
        Some(State { once: entry, ..*self })
    }

    /// A trial whose system started but cannot read the data disk (a filesystem format it
    /// does not know): it fails now, so the next start goes back to the system before it,
    /// instead of keeping a desktop that has none of the person's files or settings.
    pub fn on_unreadable(&self, booted: Slot) -> Option<State> {
        if !matches!(self.trial, Trial::Started | Trial::Pending) || booted != self.current || self.prev == 0 { return None; }
        Some(State { trial: Trial::Failed, once: 0, attempts: 0, ..*self })
    }

    /// The person (or the x17 update loop) turns down a staged update before starting it:
    /// the trial fails now, so the next start stays on the running system and the next
    /// update may write the declined slot again. Only a trial that has not started yet,
    /// asked from the running system, and only when there is a previous system to keep.
    pub fn decline(&self, booted: Slot) -> Option<State> {
        if self.trial != Trial::Pending || self.prev == 0 || booted == self.current { return None; }
        Some(State { trial: Trial::Failed, once: 0, attempts: 0, ..*self })
    }

    /// Marks `booted` healthy when `/store` is readable and Spindle/Tether confirmation arrives.
    pub fn on_healthy(&self, booted: Slot) -> Option<State> {
        self.on_healthy_with_epoch(booted, self.candidate_epoch.max(self.candidate))
    }

    /// Whether the recorded previous healthy slot may be rolled back to.
    ///
    /// A manual rollback is one step back to `prev` (the slot this update replaced), not an
    /// arbitrary downgrade. A normal release raises the effective epoch with its version
    /// (`565 -> 566`: no explicit `epoch=`, so `Index::effective_epoch()` is the version);
    /// that version-tracked rise must not veto returning to the previous healthy slot.
    /// The update path still checks every new index against the high-water
    /// `effective_epoch()` (which a rollback leaves untouched) and the hybrid-OTA staging
    /// floor stays at the highest healthy epoch, so arbitrary older images are still
    /// refused. A deliberate security-epoch bump (`epoch` above the version chain) keeps
    /// its floor and still refuses the rollback.
    pub fn rollback_epoch_allows(&self) -> bool {
        self.prev_epoch >= self.effective_epoch()
            || self.effective_epoch() == self.version.max(self.candidate)
    }

    /// Manually reverts to the previous slot (`prev`) by setting `trial = Trial::Failed`,
    /// clearing `once` and `attempts`, which flips `DEFAULT_ENTRY` to `prev`.
    /// See [`State::rollback_epoch_allows`]: a version-tracked epoch rise allows the
    /// one-slot rollback, while an explicit security-epoch bump still refuses (`Error::Older`).
    pub fn rollback(&self) -> Result<State, Error> {
        if self.prev == 0 {
            return Err(Error::NotFound);
        }
        if !self.rollback_epoch_allows() {
            return Err(Error::Older);
        }
        Ok(State { trial: Trial::Failed, once: 0, attempts: 0, ..*self })
    }

    /// Explicit Tether/desktop health confirmation alias for [`State::on_healthy_with_epoch`].
    pub fn confirm_boot_healthy(&self, booted: Slot, candidate_epoch: u64) -> Option<State> {
        self.on_healthy_with_epoch(booted, candidate_epoch)
    }

    /// Promotes `booted` to healthy and latches the monotonic anti-rollback `security_epoch`.
    /// Only transitions an active trial (`Pending` or `Started`) in `booted == current`.
    pub fn on_healthy_with_epoch(&self, booted: Slot, candidate_epoch: u64) -> Option<State> {
        if !matches!(self.trial, Trial::Started | Trial::Pending) || booted != self.current { return None; }
        let next_ver = self.version.max(self.candidate);
        let next_epoch = self.effective_epoch().max(candidate_epoch).max(next_ver);
        Some(State {
            version: next_ver,
            trial: Trial::None,
            attempts: 0,
            epoch: next_epoch,
            candidate_epoch: next_epoch,
            ..*self
        })
    }

    /// Projects this persisted menu state into a Patchwork [`SlotHealthController`].
    ///
    /// Guarantees at least one slot stays `Healthy` whenever `prev != 0`, and when
    /// `trial == Failed` with `prev != 0` reports the healthy fallback slot (`current.other()`)
    /// as the active bootable slot.
    #[cfg(feature = "hybrid-ota")]
    pub fn to_slot_health(
        &self,
        active_image_sha256: [u8; 32],
    ) -> patchwork::ota_delta_server::SlotHealthController {
        use patchwork::ota_delta_server::{BootSlot, SlotHealthController, SlotMetadata, SlotState};
        let to_boot = |s: Slot| match s {
            Slot::A => BootSlot::SlotA,
            Slot::B => BootSlot::SlotB,
        };
        if self.trial == Trial::Failed && self.prev != 0 {
            let healthy = to_boot(self.current.other());
            let failed = to_boot(self.current);
            let healthy_meta = SlotMetadata {
                slot: healthy,
                state: SlotState::Healthy,
                security_epoch: self.effective_epoch(),
                image_sha256: [0u8; 32],
                boot_attempts: 0,
            };
            let failed_meta = SlotMetadata {
                slot: failed,
                state: SlotState::Unbootable,
                security_epoch: self.candidate,
                image_sha256: active_image_sha256,
                boot_attempts: DEFAULT_EARLY_ATTEMPTS,
            };
            let (slot_a, slot_b) = match healthy {
                BootSlot::SlotA => (healthy_meta, failed_meta),
                BootSlot::SlotB => (failed_meta, healthy_meta),
            };
            return SlotHealthController::from_persisted(healthy, slot_a, slot_b, DEFAULT_EARLY_ATTEMPTS);
        }
        let active = to_boot(self.current);
        let active_state = match self.trial {
            Trial::None => SlotState::Healthy,
            Trial::Pending | Trial::Started => SlotState::StagedUnverified,
            Trial::Failed => SlotState::Unbootable,
        };
        let other_state = if self.prev != 0 { SlotState::Healthy } else { SlotState::Unbootable };
        let attempts_used = DEFAULT_EARLY_ATTEMPTS.saturating_sub(self.attempts);
        let active_meta = SlotMetadata {
            slot: active,
            state: active_state,
            security_epoch: if active_state == SlotState::Healthy {
                self.effective_epoch()
            } else {
                self.candidate_epoch.max(self.candidate)
            },
            image_sha256: active_image_sha256,
            boot_attempts: attempts_used,
        };
        let other = active.other();
        let other_meta = SlotMetadata {
            slot: other,
            state: other_state,
            security_epoch: if self.prev != 0 { self.prev_epoch } else { 0 },
            image_sha256: [0u8; 32],
            boot_attempts: 0,
        };
        let (slot_a, slot_b) = match active {
            BootSlot::SlotA => (active_meta, other_meta),
            BootSlot::SlotB => (other_meta, active_meta),
        };
        SlotHealthController::from_persisted(active, slot_a, slot_b, DEFAULT_EARLY_ATTEMPTS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EarlyBootStatus {
    NoBootFacts,
    NoSystem,
    NotInstalledSlot,
    MenuError,
    GuardRefused,
    WriteError,
    Unchanged,
    Updated,
}

impl EarlyBootStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoBootFacts => "no_boot_facts",
            Self::NoSystem => "no_system",
            Self::NotInstalledSlot => "not_slot",
            Self::MenuError => "menu_err",
            Self::GuardRefused => "guard_refused",
            Self::WriteError => "write_err",
            Self::Unchanged => "unchanged",
            Self::Updated => "updated",
        }
    }
}

/// Complete early-boot inspection and decision record (for unconditional serial logging).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarlyBootReport {
    pub status: EarlyBootStatus,
    pub booted: Option<Slot>,
    pub state: Option<State>,
    pub prev_attempts: u8,
    pub legacy_metadata: bool,
    pub changed: bool,
}

/// Resolves the booted [`Slot`] from the kernel's 96-byte `BOOT_FACTS_SLOT` record.
pub fn slot_from_boot_facts(sys: &System, facts: &[u8]) -> Option<Slot> {
    if facts.len() < 16 {
        return None;
    }
    (0..=facts.len() - 16).step_by(4).find_map(|at| {
        let g = Guid(facts[at..at + 16].try_into().ok()?);
        if g.is_zero() { None } else { sys.slot_of(g) }
    })
}

/// Runs the pre-Files early-boot evaluation against an already-discovered [`System`] and
/// bounded update-metadata [`BlockDev`], rewriting ONLY `sys.menu` in place if needed and
/// always returning an [`EarlyBootReport`] with the read metadata and decision.
pub fn tick_early_boot_on_system<D: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    facts: &[u8],
) -> EarlyBootReport {
    let Some(slot) = slot_from_boot_facts(sys, facts) else {
        return EarlyBootReport {
            status: EarlyBootStatus::NotInstalledSlot,
            booted: None,
            state: None,
            prev_attempts: 0,
            legacy_metadata: false,
            changed: false,
        };
    };
    let Ok(menu) = sys.read_menu(dev) else {
        return EarlyBootReport {
            status: EarlyBootStatus::MenuError,
            booted: Some(slot),
            state: None,
            prev_attempts: 0,
            legacy_metadata: false,
            changed: false,
        };
    };
    let Ok((st, legacy_metadata)) = State::parse_with_legacy(&menu) else {
        return EarlyBootReport {
            status: EarlyBootStatus::MenuError,
            booted: Some(slot),
            state: None,
            prev_attempts: 0,
            legacy_metadata: false,
            changed: false,
        };
    };
    let Some(next) = st.on_early_boot(slot) else {
        return EarlyBootReport {
            status: EarlyBootStatus::Unchanged,
            booted: Some(slot),
            state: Some(st),
            prev_attempts: st.attempts,
            legacy_metadata,
            changed: false,
        };
    };
    let Ok(updated) = restate(&menu, &next) else {
        return EarlyBootReport {
            status: EarlyBootStatus::MenuError,
            booted: Some(slot),
            state: Some(st),
            prev_attempts: st.attempts,
            legacy_metadata,
            changed: false,
        };
    };
    if sys.write_menu_in_place(dev, &updated).is_err() {
        return EarlyBootReport {
            status: EarlyBootStatus::WriteError,
            booted: Some(slot),
            state: Some(st),
            prev_attempts: st.attempts,
            legacy_metadata,
            changed: false,
        };
    }
    EarlyBootReport {
        status: EarlyBootStatus::Updated,
        booted: Some(slot),
        state: Some(next),
        prev_attempts: st.attempts,
        legacy_metadata,
        changed: true,
    }
}

/// Runs the pre-Files early-boot attempt counter tick using the raw 96-byte `boot_facts` page.
pub fn tick_early_boot_from_facts<D: BlockDev + ?Sized>(dev: &mut D, facts: &[u8]) -> Result<Option<State>, Error> {
    let sys = System::find(dev)?;
    let report = tick_early_boot_on_system(dev, &sys, facts);
    match report.status {
        EarlyBootStatus::Updated => Ok(report.state),
        EarlyBootStatus::Unchanged | EarlyBootStatus::NotInstalledSlot => Ok(None),
        EarlyBootStatus::WriteError => Err(Error::Io),
        _ => Err(Error::Corrupt),
    }
}

/// Runs the pre-Files early-boot attempt counter tick on `dev` for `booted` partition GUID.
///
/// Only rewrites `LIMINE.CFG` in place when `booted` belongs to an installed slot AND
/// `trial == Pending` with `prev != 0` and remaining `attempts > 0` (or `booted != current`).
/// Returns `Ok(None)` on normal, upgraded/legacy, or live-USB/ISO boots so normal starts
/// never write the ESP.
pub fn tick_early_boot<D: BlockDev + ?Sized>(dev: &mut D, booted: Guid) -> Result<Option<State>, Error> {
    if booted.is_zero() {
        return Ok(None);
    }
    let sys = System::find(dev)?;
    let Some(slot) = sys.slot_of(booted) else {
        return Ok(None);
    };
    let menu = sys.read_menu(dev)?;
    let (st, _) = State::parse_with_legacy(&menu)?;
    let Some(next) = st.on_early_boot(slot) else {
        return Ok(None);
    };
    let updated = restate(&menu, &next)?;
    sys.write_menu_in_place(dev, &updated)?;
    Ok(Some(next))
}

/// The number Limine gives the menu entry titled `title` (top-level entries from 1, as
/// `DEFAULT_ENTRY` counts them), matched without case.
pub fn entry_number(menu: &[u8], title: &str) -> Option<u32> {
    let text = core::str::from_utf8(menu).ok()?;
    let want = title.trim();
    text.lines().filter_map(|l| { let t = l.trim_start(); (t.starts_with(':') && !t.starts_with("::")).then(|| t[1..].trim()) })
        .position(|t| t.eq_ignore_ascii_case(want)).map(|i| i as u32 + 1)
}

/// The ESP files (paths from the ESP's root, e.g. `/EFI/SEXOS/NVGSP.PAK`) that menu entry
/// `entry` loads; Limine cannot start the entry without them.
pub fn esp_files(menu: &[u8], entry: u32) -> Vec<String> {
    let Ok(text) = core::str::from_utf8(menu) else { return Vec::new() };
    let mut n = 0u32;
    let mut out = Vec::new();
    for l in text.lines() {
        let t = l.trim_start();
        if t.starts_with(':') && !t.starts_with("::") { n += 1; continue; }
        if n != entry { continue; }
        if let Some(at) = t.find(ESP_PATH_PREFIX) {
            out.push(String::from(t[at + "boot://".len()..].trim()));
        }
    }
    out
}

/// Extracts all `KERNEL_PATH=boot:///...` and `MODULE_PATH=boot:///...` paths inside entry
/// `entry` (excluding `boot:///EFI/...` ESP paths and `boot:///boot.img`).
pub fn slot_entry_files(menu: &[u8], entry: u32) -> Vec<String> {
    let Ok(text) = core::str::from_utf8(menu) else { return Vec::new() };
    let mut n = 0u32;
    let mut out = Vec::new();
    for l in text.lines() {
        let t = l.trim_start();
        if t.starts_with(':') && !t.starts_with("::") { n += 1; continue; }
        if n != entry { continue; }
        let val = t.strip_prefix("KERNEL_PATH=").or_else(|| t.strip_prefix("MODULE_PATH="));
        if let Some(raw) = val {
            let clean = raw.split('#').next().unwrap_or(raw).trim();
            if let Some(rel) = clean.strip_prefix("boot://") {
                if !clean.starts_with(ESP_PATH_PREFIX) && rel != "/boot.img" {
                    out.push(String::from(rel));
                }
            }
        }
    }
    out
}

/// Checks whether a firmware pack header is a valid NVIDIA GSP pack (`SEXNVFW` + non-zero file count).
pub fn valid_nvgsp_header(head: &[u8]) -> bool {
    if head.len() < 12 || &head[..7] != b"SEXNVFW" {
        return false;
    }
    let files = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
    files > 0
}

fn valid_menu_size(len: usize) -> bool {
    len == MENU_BYTES || len == LEGACY_MENU_BYTES
}

/// `menu` with its state line and default entry replaced by `state`'s, same size.
pub fn restate(menu: &[u8], state: &State) -> Result<Vec<u8>, Error> {
    State::parse(menu)?;
    let text = core::str::from_utf8(menu).map_err(|_| Error::Corrupt)?;
    let has_default = text.lines().any(|l| l.starts_with("DEFAULT_ENTRY="));
    let mut out = String::new();
    for line in text.lines() {
        if line.starts_with(STATE_TAG) {
            out.push_str(&state.line());
            if !has_default {
                out.push_str(&format!("DEFAULT_ENTRY={}\n", state.default_entry()));
            }
            continue;
        }
        if line.starts_with("DEFAULT_ENTRY=") { out.push_str(&format!("DEFAULT_ENTRY={}\n", state.default_entry())); continue; }
        // The padding line goes; `pad` puts it back at the new length.
        if line.starts_with('#') && line.len() > 1 && line[1..].bytes().all(|b| b == b' ') { continue; }
        out.push_str(line);
        out.push('\n');
    }
    let bytes = out.into_bytes();
    if valid_menu_size(menu.len()) && bytes.len() + 2 <= menu.len() {
        pad_to(bytes, menu.len())
    } else {
        pad(bytes)
    }
}

/// A signed index: which image, how big, its hashes, its version/epoch, and optional
/// delta/quorum/firmware consistency metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Index {
    pub version: u64,
    pub security_epoch: Option<u64>,
    pub channel: Option<String>,
    pub image: String,
    pub sha256: [u8; 32],
    pub sha384: Option<[u8; 48]>,
    pub blake3: Option<[u8; 32]>,
    pub bytes: u64,
    pub source_sha256: Option<[u8; 32]>,
    pub delta_plan_sha256: Option<[u8; 32]>,
    pub delta_file: Option<String>,
    pub threshold: Option<usize>,
    pub nvgsp_sha256: Option<[u8; 32]>,
    pub nvgsp_bytes: Option<u64>,
    pub programs_sha256: Option<[u8; 32]>,
}

impl Index {
    /// Monotonic security epoch floor (`security_epoch` if explicitly set, else `version`).
    pub fn effective_epoch(&self) -> u64 {
        self.security_epoch.unwrap_or(self.version)
    }
}

pub const HYBRID_INDEX_DOMAIN: &[u8] = b"sexos.update.index.v2";
pub const ROOT_DELEGATION_DOMAIN: &[u8] = b"sexos.ota.root_delegation.v2";

fn hex_nibble(b: u8) -> Option<u8> {
    match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None }
}
pub fn unhex<const N: usize>(text: &[u8]) -> Option<[u8; N]> {
    let text = text.trim_ascii();
    if text.len() != 2 * N { return None; }
    let mut out = [0u8; N];
    for (i, pair) in text.chunks(2).enumerate() { out[i] = hex_nibble(pair[0])? << 4 | hex_nibble(pair[1])?; }
    Some(out)
}
pub fn unhex_vec(text: &[u8]) -> Option<Vec<u8>> {
    let s = core::str::from_utf8(text).ok()?;
    let mut cleaned = Vec::with_capacity(text.len());
    for line in s.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        cleaned.extend_from_slice(l.as_bytes());
    }
    if cleaned.is_empty() || cleaned.len() % 2 != 0 { return None; }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for pair in cleaned.chunks(2) { out.push(hex_nibble(pair[0])? << 4 | hex_nibble(pair[1])?); }
    Some(out)
}

impl Index {
    pub fn parse(text: &[u8]) -> Result<Self, Error> {
        let text = core::str::from_utf8(text).map_err(|_| Error::Corrupt)?;
        let (mut version, mut security_epoch, mut channel) = (None, None, None);
        let (mut image, mut sha256, mut sha384, mut blake3, mut bytes) = (None, None, None, None, None);
        let (mut source_sha256, mut delta_plan_sha256, mut delta_file) = (None, None, None);
        let (mut threshold, mut nvgsp_sha256, mut nvgsp_bytes, mut programs_sha256) = (None, None, None, None);
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let (k, v) = line.split_once('=').ok_or(Error::Corrupt)?;
            match k.trim() {
                "version" => version = Some(v.trim().parse().map_err(|_| Error::Corrupt)?),
                "security_epoch" | "epoch" => security_epoch = Some(v.trim().parse().map_err(|_| Error::Corrupt)?),
                "channel" => channel = Some(String::from(v.trim())),
                "image" => {
                    let img = v.trim();
                    if img.is_empty() { return Err(Error::Corrupt); }
                    image = Some(String::from(img));
                }
                "sha256" => sha256 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "sha384" => sha384 = Some(unhex::<48>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "blake3" => blake3 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "bytes" => bytes = Some(v.trim().parse().map_err(|_| Error::Corrupt)?),
                "source_sha256" => source_sha256 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "delta_plan_sha256" => delta_plan_sha256 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "delta" => delta_file = Some(String::from(v.trim())),
                "threshold" | "quorum" => {
                    let t: usize = v.trim().parse().map_err(|_| Error::Corrupt)?;
                    if t == 0 { return Err(Error::Corrupt); }
                    threshold = Some(t);
                }
                "nvgsp_sha256" => nvgsp_sha256 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                "nvgsp_bytes" => nvgsp_bytes = Some(v.trim().parse().map_err(|_| Error::Corrupt)?),
                "programs_sha256" => programs_sha256 = Some(unhex::<32>(v.as_bytes()).ok_or(Error::Corrupt)?),
                _ => {}
            }
        }
        let bytes: u64 = bytes.ok_or(Error::Corrupt)?;
        if bytes == 0 || bytes % SECTOR as u64 != 0 { return Err(Error::Corrupt); }
        Ok(Index {
            version: version.ok_or(Error::Corrupt)?,
            security_epoch,
            channel,
            image: image.ok_or(Error::Corrupt)?,
            sha256: sha256.ok_or(Error::Corrupt)?,
            sha384,
            blake3,
            bytes,
            source_sha256,
            delta_plan_sha256,
            delta_file,
            threshold,
            nvgsp_sha256,
            nvgsp_bytes,
            programs_sha256,
        })
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use core::fmt::Write;
        let _ = write!(s, "{:02x}", b);
    }
    s
}

/// Lowercase hex SHA-256 fingerprint of a public verifying key.
pub fn key_fingerprint_hex(key_bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(key_bytes).into();
    hex_encode(&digest)
}

/// Checks whether a signer is revoked by `key_id`, raw SHA-256 key fingerprint hex,
/// or `sha256:<hex>` prefix.
pub fn is_key_revoked(key_id: Option<&str>, key_bytes: &[u8], revoked: &[&str]) -> bool {
    if revoked.is_empty() {
        return false;
    }
    let fp = key_fingerprint_hex(key_bytes);
    revoked.iter().any(|entry| {
        let r = entry.trim();
        if r.is_empty() {
            return false;
        }
        if let Some(id) = key_id {
            if id == r {
                return true;
            }
        }
        let hex_part = r.strip_prefix("sha256:").unwrap_or(r);
        hex_part.eq_ignore_ascii_case(&fp)
    })
}

/// Enforces `channel` binding when the device is subscribed to a specific OTA channel.
/// If `expected_channel` is `Some(_)`, the manifest MUST explicitly carry a matching `channel=`.
pub fn verify_channel(index: &Index, expected_channel: Option<&str>) -> Result<(), Error> {
    if let Some(exp) = expected_channel {
        match index.channel.as_deref() {
            Some(actual) if actual.eq_ignore_ascii_case(exp) => {}
            _ => return Err(Error::BadSignature),
        }
    }
    Ok(())
}

/// Extracts an optional `# key_id=<id>` or `key_id=<id>` annotation from a key file.
pub fn extract_key_id(key_file: &[u8]) -> Option<&str> {
    let s = core::str::from_utf8(key_file).ok()?;
    for line in s.lines() {
        let t = line.trim().trim_start_matches('#').trim();
        if let Some(rest) = t.strip_prefix("key_id=") {
            let id = rest.trim();
            if !id.is_empty() {
                return Some(id);
            }
        }
    }
    None
}

/// Checks `sig` (64 bytes, or 128 hex digits) over `index` with the release key, then reads it.
pub fn verify_index(index: &[u8], sig: &[u8], key: &[u8; 32]) -> Result<Index, Error> {
    verify_index_checked(index, sig, key, None, &[])
}

/// Like [`verify_index`], enforcing optional channel binding and key revocation list.
pub fn verify_index_checked(
    index: &[u8],
    sig: &[u8],
    key: &[u8; 32],
    expected_channel: Option<&str>,
    revoked: &[&str],
) -> Result<Index, Error> {
    if is_key_revoked(Some("release"), key, revoked) {
        return Err(Error::BadSignature);
    }
    let sig: [u8; 64] = if sig.len() == 64 { sig.try_into().unwrap() } else { unhex::<64>(sig).ok_or(Error::BadSignature)? };
    let pk = ed25519_compact::PublicKey::new(*key);
    pk.verify(index, &ed25519_compact::Signature::new(sig)).map_err(|_| Error::BadSignature)?;
    let parsed = Index::parse(index)?;
    verify_channel(&parsed, expected_channel)?;
    Ok(parsed)
}

/// Checks a dual-mandatory `Ed25519 + ML-DSA-87` hybrid signature (raw bytes or hex) over
/// `index` with `vk_bytes` (2624 bytes), then parses the index.
#[cfg(feature = "hybrid-ota")]
pub fn verify_hybrid_index(index: &[u8], sig: &[u8], vk_bytes: &[u8]) -> Result<Index, Error> {
    verify_hybrid_index_checked(index, sig, vk_bytes, None, &[])
}

/// Like [`verify_hybrid_index`], enforcing optional channel binding and key revocation list.
#[cfg(feature = "hybrid-ota")]
pub fn verify_hybrid_index_checked(
    index: &[u8],
    sig: &[u8],
    vk_bytes: &[u8],
    expected_channel: Option<&str>,
    revoked: &[&str],
) -> Result<Index, Error> {
    use sex_crypt::hybrid::{HybridSignature, HybridVerifyKey, HYBRID_SIG_LEN};
    if is_key_revoked(Some("release-hybrid"), vk_bytes, revoked) {
        return Err(Error::BadSignature);
    }
    let vk = HybridVerifyKey::from_bytes(vk_bytes).map_err(|_| Error::BadSignature)?;
    let sig_bytes = if sig.len() == HYBRID_SIG_LEN {
        sig.to_vec()
    } else {
        unhex_vec(sig).ok_or(Error::BadSignature)?
    };
    let hsig = HybridSignature::from_bytes(&sig_bytes).map_err(|_| Error::BadSignature)?;
    vk.verify(HYBRID_INDEX_DOMAIN, index, &hsig).map_err(|_| Error::BadSignature)?;
    let parsed = Index::parse(index)?;
    verify_channel(&parsed, expected_channel)?;
    Ok(parsed)
}

/// Verifies a 2-tier root-delegated update: first checks that the pinned offline
/// `Ed25519 + SLH-DSA-SHAKE-256f` root key signed `release_vk` (`delegation_sig`),
/// then verifies `hsig` (`Ed25519 + ML-DSA-87`) over `index`.
#[cfg(feature = "hybrid-ota")]
pub fn verify_root_delegated_index(
    index: &[u8],
    hsig: &[u8],
    release_vk: &[u8],
    delegation_sig: &[u8],
    root_vk_bytes: &[u8],
) -> Result<Index, Error> {
    verify_root_delegated_index_checked(index, hsig, release_vk, delegation_sig, root_vk_bytes, None, &[])
}

/// Like [`verify_root_delegated_index`], enforcing optional channel binding and key revocation list.
#[cfg(feature = "hybrid-ota")]
pub fn verify_root_delegated_index_checked(
    index: &[u8],
    hsig: &[u8],
    release_vk: &[u8],
    delegation_sig: &[u8],
    root_vk_bytes: &[u8],
    expected_channel: Option<&str>,
    revoked: &[&str],
) -> Result<Index, Error> {
    use sex_crypt::hybrid::{RootSignature, RootVerifyKey, HYBRID_VK_LEN, ROOT_SIG_LEN};
    if is_key_revoked(Some("root"), root_vk_bytes, revoked) {
        return Err(Error::BadSignature);
    }
    let root_vk = RootVerifyKey::from_bytes(root_vk_bytes).map_err(|_| Error::BadSignature)?;
    let key_id_hint = extract_key_id(release_vk);
    let rel_bytes = if release_vk.len() == HYBRID_VK_LEN {
        release_vk.to_vec()
    } else {
        unhex_vec(release_vk).ok_or(Error::BadSignature)?
    };
    if is_key_revoked(key_id_hint.or(Some("release-hybrid")), &rel_bytes, revoked) {
        return Err(Error::BadSignature);
    }
    let del_bytes = if delegation_sig.len() == ROOT_SIG_LEN {
        delegation_sig.to_vec()
    } else {
        unhex_vec(delegation_sig).ok_or(Error::BadSignature)?
    };
    let del_sig = RootSignature::from_bytes(&del_bytes).map_err(|_| Error::BadSignature)?;
    root_vk
        .verify(ROOT_DELEGATION_DOMAIN, &rel_bytes, &del_sig)
        .map_err(|_| Error::BadSignature)?;
    verify_hybrid_index_checked(index, hsig, &rel_bytes, expected_channel, revoked)
}

/// One signer's entry in an M-of-N [`QuorumManifest`] (`sexos-update.quorum`).
#[cfg(feature = "hybrid-ota")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumSignerEntry {
    pub key_id: String,
    pub sig_hex: String,
    /// Optional per-signer root delegation `(not_before, not_after, release_vk_hex, root_del_sig_hex)`.
    pub delegation: Option<(u64, u64, String, String)>,
}

/// Parsed M-of-N threshold signature manifest (`sexos-update.quorum`).
#[cfg(feature = "hybrid-ota")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumManifest {
    pub threshold: usize,
    pub channel: Option<String>,
    pub signers: Vec<QuorumSignerEntry>,
}

#[cfg(feature = "hybrid-ota")]
impl QuorumManifest {
    /// Parses text quorum manifest lines:
    /// - `threshold=<M>` (optional, defaults to 1)
    /// - `channel=<stable|beta|canary>` (optional)
    /// - `signer=<key_id> <sig_hex> [<not_before> <not_after> <hpub_hex> <root_del_hex>]`
    pub fn parse(text: &[u8]) -> Result<Self, Error> {
        let s = core::str::from_utf8(text).map_err(|_| Error::Corrupt)?;
        let mut threshold = 1usize;
        let mut channel = None;
        let mut signers = Vec::new();
        for raw in s.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or(Error::Corrupt)?;
            match k.trim() {
                "threshold" | "quorum" => {
                    threshold = v.trim().parse().map_err(|_| Error::Corrupt)?;
                    if threshold == 0 {
                        return Err(Error::Corrupt);
                    }
                }
                "channel" => channel = Some(String::from(v.trim())),
                "signer" => {
                    let parts: Vec<&str> = v.split_ascii_whitespace().collect();
                    if parts.len() == 2 {
                        signers.push(QuorumSignerEntry {
                            key_id: String::from(parts[0]),
                            sig_hex: String::from(parts[1]),
                            delegation: None,
                        });
                    } else if parts.len() == 6 {
                        let nb = parts[2].parse::<u64>().map_err(|_| Error::Corrupt)?;
                        let na = parts[3].parse::<u64>().map_err(|_| Error::Corrupt)?;
                        signers.push(QuorumSignerEntry {
                            key_id: String::from(parts[0]),
                            sig_hex: String::from(parts[1]),
                            delegation: Some((nb, na, String::from(parts[4]), String::from(parts[5]))),
                        });
                    } else {
                        return Err(Error::Corrupt);
                    }
                }
                _ => {}
            }
        }
        if signers.is_empty() {
            return Err(Error::Corrupt);
        }
        Ok(Self { threshold, channel, signers })
    }
}

/// Verifies an M-of-N threshold quorum manifest over `index_bytes`.
///
/// Supports:
/// - `root_vk_bytes` (`Some(&[u8; 96])`): `Ed25519 + SLH-DSA` root verifies each signer's
///   `RootDelegation` (channel + `[not_before, not_after]` epoch window + `release_vk`), then
///   `release_vk` verifies the signer's `Ed25519 + ML-DSA-87` signature.
/// - `trusted_keys`: explicit `(key_id, raw_vk_bytes)` keys (either 2624-byte hybrid or 32-byte Ed25519)
///   for pinned-key quorums without a root delegation.
/// - `revoked_key_ids`: any signer ID in this slice is immediately rejected.
#[cfg(feature = "hybrid-ota")]
pub fn verify_quorum_index(
    index_bytes: &[u8],
    quorum: &QuorumManifest,
    required_threshold: usize,
    expected_channel: Option<&str>,
    root_vk_bytes: Option<&[u8]>,
    trusted_keys: &[(&str, &[u8])],
    revoked_key_ids: &[&str],
) -> Result<(Index, Vec<String>), Error> {
    use alloc::collections::BTreeSet;
    use patchwork::hybrid_ota::RootDelegation;
    use patchwork::ota_delta_server::OtaChannel;
    use sex_crypt::hybrid::{HybridSignature, HybridVerifyKey, RootSignature, RootVerifyKey, HYBRID_SIG_LEN};

    let idx = Index::parse(index_bytes)?;
    let epoch = idx.effective_epoch();
    let effective_req = required_threshold
        .max(idx.threshold.unwrap_or(1))
        .max(quorum.threshold)
        .max(1);

    verify_channel(&idx, expected_channel)?;
    if let Some(exp_ch) = expected_channel {
        if let Some(ref q_ch) = quorum.channel {
            if !q_ch.eq_ignore_ascii_case(exp_ch) {
                return Err(Error::BadSignature);
            }
        }
    }

    let root_vk = match root_vk_bytes {
        Some(b) => {
            if is_key_revoked(Some("root"), b, revoked_key_ids) {
                return Err(Error::BadSignature);
            }
            Some(RootVerifyKey::from_bytes(b).map_err(|_| Error::BadSignature)?)
        }
        None => None,
    };

    let ch_tag = expected_channel
        .or(quorum.channel.as_deref())
        .or(idx.channel.as_deref())
        .and_then(OtaChannel::from_str_ascii)
        .unwrap_or(OtaChannel::Stable);

    let mut seen = BTreeSet::new();
    let mut seen_vks: BTreeSet<[u8; 32]> = BTreeSet::new();
    let mut approved = Vec::new();

    for entry in &quorum.signers {
        if !seen.insert(entry.key_id.as_str()) {
            return Err(Error::BadSignature);
        }
        if is_key_revoked(Some(&entry.key_id), &[], revoked_key_ids) {
            return Err(Error::BadSignature);
        }

        let sig_bytes = unhex_vec(entry.sig_hex.as_bytes()).ok_or(Error::BadSignature)?;

        if let (Some(ref rvk), Some((nb, na, vk_hex, del_hex))) = (&root_vk, &entry.delegation) {
            if epoch < *nb || epoch > *na {
                return Err(Error::BadSignature);
            }
            let rel_bytes = unhex_vec(vk_hex.as_bytes()).ok_or(Error::BadSignature)?;
            if is_key_revoked(Some(&entry.key_id), &rel_bytes, revoked_key_ids) {
                return Err(Error::BadSignature);
            }
            let vk_fp: [u8; 32] = Sha256::digest(&rel_bytes).into();
            if !seen_vks.insert(vk_fp) {
                return Err(Error::BadSignature);
            }
            let rel_vk = HybridVerifyKey::from_bytes(&rel_bytes).map_err(|_| Error::BadSignature)?;
            let del_bytes = unhex_vec(del_hex.as_bytes()).ok_or(Error::BadSignature)?;
            let root_sig = RootSignature::from_bytes(&del_bytes).map_err(|_| Error::BadSignature)?;
            let del = RootDelegation {
                key_id: entry.key_id.clone(),
                channel: ch_tag,
                not_before_epoch: *nb,
                not_after_epoch: *na,
                release_vk: rel_vk.clone(),
                root_signature: root_sig,
            };
            del.verify(rvk).map_err(|_| Error::BadSignature)?;
            if sig_bytes.len() != HYBRID_SIG_LEN {
                return Err(Error::BadSignature);
            }
            let hsig = HybridSignature::from_bytes(&sig_bytes).map_err(|_| Error::BadSignature)?;
            rel_vk
                .verify(HYBRID_INDEX_DOMAIN, index_bytes, &hsig)
                .map_err(|_| Error::BadSignature)?;
            approved.push(entry.key_id.clone());
        } else if let Some((_, raw_vk)) = trusted_keys.iter().find(|(id, _)| *id == entry.key_id) {
            if is_key_revoked(Some(&entry.key_id), raw_vk, revoked_key_ids) {
                return Err(Error::BadSignature);
            }
            let vk_fp: [u8; 32] = Sha256::digest(raw_vk).into();
            if !seen_vks.insert(vk_fp) {
                return Err(Error::BadSignature);
            }
            if raw_vk.len() == 32 && sig_bytes.len() == 64 {
                let pk: [u8; 32] = (*raw_vk).try_into().unwrap();
                let sig: [u8; 64] = sig_bytes.try_into().unwrap();
                let pk = ed25519_compact::PublicKey::new(pk);
                pk.verify(index_bytes, &ed25519_compact::Signature::new(sig))
                    .map_err(|_| Error::BadSignature)?;
                approved.push(entry.key_id.clone());
            } else if sig_bytes.len() == HYBRID_SIG_LEN {
                let vk = HybridVerifyKey::from_bytes(raw_vk).map_err(|_| Error::BadSignature)?;
                let hsig = HybridSignature::from_bytes(&sig_bytes).map_err(|_| Error::BadSignature)?;
                vk.verify(HYBRID_INDEX_DOMAIN, index_bytes, &hsig)
                    .map_err(|_| Error::BadSignature)?;
                approved.push(entry.key_id.clone());
            } else {
                return Err(Error::BadSignature);
            }
        } else {
            return Err(Error::BadSignature);
        }
    }

    if approved.len() < effective_req {
        return Err(Error::BadSignature);
    }
    Ok((idx, approved))
}

/// Where an installed SexOS lives on its disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct System { pub a: (Extent, Guid), pub b: (Extent, Guid), pub esp: Extent, pub menu: fat::Extent }
impl System {
    pub fn find<D: BlockDev + ?Sized>(dev: &mut D) -> Result<Self, Error> {
        let gpt = Gpt::read(dev)?;
        gpt.check()?;
        let mut slots: Vec<(Extent, Guid)> = gpt.find_type(TYPE_SEXOS_BOOT).map(|e| (Extent { first: e.first(), sectors: e.sectors() }, e.part_guid())).collect();
        if slots.len() != 2 { return Err(Error::NotFound); }
        slots.sort_by_key(|s| s.0.first);
        for e in gpt.find_type(TYPE_ESP) {
            let esp = Extent { first: e.first(), sectors: e.sectors() };
            let mut w = Window::new(dev, esp.first, esp.sectors)?;
            let f = match Fat::open(&mut w) {
                Ok(f) => f,
                Err(Error::Io) => return Err(Error::Io),
                Err(_) => continue,
            };
            let at = match f.extent(&mut w, MENU_PATH) {
                Ok(at) => at,
                Err(Error::Io) => return Err(Error::Io),
                Err(_) => continue,
            };
            let Some(menu_bytes) = at.sectors.checked_mul(SECTOR as u64).and_then(|b| usize::try_from(b).ok()) else { continue };
            if !valid_menu_size(menu_bytes) { continue; }
            let Some(first_lba) = at.first_lba.checked_add(esp.first) else { continue };
            let menu = fat::Extent { first_lba, sectors: at.sectors };
            return Ok(System { a: slots[0], b: slots[1], esp, menu });
        }
        Err(Error::NotFound)
    }
    pub fn slot_of(&self, part: Guid) -> Option<Slot> {
        if part == self.a.1 { Some(Slot::A) } else if part == self.b.1 { Some(Slot::B) } else { None }
    }
    pub fn slot(&self, s: Slot) -> (Extent, Guid) { match s { Slot::A => self.a, Slot::B => self.b } }
    fn menu_len(&self) -> Result<usize, Error> {
        self.menu
            .sectors
            .checked_mul(SECTOR as u64)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or(Error::Invalid)
    }
    pub fn read_menu<D: BlockDev + ?Sized>(&self, dev: &mut D) -> Result<Vec<u8>, Error> {
        let len = self.menu_len()?;
        if !valid_menu_size(len) { return Err(Error::Invalid); }
        let mut m = vec![0u8; len];
        dev.read(self.menu.first_lba, &mut m)?;
        Ok(m)
    }
    /// Rewrites ONLY the existing contiguous `LIMINE.CFG` extent in place; never allocates or
    /// touches FAT metadata/clusters (used by early boot so ESP payloads/FAT cannot be mutated).
    pub fn write_menu_in_place<D: BlockDev + ?Sized>(&self, dev: &mut D, menu: &[u8]) -> Result<(), Error> {
        let len = self.menu_len().map_err(|_| Error::NoSpace)?;
        if !valid_menu_size(menu.len()) || menu.len() != len {
            return Err(Error::NoSpace);
        }
        dev.write(self.menu.first_lba, menu)
    }

    /// Rewrites the menu in place when its size matches the existing extent, or replaces
    /// it atomically on the ESP FAT filesystem when upgrading from a legacy 16 KiB menu.
    pub fn write_menu<D: BlockDev + ?Sized>(&self, dev: &mut D, menu: &[u8]) -> Result<(), Error> {
        if !valid_menu_size(menu.len()) { return Err(Error::Invalid); }
        if self.menu_len().is_ok_and(|len| menu.len() == len) {
            return dev.write(self.menu.first_lba, menu);
        }
        let mut esp = Window::new(dev, self.esp.first, self.esp.sectors)?;
        let f = Fat::open(&mut esp)?;
        f.write_file(&mut esp, MENU_PATH, menu)?;
        Ok(())
    }
}

/// The entry blocks of a menu: each from its `:` line to the next.
fn blocks(menu: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in menu.lines() {
        let t = line.trim_start();
        if t.starts_with(':') && !t.starts_with("::") { out.push(String::new()); }
        if line.starts_with('#') && line.len() > 1 && line[1..].bytes().all(|b| b == b' ') { continue; }
        if let Some(b) = out.last_mut() { b.push_str(line); b.push('\n'); }
    }
    out
}

/// The menu after an update into `target`: the new image's entries, then the running
/// system's first entry as "SexOS previous system", then the other systems' entries.
pub fn update_menu(old: &[u8], image_cfg: &str, target: (Slot, Guid), booted: Guid, version: u64) -> Result<Vec<u8>, Error> {
    let st = State::parse(old)?;
    let old = core::str::from_utf8(old).map_err(|_| Error::Corrupt)?;
    let mark = format!("guid://{}/", core::str::from_utf8(&booted.text()).unwrap());
    let all = blocks(old);
    let mut prev = all.iter().find(|b| b.contains(&mark)).cloned().ok_or(Error::NotFound)?;
    let first_line = prev.find('\n').unwrap_or(prev.len());
    prev.replace_range(..first_line, PREVIOUS_TITLE);
    let mut extra = vec![prev];
    extra.extend(all.into_iter().filter(|b| b.contains("PROTOCOL=efi_chainload")));
    let entries = image_cfg.lines().filter(|l| { let t = l.trim_start(); t.starts_with(':') && !t.starts_with("::") }).count() as u32;
    let state = State {
        version: st.version,
        candidate: version,
        current: target.0,
        trial: Trial::Pending,
        prev: entries + 1,
        once: 0,
        attempts: DEFAULT_EARLY_ATTEMPTS,
        epoch: st.effective_epoch(),
        prev_epoch: st.effective_epoch(),
        candidate_epoch: version,
    };
    compose(image_cfg, target.1, &extra, &state)
}

const CHUNK: usize = 256;

/// Streaming image digests computed in a single pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digests {
    pub sha256: [u8; 32],
    pub sha384: [u8; 48],
    pub blake3: Option<[u8; 32]>,
}

impl Digests {
    pub fn matches(&self, index: &Index) -> bool {
        if self.sha256 != index.sha256 { return false; }
        if let Some(want) = index.sha384 {
            if self.sha384 != want { return false; }
        }
        if let Some(want) = index.blake3 {
            if self.blake3 != Some(want) { return false; }
        }
        true
    }
}

/// Streams `bytes` of `dev` once, returning SHA-256, SHA-384, and (with `hybrid-ota`) BLAKE3.
pub fn hash_all<D: BlockDev + ?Sized>(dev: &mut D, at: u64, bytes: u64) -> Result<Digests, Error> {
    if bytes % SECTOR as u64 != 0 { return Err(Error::Invalid); }
    let mut h256 = Sha256::new();
    let mut h384 = Sha384::new();
    #[cfg(feature = "hybrid-ota")]
    let mut hb3 = blake3::Hasher::new();
    let mut buf = vec![0u8; CHUNK * SECTOR];
    let sectors = bytes / SECTOR as u64;
    let mut done = 0;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        let lba = at.checked_add(done).ok_or(Error::Invalid)?;
        dev.read(lba, &mut buf[..n * SECTOR])?;
        h256.update(&buf[..n * SECTOR]);
        h384.update(&buf[..n * SECTOR]);
        #[cfg(feature = "hybrid-ota")]
        hb3.update(&buf[..n * SECTOR]);
        done += n as u64;
    }
    #[cfg(feature = "hybrid-ota")]
    let blake3 = Some(*hb3.finalize().as_bytes());
    #[cfg(not(feature = "hybrid-ota"))]
    let blake3 = None;
    Ok(Digests { sha256: h256.finalize().into(), sha384: h384.finalize().into(), blake3 })
}

/// SHA-256 of the first `bytes` of `dev`.
pub fn hash<D: BlockDev + ?Sized>(dev: &mut D, at: u64, bytes: u64) -> Result<[u8; 32], Error> {
    Ok(hash_all(dev, at, bytes)?.sha256)
}

/// Verifies every kernel (`KERNEL_PATH`), `/programs/*`, and `/firmware/*` module referenced
/// by `image_cfg` exists and is non-empty inside the staged FAT boot image.
pub fn verify_slot_fat_modules<I: BlockDev + ?Sized>(
    image: &mut I,
    image_cfg: &str,
) -> Result<(), Error> {
    let img_fat = Fat::open(image)?;
    let total_entries = image_cfg
        .lines()
        .filter(|l| { let t = l.trim_start(); t.starts_with(':') && !t.starts_with("::") })
        .count() as u32;
    let text = image_cfg;
    let mut entry_num = 0u32;
    for raw in text.lines() {
        let t = raw.trim_start();
        if t.starts_with(':') && !t.starts_with("::") {
            entry_num += 1;
            continue;
        }
        if entry_num == 0 || entry_num > total_entries {
            continue;
        }
        let is_kernel = t.starts_with("KERNEL_PATH=");
        let is_module = t.starts_with("MODULE_PATH=");
        if !is_kernel && !is_module {
            continue;
        }
        let val = t.split_once('=').map(|(_, v)| v).unwrap_or("");
        let clean = val.split('#').next().unwrap_or(val).trim();
        let Some(rel) = clean.strip_prefix("boot://") else { continue };
        if clean.starts_with(ESP_PATH_PREFIX) || rel == "/boot.img" {
            continue;
        }
        if is_kernel || rel.starts_with("/programs/") || rel.starts_with("/firmware/") {
            let entry = match img_fat.find(image, rel) {
                Ok(e) => e,
                Err(Error::Io) => return Err(Error::Io),
                Err(_) => return Err(Error::BundleInconsistent),
            };
            if entry.is_dir || entry.size == 0 {
                return Err(Error::BundleInconsistent);
            }
        }
    }
    Ok(())
}

/// Verifies ESP `boot:///EFI/...` modules required by entry 1 and validates `/EFI/SEXOS/NVGSP.PAK`
/// (`SEXNVFW` header + optional `nvgsp_sha256` / `nvgsp_bytes` from the signed index).
/// When `staged_nvgsp_deferred` is true, a validated replacement `NVGSP.PAK` is pending commit
/// via `before_menu` after slot verification succeeds, so the pre-commit ESP copy is not
/// required to match the new `nvgsp_sha256` yet.
pub fn verify_esp_firmware<D: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    image_cfg: &str,
    index: &Index,
) -> Result<(), Error> {
    verify_esp_firmware_inner(dev, sys, image_cfg, index, false)
}

fn verify_esp_firmware_inner<D: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    image_cfg: &str,
    index: &Index,
    staged_nvgsp_deferred: bool,
) -> Result<(), Error> {
    let entry1_esp = esp_files(image_cfg.as_bytes(), 1);
    let mut esp = Window::new(dev, sys.esp.first, sys.esp.sectors)?;
    let esp_fat = Fat::open(&mut esp)?;
    for p in &entry1_esp {
        let e = match esp_fat.find(&mut esp, p) {
            Ok(e) => e,
            Err(Error::Io) => return Err(Error::Io),
            Err(_) => return Err(Error::BundleInconsistent),
        };
        if e.is_dir || e.size == 0 {
            return Err(Error::BundleInconsistent);
        }
    }
    if staged_nvgsp_deferred {
        return Ok(());
    }
    let nvgsp_path = "/EFI/SEXOS/NVGSP.PAK";
    match esp_fat.find(&mut esp, nvgsp_path) {
        Ok(entry) if !entry.is_dir && entry.size >= 16 => {
            let ext = match esp_fat.extent(&mut esp, nvgsp_path) {
                Ok(e) => e,
                Err(Error::Io) => return Err(Error::Io),
                Err(_) => return Err(Error::BundleInconsistent),
            };
            let mut head = [0u8; SECTOR];
            esp.read(ext.first_lba, &mut head)?;
            if !valid_nvgsp_header(&head[..16]) {
                return Err(Error::BundleInconsistent);
            }
            if let Some(want_bytes) = index.nvgsp_bytes {
                if u64::from(entry.size) != want_bytes {
                    return Err(Error::BundleInconsistent);
                }
            }
            if let Some(want_sha) = index.nvgsp_sha256 {
                let full = match esp_fat.read_file(&mut esp, nvgsp_path) {
                    Ok(v) => v,
                    Err(Error::Io) => return Err(Error::Io),
                    Err(_) => return Err(Error::BundleInconsistent),
                };
                let got_sha: [u8; 32] = Sha256::digest(&full).into();
                if got_sha != want_sha {
                    return Err(Error::BundleInconsistent);
                }
            }
        }
        Ok(_) => return Err(Error::BundleInconsistent),
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => {
            if index.nvgsp_sha256.is_some() && entry1_esp.iter().any(|p| p.eq_ignore_ascii_case(nvgsp_path)) {
                return Err(Error::BundleInconsistent);
            }
        }
    }
    Ok(())
}

/// Verifies staged slot FAT bundle & ESP firmware consistency before writing `LIMINE.CFG`.
pub fn verify_staged_bundle<D: BlockDev + ?Sized, I: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    image: &mut I,
    image_cfg: &str,
    index: &Index,
) -> Result<(), Error> {
    verify_slot_fat_modules(image, image_cfg)?;
    verify_esp_firmware(dev, sys, image_cfg, index)
}

/// Writes a verified image into the slot that is not running and points the menu at it
/// for one try. `booted` is the partition the running kernel came from. Returns the slot
/// written. Until the menu's last write the running system's menu is untouched, so a
/// failure anywhere before leaves every start as it was.
pub fn apply<D: BlockDev + ?Sized, I: BlockDev + ?Sized>(dev: &mut D, sys: &System, booted: Guid, index: &Index, image: &mut I, progress: &mut dyn FnMut(&str)) -> Result<Slot, Error> {
    apply_with_hooks(dev, sys, booted, index, image, progress, false, &mut |_, _| Ok(()))
}

/// Like [`apply`], running `before_menu(dev, sys)` only after the standby slot has been
/// written, read back, hash-verified, and bundle-verified (just before `LIMINE.CFG` commits).
pub fn apply_with_hooks<D: BlockDev + ?Sized, I: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    booted: Guid,
    index: &Index,
    image: &mut I,
    progress: &mut dyn FnMut(&str),
    staged_nvgsp_deferred: bool,
    before_menu: &mut dyn FnMut(&mut D, &System) -> Result<(), Error>,
) -> Result<Slot, Error> {
    let running = sys.slot_of(booted).ok_or(Error::Unsupported)?;
    let old = sys.read_menu(dev)?;
    let st = State::parse(&old)?;
    if index.version <= st.version || index.effective_epoch() < st.effective_epoch() {
        return Err(Error::Older);
    }
    // The menu already starts the other slot next: overwriting it now could leave the
    // default entry on a half-written image that fails before Files can fall back.
    if st.trial == Trial::Pending { return Err(Error::Pending); }
    let target = running.other();
    let (extent, guid) = sys.slot(target);
    let sectors = index.bytes / SECTOR as u64;
    if image.sectors() < sectors { return Err(Error::BadSignature); }
    if sectors > extent.sectors { return Err(Error::NoSpace); }
    progress("checking the image");
    if !hash_all(image, 0, index.bytes)?.matches(index) { return Err(Error::BadSignature); }
    let cfg = {
        let mut img_win = Window::new(image, 0, sectors)?;
        let img = Fat::open(&mut img_win)?;
        let cfg = String::from_utf8(img.read_file(&mut img_win, "/limine.cfg")?).map_err(|_| Error::Corrupt)?;
        verify_slot_fat_modules(&mut img_win, &cfg)?;
        cfg
    };
    verify_esp_firmware_inner(dev, sys, &cfg, index, staged_nvgsp_deferred)?;
    let mut menu = update_menu(&old, &cfg, (target, guid), booted, index.version)?;
    {
        let mut new_st = State::parse(&menu)?;
        new_st.epoch = st.effective_epoch();
        new_st.prev_epoch = st.effective_epoch();
        new_st.candidate_epoch = index.effective_epoch();
        menu = restate(&menu, &new_st)?;
    }
    progress("writing the other system slot");
    let mut buf = vec![0u8; CHUNK * SECTOR];
    let mut done = 0;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        let dst_lba = extent.first.checked_add(done).ok_or(Error::Invalid)?;
        image.read(done, &mut buf[..n * SECTOR])?;
        dev.write(dst_lba, &buf[..n * SECTOR])?;
        done += n as u64;
    }
    progress("reading the slot back");
    if !hash_all(dev, extent.first, index.bytes)?.matches(index) { return Err(Error::Io); }
    before_menu(dev, sys)?;
    progress("pointing the boot menu at it");
    sys.write_menu(dev, &menu)?;
    Ok(target)
}

/// Applies a verified Patchwork [`DeltaChunkPlan`] from the active running slot directly
/// into the standby slot in streaming sector chunks, verifies the full target image digests
/// and bundle consistency, and arms the boot menu with `attempts = DEFAULT_EARLY_ATTEMPTS`.
///
/// Returns `Err(Error::DeltaBaseMismatch)` if the running slot's hash differs from
/// `plan.source_image_sha256` so the caller can safely fall back to a full image.
#[cfg(feature = "hybrid-ota")]
pub fn apply_delta_plan<D: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    booted: Guid,
    index: &Index,
    plan: &patchwork::ota_delta_server::DeltaChunkPlan,
    progress: &mut dyn FnMut(&str),
) -> Result<Slot, Error> {
    apply_delta_plan_with_hooks(dev, sys, booted, index, plan, progress, false, &mut |_, _, _| Ok(()), &mut |_, _| Ok(()))
}

/// Like [`apply_delta_plan`], with a caller-supplied pre-menu validation hook over
/// `(dev, dst_first_lba, target_bytes)` after read-back verification succeeds.
#[cfg(feature = "hybrid-ota")]
pub fn apply_delta_plan_checked<D: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    booted: Guid,
    index: &Index,
    plan: &patchwork::ota_delta_server::DeltaChunkPlan,
    progress: &mut dyn FnMut(&str),
    post_verify: &mut dyn FnMut(&mut D, u64, u64) -> Result<(), Error>,
) -> Result<Slot, Error> {
    apply_delta_plan_with_hooks(dev, sys, booted, index, plan, progress, false, post_verify, &mut |_, _| Ok(()))
}

/// Like [`apply_delta_plan_checked`], adding `before_menu(dev, sys)` after all slot & bundle
/// checks succeed (so staged ESP firmware like `NVGSP.PAK` is never written before slot validation).
#[cfg(feature = "hybrid-ota")]
pub fn apply_delta_plan_with_hooks<D: BlockDev + ?Sized>(
    dev: &mut D,
    sys: &System,
    booted: Guid,
    index: &Index,
    plan: &patchwork::ota_delta_server::DeltaChunkPlan,
    progress: &mut dyn FnMut(&str),
    staged_nvgsp_deferred: bool,
    post_verify: &mut dyn FnMut(&mut D, u64, u64) -> Result<(), Error>,
    before_menu: &mut dyn FnMut(&mut D, &System) -> Result<(), Error>,
) -> Result<Slot, Error> {
    use patchwork::ota_delta_server::{constant_time_eq, sha256, DeltaChunk};

    let running = sys.slot_of(booted).ok_or(Error::Unsupported)?;
    let old = sys.read_menu(dev)?;
    let st = State::parse(&old)?;
    if index.version <= st.version || index.effective_epoch() < st.effective_epoch() {
        return Err(Error::Older);
    }
    if st.trial == Trial::Pending {
        return Err(Error::Pending);
    }
    if let Some(expected_plan_digest) = index.delta_plan_sha256 {
        if !constant_time_eq(&plan.canonical_digest(), &expected_plan_digest) {
            return Err(Error::BadSignature);
        }
    }
    if let Some(expected_src_sha) = index.source_sha256 {
        if !constant_time_eq(&plan.source_image_sha256, &expected_src_sha) {
            return Err(Error::BadSignature);
        }
    }
    if plan.target_image_size != index.bytes
        || !constant_time_eq(&plan.target_image_sha256, &index.sha256)
    {
        return Err(Error::BadSignature);
    }
    if plan.source_image_size == 0
        || plan.source_image_size % SECTOR as u64 != 0
        || plan.target_image_size == 0
        || plan.target_image_size % SECTOR as u64 != 0
    {
        return Err(Error::Corrupt);
    }

    let (src_extent, _) = sys.slot(running);
    let target = running.other();
    let (dst_extent, dst_guid) = sys.slot(target);
    let src_sectors = plan.source_image_size / SECTOR as u64;
    let dst_sectors = plan.target_image_size / SECTOR as u64;
    if src_sectors > src_extent.sectors {
        return Err(Error::DeltaBaseMismatch);
    }
    if dst_sectors > dst_extent.sectors {
        return Err(Error::NoSpace);
    }

    // Check active slot base hash before touching the standby slot.
    progress("checking active slot base hash");
    let actual_src = hash(dev, src_extent.first, plan.source_image_size)?;
    if !constant_time_eq(&actual_src, &plan.source_image_sha256) {
        return Err(Error::DeltaBaseMismatch);
    }

    // Stream delta chunks into a sector-aligned write buffer targeting `dst_extent`.
    progress("applying delta to standby slot");
    let buf_cap = CHUNK * SECTOR;
    let mut sector_buf = vec![0u8; buf_cap];
    let mut buf_used = 0usize;
    let mut dst_lba = 0u64;
    let mut total_written = 0u64;

    let flush_buf = |dev: &mut D, buf: &[u8], lba: &mut u64| -> Result<(), Error> {
        if buf.is_empty() {
            return Ok(());
        }
        if buf.len() % SECTOR != 0 {
            return Err(Error::Corrupt);
        }
        let n_sec = (buf.len() / SECTOR) as u64;
        let next_lba = lba.checked_add(n_sec).ok_or(Error::NoSpace)?;
        if next_lba > dst_sectors {
            return Err(Error::NoSpace);
        }
        let phys = dst_extent.first.checked_add(*lba).ok_or(Error::Invalid)?;
        dev.write(phys, buf)?;
        *lba = next_lba;
        Ok(())
    };

    for chunk in &plan.chunks {
        match chunk {
            DeltaChunk::CopyFromSlotA { src_offset, len } => {
                if src_offset.checked_add(*len).is_none_or(|e| e > plan.source_image_size) {
                    return Err(Error::Corrupt);
                }
                let mut rem = *len;
                let mut cur_off = *src_offset;
                let mut read_scratch = vec![0u8; SECTOR];
                while rem > 0 {
                    let cur_lba = cur_off / SECTOR as u64;
                    let intra = (cur_off % SECTOR as u64) as usize;
                    let src_phys = src_extent.first.checked_add(cur_lba).ok_or(Error::Invalid)?;
                    if intra == 0 && rem >= SECTOR as u64 && buf_used == 0 {
                        let max_copy = ((rem / SECTOR as u64).min(CHUNK as u64) as usize) * SECTOR;
                        dev.read(src_phys, &mut sector_buf[..max_copy])?;
                        flush_buf(dev, &sector_buf[..max_copy], &mut dst_lba)?;
                        cur_off += max_copy as u64;
                        rem -= max_copy as u64;
                        total_written = total_written.checked_add(max_copy as u64).ok_or(Error::Corrupt)?;
                    } else {
                        dev.read(src_phys, &mut read_scratch)?;
                        let take = rem.min((SECTOR - intra) as u64) as usize;
                        let space = buf_cap - buf_used;
                        let piece = take.min(space);
                        sector_buf[buf_used..buf_used + piece]
                            .copy_from_slice(&read_scratch[intra..intra + piece]);
                        buf_used += piece;
                        cur_off += piece as u64;
                        rem -= piece as u64;
                        total_written = total_written.checked_add(piece as u64).ok_or(Error::Corrupt)?;
                        if buf_used == buf_cap {
                            flush_buf(dev, &sector_buf[..buf_cap], &mut dst_lba)?;
                            buf_used = 0;
                        }
                    }
                }
            }
            DeltaChunk::PatchDeltaBytes { data, chunk_sha256 } => {
                if !constant_time_eq(&sha256(data), chunk_sha256) {
                    return Err(Error::BadSignature);
                }
                let mut off = 0usize;
                while off < data.len() {
                    let take = (data.len() - off).min(buf_cap - buf_used);
                    sector_buf[buf_used..buf_used + take].copy_from_slice(&data[off..off + take]);
                    buf_used += take;
                    off += take;
                    total_written = total_written.checked_add(take as u64).ok_or(Error::Corrupt)?;
                    if buf_used == buf_cap {
                        flush_buf(dev, &sector_buf[..buf_cap], &mut dst_lba)?;
                        buf_used = 0;
                    }
                }
            }
        }
    }
    if buf_used > 0 {
        flush_buf(dev, &sector_buf[..buf_used], &mut dst_lba)?;
    }
    if total_written != plan.target_image_size {
        return Err(Error::Corrupt);
    }

    progress("reading the slot back");
    if !hash_all(dev, dst_extent.first, index.bytes)?.matches(index) {
        return Err(Error::Io);
    }
    post_verify(dev, dst_extent.first, index.bytes)?;

    let cfg = {
        let mut slot_win = Window::new(dev, dst_extent.first, dst_sectors)?;
        let img = Fat::open(&mut slot_win)?;
        let cfg_bytes = img.read_file(&mut slot_win, "/limine.cfg")?;
        let cfg_str = String::from_utf8(cfg_bytes).map_err(|_| Error::Corrupt)?;
        verify_slot_fat_modules(&mut slot_win, &cfg_str)?;
        cfg_str
    };
    verify_esp_firmware_inner(dev, sys, &cfg, index, staged_nvgsp_deferred)?;
    before_menu(dev, sys)?;

    let mut menu = update_menu(&old, &cfg, (target, dst_guid), booted, index.version)?;
    {
        let mut new_st = State::parse(&menu)?;
        new_st.epoch = st.effective_epoch();
        new_st.prev_epoch = st.effective_epoch();
        new_st.candidate_epoch = index.effective_epoch();
        menu = restate(&menu, &new_st)?;
    }
    progress("pointing the boot menu at it");
    sys.write_menu(dev, &menu)?;
    Ok(target)
}

pub const READS_NEEDLE: &[u8] = b"sexos.sexfs.reads=";

fn entry_block(menu: &[u8], entry: u32) -> Option<String> {
    if entry == 0 { return None; }
    let text = core::str::from_utf8(menu).ok()?;
    let mut n = 0u32;
    let mut out = String::new();
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with(':') && !t.starts_with("::") {
            n += 1;
            if n > entry { break; }
        }
        if n == entry {
            out.push_str(line);
            out.push('\n');
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn scan_file_reads<D: BlockDev + ?Sized>(f: &Fat, dev: &mut D, path: &str, best: &mut u32) -> Result<(), Error> {
    let of = match f.open_file(dev, path) {
        Ok(o) => o,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(()),
    };
    const SCAN_CHUNK: usize = 64 * 1024;
    let keep = READS_NEEDLE.len();
    let mut buf = vec![0u8; SCAN_CHUNK + keep + 16];
    let (mut off, mut carry) = (0u64, 0usize);
    while off < of.size {
        let n = f.read_at(dev, &of, off, &mut buf[carry..carry + SCAN_CHUNK])?;
        if n == 0 { break; }
        let end = carry + n;
        let mut i = 0usize;
        while i + keep < end {
            if &buf[i..i + keep] == READS_NEEDLE && buf[i + keep].is_ascii_digit() {
                let mut val = 0u32;
                let mut j = i + keep;
                while j < end && buf[j].is_ascii_digit() {
                    val = val.saturating_mul(10).saturating_add((buf[j] - b'0') as u32);
                    j += 1;
                }
                if val > 0 { *best = (*best).max(val); }
            }
            i += 1;
        }
        let tail = end.min(keep + 15);
        buf.copy_within(end - tail..end, 0);
        carry = tail;
        off += n as u64;
    }
    Ok(())
}

/// Scans the boot slot's kernel and service modules for `sexos.sexfs.reads=N`.
/// Returns `1` when no mark is present (matching `sexfiles::updater`).
pub fn slot_sexfs_reads<D: BlockDev + ?Sized>(dev: &mut D, slot: Extent) -> Result<u32, Error> {
    let mut win = Window::new(dev, slot.first, slot.sectors)?;
    let f = Fat::open(&mut win)?;
    let cfg_bytes = f.read_file(&mut win, "/limine.cfg")?;
    let cfg = core::str::from_utf8(&cfg_bytes).map_err(|_| Error::Corrupt)?;
    let mut paths: Vec<String> = Vec::new();
    for line in cfg.lines() {
        let t = line.trim();
        for prefix in ["KERNEL_PATH=", "MODULE_PATH="] {
            if let Some(rest) = t.strip_prefix(prefix) {
                let val = rest.split('#').next().unwrap_or(rest).trim();
                if val.contains("boot.img") || val.starts_with(crate::install::ESP_PATH_PREFIX) {
                    continue;
                }
                if let Some(rel) = val.strip_prefix("boot:///") {
                    let p = format!("/{rel}");
                    if !paths.contains(&p) { paths.push(p); }
                }
            }
        }
    }
    let default_files = String::from("/servers/sexfiles");
    if !paths.contains(&default_files) {
        paths.push(default_files);
    }
    let mut best = 1u32;
    for p in &paths {
        scan_file_reads(&f, &mut win, p, &mut best)?;
    }
    Ok(best)
}

/// Safely rolls back to the previous system slot (`st.prev` / `st.current.other()`),
/// even when the running update was already confirmed (`Trial::None`) at the same security epoch.
///
/// Verifies:
/// 1. `LIMINE.CFG` has a valid `prev` entry pointing to the sibling slot's GUID,
/// 2. the rollback epoch rule (`st.rollback_epoch_allows()`): a version-tracked
///    epoch rise allows the one-slot rollback, an explicit security-epoch bump does not,
/// 3. any ESP files required by that entry exist on the ESP,
/// 4. the sibling slot holds a readable, valid SexOS boot image, and
/// 5. the sibling slot's `sexos.sexfs.reads=N` mark supports `/store`'s `sexfs` version,
/// before rewriting `LIMINE.CFG` (`DEFAULT_ENTRY = prev`, `trial = failed`).
pub fn rollback<D: BlockDev + ?Sized>(dev: &mut D, sys: &System, disk_sexfs_version: Option<u32>) -> Result<Slot, Error> {
    let menu = sys.read_menu(dev)?;
    let st = State::parse(&menu)?;
    if st.prev == 0 {
        return Err(Error::NotFound);
    }
    if !st.rollback_epoch_allows() {
        return Err(Error::Older);
    }
    let target = st.current.other();
    let (target_ext, target_guid) = sys.slot(target);
    let mark = format!("guid://{}/", core::str::from_utf8(&target_guid.text()).unwrap());
    let Some(block) = entry_block(&menu, st.prev) else {
        return Err(Error::NotFound);
    };
    if !block.contains(&mark) {
        return Err(Error::NotFound);
    }
    {
        let mut esp = Window::new(dev, sys.esp.first, sys.esp.sectors)?;
        let f = Fat::open(&mut esp)?;
        for path in esp_files(&menu, st.prev) {
            match f.find(&mut esp, &path) {
                Ok(e) if !e.is_dir => {}
                Err(Error::Io) => return Err(Error::Io),
                _ => return Err(Error::NotFound),
            }
        }
    }
    match crate::install::probe_slot(dev, target_ext)? {
        crate::install::SlotHealth::Healthy => {}
        crate::install::SlotHealth::Empty => return Err(Error::NotFound),
        crate::install::SlotHealth::Corrupt(_) => return Err(Error::Corrupt),
    }
    let required_format = match disk_sexfs_version {
        Some(v) => v,
        None => {
            let gpt = Gpt::read(dev)?;
            gpt.check()?;
            let store = gpt
                .find_type(crate::gpt::TYPE_SEXOS_DATA)
                .next()
                .map(|e| Extent { first: e.first(), sectors: e.sectors() });
            if let Some(store) = store {
                match crate::install::probe_store_sexfs(dev, store)? {
                    crate::install::StoreHealth::Healthy { version, .. } => version,
                    crate::install::StoreHealth::TooNew { version } => version,
                    crate::install::StoreHealth::Corrupt => return Err(Error::Corrupt),
                    crate::install::StoreHealth::Unformatted => 1,
                }
            } else {
                1
            }
        }
    };
    let reads = slot_sexfs_reads(dev, target_ext)?;
    if reads < required_format {
        return Err(Error::Unsupported);
    }
    let next = st.rollback()?;
    let new_menu = restate(&menu, &next)?;
    sys.write_menu(dev, &new_menu)?;
    Ok(target)
}

#[cfg(test)]
mod tests;
