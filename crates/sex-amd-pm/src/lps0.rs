// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The low-power S0 idle `_DSM`s on an AMD machine, in the order Linux runs them
//! (`drivers/acpi/x86/s2idle.c` at 007722b8211f, the `acpi_s2idle_vendor_amd()` branches).
//!
//! The device is the one with id `PNP0D80`. On an AMD CPU Linux evaluates two `_DSM`s on it,
//! both with revision 0 (`rev_id` stays 0 on AMD): AMD's (function 0's mask decides which of
//! screen off 4, entry 2, exit 3, screen on 5 run) and Microsoft's (screen off 3, entry 5,
//! exit 6, screen on 4, modern standby entry 7 / exit 8, "turn on display" 9). Intel's UUID
//! is never used on AMD. Function 0 must answer a buffer of 1 to 4 bytes; any other answer
//! means that `_DSM` is not there. Picasso-era devices (`_HID` `AMD0004`, `AMD0005`,
//! `AMDI0005`) number AMD's functions one too low: a mask above 3 is shifted left by one and
//! bit 0 set. The PMC callbacks (OS hint) run between the entry calls and the exit calls.

/// `e3f32452-febc-43ce-9039-932122d37721` in `_DSM` buffer byte order.
pub const UUID_AMD: [u8; 16] = [0x52, 0x24, 0xF3, 0xE3, 0xBC, 0xFE, 0xCE, 0x43, 0x90, 0x39, 0x93, 0x21, 0x22, 0xD3, 0x77, 0x21];
/// `11e00d56-ce64-47ce-837b-1f898f9aa461` in `_DSM` buffer byte order.
pub const UUID_MICROSOFT: [u8; 16] = [0x56, 0x0D, 0xE0, 0x11, 0x64, 0xCE, 0xCE, 0x47, 0x83, 0x7B, 0x1F, 0x89, 0x8F, 0x9A, 0xA4, 0x61];
/// The `_DSM` revision on AMD, for both UUIDs.
pub const REVISION: u64 = 0;

/// The device Linux's LPS0 scan handler takes (`lps0_device_ids`).
pub const DEVICE_ID: &str = "PNP0D80";

pub const AMD_ENTRY: u8 = 2;
pub const AMD_EXIT: u8 = 3;
pub const AMD_SCREEN_OFF: u8 = 4;
pub const AMD_SCREEN_ON: u8 = 5;

pub const MS_SCREEN_OFF: u8 = 3;
pub const MS_SCREEN_ON: u8 = 4;
pub const MS_ENTRY: u8 = 5;
pub const MS_EXIT: u8 = 6;
pub const MS_MODERN_STANDBY_ENTRY: u8 = 7;
pub const MS_MODERN_STANDBY_EXIT: u8 = 8;
pub const MS_TURN_ON_DISPLAY: u8 = 9;

/// `_HID`s whose AMD function mask is off by one (`amd_picasso` in `amd_hid_ids`).
pub const OFF_BY_ONE_HIDS: [&str; 3] = ["AMD0004", "AMD0005", "AMDI0005"];

/// What function 0 answered: the bytes of a buffer, or `None` for anything else (no `_DSM`,
/// an integer, a failed evaluation).
pub type Answer<'a> = Option<&'a [u8]>;

/// `validate_dsm`: the function mask, or `None` when that `_DSM` is not usable (Linux's
/// -EINVAL). Linux reads an `int` from the buffer; a buffer shorter than 4 bytes is read
/// here with the missing bytes as 0.
pub fn validate(answer: Answer) -> Option<i32> {
    let b = answer.filter(|b| !b.is_empty() && b.len() <= 4)?;
    let mut w = [0u8; 4];
    w[..b.len()].copy_from_slice(b);
    Some(i32::from_le_bytes(w))
}

/// Both masks as `lps0_device_attach` keeps them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Masks { pub amd: Option<i32>, pub microsoft: Option<i32> }

impl Masks {
    /// `hid` is the device's `_HID` (not its `_CID`s).
    pub fn new(amd: Answer, microsoft: Answer, hid: Option<&str>) -> Self {
        let mut amd = validate(amd);
        if let Some(m) = amd {
            if m > 0x3 && hid.map_or(false, |h| OFF_BY_ONE_HIDS.contains(&h)) { amd = Some((m << 1) | 0x1); }
        }
        Self { amd, microsoft: validate(microsoft) }
    }
    /// Linux uses the device unless both evaluations failed.
    pub fn attach(&self) -> bool { self.amd.is_some() || self.microsoft.is_some() }
    fn on(mask: Option<i32>) -> Option<u32> { mask.filter(|m| *m > 0).map(|m| m as u32) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Uuid { Amd, Microsoft }

impl Uuid {
    pub fn bytes(self) -> &'static [u8; 16] { match self { Uuid::Amd => &UUID_AMD, Uuid::Microsoft => &UUID_MICROSOFT } }
    pub fn name(self) -> &'static str { match self { Uuid::Amd => "amd", Uuid::Microsoft => "microsoft" } }
}

/// One step of suspend to idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Evaluate `_DSM(uuid, 0, function)`.
    Dsm(Uuid, u8),
    /// The LPS0 device handlers' `prepare` (PMC: start statistics, OS hint 1).
    Prepare,
    /// Their `check` after a wake (PMC: idle mask).
    Check,
    /// Their `restore` (PMC: OS hint 0, statistics).
    Restore,
}

/// At most this many steps in one direction.
pub const MAX_STEPS: usize = 8;

/// The steps in order: `acpi_s2idle_prepare_late_lps0` going down, `acpi_s2idle_check_lps0`
/// then `acpi_s2idle_restore_early_lps0` coming back. A `_DSM` call is left out when its
/// function's bit is clear (`acpi_sleep_run_lps0_dsm`).
pub fn plan(enter: bool, masks: &Masks) -> ([Option<Step>; MAX_STEPS], usize) {
    let (amd, ms) = (Masks::on(masks.amd), Masks::on(masks.microsoft));
    let mut out = [None; MAX_STEPS];
    let mut n = 0;
    let mut push = |s: Step| { out[n] = Some(s); n += 1; };
    let dsm = |push: &mut dyn FnMut(Step), uuid: Uuid, mask: Option<u32>, f: u8| {
        if let Some(m) = mask { if m & (1 << f) != 0 { push(Step::Dsm(uuid, f)); } }
    };
    if enter {
        dsm(&mut push, Uuid::Amd, amd, AMD_SCREEN_OFF);
        dsm(&mut push, Uuid::Microsoft, ms, MS_SCREEN_OFF);
        dsm(&mut push, Uuid::Amd, amd, AMD_ENTRY);
        dsm(&mut push, Uuid::Microsoft, ms, MS_MODERN_STANDBY_ENTRY);
        dsm(&mut push, Uuid::Microsoft, ms, MS_ENTRY);
        push(Step::Prepare);
    } else {
        push(Step::Check);
        push(Step::Restore);
        dsm(&mut push, Uuid::Amd, amd, AMD_EXIT);
        dsm(&mut push, Uuid::Microsoft, ms, MS_EXIT);
        dsm(&mut push, Uuid::Microsoft, ms, MS_TURN_ON_DISPLAY);
        dsm(&mut push, Uuid::Microsoft, ms, MS_MODERN_STANDBY_EXIT);
        dsm(&mut push, Uuid::Microsoft, ms, MS_SCREEN_ON);
        dsm(&mut push, Uuid::Amd, amd, AMD_SCREEN_ON);
    }
    (out, n)
}

/// What one direction ran: each step and whether it answered (a `_DSM` that evaluated, a
/// handler that reported success).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ran { pub steps: [Option<(Step, bool)>; MAX_STEPS], pub n: usize }

impl Ran {
    pub fn iter(&self) -> impl Iterator<Item = (Step, bool)> + '_ { self.steps[..self.n].iter().flatten().copied() }
}

/// Runs [`plan`]: `dsm` evaluates `_DSM(uuid, REVISION, function)` on the LPS0 device,
/// `handler` runs a PMC step. Nothing runs when the device was not attached.
pub fn run(enter: bool, masks: &Masks, mut dsm: impl FnMut(Uuid, u8) -> bool, mut handler: impl FnMut(Step) -> bool) -> Ran {
    let mut ran = Ran { steps: [None; MAX_STEPS], n: 0 };
    if !masks.attach() { return ran; }
    let (steps, n) = plan(enter, masks);
    for s in steps[..n].iter().flatten() {
        let ok = match *s { Step::Dsm(u, f) => dsm(u, f), other => handler(other) };
        ran.steps[ran.n] = Some((*s, ok));
        ran.n += 1;
    }
    ran
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(text: &str) -> [u8; 16] {
        let raw: Vec<u8> = text.split('-').collect::<String>().as_bytes().chunks(2)
            .map(|c| u8::from_str_radix(core::str::from_utf8(c).unwrap(), 16).unwrap()).collect();
        [raw[3], raw[2], raw[1], raw[0], raw[5], raw[4], raw[7], raw[6], raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]
    }

    fn steps(enter: bool, m: &Masks) -> Vec<Step> { let (s, n) = plan(enter, m); s[..n].iter().map(|s| s.unwrap()).collect() }

    #[test]
    fn uuid_byte_order() {
        assert_eq!(packed("e3f32452-febc-43ce-9039-932122d37721"), UUID_AMD);
        assert_eq!(packed("11e00d56-ce64-47ce-837b-1f898f9aa461"), UUID_MICROSOFT);
    }

    #[test]
    fn mask_validation() {
        assert_eq!(validate(Some(&[0x3F])), Some(0x3F));
        assert_eq!(validate(Some(&[0xFF, 0x03])), Some(0x3FF));
        assert_eq!(validate(Some(&[1, 0, 0, 0])), Some(1));
        assert_eq!(validate(Some(&[])), None);
        assert_eq!(validate(Some(&[1, 0, 0, 0, 0])), None);
        assert_eq!(validate(None), None);
        // A buffer with the top bit set is a negative int: attached, but never "> 0".
        let neg = Masks::new(Some(&[0, 0, 0, 0x80]), None, None);
        assert!(neg.attach());
        assert_eq!(steps(true, &neg), [Step::Prepare]);
        assert!(!Masks::new(None, None, None).attach());
        assert!(Masks::new(Some(&[0]), None, None).attach());
    }

    #[test]
    fn picasso_off_by_one() {
        // Picasso firmware says 0x1F meaning functions 1-5 numbered from 0.
        assert_eq!(Masks::new(Some(&[0x1F]), None, Some("AMDI0005")).amd, Some(0x3F));
        assert_eq!(Masks::new(Some(&[0x1F]), None, Some("AMD0004")).amd, Some(0x3F));
        // Not on later devices, nor at 3 or below, nor by _CID.
        assert_eq!(Masks::new(Some(&[0x1F]), None, Some("AMDI0007")).amd, Some(0x1F));
        assert_eq!(Masks::new(Some(&[0x03]), None, Some("AMDI0005")).amd, Some(0x03));
        assert_eq!(Masks::new(Some(&[0x1F]), None, None).amd, Some(0x1F));
    }

    #[test]
    fn amd_only_order() {
        let m = Masks::new(Some(&[0x3F]), None, Some("AMDI0007"));
        assert_eq!(steps(true, &m), [Step::Dsm(Uuid::Amd, 4), Step::Dsm(Uuid::Amd, 2), Step::Prepare]);
        assert_eq!(steps(false, &m), [Step::Check, Step::Restore, Step::Dsm(Uuid::Amd, 3), Step::Dsm(Uuid::Amd, 5)]);
    }

    #[test]
    fn amd_and_microsoft_order() {
        let m = Masks::new(Some(&[0x3F]), Some(&[0xFF, 0x03]), Some("AMDI0007"));
        use Uuid::{Amd, Microsoft};
        assert_eq!(steps(true, &m), [Step::Dsm(Amd, 4), Step::Dsm(Microsoft, 3), Step::Dsm(Amd, 2), Step::Dsm(Microsoft, 7),
            Step::Dsm(Microsoft, 5), Step::Prepare]);
        assert_eq!(steps(false, &m), [Step::Check, Step::Restore, Step::Dsm(Amd, 3), Step::Dsm(Microsoft, 6), Step::Dsm(Microsoft, 9),
            Step::Dsm(Microsoft, 8), Step::Dsm(Microsoft, 4), Step::Dsm(Amd, 5)]);
        // Functions firmware does not list are skipped one by one.
        let partial = Masks::new(Some(&[0b0001_0101]), Some(&[0b0000_1001]), None);
        assert_eq!(steps(true, &partial), [Step::Dsm(Amd, 4), Step::Dsm(Microsoft, 3), Step::Dsm(Amd, 2), Step::Prepare]);
        assert_eq!(steps(false, &partial), [Step::Check, Step::Restore]);
    }

    #[test]
    fn run_follows_plan() {
        let m = Masks::new(Some(&[0x3F]), None, None);
        let mut log = Vec::new();
        let ran = run(true, &m, |u, f| { log.push(alloc_fmt(u, f)); f != 2 }, |_| true);
        assert_eq!(log, ["amd:4", "amd:2"]);
        assert_eq!(ran.iter().collect::<Vec<_>>(), [(Step::Dsm(Uuid::Amd, 4), true), (Step::Dsm(Uuid::Amd, 2), false), (Step::Prepare, true)]);
        // No usable _DSM at all: Linux does not take the device, so no PMC step either.
        let none = run(true, &Masks::default(), |_, _| true, |_| panic!("no handler without a device"));
        assert_eq!(none.n, 0);
    }

    fn alloc_fmt(u: Uuid, f: u8) -> String { format!("{}:{}", u.name(), f) }

    #[test]
    fn microsoft_only_order() {
        let m = Masks::new(None, Some(&[0xFF, 0x03]), None);
        use Uuid::Microsoft;
        assert_eq!(steps(true, &m), [Step::Dsm(Microsoft, 3), Step::Dsm(Microsoft, 7), Step::Dsm(Microsoft, 5), Step::Prepare]);
        assert_eq!(steps(false, &m), [Step::Check, Step::Restore, Step::Dsm(Microsoft, 6), Step::Dsm(Microsoft, 9),
            Step::Dsm(Microsoft, 8), Step::Dsm(Microsoft, 4)]);
    }
}
