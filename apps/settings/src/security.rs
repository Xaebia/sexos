// SPDX-License-Identifier: GPL-3.0-only
//! Security / Keyholder timed grants (`Collar`) and per-app `Choke` firewall rules
//! state and pure policy operations for Tatami Settings (`SidebarView::Privacy`).

#[cfg(not(test))]
use alloc::format;
#[cfg(not(test))]
use alloc::string::{String, ToString};
#[cfg(not(test))]
use alloc::vec::Vec;
#[cfg(test)]
use std::format;
#[cfg(test)]
use std::string::{String, ToString};
#[cfg(test)]
use std::vec::Vec;
use sex_collar::{DiaryRecord, Right, Rule, TimedGrantError, TimedGrantStore};
use sex_net::firewall::{is_protected_recovery_program, Firewall};

pub const GRANT_TARGETS: [&str; 6] = [
    "kaleidoscope",
    "cabaret",
    "splicy",
    "streamtube",
    "broot",
    "spindle",
];

pub const GRANT_RIGHTS: [(Right, &[u8]); 5] = [
    (Right::Network, b"network"),
    (Right::Disks, b"disks"),
    (Right::Devices, b"devices"),
    (Right::Graft, b"graft"),
    (Right::Update, b"update"),
];

pub const GRANT_DURATIONS: [(u64, &[u8]); 4] = [
    (300, b"5m"),
    (900, b"15m"),
    (3600, b"1h"),
    (14_400, b"4h"),
];

pub const CHOKE_APPS: [&str; 6] = [
    "kaleidoscope",
    "streamtube",
    "cabaret",
    "web",
    "quil",
    "loom",
];

pub const CHOKE_TARGETS: [(&str, &[u8]); 4] = [
    ("any", b"any"),
    ("lan", b"lan"),
    ("loopback", b"loopback"),
    ("any:443", b":443"),
];

pub const DIARY_KEEP_LINES: usize = 16;

pub struct SecurityState {
    pub grants: TimedGrantStore,
    pub rules: Vec<Rule>,
    pub diary_lines: Vec<String>,
    pub grant_target_idx: usize,
    pub grant_right_idx: usize,
    pub grant_dur_idx: usize,
    pub firewall: Firewall,
    pub fw_app_idx: usize,
    pub fw_allow: bool,
    pub fw_dir_out: bool,
    pub fw_target_idx: usize,
    pub note: &'static [u8],
    pub note_bad: bool,
    pub loaded: bool,
    pub now_secs: u64,
}

impl SecurityState {
    pub const fn new() -> Self {
        Self {
            grants: TimedGrantStore::new(),
            rules: Vec::new(),
            diary_lines: Vec::new(),
            grant_target_idx: 0,
            grant_right_idx: 0,
            grant_dur_idx: 1,
            firewall: Firewall::empty(),
            fw_app_idx: 0,
            fw_allow: false,
            fw_dir_out: true,
            fw_target_idx: 1,
            note: b"",
            note_bad: false,
            loaded: false,
            now_secs: 0,
        }
    }

    /// Loads Collar grants, rules, audit diary tail, and Choke firewall rules.
    /// Returns `true` if expired Keyholder grants were auto-revoked and need saving.
    pub fn load(
        &mut self,
        grants_text: Option<&str>,
        collar_rules: Option<&str>,
        diary_text: Option<&str>,
        choke_text: Option<&str>,
        now: u64,
    ) -> bool {
        self.rules = collar_rules
            .and_then(|s| sex_collar::parse_rules(s).ok())
            .unwrap_or_default();
        self.grants = grants_text
            .and_then(|s| TimedGrantStore::parse(s).ok())
            .unwrap_or_else(TimedGrantStore::new);
        self.diary_lines = diary_text
            .map(|s| {
                let mut lines: Vec<String> = s
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(ToString::to_string)
                    .collect();
                if lines.len() > DIARY_KEEP_LINES {
                    let drop_n = lines.len() - DIARY_KEEP_LINES;
                    lines.drain(..drop_n);
                }
                lines
            })
            .unwrap_or_default();

        self.firewall = match choke_text.map(str::trim) {
            Some(s) if !s.is_empty() => Firewall::parse(s).unwrap_or_else(|_| Firewall::default_choke()),
            _ => Firewall::default_choke(),
        };
        self.loaded = true;
        self.now_secs = now;
        self.sweep_expired(now)
    }

    /// Auto-revokes expired Collar timed grants and records `"collar:auto_expired"` diary entries.
    pub fn sweep_expired(&mut self, now: u64) -> bool {
        self.now_secs = now;
        let expired = self.grants.sweep_expired(now);
        if expired.is_empty() {
            return false;
        }
        for rec in &expired {
            self.push_diary_record(rec);
        }
        self.note = b"Auto-revoked expired Keyholder elevation grant.";
        self.note_bad = false;
        true
    }

    pub fn issue_timed_grant(&mut self, caller_is_keyholder: bool, now: u64) -> bool {
        let target = GRANT_TARGETS[self.grant_target_idx % GRANT_TARGETS.len()];
        let (right, _) = GRANT_RIGHTS[self.grant_right_idx % GRANT_RIGHTS.len()];
        let (dur, _) = GRANT_DURATIONS[self.grant_dur_idx % GRANT_DURATIONS.len()];
        match self.grants.grant_elevation(
            caller_is_keyholder,
            true,
            &self.rules,
            right,
            target,
            dur,
            "tatami:keyholder",
            now,
        ) {
            Ok((_grant, rec)) => {
                self.push_diary_record(&rec);
                self.note = b"Issued timed Keyholder elevation grant.";
                self.note_bad = false;
                true
            }
            Err(err) => {
                self.set_grant_error(err);
                false
            }
        }
    }

    pub fn extend_grant(
        &mut self,
        caller_is_keyholder: bool,
        id: u64,
        extra_secs: u64,
        now: u64,
    ) -> bool {
        match self.grants.extend_elevation(
            caller_is_keyholder,
            true,
            &self.rules,
            id,
            extra_secs,
            now,
        ) {
            Ok((_grant, rec)) => {
                self.push_diary_record(&rec);
                self.note = b"Extended Keyholder timed grant.";
                self.note_bad = false;
                true
            }
            Err(err) => {
                self.set_grant_error(err);
                false
            }
        }
    }

    pub fn revoke_grant(&mut self, caller_is_keyholder: bool, id: u64, now: u64) -> bool {
        match self
            .grants
            .revoke_elevation(caller_is_keyholder, true, id, now)
        {
            Ok(rec) => {
                self.push_diary_record(&rec);
                self.note = b"Revoked Keyholder timed grant.";
                self.note_bad = false;
                true
            }
            Err(err) => {
                self.set_grant_error(err);
                false
            }
        }
    }

    fn set_grant_error(&mut self, err: TimedGrantError) {
        self.note = match err {
            TimedGrantError::PermissionDenied => b"Keyholder authentication required to modify grants.",
            TimedGrantError::RuleDenied => b"Denied by Collar rule policy (/system/collar/rules).",
            TimedGrantError::Expired => b"Cannot extend an already expired grant.",
            TimedGrantError::Revoked => b"Grant is already revoked.",
            TimedGrantError::Full => b"Timed grant table is full.",
            _ => b"Could not update Keyholder timed grant.",
        };
        self.note_bad = true;
    }

    pub fn add_firewall_rule(&mut self) -> bool {
        let app = CHOKE_APPS[self.fw_app_idx % CHOKE_APPS.len()];
        if !self.fw_allow && is_protected_recovery_program(app.as_bytes()) {
            self.note = b"Recovery tools (Spindle/Tether) cannot be blocked.";
            self.note_bad = true;
            return false;
        }
        let action = if self.fw_allow { "allow" } else { "deny" };
        let dir = if self.fw_dir_out { "out" } else { "listen" };
        let (target, _) = CHOKE_TARGETS[self.fw_target_idx % CHOKE_TARGETS.len()];
        let line = format!("{app} {action} {dir} {target}");
        match self.firewall.add_line(&line) {
            Ok(()) => {
                self.note = b"Saved Choke firewall rule.";
                self.note_bad = false;
                true
            }
            Err(_) => {
                self.note = b"Choke rule table full or invalid.";
                self.note_bad = true;
                false
            }
        }
    }

    pub fn toggle_firewall_rule(&mut self, idx: usize) -> bool {
        if self.firewall.toggle_at(idx) {
            self.note = b"Updated Choke firewall rule.";
            self.note_bad = false;
            true
        } else {
            self.note = b"Protected recovery allow rules cannot be denied.";
            self.note_bad = true;
            false
        }
    }

    pub fn remove_firewall_rule(&mut self, idx: usize) -> bool {
        if self.firewall.remove_at(idx) {
            self.note = b"Removed Choke firewall rule.";
            self.note_bad = false;
            true
        } else {
            self.note = b"Protected recovery allow rules cannot be removed.";
            self.note_bad = true;
            false
        }
    }

    pub fn reset_firewall_defaults(&mut self) {
        self.firewall = Firewall::default_choke();
        self.note = b"Restored default Choke firewall rules.";
        self.note_bad = false;
    }

    pub fn push_diary_record(&mut self, rec: &DiaryRecord) {
        let line = format!(
            "at={} {} {} target={} until={} actor={}",
            rec.at,
            rec.effect.as_str(),
            rec.right.as_str(),
            rec.target,
            rec.expires_at,
            rec.actor
        );
        self.diary_lines.push(line);
        if self.diary_lines.len() > DIARY_KEEP_LINES {
            let drop_n = self.diary_lines.len() - DIARY_KEEP_LINES;
            self.diary_lines.drain(..drop_n);
        }
    }

    pub fn encode_diary(&self) -> String {
        let mut out = String::new();
        for l in &self.diary_lines {
            out.push_str(l);
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_net::firewall::{Address as FwAddr, Direction as FwDir, PolicyVerdict};

    #[test]
    fn keyholder_timed_grants_enforce_auth_extend_and_auto_expire() {
        let mut sec = SecurityState::new();
        // Missing files on an upgraded machine keep default Spindle/Tether allow rules cleanly.
        assert!(!sec.load(None, None, None, None, 100));
        assert!(sec
            .firewall
            .check_policy(Some(b"spindle"), true, FwDir::Out, Some(FwAddr::V4([10, 0, 0, 5])), 8080)
            .is_allowed());

        // Non-keyholder caller refused (Rule 3).
        assert!(!sec.issue_timed_grant(false, 100));
        assert!(sec.note_bad);
        assert!(sec.grants.grants.is_empty());

        // Keyholder issues 15m grant (idx 1 = 900s).
        assert!(sec.issue_timed_grant(true, 100));
        assert!(!sec.note_bad);
        assert_eq!(sec.grants.grants.len(), 1);
        let id = sec.grants.grants[0].id;
        assert_eq!(sec.grants.grants[0].expires_at, 1000);

        // Extend by 5m.
        assert!(sec.extend_grant(true, id, 300, 500));
        assert_eq!(sec.grants.grants[0].expires_at, 1300);

        // Auto-revoke on expiry at t=1300.
        assert!(sec.sweep_expired(1300));
        assert!(sec.grants.grants[0].revoked);
        assert!(sec
            .diary_lines
            .iter()
            .any(|l| l.contains("collar:auto_expired")));

        // Issue a second grant and revoke manually.
        assert!(sec.issue_timed_grant(true, 1305));
        let id2 = sec.grants.grants[1].id;
        assert!(sec.revoke_grant(true, id2, 1310));
        assert!(sec.grants.grants[1].revoked);
    }

    #[test]
    fn choke_rules_editor_blocks_apps_and_protects_recovery() {
        let mut sec = SecurityState::new();
        sec.load(None, None, None, None, 50);
        let base_count = sec.firewall.len();
        assert!(base_count >= 3);

        // Protected spindle allow rule at idx 0 cannot be toggled to deny or removed (Rule 2).
        assert!(!sec.toggle_firewall_rule(0));
        assert!(!sec.remove_firewall_rule(0));
        assert_eq!(sec.firewall.len(), base_count);

        // Add deny LAN rule for kaleidoscope (fw_app_idx=0, fw_allow=false, fw_dir_out=true, fw_target_idx=1="lan").
        assert!(sec.add_firewall_rule());
        assert_eq!(sec.firewall.len(), base_count + 1);
        let lan_deny = sec.firewall.check_policy(
            Some(b"kaleidoscope"),
            true,
            FwDir::Out,
            Some(FwAddr::V4([192, 168, 1, 20])),
            80,
        );
        assert!(matches!(lan_deny, PolicyVerdict::Deny { .. }));

        // Absent +net permission -> default deny even if no Choke deny rule matches.
        let no_perm = sec.firewall.check_policy(
            Some(b"quil"),
            false,
            FwDir::Out,
            Some(FwAddr::V4([93, 184, 216, 34])),
            443,
        );
        assert!(matches!(
            no_perm,
            PolicyVerdict::Deny {
                reason: sex_net::firewall::DenyKind::PermissionAbsent,
                ..
            }
        ));

        // Toggle user-added rule and remove it.
        assert!(sec.toggle_firewall_rule(base_count));
        assert!(sec
            .firewall
            .check_policy(
                Some(b"kaleidoscope"),
                true,
                FwDir::Out,
                Some(FwAddr::V4([192, 168, 1, 20])),
                80,
            )
            .is_allowed());
        assert!(sec.remove_firewall_rule(base_count));
        assert_eq!(sec.firewall.len(), base_count);
    }
}
