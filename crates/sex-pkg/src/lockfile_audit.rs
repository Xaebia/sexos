// SPDX-License-Identifier: GPL-3.0-only
//! Software Bill of Materials (SBOM) generator and lockfile security auditor.
//!
//! Evaluates locked dependencies against SPDX license allowlists, security advisory version
//! ranges, yanked flags, and duplicate-major bloat, and exports a compact CycloneDX 1.5-lite
//! JSON SBOM.

use crate::Version;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

/// Default permissive SPDX license identifiers allowed by [`LicensePolicy::default_permissive`].
pub const DEFAULT_SPDX_ALLOWLIST: [&str; 6] = [
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
];

/// A single locked dependency record from a lockfile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockedCrate {
    pub name: String,
    pub version: Version,
    /// SPDX license expression (e.g. `"MIT"`, `"MIT OR Apache-2.0"`, `"BSD-3-Clause"`).
    pub license: String,
    /// Hex-encoded SHA-256 checksum of the locked crate archive.
    pub checksum: String,
    /// Source registry or repository URI.
    pub source: String,
    /// Whether the registry marked this version as yanked.
    pub yanked: bool,
    /// Direct dependency `bom-ref`s or `"name@version"` identifiers.
    pub dependencies: Vec<String>,
}

impl LockedCrate {
    /// Creates a new non-yanked [`LockedCrate`] with default SexPkg registry source.
    pub fn new(
        name: impl Into<String>,
        version: Version,
        license: impl Into<String>,
        checksum: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            version,
            license: license.into(),
            checksum: checksum.into(),
            source: String::from("registry+sexpkg"),
            yanked: false,
            dependencies: Vec::new(),
        }
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }

    pub fn with_yanked(mut self, yanked: bool) -> Self {
        self.yanked = yanked;
        self
    }

    pub fn with_dependencies(mut self, dependencies: Vec<String>) -> Self {
        self.dependencies = dependencies;
        self
    }

    /// Canonical CycloneDX `bom-ref` identifier: `"<name>@<version>"`.
    pub fn bom_ref(&self) -> String {
        format!("{}@{}", self.name, self.version)
    }
}

/// Severity classification for a [`AdvisoryRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Low,
    Medium,
    High,
    Critical,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Low => "low",
            Severity::Medium => "medium",
            Severity::High => "high",
            Severity::Critical => "critical",
        }
    }
}

/// A security advisory matching a crate across an optional version range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdvisoryRule {
    /// Advisory ID (e.g. `"RUSTSEC-2026-0042"` or `"CVE-2026-9999"`).
    pub id: String,
    /// Target crate name.
    pub crate_name: String,
    /// Inclusive lower bound of affected versions (`version >= min_affected`).
    pub min_affected: Option<Version>,
    /// Exclusive upper bound of affected versions (`version < patched_version`).
    pub patched_version: Option<Version>,
    /// Optional inclusive upper bound of affected versions (`version <= max_affected`).
    pub max_affected: Option<Version>,
    pub severity: Severity,
    pub title: String,
}

impl AdvisoryRule {
    /// Returns `true` if `(crate_name, version)` falls inside this advisory's affected range.
    pub fn matches(&self, crate_name: &str, version: Version) -> bool {
        if self.crate_name != crate_name {
            return false;
        }
        if let Some(min) = self.min_affected {
            if version < min {
                return false;
            }
        }
        if let Some(patched) = self.patched_version {
            if version >= patched {
                return false;
            }
        }
        if let Some(max) = self.max_affected {
            if version > max {
                return false;
            }
        }
        true
    }
}

/// SPDX license allowlist policy supporting `OR`, `AND`, `/`, and parenthesized expressions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LicensePolicy {
    allowed: Vec<String>,
    allow_unlicensed: bool,
}

impl Default for LicensePolicy {
    fn default() -> Self {
        Self::default_permissive()
    }
}

impl LicensePolicy {
    /// Creates the default permissive policy allowing `MIT`, `Apache-2.0`, `BSD-2-Clause`,
    /// `BSD-3-Clause`, `ISC`, and `Zlib`.
    pub fn default_permissive() -> Self {
        Self {
            allowed: DEFAULT_SPDX_ALLOWLIST
                .iter()
                .map(|&s| String::from(s))
                .collect(),
            allow_unlicensed: false,
        }
    }

    /// Creates a policy with an explicit allowlist of SPDX identifiers.
    pub fn new(allowed: Vec<String>) -> Self {
        Self {
            allowed,
            allow_unlicensed: false,
        }
    }

    /// Adds an additional allowed SPDX identifier.
    pub fn allow(mut self, spdx_id: impl Into<String>) -> Self {
        self.allowed.push(spdx_id.into());
        self
    }

    /// Configures whether empty/missing license strings are permitted.
    pub fn allow_unlicensed(mut self, allow: bool) -> Self {
        self.allow_unlicensed = allow;
        self
    }

    /// Returns the configured allowlist.
    pub fn allowed_licenses(&self) -> &[String] {
        &self.allowed
    }

    /// Evaluates an SPDX license expression against this policy.
    ///
    /// Supports `OR` (and legacy `/`), `AND`, and parentheses, with `AND` binding tighter than `OR`.
    pub fn is_allowed(&self, expr: &str) -> bool {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return self.allow_unlicensed;
        }
        // Fast path: atomic SPDX identifier with no parens, '/', or whitespace.
        if !trimmed
            .bytes()
            .any(|b| b == b'(' || b == b')' || b == b'/' || b.is_ascii_whitespace())
        {
            return self.allowed.iter().any(|a| a.eq_ignore_ascii_case(trimmed));
        }
        if !parens_balanced_within(trimmed, 16) {
            return false;
        }
        self.eval_expr(trimmed, 0).unwrap_or(false)
    }

    fn eval_expr(&self, expr: &str, depth: usize) -> Option<bool> {
        if depth > 16 {
            return None;
        }
        let expr = strip_outer_parens(expr.trim());
        if expr.is_empty() {
            return None;
        }

        // Split on top-level `OR` or `/` first (lowest precedence) with zero heap allocation.
        // Evaluate ALL branches (no short-circuit) so malformed right-hand operands fail closed.
        let bytes = expr.as_bytes();
        {
            let mut paren = 0usize;
            let mut start = 0usize;
            let mut i = 0usize;
            let mut saw_or = false;
            let mut any_ok = false;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => paren += 1,
                    b')' => paren = paren.saturating_sub(1),
                    b'/' if paren == 0 => {
                        let part = expr[start..i].trim();
                        if part.is_empty() {
                            return None;
                        }
                        any_ok |= self.eval_expr(part, depth + 1)?;
                        saw_or = true;
                        start = i + 1;
                    }
                    _ if paren == 0
                        && i + 2 <= bytes.len()
                        && bytes[i..i + 2].eq_ignore_ascii_case(b"OR")
                        && (i > 0 && is_boundary(bytes, i - 1))
                        && is_boundary(bytes, i + 2) =>
                    {
                        let part = expr[start..i].trim();
                        if part.is_empty() {
                            return None;
                        }
                        any_ok |= self.eval_expr(part, depth + 1)?;
                        saw_or = true;
                        i += 2;
                        start = i;
                        continue;
                    }
                    _ => {}
                }
                i += 1;
            }
            if saw_or {
                let tail = expr[start..].trim();
                if tail.is_empty() {
                    return None;
                }
                any_ok |= self.eval_expr(tail, depth + 1)?;
                return Some(any_ok);
            }
        }

        // Split on top-level `AND` next with zero heap allocation.
        {
            let mut paren = 0usize;
            let mut start = 0usize;
            let mut i = 0usize;
            let mut saw_and = false;
            let mut all_ok = true;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => paren += 1,
                    b')' => paren = paren.saturating_sub(1),
                    _ if paren == 0
                        && i + 3 <= bytes.len()
                        && bytes[i..i + 3].eq_ignore_ascii_case(b"AND")
                        && (i > 0 && is_boundary(bytes, i - 1))
                        && is_boundary(bytes, i + 3) =>
                    {
                        let part = expr[start..i].trim();
                        if part.is_empty() {
                            return None;
                        }
                        all_ok &= self.eval_expr(part, depth + 1)?;
                        saw_and = true;
                        i += 3;
                        start = i;
                        continue;
                    }
                    _ => {}
                }
                i += 1;
            }
            if saw_and {
                let tail = expr[start..].trim();
                if tail.is_empty() {
                    return None;
                }
                all_ok &= self.eval_expr(tail, depth + 1)?;
                return Some(all_ok);
            }
        }

        // Atomic SPDX identifier.
        Some(self.allowed.iter().any(|a| a.eq_ignore_ascii_case(expr)))
    }
}

fn parens_balanced_within(s: &str, max_depth: usize) -> bool {
    let mut depth = 0usize;
    for &b in s.as_bytes() {
        match b {
            b'(' => {
                depth += 1;
                if depth > max_depth {
                    return false;
                }
            }
            b')' => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    depth == 0
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let bytes = s.as_bytes();
        if bytes.len() >= 2 && bytes[0] == b'(' && bytes[bytes.len() - 1] == b')' {
            let mut depth = 0usize;
            let mut wraps_whole = true;
            for (i, &b) in bytes.iter().enumerate() {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 && i + 1 < bytes.len() {
                            wraps_whole = false;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if wraps_whole && depth == 0 {
                s = s[1..s.len() - 1].trim();
                continue;
            }
        }
        return s;
    }
}

fn is_boundary(bytes: &[u8], idx: usize) -> bool {
    bytes
        .get(idx)
        .is_none_or(|&b| b.is_ascii_whitespace() || b == b'(' || b == b')')
}

/// Compatibility major key: `(major, 0)` for `>= 1.0`, `(0, minor)` for `0.x`.
fn compat_major(v: Version) -> (u32, u32) {
    if v.0[0] == 0 {
        (0, v.0[1])
    } else {
        (v.0[0], 0)
    }
}

/// Individual policy or security violation detected during a lockfile audit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditFinding {
    ForbiddenLicense {
        crate_name: String,
        version: Version,
        license: String,
    },
    YankedCrate {
        crate_name: String,
        version: Version,
    },
    SecurityAdvisory {
        crate_name: String,
        version: Version,
        advisory_id: String,
        severity: Severity,
        title: String,
    },
    DuplicateMajor {
        crate_name: String,
        versions: Vec<Version>,
    },
}

/// Structured result of auditing a lockfile dependency graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AuditReport {
    pub total_crates: usize,
    pub forbidden_licenses: Vec<AuditFinding>,
    pub yanked_crates: Vec<AuditFinding>,
    pub advisories: Vec<AuditFinding>,
    pub duplicate_majors: Vec<AuditFinding>,
}

impl AuditReport {
    /// Returns `true` when zero findings of any kind were reported.
    pub fn is_clean(&self) -> bool {
        self.forbidden_licenses.is_empty()
            && self.yanked_crates.is_empty()
            && self.advisories.is_empty()
            && self.duplicate_majors.is_empty()
    }

    /// Returns `true` if any license violation, yanked crate, or security advisory was found.
    pub fn has_blocking_issues(&self) -> bool {
        !self.forbidden_licenses.is_empty()
            || !self.yanked_crates.is_empty()
            || !self.advisories.is_empty()
    }

    /// Total number of findings across all categories.
    pub fn total_findings(&self) -> usize {
        self.forbidden_licenses.len()
            + self.yanked_crates.len()
            + self.advisories.len()
            + self.duplicate_majors.len()
    }
}

/// Lockfile security auditor and CycloneDX-lite SBOM exporter.
#[derive(Clone, Debug, Default)]
pub struct LockfileAuditor {
    pub license_policy: LicensePolicy,
    pub advisories: Vec<AdvisoryRule>,
}

impl LockfileAuditor {
    /// Creates an auditor with a custom [`LicensePolicy`].
    pub fn new(license_policy: LicensePolicy) -> Self {
        Self {
            license_policy,
            advisories: Vec::new(),
        }
    }

    /// Creates an auditor configured with [`LicensePolicy::default_permissive`].
    pub fn with_default_policy() -> Self {
        Self::new(LicensePolicy::default_permissive())
    }

    /// Registers a security advisory rule.
    pub fn add_advisory(&mut self, rule: AdvisoryRule) {
        self.advisories.push(rule);
    }

    /// Audits `crates` for forbidden licenses, yanked versions, matching security advisories,
    /// and duplicate-major dependency bloat.
    pub fn audit(&self, crates: &[LockedCrate]) -> AuditReport {
        let mut report = AuditReport {
            total_crates: crates.len(),
            ..AuditReport::default()
        };

        let advisories_by_crate: BTreeMap<&str, Vec<&AdvisoryRule>> = if self.advisories.is_empty()
        {
            BTreeMap::new()
        } else {
            let mut map: BTreeMap<&str, Vec<&AdvisoryRule>> = BTreeMap::new();
            for rule in &self.advisories {
                map.entry(rule.crate_name.as_str()).or_default().push(rule);
            }
            map
        };

        let mut by_name: BTreeMap<&str, Vec<Version>> = BTreeMap::new();

        for krate in crates {
            by_name
                .entry(krate.name.as_str())
                .or_default()
                .push(krate.version);

            if !self.license_policy.is_allowed(&krate.license) {
                report
                    .forbidden_licenses
                    .push(AuditFinding::ForbiddenLicense {
                        crate_name: krate.name.clone(),
                        version: krate.version,
                        license: krate.license.clone(),
                    });
            }

            if krate.yanked {
                report.yanked_crates.push(AuditFinding::YankedCrate {
                    crate_name: krate.name.clone(),
                    version: krate.version,
                });
            }

            if let Some(rules) = advisories_by_crate.get(krate.name.as_str()) {
                for rule in rules {
                    if rule.matches(&krate.name, krate.version) {
                        report.advisories.push(AuditFinding::SecurityAdvisory {
                            crate_name: krate.name.clone(),
                            version: krate.version,
                            advisory_id: rule.id.clone(),
                            severity: rule.severity,
                            title: rule.title.clone(),
                        });
                    }
                }
            }
        }

        for (name, mut versions) in by_name {
            if versions.len() <= 1 {
                continue;
            }
            versions.sort_unstable();
            versions.dedup();
            let first_major = compat_major(versions[0]);
            if versions[1..].iter().any(|&v| compat_major(v) != first_major) {
                report.duplicate_majors.push(AuditFinding::DuplicateMajor {
                    crate_name: name.to_string(),
                    versions,
                });
            }
        }

        report
    }

    /// Emits a compact, deterministic CycloneDX 1.5-lite JSON SBOM for `crates`.
    pub fn export_cyclonedx_json(
        &self,
        project_name: &str,
        project_version: &str,
        crates: &[LockedCrate],
    ) -> String {
        let mut sorted: Vec<&LockedCrate> = crates.iter().collect();
        sorted.sort_unstable_by(|a, b| a.name.cmp(&b.name).then_with(|| a.version.cmp(&b.version)));

        let mut out = String::with_capacity(128 + sorted.len() * 256);
        out.push_str("{\"bomFormat\":\"CycloneDX\",\"specVersion\":\"1.5\",\"version\":1,\"metadata\":{\"component\":{\"type\":\"application\",\"name\":");
        push_json_str(&mut out, project_name);
        out.push_str(",\"version\":");
        push_json_str(&mut out, project_version);
        out.push_str("}},\"components\":[");

        for (idx, krate) in sorted.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"type\":\"library\",\"bom-ref\":\"");
            push_json_body(&mut out, &krate.name);
            out.push('@');
            let _ = write!(out, "{}", krate.version);
            out.push_str("\",\"name\":");
            push_json_str(&mut out, &krate.name);
            out.push_str(",\"version\":\"");
            let _ = write!(out, "{}", krate.version);
            out.push_str("\",\"purl\":\"pkg:cargo/");
            push_json_body(&mut out, &krate.name);
            out.push('@');
            let _ = write!(out, "{}", krate.version);
            out.push('"');

            let lic = krate.license.trim();
            if !lic.is_empty() {
                out.push_str(",\"licenses\":[{\"expression\":");
                push_json_str(&mut out, lic);
                out.push_str("}]");
            }
            let cksum = krate.checksum.trim();
            if !cksum.is_empty() {
                out.push_str(",\"hashes\":[{\"alg\":\"SHA-256\",\"content\":");
                push_json_str(&mut out, cksum);
                out.push_str("}]");
            }
            out.push('}');
        }

        out.push_str("],\"dependencies\":[");
        let mut dep_refs: Vec<&str> = Vec::new();
        for (idx, krate) in sorted.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"ref\":\"");
            push_json_body(&mut out, &krate.name);
            out.push('@');
            let _ = write!(out, "{}", krate.version);
            out.push_str("\",\"dependsOn\":[");
            dep_refs.clear();
            dep_refs.extend(krate.dependencies.iter().map(String::as_str));
            dep_refs.sort_unstable();
            for (d_idx, dep) in dep_refs.iter().enumerate() {
                if d_idx > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, dep);
            }
            out.push_str("]}");
        }
        out.push_str("]}");
        out
    }
}

#[inline]
fn push_json_body(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' || b == b'\\' || b < 0x20 {
            if start < i {
                out.push_str(&s[start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                c => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
            }
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

#[inline]
fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_body(out, s);
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn ver(s: &str) -> Version {
        Version::parse(s).expect("valid version")
    }

    #[test]
    fn spdx_license_policy_evaluates_allowlist_and_boolean_expressions() {
        let policy = LicensePolicy::default_permissive();

        assert!(policy.is_allowed("MIT"));
        assert!(policy.is_allowed("Apache-2.0"));
        assert!(policy.is_allowed("BSD-2-Clause"));
        assert!(policy.is_allowed("BSD-3-Clause"));
        assert!(policy.is_allowed("ISC"));
        assert!(policy.is_allowed("Zlib"));
        assert!(policy.is_allowed("MIT OR Apache-2.0"));
        assert!(policy.is_allowed("MIT/Apache-2.0"));
        assert!(policy.is_allowed("(MIT OR GPL-3.0-only) AND Zlib"));
        assert!(policy.is_allowed("GPL-3.0-only OR BSD-2-Clause"));

        assert!(!policy.is_allowed("GPL-3.0-only"));
        assert!(!policy.is_allowed("MIT AND GPL-3.0-only"));
        assert!(!policy.is_allowed("AGPL-3.0-only OR Proprietary"));
        assert!(!policy.is_allowed(""));
    }

    #[test]
    fn auditor_detects_forbidden_license_yanked_advisory_and_duplicate_major() {
        let mut auditor = LockfileAuditor::with_default_policy();
        auditor.add_advisory(AdvisoryRule {
            id: String::from("RUSTSEC-2026-0001"),
            crate_name: String::from("tls-lite"),
            min_affected: Some(ver("1.0.0")),
            patched_version: Some(ver("1.4.2")),
            max_affected: None,
            severity: Severity::Critical,
            title: String::from("Certificate chain verification bypass"),
        });

        let crates = vec![
            LockedCrate::new("sha2", ver("0.10.9"), "MIT OR Apache-2.0", "aaaa"),
            LockedCrate::new("tls-lite", ver("1.3.0"), "ISC", "bbbb").with_yanked(true),
            LockedCrate::new("tls-lite", ver("2.0.1"), "MIT", "cccc"),
            LockedCrate::new("copyleft-util", ver("0.4.0"), "AGPL-3.0-only", "dddd"),
        ];

        let report = auditor.audit(&crates);
        assert_eq!(report.total_crates, 4);
        assert!(!report.is_clean());
        assert!(report.has_blocking_issues());

        assert_eq!(report.forbidden_licenses.len(), 1);
        assert_eq!(
            report.forbidden_licenses[0],
            AuditFinding::ForbiddenLicense {
                crate_name: String::from("copyleft-util"),
                version: ver("0.4.0"),
                license: String::from("AGPL-3.0-only"),
            }
        );

        assert_eq!(report.yanked_crates.len(), 1);
        assert_eq!(
            report.yanked_crates[0],
            AuditFinding::YankedCrate {
                crate_name: String::from("tls-lite"),
                version: ver("1.3.0"),
            }
        );

        assert_eq!(report.advisories.len(), 1);
        assert_eq!(
            report.advisories[0],
            AuditFinding::SecurityAdvisory {
                crate_name: String::from("tls-lite"),
                version: ver("1.3.0"),
                advisory_id: String::from("RUSTSEC-2026-0001"),
                severity: Severity::Critical,
                title: String::from("Certificate chain verification bypass"),
            }
        );

        assert_eq!(report.duplicate_majors.len(), 1);
        assert_eq!(
            report.duplicate_majors[0],
            AuditFinding::DuplicateMajor {
                crate_name: String::from("tls-lite"),
                versions: vec![ver("1.3.0"), ver("2.0.1")],
            }
        );
        assert_eq!(report.total_findings(), 4);
    }

    #[test]
    fn clean_lockfile_passes_audit_without_findings() {
        let mut auditor = LockfileAuditor::with_default_policy();
        auditor.add_advisory(AdvisoryRule {
            id: String::from("RUSTSEC-2026-0002"),
            crate_name: String::from("sha2"),
            min_affected: None,
            patched_version: Some(ver("0.10.8")),
            max_affected: None,
            severity: Severity::High,
            title: String::from("Fixed in 0.10.8"),
        });

        let crates = vec![
            LockedCrate::new("sha2", ver("0.10.9"), "MIT OR Apache-2.0", "1111"),
            LockedCrate::new("zlib-rs", ver("1.2.0"), "Zlib", "2222"),
            LockedCrate::new("zlib-rs", ver("1.3.1"), "Zlib", "3333"),
        ];

        let report = auditor.audit(&crates);
        assert!(report.is_clean());
        assert!(!report.has_blocking_issues());
        assert_eq!(report.total_findings(), 0);
    }

    #[test]
    fn export_cyclonedx_json_produces_compact_deterministic_sbom() {
        let auditor = LockfileAuditor::with_default_policy();
        let crates = vec![
            LockedCrate::new("zlib-rs", ver("1.2.0"), "Zlib", "deadbeef")
                .with_dependencies(vec![String::from("core-mem@0.2")]),
            LockedCrate::new("core-mem", ver("0.2.0"), "MIT OR Apache-2.0", "cafebabe"),
        ];

        let json = auditor.export_cyclonedx_json("sex-pkg", "0.1.0", &crates);
        assert!(json.starts_with("{\"bomFormat\":\"CycloneDX\",\"specVersion\":\"1.5\",\"version\":1,"));
        assert!(json.contains("\"name\":\"sex-pkg\",\"version\":\"0.1.0\""));
        assert!(json.contains("\"bom-ref\":\"core-mem@0.2\",\"name\":\"core-mem\""));
        assert!(json.contains("\"purl\":\"pkg:cargo/zlib-rs@1.2\""));
        assert!(json.contains("\"licenses\":[{\"expression\":\"MIT OR Apache-2.0\"}]"));
        assert!(json.contains("\"hashes\":[{\"alg\":\"SHA-256\",\"content\":\"deadbeef\"}]"));
        assert!(json.contains("\"ref\":\"zlib-rs@1.2\",\"dependsOn\":[\"core-mem@0.2\"]"));

        // Component ordering is deterministic regardless of input slice order.
        let reversed = vec![crates[1].clone(), crates[0].clone()];
        assert_eq!(
            json,
            auditor.export_cyclonedx_json("sex-pkg", "0.1.0", &reversed)
        );
    }

    #[test]
    fn zero_major_duplicate_bloat_and_json_escaping_are_handled() {
        let mut auditor = LockfileAuditor::with_default_policy();
        auditor.add_advisory(AdvisoryRule {
            id: String::from("CVE-2026-4242"),
            crate_name: String::from("parser-ng"),
            min_affected: Some(ver("0.2.0")),
            patched_version: None,
            max_affected: Some(ver("0.2.5")),
            severity: Severity::Medium,
            title: String::from("Stack overflow on nested input"),
        });

        let crates = vec![
            LockedCrate::new("parser-ng", ver("0.2.5"), "MIT", "aaa"),
            LockedCrate::new("parser-ng", ver("0.3.0"), "MIT", "bbb"),
        ];

        let report = auditor.audit(&crates);
        assert_eq!(report.advisories.len(), 1);
        assert_eq!(report.duplicate_majors.len(), 1);

        let sbom = auditor.export_cyclonedx_json("demo\"app\\1", "0.1.0\n", &crates);
        assert!(sbom.contains("\"name\":\"demo\\\"app\\\\1\""));
        assert!(sbom.contains("\"version\":\"0.1.0\\n\""));
    }
}
