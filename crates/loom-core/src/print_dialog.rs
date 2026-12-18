// SPDX-License-Identifier: GPL-3.0-only
//! Print & Scan dialog state and Collar-confined Needle launch planners for Loom (`apps/files`).
//!
//! Pure `#![no_std]` + `alloc` state and caller checks so host tests can verify:
//! - Upgraded-machine safety when no saved printers/scanners exist (`parse_saved_uris`).
//! - Strict `app_permissions` enforcement (`has_network == false` refused cleanly).
//! - Path traversal, root grant, shell metacharacter, URI, copies, and page-range validation.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use sex_print::escl::InputSourcePref;
use sex_print::spool_queue::{parse_page_ranges, ColorMode, DuplexMode};
use sex_print::url::Url;

use crate::actions::CollarLaunchPlan;

/// Maximum command-line argument line length enforced by SexOS `fs::ARGS_MAX`.
pub const ARGS_MAX: usize = 512;
pub const DEFAULT_SCANS_DIR: &str = "/pictures/Scans";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintPlanError {
    NetworkPermissionDenied,
    InvalidPrinterUri,
    TlsUnsupported,
    InvalidFilePath,
    RootGrantForbidden,
    PathTraversal,
    ShellMetacharacter,
    InvalidCopies,
    InvalidPageRanges,
    InvalidMedia,
    InvalidDpi,
    InvalidFormat,
    ArgsTooLong,
}

impl fmt::Display for PrintPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NetworkPermissionDenied => write!(f, "network permission required (+net)"),
            Self::InvalidPrinterUri => write!(f, "invalid printer or scanner URI"),
            Self::TlsUnsupported => write!(f, "ipps:// and https:// TLS endpoints are not supported yet; use ipp:// or http://"),
            Self::InvalidFilePath => write!(f, "file path must be an absolute SexFS path"),
            Self::RootGrantForbidden => write!(f, "root grant / is forbidden"),
            Self::PathTraversal => write!(f, "path traversal (..) is rejected"),
            Self::ShellMetacharacter => write!(f, "unsafe whitespace or shell metacharacter rejected"),
            Self::InvalidCopies => write!(f, "copies must be between 1 and 99"),
            Self::InvalidPageRanges => write!(f, "invalid page range (use e.g. 1-3,5)"),
            Self::InvalidMedia => write!(f, "invalid paper media keyword"),
            Self::InvalidDpi => write!(f, "DPI must be 75, 150, 300, or 600"),
            Self::InvalidFormat => write!(f, "scan format must be png, jpeg, or pdf"),
            Self::ArgsTooLong => write!(f, "launch arguments exceed command limit"),
        }
    }
}

/// Parse saved printer or scanner URIs (`printers` / `scanners` newline-delimited list).
/// Missing/empty/comment-only input returns an empty list with zero errors (upgraded-machine safe).
pub fn parse_saved_uris(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(url) = Url::parse(t) {
            if !url.tls() && !out.iter().any(|u| u == t) {
                out.push(t.to_string());
            }
        }
    }
    out
}

fn has_unsafe_token_chars(s: &str) -> bool {
    s.bytes().any(|b| {
        b.is_ascii_control()
            || matches!(
                b,
                b' ' | b'\t' | b'\n' | b'\r' | b';' | b'&' | b'|' | b'$' | b'`' | b'>' | b'<' | b'"' | b'\'' | b'\\'
            )
    })
}

fn validate_abs_path(path: &str) -> Result<String, PrintPlanError> {
    let trimmed = path.trim();
    if trimmed.is_empty() || !trimmed.starts_with('/') {
        return Err(PrintPlanError::InvalidFilePath);
    }
    if has_unsafe_token_chars(trimmed) {
        return Err(PrintPlanError::ShellMetacharacter);
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in trimmed.split('/') {
        match seg {
            "" | "." => continue,
            ".." => return Err(PrintPlanError::PathTraversal),
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        return Err(PrintPlanError::RootGrantForbidden);
    }
    Ok(format!("/{}", parts.join("/")))
}

fn validate_uri(raw: &str, allowed_schemes: &[&str]) -> Result<Url, PrintPlanError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || has_unsafe_token_chars(trimmed) {
        return Err(PrintPlanError::InvalidPrinterUri);
    }
    let url = Url::parse(trimmed).ok_or(PrintPlanError::InvalidPrinterUri)?;
    if url.tls() {
        return Err(PrintPlanError::TlsUnsupported);
    }
    if !allowed_schemes.iter().any(|s| *s == url.scheme) {
        return Err(PrintPlanError::InvalidPrinterUri);
    }
    Ok(url)
}

/// Interactive state for Loom's Print modal (`Ctrl+P` / context menu `Print…`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintDialogState {
    pub file_path: String,
    pub saved_printers: Vec<String>,
    pub printer_uri: String,
    pub copies: u16,
    pub duplex: DuplexMode,
    pub color: ColorMode,
    pub media: String,
    pub page_ranges: String,
    pub create_job: bool,
    pub focus: usize,
    pub error: Option<String>,
}

impl PrintDialogState {
    pub const MEDIA_OPTIONS: &[&str] = &["iso_a4_210x297mm", "na_letter_8.5x11in"];

    pub fn new(file_path: String, saved_printers: Vec<String>) -> Self {
        let printer_uri = saved_printers.first().cloned().unwrap_or_default();
        Self {
            file_path,
            saved_printers,
            printer_uri,
            copies: 1,
            duplex: DuplexMode::OneSided,
            color: ColorMode::Auto,
            media: String::from("iso_a4_210x297mm"),
            page_ranges: String::new(),
            create_job: false,
            focus: 0,
            error: None,
        }
    }

    pub fn cycle_printer(&mut self) {
        if self.saved_printers.is_empty() {
            return;
        }
        let next = self
            .saved_printers
            .iter()
            .position(|p| p == &self.printer_uri)
            .map_or(0, |i| (i + 1) % self.saved_printers.len());
        self.printer_uri = self.saved_printers[next].clone();
    }

    pub fn cycle_duplex(&mut self) {
        self.duplex = match self.duplex {
            DuplexMode::OneSided => DuplexMode::TwoSidedLongEdge,
            DuplexMode::TwoSidedLongEdge => DuplexMode::TwoSidedShortEdge,
            DuplexMode::TwoSidedShortEdge => DuplexMode::OneSided,
        };
    }

    pub fn cycle_color(&mut self) {
        self.color = match self.color {
            ColorMode::Auto => ColorMode::Color,
            ColorMode::Color => ColorMode::Monochrome,
            ColorMode::Monochrome => ColorMode::Auto,
        };
    }

    pub fn cycle_media(&mut self) {
        let next = Self::MEDIA_OPTIONS
            .iter()
            .position(|m| *m == self.media)
            .map_or(0, |i| (i + 1) % Self::MEDIA_OPTIONS.len());
        self.media = Self::MEDIA_OPTIONS[next].to_string();
    }

    pub fn build_plan(&self, has_network: bool) -> Result<CollarLaunchPlan, PrintPlanError> {
        plan_print_launch(
            has_network,
            &self.printer_uri,
            &self.file_path,
            self.copies,
            self.duplex,
            self.color,
            &self.media,
            &self.page_ranges,
            self.create_job,
        )
    }
}

/// Interactive state for Loom's Scan modal (`Scan Document…`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanDialogState {
    pub saved_scanners: Vec<String>,
    pub scanner_url: String,
    pub source: InputSourcePref,
    pub duplex: bool,
    pub color: bool,
    pub dpi: u32,
    pub format: String,
    pub out_path: String,
    pub focus: usize,
    pub error: Option<String>,
}

impl ScanDialogState {
    pub const DPI_OPTIONS: &[u32] = &[150, 300, 600];
    pub const FORMAT_OPTIONS: &[&str] = &["png", "jpeg", "pdf"];

    pub fn new(saved_scanners: Vec<String>, out_path: String) -> Self {
        let scanner_url = saved_scanners.first().cloned().unwrap_or_default();
        Self {
            saved_scanners,
            scanner_url,
            source: InputSourcePref::Auto,
            duplex: false,
            color: true,
            dpi: 300,
            format: String::from("png"),
            out_path,
            focus: 0,
            error: None,
        }
    }

    pub fn cycle_source(&mut self) {
        self.source = match self.source {
            InputSourcePref::Auto => InputSourcePref::Platen,
            InputSourcePref::Platen => InputSourcePref::Feeder,
            InputSourcePref::Feeder => InputSourcePref::Auto,
        };
    }

    pub fn cycle_scanner(&mut self) {
        if self.saved_scanners.is_empty() {
            return;
        }
        let next = self
            .saved_scanners
            .iter()
            .position(|s| s == &self.scanner_url)
            .map_or(0, |i| (i + 1) % self.saved_scanners.len());
        self.scanner_url = self.saved_scanners[next].clone();
    }

    pub fn cycle_dpi(&mut self) {
        let next = Self::DPI_OPTIONS
            .iter()
            .position(|d| *d == self.dpi)
            .map_or(0, |i| (i + 1) % Self::DPI_OPTIONS.len());
        self.dpi = Self::DPI_OPTIONS[next];
    }

    pub fn cycle_format(&mut self) {
        let next = Self::FORMAT_OPTIONS
            .iter()
            .position(|f| *f == self.format)
            .map_or(0, |i| (i + 1) % Self::FORMAT_OPTIONS.len());
        self.format = Self::FORMAT_OPTIONS[next].to_string();
        if let Some((stem, _)) = self.out_path.rsplit_once('.') {
            let ext = if self.format == "jpeg" { "jpg" } else { self.format.as_str() };
            self.out_path = format!("{stem}.{ext}");
        }
    }

    pub fn build_plan(&self, has_network: bool) -> Result<CollarLaunchPlan, PrintPlanError> {
        plan_scan_launch(
            has_network,
            &self.scanner_url,
            &self.out_path,
            self.source,
            self.duplex,
            self.color,
            self.dpi,
            &self.format,
        )
    }
}

/// Pure caller & permission validation for printing a file through `/bin/needle`.
#[allow(clippy::too_many_arguments)]
pub fn plan_print_launch(
    has_network: bool,
    printer_uri: &str,
    file_path: &str,
    copies: u16,
    duplex: DuplexMode,
    color: ColorMode,
    media: &str,
    page_ranges: &str,
    create_job: bool,
) -> Result<CollarLaunchPlan, PrintPlanError> {
    if !has_network {
        return Err(PrintPlanError::NetworkPermissionDenied);
    }
    let url = validate_uri(printer_uri, &["ipp", "http"])?;
    let canon_path = validate_abs_path(file_path)?;
    if copies == 0 || copies > 99 {
        return Err(PrintPlanError::InvalidCopies);
    }
    let media_trimmed = media.trim();
    if media_trimmed.is_empty() || has_unsafe_token_chars(media_trimmed) {
        return Err(PrintPlanError::InvalidMedia);
    }
    let trimmed_pages = page_ranges.trim();
    if !trimmed_pages.is_empty() && parse_page_ranges(trimmed_pages).is_err() {
        return Err(PrintPlanError::InvalidPageRanges);
    }

    let grant = format!("@{canon_path}");
    let mut args = vec![
        String::from("print"),
        url.to_string(),
        grant.clone(),
        String::from("--copies"),
        format!("{copies}"),
        String::from("--sides"),
        duplex.ipp_keyword().to_string(),
        String::from("--media"),
        media_trimmed.to_string(),
    ];
    if color == ColorMode::Color {
        args.push(String::from("--color"));
    }
    if !trimmed_pages.is_empty() {
        args.push(String::from("--pages"));
        args.push(trimmed_pages.to_string());
    }
    if create_job {
        args.push(String::from("--create-job"));
    }

    let joined_len = args.iter().map(String::len).sum::<usize>() + args.len().saturating_sub(1);
    if joined_len > ARGS_MAX {
        return Err(PrintPlanError::ArgsTooLong);
    }

    Ok(CollarLaunchPlan {
        action_id: String::from("loom-print"),
        program: String::from("/bin/needle"),
        args,
        grants: vec![grant],
        needs_net: true,
    })
}

/// Pure caller & permission validation for scanning a document into `out_path` via `/bin/needle`.
#[allow(clippy::too_many_arguments)]
pub fn plan_scan_launch(
    has_network: bool,
    scanner_url: &str,
    out_path: &str,
    source: InputSourcePref,
    duplex: bool,
    color: bool,
    dpi: u32,
    format: &str,
) -> Result<CollarLaunchPlan, PrintPlanError> {
    if !has_network {
        return Err(PrintPlanError::NetworkPermissionDenied);
    }
    let url = validate_uri(scanner_url, &["http"])?;
    let canon_out = validate_abs_path(out_path)?;
    if !matches!(dpi, 75 | 150 | 300 | 600) {
        return Err(PrintPlanError::InvalidDpi);
    }
    let fmt = format.trim().to_ascii_lowercase();
    if !matches!(fmt.as_str(), "png" | "jpeg" | "jpg" | "pdf") {
        return Err(PrintPlanError::InvalidFormat);
    }
    let src_kw = match source {
        InputSourcePref::Auto => "auto",
        InputSourcePref::Platen => "platen",
        InputSourcePref::Feeder => "adf",
    };

    let (grant, mut args) = match canon_out.rsplit_once('/') {
        Some((parent, file_name)) if !parent.is_empty() && !file_name.is_empty() => {
            // Grant the non-root target directory so ADF multi-page scans
            // (scan-001.png, scan-001-2.png, ...) remain confined cleanly.
            let dir_grant = format!("@{parent}");
            let args = vec![
                String::from("scan"),
                url.to_string(),
                file_name.to_string(),
                String::from("--dir"),
                dir_grant.clone(),
                String::from("--source"),
                src_kw.to_string(),
                String::from("--dpi"),
                format!("{dpi}"),
                String::from("--format"),
                fmt,
            ];
            (dir_grant, args)
        }
        _ => {
            let file_grant = format!("@{canon_out}");
            let args = vec![
                String::from("scan"),
                url.to_string(),
                file_grant.clone(),
                String::from("--source"),
                src_kw.to_string(),
                String::from("--dpi"),
                format!("{dpi}"),
                String::from("--format"),
                fmt,
            ];
            (file_grant, args)
        }
    };
    if duplex {
        args.push(String::from("--duplex"));
    }
    if color {
        args.push(String::from("--color"));
    }

    let joined_len = args.iter().map(String::len).sum::<usize>() + args.len().saturating_sub(1);
    if joined_len > ARGS_MAX {
        return Err(PrintPlanError::ArgsTooLong);
    }

    Ok(CollarLaunchPlan {
        action_id: String::from("loom-scan"),
        program: String::from("/bin/needle"),
        args,
        grants: vec![grant],
        needs_net: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upgraded_machine_without_saved_printers_has_zero_regressions() {
        let printers = parse_saved_uris("");
        assert!(printers.is_empty());
        let state = PrintDialogState::new("/documents/report.pdf".into(), printers);
        assert_eq!(state.printer_uri, "");
        assert_eq!(state.copies, 1);

        // Comments, blank lines, and TLS-only entries are safely ignored.
        let parsed = parse_saved_uris("# comment\n\nipps://sec.local:631/ipp/print\nipp://10.0.2.2:631/ipp/print\n");
        assert_eq!(parsed, vec!["ipp://10.0.2.2:631/ipp/print"]);
    }

    #[test]
    fn pure_caller_checks_enforce_app_permissions_and_collar_safety() {
        // Without +net right, launching Needle is strictly refused.
        assert_eq!(
            plan_print_launch(
                false,
                "ipp://10.0.2.2:631/ipp/print",
                "/documents/a.pdf",
                1,
                DuplexMode::OneSided,
                ColorMode::Auto,
                "iso_a4_210x297mm",
                "",
                false,
            ),
            Err(PrintPlanError::NetworkPermissionDenied)
        );

        // Path traversal & root grants & shell metacharacters are rejected.
        assert_eq!(
            plan_print_launch(true, "ipp://10.0.2.2:631/ipp/print", "/documents/../etc/passwd", 1, DuplexMode::OneSided, ColorMode::Auto, "iso_a4_210x297mm", "", false),
            Err(PrintPlanError::PathTraversal)
        );
        assert_eq!(
            plan_print_launch(true, "ipp://10.0.2.2:631/ipp/print", "/", 1, DuplexMode::OneSided, ColorMode::Auto, "iso_a4_210x297mm", "", false),
            Err(PrintPlanError::RootGrantForbidden)
        );
        assert_eq!(
            plan_print_launch(true, "ipp://10.0.2.2:631/ipp/print;rm", "/documents/a.pdf", 1, DuplexMode::OneSided, ColorMode::Auto, "iso_a4_210x297mm", "", false),
            Err(PrintPlanError::InvalidPrinterUri)
        );
        assert_eq!(
            plan_print_launch(true, "ipp://10.0.2.2:631/ipp/print", "/documents/a.pdf", 1, DuplexMode::OneSided, ColorMode::Auto, "iso_a4_210x297mm", "5-1", false),
            Err(PrintPlanError::InvalidPageRanges)
        );

        // Valid print plan emits explicit @/path grant and +net.
        let plan = plan_print_launch(
            true,
            "ipp://10.0.2.2:631/ipp/print",
            "/documents/a.pdf",
            2,
            DuplexMode::TwoSidedLongEdge,
            ColorMode::Color,
            "na_letter_8.5x11in",
            "1-3,5",
            true,
        )
        .unwrap();
        assert_eq!(plan.program, "/bin/needle");
        assert!(plan.needs_net);
        assert_eq!(plan.grants, vec!["@/documents/a.pdf"]);
        assert!(plan.args.contains(&String::from("@/documents/a.pdf")));
        assert!(plan.args.contains(&String::from("--create-job")));
        assert!(plan.args.contains(&String::from("1-3,5")));

        // Valid scan plan emits parent-dir @/pictures/Scans grant (for multi-page ADF) and +net.
        let scan_plan = plan_scan_launch(
            true,
            "http://10.0.2.2:8080/eSCL",
            "/pictures/Scans/scan-001.png",
            InputSourcePref::Feeder,
            true,
            true,
            300,
            "png",
        )
        .unwrap();
        assert_eq!(scan_plan.grants, vec!["@/pictures/Scans"]);
        assert!(scan_plan.needs_net);
        assert!(scan_plan.args.contains(&String::from("--dir")));
        assert!(scan_plan.args.contains(&String::from("@/pictures/Scans")));
        assert!(scan_plan.args.contains(&String::from("scan-001.png")));
        assert!(scan_plan.args.contains(&String::from("--duplex")));

        // Top-level path still emits exact file grant, never root @/.
        let top_scan = plan_scan_launch(
            true,
            "http://10.0.2.2:8080/eSCL",
            "/scan.png",
            InputSourcePref::Platen,
            false,
            true,
            150,
            "png",
        )
        .unwrap();
        assert_eq!(top_scan.grants, vec!["@/scan.png"]);
    }
}
