// SPDX-License-Identifier: GPL-3.0-only
//! Loom's interactive Print and Scan modal dialogs, backed by `loom_core::print_dialog`
//! and Collar-scoped `/bin/needle` launches (`+net` + explicit `@/path` grants).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};
use loom_core::print_dialog::{parse_saved_uris, PrintDialogState, ScanDialogState, DEFAULT_SCANS_DIR};
use sex_app::files;
use sex_app::net::{self, Error as NetError};
use sex_app::Window;

use crate::actions::Registry;
use crate::{at, join, shown, App, ENTER, ESC};

static PRINT_COOKIES: AtomicU32 = AtomicU32::new(0x5052_0000);

const PRINTER_LIST_PATHS: &[&[u8]] = &[b"/data/needle/printers", b"/documents/printers", b"/system/printers"];
const SCANNER_LIST_PATHS: &[&[u8]] = &[b"/data/needle/scanners", b"/documents/scanners", b"/system/scanners"];

pub struct PrintModal {
    pub state: PrintDialogState,
    pub has_network: bool,
    pub permission_note: Option<String>,
}

pub struct ScanModal {
    pub state: ScanDialogState,
    pub has_network: bool,
    pub permission_note: Option<String>,
}

fn check_network_right() -> (bool, Option<String>) {
    match net::direct::up() {
        Ok(_) => (true, None),
        Err(NetError::NotAllowed) => (
            false,
            Some(String::from("Loom has no +net permission: enable Loom +net in Settings (App Permissions) or start with `run +net loom`.")),
        ),
        Err(NetError::Offline) => (
            true,
            Some(String::from("Network is offline or still acquiring an IP lease.")),
        ),
        Err(_) => (true, None),
    }
}

fn load_saved_list(window: &mut Window, paths: &[&[u8]]) -> Vec<String> {
    let mut out = Vec::new();
    for path in paths {
        let mut buf = vec![0u8; 4096];
        if let Ok(n) = files::read(window, &at(path), &mut buf) {
            if let Ok(text) = core::str::from_utf8(&buf[..n]) {
                for uri in parse_saved_uris(text) {
                    if !out.contains(&uri) {
                        out.push(uri);
                    }
                }
            }
        }
    }
    out
}

fn next_scan_output_path(window: &mut Window, dir: &[u8], ext: &str) -> String {
    let dir_str = shown(dir);
    for idx in 1..=999u32 {
        let candidate = format!("{}/scan-{idx:03}.{ext}", dir_str.trim_end_matches('/'));
        if files::stat(window, &at(candidate.as_bytes())).is_err() {
            return candidate;
        }
    }
    format!("{}/scan.{ext}", dir_str.trim_end_matches('/'))
}

impl PrintModal {
    pub fn render(&self) -> String {
        let s = &self.state;
        let row = |idx: usize, label: &str, val: &str| -> String {
            let mark = if s.focus == idx { "> " } else { "  " };
            format!("{mark}{label}: {val}\n")
        };
        let mut out = format!("Document: {}\n\n", s.file_path);
        let uri_shown = if s.printer_uri.is_empty() {
            "(type ipp://host:631/ipp/print or press Left/Right for saved)"
        } else {
            s.printer_uri.as_str()
        };
        out.push_str(&row(0, "Printer URI", uri_shown));
        out.push_str(&row(1, "Copies", &format!("{}", s.copies)));
        out.push_str(&row(2, "Sides", s.duplex.ipp_keyword()));
        out.push_str(&row(3, "Color", s.color.ipp_keyword()));
        out.push_str(&row(4, "Media", &s.media));
        let pages = if s.page_ranges.is_empty() { "All" } else { s.page_ranges.as_str() };
        out.push_str(&row(5, "Pages", pages));
        out.push_str(&row(6, "Protocol", if s.create_job { "Create-Job + Send-Document" } else { "Print-Job" }));
        if !s.saved_printers.is_empty() {
            out.push_str(&format!("\nSaved printers: {}\n", s.saved_printers.len()));
        } else {
            out.push_str("\nNo saved printers yet (run `run +net needle discover` or type an ipp:// URI).\n");
        }
        if let Some(note) = &self.permission_note {
            out.push_str(&format!("\n{note}\n"));
        }
        if let Some(err) = &s.error {
            out.push_str(&format!("\nError: {err}\n"));
        }
        out.push_str("\nUp/Down field  Left/Right or type value  Enter Print  Esc Cancel\n");
        out
    }
}

impl ScanModal {
    pub fn render(&self) -> String {
        let s = &self.state;
        let row = |idx: usize, label: &str, val: &str| -> String {
            let mark = if s.focus == idx { "> " } else { "  " };
            format!("{mark}{label}: {val}\n")
        };
        let src_label = match s.source {
            sex_print::escl::InputSourcePref::Auto => "Auto (Platen then ADF)",
            sex_print::escl::InputSourcePref::Platen => "Flatbed (Platen)",
            sex_print::escl::InputSourcePref::Feeder => "Document Feeder (ADF)",
        };
        let mut out = String::from("AirScan / eSCL Network Scanner\n\n");
        let url_shown = if s.scanner_url.is_empty() {
            "(type http://host:8080/eSCL or Left/Right for saved)"
        } else {
            s.scanner_url.as_str()
        };
        out.push_str(&row(0, "Scanner URL", url_shown));
        out.push_str(&row(1, "Source", src_label));
        out.push_str(&row(2, "ADF Duplex", if s.duplex { "Two-sided" } else { "Simplex" }));
        out.push_str(&row(3, "Color", if s.color { "RGB24 Color" } else { "Grayscale8" }));
        out.push_str(&row(4, "Resolution", &format!("{} DPI", s.dpi)));
        out.push_str(&row(5, "Format", &s.format));
        out.push_str(&row(6, "Save To", &s.out_path));
        if let Some(note) = &self.permission_note {
            out.push_str(&format!("\n{note}\n"));
        }
        if let Some(err) = &s.error {
            out.push_str(&format!("\nError: {err}\n"));
        }
        out.push_str("\nUp/Down field  Left/Right or type value  Enter Scan  Esc Cancel\n");
        out
    }
}

impl App {
    /// Opens Loom's Print modal (`Ctrl+P` or right-click `Print…`) for the selected file.
    pub(crate) fn print_open(&mut self, window: &mut Window) {
        let Some(entry) = self.entries.get(self.cursor) else {
            self.status = "Select a file to print first.".into();
            return;
        };
        if entry.dir {
            self.status = "Folders cannot be printed; select a PDF, image, or text document.".into();
            return;
        }
        let path = join(&self.cwd, &entry.name);
        let Ok(path_str) = core::str::from_utf8(&path) else {
            self.status = "File path must be valid UTF-8.".into();
            return;
        };
        let saved = load_saved_list(window, PRINTER_LIST_PATHS);
        let (has_network, permission_note) = check_network_right();
        self.loom.mode = crate::loom::Mode::Print(PrintModal {
            state: PrintDialogState::new(path_str.to_string(), saved),
            has_network,
            permission_note,
        });
    }

    /// Opens Loom's Scan modal (`Scan Document…`) targeting `/pictures/Scans` (or current folder).
    pub(crate) fn scan_open(&mut self, window: &mut Window) {
        let saved = load_saved_list(window, SCANNER_LIST_PATHS);
        let (has_network, permission_note) = check_network_right();
        let target_dir = if self.portal && files::stat(window, &at(b"/pictures")).is_ok() {
            DEFAULT_SCANS_DIR.as_bytes().to_vec()
        } else {
            self.cwd.clone()
        };
        let out_path = next_scan_output_path(window, &target_dir, "png");
        self.loom.mode = crate::loom::Mode::Scan(ScanModal {
            state: ScanDialogState::new(saved, out_path),
            has_network,
            permission_note,
        });
    }

    pub(crate) fn print_key(&mut self, window: &mut Window, key: sex_pdx::app_key::Key) {
        let crate::loom::Mode::Print(modal) = &mut self.loom.mode else { return };
        modal.state.error = None;
        match (key.code, sex_app::nav(key)) {
            (ESC, _) => {
                self.loom.mode = crate::loom::Mode::None;
                self.status.clear();
            }
            (_, Some(sex_app::Nav::Up)) => {
                modal.state.focus = modal.state.focus.saturating_sub(1);
            }
            (_, Some(sex_app::Nav::Down)) => {
                modal.state.focus = (modal.state.focus + 1).min(6);
            }
            (_, Some(sex_app::Nav::Left)) => match modal.state.focus {
                0 => modal.state.cycle_printer(),
                1 => modal.state.copies = modal.state.copies.saturating_sub(1).max(1),
                2 => modal.state.cycle_duplex(),
                3 => modal.state.cycle_color(),
                4 => modal.state.cycle_media(),
                6 => modal.state.create_job = !modal.state.create_job,
                _ => {}
            },
            (_, Some(sex_app::Nav::Right)) => match modal.state.focus {
                0 => modal.state.cycle_printer(),
                1 => modal.state.copies = (modal.state.copies + 1).min(99),
                2 => modal.state.cycle_duplex(),
                3 => modal.state.cycle_color(),
                4 => modal.state.cycle_media(),
                6 => modal.state.create_job = !modal.state.create_job,
                _ => {}
            },
            (crate::BACKSPACE, _) => match modal.state.focus {
                0 => { modal.state.printer_uri.pop(); }
                5 => { modal.state.page_ranges.pop(); }
                _ => {}
            },
            (ENTER, _) => {
                match modal.state.build_plan(modal.has_network) {
                    Ok(plan) => {
                        let Some(args) = Registry::args_line(&plan) else {
                            modal.state.error = Some(String::from("Arguments exceed command limit."));
                            return;
                        };
                        let prog = Registry::program_token(&plan.program);
                        let cookie = PRINT_COOKIES.fetch_add(1, Ordering::Relaxed);
                        let printer_uri = modal.state.printer_uri.clone();
                        let file_path = modal.state.file_path.clone();
                        self.loom.mode = crate::loom::Mode::None;
                        match sex_app::launch::run_with(&prog, &args, true, false, cookie) {
                            Ok(()) => {
                                sex_pdx::serial_record!(
                                    "[files.app.print.launch] printer={} path={}",
                                    printer_uri,
                                    file_path
                                );
                                self.status = format!("Sent {} to Needle ({}).", file_path, printer_uri);
                                self.opening = Some((cookie, prog));
                            }
                            Err(e) => {
                                sex_pdx::serial_record!(
                                    "[files.app.print.failed] printer={} error={:?}",
                                    printer_uri,
                                    e
                                );
                                self.status = format!("Couldn't start Needle for printing: check +net permission.");
                            }
                        }
                    }
                    Err(e) => {
                        modal.state.error = Some(format!("{e}"));
                    }
                }
            }
            _ => {
                if let Some(ch) = sex_app::text(key).filter(|c| !c.is_control() && !key.control) {
                    match modal.state.focus {
                        0 if modal.state.printer_uri.len() < 160 => modal.state.printer_uri.push(ch),
                        5 if (ch.is_ascii_digit() || ch == '-' || ch == ',') && modal.state.page_ranges.len() < 48 => {
                            modal.state.page_ranges.push(ch);
                        }
                        _ => {}
                    }
                }
            }
        }
        let _ = window;
    }

    pub(crate) fn scan_key(&mut self, window: &mut Window, key: sex_pdx::app_key::Key) {
        let crate::loom::Mode::Scan(modal) = &mut self.loom.mode else { return };
        modal.state.error = None;
        match (key.code, sex_app::nav(key)) {
            (ESC, _) => {
                self.loom.mode = crate::loom::Mode::None;
                self.status.clear();
            }
            (_, Some(sex_app::Nav::Up)) => {
                modal.state.focus = modal.state.focus.saturating_sub(1);
            }
            (_, Some(sex_app::Nav::Down)) => {
                modal.state.focus = (modal.state.focus + 1).min(6);
            }
            (_, Some(sex_app::Nav::Left | sex_app::Nav::Right)) => match modal.state.focus {
                0 => modal.state.cycle_scanner(),
                1 => modal.state.cycle_source(),
                2 => modal.state.duplex = !modal.state.duplex,
                3 => modal.state.color = !modal.state.color,
                4 => modal.state.cycle_dpi(),
                5 => modal.state.cycle_format(),
                _ => {}
            },
            (crate::BACKSPACE, _) => match modal.state.focus {
                0 => { modal.state.scanner_url.pop(); }
                6 => { modal.state.out_path.pop(); }
                _ => {}
            },
            (ENTER, _) => {
                let out_path = modal.state.out_path.clone();
                if let Some((parent, _)) = out_path.rsplit_once('/') {
                    let rel = parent.trim_start_matches('/');
                    if !rel.is_empty() {
                        let mut made = alloc::collections::BTreeSet::new();
                        let _ = crate::archive::mkdirs(b"/", rel, &mut made);
                    }
                }
                match modal.state.build_plan(modal.has_network) {
                    Ok(plan) => {
                        let Some(args) = Registry::args_line(&plan) else {
                            modal.state.error = Some(String::from("Arguments exceed command limit."));
                            return;
                        };
                        let prog = Registry::program_token(&plan.program);
                        let cookie = PRINT_COOKIES.fetch_add(1, Ordering::Relaxed);
                        let scanner_url = modal.state.scanner_url.clone();
                        self.loom.mode = crate::loom::Mode::None;
                        match sex_app::launch::run_with(&prog, &args, true, false, cookie) {
                            Ok(()) => {
                                sex_pdx::serial_record!(
                                    "[files.app.scan.launch] scanner={} out={}",
                                    scanner_url,
                                    out_path
                                );
                                self.status = format!("Scanning from {} to {}…", scanner_url, out_path);
                                self.opening = Some((cookie, prog));
                            }
                            Err(e) => {
                                sex_pdx::serial_record!(
                                    "[files.app.scan.failed] scanner={} error={:?}",
                                    scanner_url,
                                    e
                                );
                                self.status = String::from("Couldn't start Needle for scanning: check +net permission.");
                            }
                        }
                    }
                    Err(e) => {
                        modal.state.error = Some(format!("{e}"));
                    }
                }
            }
            _ => {
                if let Some(ch) = sex_app::text(key).filter(|c| !c.is_control() && !key.control) {
                    match modal.state.focus {
                        0 if modal.state.scanner_url.len() < 160 => modal.state.scanner_url.push(ch),
                        6 if modal.state.out_path.len() < 160 => modal.state.out_path.push(ch),
                        _ => {}
                    }
                }
            }
        }
    }

    pub(crate) fn print_render(&self) -> Option<String> {
        let crate::loom::Mode::Print(modal) = &self.loom.mode else { return None };
        Some(modal.render())
    }

    pub(crate) fn scan_render(&self) -> Option<String> {
        let crate::loom::Mode::Scan(modal) = &self.loom.mode else { return None };
        Some(modal.render())
    }
}
