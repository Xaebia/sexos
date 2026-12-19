// SPDX-License-Identifier: GPL-3.0-only
//! Vellum IPP Everywhere printing pipeline and `Ctrl+P` Print dialog glue.
//!
//! Negotiates capabilities via `Get-Printer-Attributes` (`application/pdf` when
//! accepted, falling back to `hayro` page rendering into `image/pwg-raster` or
//! `image/urf`), honours `app_permissions` (`+net`), and submits jobs via
//! `Validate-Job` -> `Print-Job` (or `Create-Job` + `Send-Document`) +
//! `Get-Job-Attributes`.

use crate::render::RenderPool;
use hayro::hayro_syntax::Pdf;
use hayro::RenderCache;
use sex_print::caps::{self, PrinterCaps};
use sex_print::dnssd::{self, DiscoveryCache, Packet};
use sex_print::http;
use sex_print::ipp::{self, Client, JobOptions, Message};
use sex_print::job::{self, DocumentInput, JobError, NegotiatedPlan, PrintRequest};
use sex_print::raster::{Color, Page};
use sex_print::spool_queue::{self, ColorMode, DuplexMode, PageRange};
use sex_print::url::Url;
use std::io::{Read, Write};
use std::net::{TcpStream, UdpSocket};
use std::time::{Duration, Instant};

const PRINTER_FILES: &[&str] = &["/data/needle/printers", "/documents/printers", "/system/printers"];
const SCANNER_DEFAULT_DPI_MAX: u32 = 300;

/// Parsed print dialog submission values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintForm {
    pub printer_uri: String,
    pub copies: u16,
    pub page_ranges_spec: String,
    pub color: ColorMode,
    pub duplex: DuplexMode,
    pub media: String,
}

/// Completed IPP submission summary shown in Vellum's status bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintOutcome {
    pub printer_uri: String,
    pub job_id: i32,
    pub format: String,
    pub bytes: usize,
    pub pages: usize,
    pub state_name: String,
}

/// Parse saved printer URIs from a needle/Loom printers file (`#` comments and blank lines skipped).
pub fn parse_saved_printers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let uri = trimmed.split_whitespace().next().unwrap_or("");
        if (uri.starts_with("ipp://") || uri.starts_with("ipps://") || uri.starts_with("http://"))
            && !out.iter().any(|u| u == uri)
        {
            out.push(uri.to_string());
        }
    }
    out
}

/// Read saved printer URIs safely; upgraded machines without any printer config yield `Vec::new()`.
pub fn load_saved_printers() -> Vec<String> {
    let mut out = Vec::new();
    for path in PRINTER_FILES {
        if let Ok(text) = std::fs::read_to_string(path) {
            for uri in parse_saved_printers(&text) {
                if !out.contains(&uri) {
                    out.push(uri);
                }
            }
        }
    }
    out
}

/// Parse Vellum's `Ctrl+P` dialog fields serialized by `compose_dialog`.
pub fn parse_dialog_payload(payload: &str) -> Result<PrintForm, String> {
    let mut parts = payload.split('\n');
    let printer_uri = parts.next().unwrap_or("").trim().to_string();
    let copies_raw = parts.next().unwrap_or("1").trim();
    let page_ranges_spec = parts.next().unwrap_or("").trim().to_string();
    let color_word = parts.next().unwrap_or("color").trim();
    let sides_word = parts.next().unwrap_or("one-sided").trim();
    let media = parts.next().unwrap_or("na_letter_8.5x11in").trim().to_string();

    let copies: u16 = copies_raw
        .parse()
        .ok()
        .filter(|&n: &u16| (1..=999).contains(&n))
        .ok_or_else(|| "Copies must be a number between 1 and 999.".to_string())?;

    let color = match color_word {
        "mono" | "monochrome" => ColorMode::Monochrome,
        "auto" => ColorMode::Auto,
        _ => ColorMode::Color,
    };
    let duplex = match sides_word {
        "two-sided-long-edge" => DuplexMode::TwoSidedLongEdge,
        "two-sided-short-edge" => DuplexMode::TwoSidedShortEdge,
        _ => DuplexMode::OneSided,
    };

    Ok(PrintForm {
        printer_uri,
        copies,
        page_ranges_spec,
        color,
        duplex,
        media: if media.is_empty() { "na_letter_8.5x11in".into() } else { media },
    })
}

/// Parse a 1-based page range string (`""`/`"all"` -> `None`) and validate against `total_pages`.
pub fn parse_page_ranges_checked(spec: &str, total_pages: usize) -> Result<Option<Vec<PageRange>>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    if total_pages == 0 {
        return Err("Document has no pages.".into());
    }
    let ranges = spool_queue::parse_page_ranges(trimmed)
        .map_err(|_| "Pages must be 'all' or ranges like '1-3, 5'.".to_string())?;
    let max_page = total_pages as u32;
    if !ranges.iter().any(|r| r.start <= max_page) {
        return Err(format!("Requested pages exceed document length ({total_pages})."));
    }
    Ok(Some(ranges))
}

/// Resolve 0-based page indices to rasterize for the given optional 1-based `PageRange` filter.
pub fn selected_page_indices(ranges: Option<&[PageRange]>, total_pages: usize) -> Result<Vec<usize>, String> {
    if total_pages == 0 {
        return Err("Document has no pages.".into());
    }
    let out: Vec<usize> = (0..total_pages)
        .filter(|&idx| {
            let one_based = (idx + 1) as u32;
            ranges.is_none_or(|rs| rs.iter().any(|r| r.contains(one_based)))
        })
        .collect();
    if out.is_empty() {
        Err("Selected page range contains zero pages.".into())
    } else {
        Ok(out)
    }
}

/// Render selected PDF pages using `hayro` into PWG/URF [`Page`] bitmaps at `dpi`.
pub fn render_pdf_pages_to_raster<'a>(
    pdf: &'a Pdf,
    cache: &RenderCache<'a>,
    page_indices: &[usize],
    dpi: u32,
    color: Color,
) -> Result<Vec<Page>, String> {
    if page_indices.is_empty() {
        return Err("Selected page range contains zero pages.".into());
    }
    let dpi = dpi.max(72);
    let scale = dpi as f32 / 72.0;
    let mut pool = RenderPool::new();
    let mut argb_buf = Vec::new();
    let mut pages = Vec::with_capacity(page_indices.len());
    for &idx in page_indices {
        let (w, h, _) = pool
            .render_into_vec(pdf, cache, idx, scale, &mut argb_buf)
            .ok_or_else(|| format!("Failed to render PDF page {}.", idx + 1))?;
        let mut pixels = Vec::with_capacity(w * h * color.bytes_per_pixel());
        for &argb in &argb_buf {
            let r = ((argb >> 16) & 0xff) as u8;
            let g = ((argb >> 8) & 0xff) as u8;
            let b = (argb & 0xff) as u8;
            match color {
                Color::Gray8 => pixels.push(((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8),
                Color::Rgb8 => pixels.extend_from_slice(&[r, g, b]),
            }
        }
        pages.push(Page {
            width: w as u32,
            height: h as u32,
            dpi,
            color,
            pixels,
        });
    }
    Ok(pages)
}

/// Build an IPP Everywhere job plan: sends `application/pdf` when supported (and no
/// subset-range PDF filter requires rasterizing), else rasterizes with `hayro`.
pub fn build_pdf_print_plan<'a>(
    caps: &PrinterCaps,
    pdf: &'a Pdf,
    cache: &RenderCache<'a>,
    doc_bytes: &[u8],
    req: &PrintRequest,
) -> Result<NegotiatedPlan, String> {
    let total_pages = pdf.pages().len();
    if total_pages == 0 || doc_bytes.is_empty() {
        return Err("Cannot print an empty PDF.".into());
    }
    let pdf_supported = caps.formats.is_empty() || caps.supports("application/pdf") || caps.supports("application/octet-stream");
    // Printers often ignore `page-ranges` on raw PDF or don't support `application/pdf` at all;
    // when either raster fallback is needed or PDF isn't supported, render pages cleanly via hayro.
    if pdf_supported && req.page_ranges.is_none() {
        match job::negotiate_and_build(caps, DocumentInput::Pdf(doc_bytes), req) {
            Ok(mut plan) => {
                plan.page_count = total_pages;
                return Ok(plan);
            }
            Err(JobError::PdfRequiresRasterizer) => {}
            Err(e) => return Err(e.to_string()),
        }
    }

    let dpi = caps
        .raster_dpi_for(req.target_dpi)
        .clamp(72, SCANNER_DEFAULT_DPI_MAX);
    let color = match req.color {
        ColorMode::Monochrome => Color::Gray8,
        ColorMode::Color | ColorMode::Auto => {
            if caps.color || caps.raster_color() { Color::Rgb8 } else { Color::Gray8 }
        }
    };
    let indices = selected_page_indices(req.page_ranges.as_deref(), total_pages)?;
    let raster_pages = render_pdf_pages_to_raster(pdf, cache, &indices, dpi, color)?;
    let mut raster_req = req.clone();
    raster_req.target_dpi = Some(dpi);
    raster_req.page_ranges = None;
    job::negotiate_and_build(caps, DocumentInput::RasterPages(raster_pages), &raster_req)
        .map_err(|e| e.to_string())
}

#[cfg(target_os = "hermit")]
fn ensure_network_allowed() -> Result<(), String> {
    match sex_std::sex_app::net::direct::up() {
        Ok(_) => Ok(()),
        Err(sex_std::sex_app::net::Error::NotAllowed) => Err(
            "Vellum has no +net permission: enable Vellum +net in Settings (App Permissions) or start with `run +net pdf`.".into(),
        ),
        Err(sex_std::sex_app::net::Error::Offline) => Err(
            "Network is offline or still acquiring an IP lease.".into(),
        ),
        Err(e) => Err(format!("Network unavailable: {e:?}")),
    }
}

#[cfg(not(target_os = "hermit"))]
fn ensure_network_allowed() -> Result<(), String> {
    Ok(())
}

fn fetch(url: &Url, method: &str, content_type: Option<&str>, body: &[u8]) -> Result<http::Response, String> {
    if url.tls() {
        return Err(format!("{}:// requires TLS; use the plain ipp:// or http:// endpoint", url.scheme));
    }
    let mut stream = TcpStream::connect((url.host.as_str(), url.port))
        .map_err(|e| format!("Cannot reach {}: {e}", url.host_header()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    stream
        .write_all(&http::request(method, url, content_type, body))
        .map_err(|e| format!("Send failed: {e}"))?;
    let mut data = Vec::new();
    let mut buf = vec![0u8; 65536];
    loop {
        let n = stream.read(&mut buf).map_err(|e| format!("Read failed: {e}"))?;
        if n > 0 {
            data.extend_from_slice(&buf[..n]);
        }
        match http::parse_response(&data, n == 0) {
            Ok(Some(resp)) => return Ok(resp),
            Ok(None) if n == 0 => return Err("Printer closed connection early.".into()),
            Ok(None) => {}
            Err(e) => return Err(format!("Malformed HTTP response: {e:?}")),
        }
    }
}

fn ipp_call(url: &Url, msg: &Message) -> Result<Message, String> {
    let resp = fetch(url, "POST", Some("application/ipp"), &msg.encode())?;
    if resp.status != 200 {
        return Err(format!("HTTP {}", resp.status));
    }
    Message::decode(&resp.body).map_err(|e| format!("Bad IPP response: {e:?}"))
}

fn discover_first_ipp(timeout_ms: u64) -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    let _ = sock.set_read_timeout(Some(Duration::from_millis(200)));
    let dest = format!("224.0.0.251:{}", dnssd::MDNS_PORT);
    let mut cache = DiscoveryCache::new();
    let mut buf = vec![0u8; 9000];
    let start = Instant::now();
    let _ = sock.send_to(&dnssd::browse_query(0x564c, true), &*dest);
    while start.elapsed() < Duration::from_millis(timeout_ms) {
        let Ok((n, _)) = sock.recv_from(&mut buf) else { continue };
        let Ok(pkt) = Packet::parse(&buf[..n]) else { continue };
        if !pkt.is_response() {
            continue;
        }
        cache.ingest_packet(&pkt, start.elapsed().as_millis() as u64);
        if let Some(svc) = cache.printers(start.elapsed().as_millis() as u64).into_iter().find(|s| !s.service.is_tls() && s.service.port != 0) {
            let uri = svc.service.uri();
            if !uri.is_empty() {
                return Some(uri);
            }
        }
    }
    None
}

/// Submit a PDF document to an IPP Everywhere printer, enforcing `app_permissions`
/// (`+net` on SexOS), capability negotiation, and `hayro` raster fallback when required.
pub fn submit_pdf_print<'a>(
    form: &PrintForm,
    pdf: &'a Pdf,
    cache: &RenderCache<'a>,
    doc_bytes: &[u8],
    doc_name: &str,
) -> Result<PrintOutcome, String> {
    ensure_network_allowed()?;

    let uri = if form.printer_uri.trim().is_empty() {
        discover_first_ipp(700)
            .ok_or_else(|| "Enter a printer URI (ipp://...) or run `run +net needle discover`.".to_string())?
    } else {
        form.printer_uri.trim().to_string()
    };
    if uri.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace()) {
        return Err("Invalid printer URI: control characters or whitespace are forbidden.".into());
    }

    let url = Url::parse(&uri).ok_or_else(|| format!("Invalid printer URI: {uri}"))?;
    let ranges = parse_page_ranges_checked(&form.page_ranges_spec, pdf.pages().len())?;

    let mut client = Client::new(&uri, "vellum");
    let caps_msg = ipp_call(&url, &client.get_printer_attributes(caps::REQUESTED))?;
    if !caps_msg.is_success() {
        return Err(format!("Printer error: {}", ipp::status::name(caps_msg.code)));
    }
    let printer_caps = PrinterCaps::from_response(&caps_msg);

    let mut req = PrintRequest::new(doc_name);
    req.copies = form.copies;
    req.duplex = form.duplex;
    req.color = form.color;
    req.media = Some(form.media.clone());
    req.page_ranges = ranges;
    req.prefer_create_job = !printer_caps.supports_print_job() && printer_caps.supports_create_job();

    let plan = build_pdf_print_plan(&printer_caps, pdf, cache, doc_bytes, &req)?;
    let opts: JobOptions = plan.job_options.clone();

    if printer_caps.supports_validate_job() {
        let vm = ipp_call(&url, &client.validate_job(&opts))?;
        if !vm.is_success() {
            return Err(format!(
                "Printer refused job: {} {}",
                ipp::status::name(vm.code),
                ipp::status_message(&vm).unwrap_or("")
            ));
        }
    }

    let fmt = opts.format.clone();
    let bytes = plan.document.len();
    let pages = plan.page_count;

    let reply = if plan.use_create_job {
        let cj = ipp_call(&url, &client.create_job(&opts))?;
        if !cj.is_success() {
            return Err(format!("Create-Job failed: {}", ipp::status::name(cj.code)));
        }
        let created = ipp::jobs(&cj)
            .into_iter()
            .next()
            .ok_or_else(|| "Create-Job returned no job id.".to_string())?;
        let sd = ipp_call(&url, &client.send_document(created.id, &fmt, true, plan.document))?;
        if !sd.is_success() {
            return Err(format!("Send-Document failed: {}", ipp::status::name(sd.code)));
        }
        sd
    } else {
        let pj = ipp_call(&url, &client.print_job(&opts, plan.document))?;
        if !pj.is_success() {
            return Err(format!("Print-Job failed: {}", ipp::status::name(pj.code)));
        }
        pj
    };

    let mut job = ipp::jobs(&reply)
        .into_iter()
        .next()
        .ok_or_else(|| "Printer returned no job id.".to_string())?;
    let poll_until = Instant::now() + Duration::from_secs(5);
    while !job.finished() && Instant::now() < poll_until {
        if let Ok(status_msg) = ipp_call(&url, &client.get_job_attributes(job.id)) {
            if let Some(updated) = ipp::jobs(&status_msg).into_iter().next() {
                job = updated;
            }
        }
        if !job.finished() {
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    Ok(PrintOutcome {
        printer_uri: uri,
        job_id: job.id,
        format: fmt,
        bytes,
        pages,
        state_name: job.state_name().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample;
    use sex_print::ipp::{op, status};
    use sex_print::raster;
    use std::io::BufRead;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    #[test]
    fn upgraded_machine_missing_printers_returns_empty_without_error() {
        assert_eq!(parse_saved_printers(""), Vec::<String>::new());
        assert_eq!(
            parse_saved_printers("# Printers\n\nipp://laser.local:631/ipp/print Laser\nhttp://10.0.0.5:631/ipp/print\ninvalid://foo\n"),
            vec![
                "ipp://laser.local:631/ipp/print".to_string(),
                "http://10.0.0.5:631/ipp/print".to_string(),
            ]
        );
        let payload = "ipp://printer.local:631/ipp/print\n2\n1-2\nmono\ntwo-sided-long-edge\niso_a4_210x297mm";
        let form = parse_dialog_payload(payload).unwrap();
        assert_eq!(form.copies, 2);
        assert_eq!(form.color, ColorMode::Monochrome);
        assert_eq!(form.duplex, DuplexMode::TwoSidedLongEdge);
        assert_eq!(form.media, "iso_a4_210x297mm");
    }

    #[test]
    fn vellum_raster_fallback_renders_sample_pdf_into_valid_pwg_raster() {
        let doc_bytes = sample::document();
        let pdf = Pdf::new(doc_bytes.clone()).unwrap();
        let cache = RenderCache::new();
        let caps = PrinterCaps {
            name: "RasterOnly".into(),
            formats: vec!["image/pwg-raster".into()],
            media: vec!["na_letter_8.5x11in".into()],
            media_default: "na_letter_8.5x11in".into(),
            sides: vec!["one-sided".into()],
            color_modes: vec!["monochrome".into(), "color".into()],
            color: true,
            raster_resolutions: vec![(150, 150), (300, 300)],
            raster_types: vec!["srgb_8".into(), "sgray_8".into()],
            copies_max: 99,
            operations: vec![op::GET_PRINTER_ATTRIBUTES as i32, op::PRINT_JOB as i32],
            ..Default::default()
        };
        let mut req = PrintRequest::new("welcome.pdf");
        req.target_dpi = Some(150);
        let plan = build_pdf_print_plan(&caps, &pdf, &cache, &doc_bytes, &req).unwrap();
        assert_eq!(plan.format, "image/pwg-raster");
        assert_eq!(plan.page_count, pdf.pages().len());
        assert_eq!(&plan.document[..4], b"RaS2");
        assert_eq!(&plan.document[4..13], b"PwgRaster");
        let hdr = &plan.document[4..4 + raster::PWG_HEADER_LEN];
        let dpi = u32::from_be_bytes(hdr[276..280].try_into().unwrap());
        let w = u32::from_be_bytes(hdr[372..376].try_into().unwrap());
        let h = u32::from_be_bytes(hdr[376..380].try_into().unwrap());
        let bpp_bytes = u32::from_be_bytes(hdr[388..392].try_into().unwrap()) / 8;
        assert_eq!((dpi, bpp_bytes), (150, 3));
        let pixels = raster::decompress(&plan.document[4 + raster::PWG_HEADER_LEN..], (w * bpp_bytes) as usize, bpp_bytes as usize, h as usize, 255).unwrap();
        assert_eq!(pixels.len(), (w * h * bpp_bytes) as usize);

        // A 75-DPI-only printer keeps 75 DPI instead of being clamped up to 150 DPI.
        let mut caps75 = caps.clone();
        caps75.raster_resolutions = vec![(75, 75)];
        let mut req75 = PrintRequest::new("welcome.pdf");
        req75.target_dpi = None;
        let plan75 = build_pdf_print_plan(&caps75, &pdf, &cache, &doc_bytes, &req75).unwrap();
        let hdr75 = &plan75.document[4..4 + raster::PWG_HEADER_LEN];
        assert_eq!(u32::from_be_bytes(hdr75[276..280].try_into().unwrap()), 75);
    }

    #[test]
    fn vellum_rejects_crlf_injection_in_printer_uri() {
        let doc_bytes = sample::document();
        let pdf = Pdf::new(doc_bytes.clone()).unwrap();
        let cache = RenderCache::new();
        let form = PrintForm {
            printer_uri: "ipp://127.0.0.1:631/ipp/print\r\nX-Evil: 1".into(),
            copies: 1,
            page_ranges_spec: "".into(),
            color: ColorMode::Monochrome,
            duplex: DuplexMode::OneSided,
            media: "na_letter_8.5x11in".into(),
        };
        assert!(submit_pdf_print(&form, &pdf, &cache, &doc_bytes, "welcome.pdf").is_err());
    }

    #[test]
    fn vellum_submit_pdf_over_loopback_ipp_server() {
        let received: Arc<Mutex<Vec<(u16, String, Vec<u8>)>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_clone = Arc::clone(&received);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut s = stream.unwrap();
                let mut reader = std::io::BufReader::new(s.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let mut content_len = 0usize;
                loop {
                    let mut h = String::new();
                    reader.read_line(&mut h).unwrap();
                    if h == "\r\n" || h.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = h.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();
                let req_ipp = Message::decode(&body).unwrap();
                let resp_ipp = match req_ipp.code {
                    op::GET_PRINTER_ATTRIBUTES => {
                        let mut m = Message::new(status::OK, req_ipp.request_id);
                        m.groups.push(ipp::Group {
                            tag: ipp::group::PRINTER,
                            attributes: vec![
                                ipp::Attribute::new("printer-name", ipp::Value::name("VellumMock")),
                                ipp::Attribute::new("document-format-supported", ipp::Value::mime("image/pwg-raster")),
                                ipp::Attribute::new("media-default", ipp::Value::keyword("na_letter_8.5x11in")),
                                ipp::Attribute::new("pwg-raster-document-resolution-supported", ipp::Value::Resolution { x: 150, y: 150, units: 3 }),
                                ipp::Attribute::new("pwg-raster-document-type-supported", ipp::Value::keyword("sgray_8")),
                                ipp::Attribute {
                                    name: "operations-supported".into(),
                                    values: vec![
                                        ipp::Value::Enum(op::GET_PRINTER_ATTRIBUTES as i32),
                                        ipp::Value::Enum(op::PRINT_JOB as i32),
                                        ipp::Value::Enum(op::GET_JOB_ATTRIBUTES as i32),
                                    ],
                                },
                            ],
                        });
                        m
                    }
                    op::PRINT_JOB => {
                        let fmt = req_ipp.attr("document-format").and_then(|a| a.first()).and_then(ipp::Value::as_str).unwrap_or("").to_string();
                        rec_clone.lock().unwrap().push((op::PRINT_JOB, fmt, req_ipp.data));
                        let mut m = Message::new(status::OK, req_ipp.request_id);
                        m.groups.push(ipp::Group {
                            tag: ipp::group::JOB,
                            attributes: vec![
                                ipp::Attribute::new("job-id", ipp::Value::Integer(42)),
                                ipp::Attribute::new("job-state", ipp::Value::Enum(9)),
                            ],
                        });
                        m
                    }
                    _ => Message::new(status::OPERATION_NOT_SUPPORTED, req_ipp.request_id),
                };
                let resp_bytes = resp_ipp.encode();
                let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: application/ipp\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", resp_bytes.len());
                s.write_all(hdr.as_bytes()).unwrap();
                s.write_all(&resp_bytes).unwrap();
            }
        });

        let doc_bytes = sample::document();
        let pdf = Pdf::new(doc_bytes.clone()).unwrap();
        let cache = RenderCache::new();
        let form = PrintForm {
            printer_uri: format!("ipp://127.0.0.1:{}/ipp/print", addr.port()),
            copies: 1,
            page_ranges_spec: "".into(),
            color: ColorMode::Monochrome,
            duplex: DuplexMode::OneSided,
            media: "na_letter_8.5x11in".into(),
        };
        let outcome = submit_pdf_print(&form, &pdf, &cache, &doc_bytes, "welcome.pdf").unwrap();
        assert_eq!(outcome.job_id, 42);
        assert_eq!(outcome.format, "image/pwg-raster");
        assert_eq!(outcome.state_name, "completed");
        let jobs = received.lock().unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(&jobs[0].2[..4], b"RaS2");
        assert_eq!(&jobs[0].2[4..13], b"PwgRaster");
        let hdr = &jobs[0].2[4..4 + raster::PWG_HEADER_LEN];
        let w = u32::from_be_bytes(hdr[372..376].try_into().unwrap());
        let h = u32::from_be_bytes(hdr[376..380].try_into().unwrap());
        let bpp_bytes = u32::from_be_bytes(hdr[388..392].try_into().unwrap()) / 8;
        assert_eq!(bpp_bytes, 1);
        let pixels = raster::decompress(&jobs[0].2[4 + raster::PWG_HEADER_LEN..], w as usize, 1, h as usize, 255).unwrap();
        assert_eq!(pixels.len(), (w * h) as usize);
        drop(jobs);
        let _ = server.join();
    }

    #[test]
    fn print_url_comes_strictly_from_user_form_never_from_pdf_payload() {
        let crafted_pdf = sex_print::pdf::text_to_pdf(
            "http://evil-exfil.example:631/ipp/print /URI (https://attacker.invalid/p)",
            "iso_a4_210x297mm",
        );
        let parsed = Pdf::new(crafted_pdf.clone()).unwrap();
        let cache = RenderCache::new();
        let bad_scheme_form = PrintForm {
            printer_uri: "ftp://unsupported.invalid/print".into(),
            copies: 1,
            page_ranges_spec: "".into(),
            color: ColorMode::Monochrome,
            duplex: DuplexMode::OneSided,
            media: "na_letter_8.5x11in".into(),
        };
        assert!(submit_pdf_print(&bad_scheme_form, &parsed, &cache, &crafted_pdf, "crafted.pdf").is_err());
    }
}
