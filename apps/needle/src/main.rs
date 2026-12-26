// SPDX-License-Identifier: GPL-3.0-only
//! Needle: driverless printing and scanning. No drivers, no CUPS, no SANE: printers
//! that speak IPP Everywhere / AirPrint and scanners that speak eSCL (AirScan).
//!
//! ```text
//! run +net needle discover [HOST[:PORT]]        DNS-SD browse (unicast to HOST, else mDNS multicast)
//! run +net needle printers [URI...]             what each printer can do (saved list if none given)
//! run +net needle print URI FILE|--test-page [--format MIME] [--copies N] [--sides KW] [--color] [--media NAME] [--dpi N] [--pages SPEC] [--create-job]
//! run +net needle jobs URI                      the printer's jobs
//! run +net needle cancel URI JOB-ID
//! run +net needle scan ESCL-URL [OUT.png|.jpg|.pdf|.pgm] [--source platen|adf|auto] [--duplex] [--color] [--dpi N] [--format png|jpeg|pdf]
//! ```
//! Lines starting `[needle.` go to the serial record too, for gates.
use sex_print::caps::{self, PrinterCaps};
use sex_print::dnssd::{self, DiscoveryCache, Packet, Service};
use sex_print::escl::{self, Capabilities, InputSourcePref, ScanSettings};
use sex_print::ipp::{self, Client, JobOptions, Message};
use sex_print::job::{self, DocumentInput, PrintRequest};
use sex_print::raster::{Color, Page};
use sex_print::spool_queue::{parse_page_ranges, ColorMode, DuplexMode, PageRange};
use sex_print::{http, pdf, url::Url};
use std::io::{Read, Write};
use std::net::{TcpStream, UdpSocket};
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(target_os = "hermit")]
use sex_std as _;

const SAVED: &str = "printers";
const SAVED_SCANNERS: &str = "scanners";

fn rec(line: &str) {
    println!("{line}");
    #[cfg(target_os = "hermit")]
    sex_std::record(line);
}
fn fail(what: &str) -> ! {
    rec(&format!("[needle.failed] {what}"));
    std::process::exit(1)
}
fn usage() -> ! {
    println!("usage: needle discover [HOST[:PORT]] | printers [URI...]");
    println!("       needle print URI FILE|--test-page [--format MIME] [--copies N] [--sides KW] [--color] [--media NAME] [--dpi N] [--pages SPEC] [--create-job]");
    println!("       needle jobs URI | cancel URI JOB-ID");
    println!("       needle scan ESCL-URL [OUT.png|.jpg|.pdf|.pgm] [--dir DIR] [--source platen|adf|auto] [--duplex] [--color] [--dpi N] [--format png|jpeg|pdf]");
    std::process::exit(2)
}

// --- transport -----------------------------------------------------------------

fn fetch(url: &Url, method: &str, content_type: Option<&str>, body: &[u8]) -> Result<http::Response, String> {
    if url.tls() { return Err(format!("{}:// needs TLS, which Needle doesn't speak yet; use the plain ipp:// or http:// address", url.scheme)); }
    let mut s = TcpStream::connect((url.host.as_str(), url.port)).map_err(|e| format!("can't reach {}: {e}", url.host_header()))?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(60)));
    s.write_all(&http::request(method, url, content_type, body)).map_err(|e| format!("send: {e}"))?;
    let mut data = Vec::new();
    let mut buf = vec![0u8; 65536];
    loop {
        let n = match s.read(&mut buf) {
            Ok(n) => n,
            Err(e) => return Err(format!("read: {e}")),
        };
        if n > 0 { data.extend_from_slice(&buf[..n]); }
        match http::parse_response(&data, n == 0) {
            Ok(Some(r)) => return Ok(r),
            Ok(None) if n == 0 => return Err("connection closed early".into()),
            Ok(None) => {}
            Err(e) => return Err(format!("bad HTTP answer: {e:?}")),
        }
    }
}

fn ipp_call(url: &Url, m: &Message) -> Result<Message, String> {
    let r = fetch(url, "POST", Some("application/ipp"), &m.encode())?;
    if r.status != 200 { return Err(format!("HTTP {}", r.status)); }
    Message::decode(&r.body).map_err(|e| format!("bad IPP answer: {e:?}"))
}

fn printer_url(s: &str) -> Url { Url::parse(s).unwrap_or_else(|| fail(&format!("not a printer address: {s}"))) }

fn get_caps(url: &Url, client: &mut Client) -> PrinterCaps {
    let m = ipp_call(url, &client.get_printer_attributes(caps::REQUESTED)).unwrap_or_else(|e| fail(&format!("printer {url}: {e}")));
    if !m.is_success() { fail(&format!("printer {url}: {}", ipp::status::name(m.code))); }
    PrinterCaps::from_response(&m)
}

// --- discover --------------------------------------------------------------------

fn discover(target: Option<&str>) {
    let sock = UdpSocket::bind("0.0.0.0:0").unwrap_or_else(|e| fail(&format!("udp: {e}")));
    let _ = sock.set_read_timeout(Some(Duration::from_millis(700)));
    let dest = match target {
        Some(t) if t.contains(':') => t.to_string(),
        Some(t) => format!("{t}:{}", dnssd::MDNS_PORT),
        None => format!("{}.{}.{}.{}:{}", 224, 0, 0, 251, dnssd::MDNS_PORT),
    };
    let start = Instant::now();
    let mut cache = DiscoveryCache::new();
    let mut buf = vec![0u8; 9000];
    let mut sent_ok = false;
    // A few sends: the first datagram may be lost while the route is learned.
    for round in 0..4u16 {
        if sock.send_to(&dnssd::browse_query(0x4e64 + round, true), &*dest).is_ok() { sent_ok = true; }
        let until = Instant::now() + Duration::from_millis(1500);
        while Instant::now() < until {
            let Ok((n, peer)) = sock.recv_from(&mut buf) else { continue };
            let Ok(p) = Packet::parse(&buf[..n]) else { continue };
            if !p.is_response() { continue; }
            cache.ingest_packet_from_peer(&p, start.elapsed().as_millis() as u64, peer.ip().is_loopback());
        }
        let now_ms = start.elapsed().as_millis() as u64;
        if !cache.services(now_ms).is_empty() { break; }
    }
    if !sent_ok {
        fail(if target.is_none() { "mDNS multicast is not available here; give the host to ask: needle discover HOST" } else { "could not send the query" });
    }
    let now_ms = start.elapsed().as_millis() as u64;
    let mut found: Vec<Service> = cache.services(now_ms).into_iter().map(|c| c.service.clone()).collect();
    // Instances whose SRV/TXT weren't in the answer: ask for them.
    for s in found.iter_mut().filter(|s| s.port == 0) {
        let q = dnssd::query(1, &[(s.instance.as_str(), dnssd::rtype::SRV), (s.instance.as_str(), dnssd::rtype::TXT)], true);
        for _ in 0..3 {
            let _ = sock.send_to(&q, &*dest);
            if let Ok((n, _)) = sock.recv_from(&mut buf) {
                if let Ok(p) = Packet::parse(&buf[..n]) { dnssd::fill(s, &p); }
            }
            if s.port != 0 { break; }
        }
    }
    let mut saved = String::new();
    let mut saved_scanners = String::new();
    for s in &found {
        // Without an address record the host name is used; .local names need mDNS, so
        // fall back to the host that answered.
        let mut s = s.clone();
        if s.v4.is_empty() && s.v6.is_empty() {
            if let Some(h) = target { s.host = h.split(':').next().unwrap_or(h).to_string(); }
        }
        let uri = s.uri();
        if uri.is_empty() { continue; }
        let kind = if s.is_printer() { "printer" } else { "scanner" };
        let mut line = format!("[needle.{kind}] name={} uri={}", s.name().replace(' ', "_"), uri);
        if s.is_printer() {
            line.push_str(&format!(" formats={} color={} duplex={}", s.txt("pdl").unwrap_or("?"), s.txt("Color").unwrap_or("?"), s.txt("Duplex").unwrap_or("?")));
            if let Some(u) = s.txt("URF") { line.push_str(&format!(" urf={u}")); }
            if !uri.starts_with("ipps") { saved.push_str(&format!("{uri}\n")); }
        } else if s.is_scanner() {
            if let Some(rs) = s.rs() { line.push_str(&format!(" rs={rs}")); }
            if let Some(cs) = s.txt("cs") { line.push_str(&format!(" cs={cs}")); }
            if let Some(ty) = s.ty() { line.push_str(&format!(" ty={}", ty.replace(' ', "_"))); }
            if !uri.starts_with("https") { saved_scanners.push_str(&format!("{uri}\n")); }
        }
        if let Some(u) = s.txt("UUID").or(s.txt("uuid")) { line.push_str(&format!(" uuid={u}")); }
        rec(&line);
    }
    if !saved.is_empty() { let _ = std::fs::write(SAVED, &saved); }
    if !saved_scanners.is_empty() { let _ = std::fs::write(SAVED_SCANNERS, &saved_scanners); }
    rec(&format!("[needle.discover] found={}", found.len()));
}

// --- printers ---------------------------------------------------------------------

fn printers(uris: &[String]) {
    let list: Vec<String> = if uris.is_empty() {
        std::fs::read_to_string(SAVED).unwrap_or_default().lines().map(String::from).filter(|l| !l.is_empty()).collect()
    } else {
        uris.to_vec()
    };
    if list.is_empty() { fail("no printers known: run `needle discover HOST` or give a printer address"); }
    for u in &list {
        let url = printer_url(u);
        let c = get_caps(&url, &mut Client::new(u, "needle"));
        // Serial records stop at 255 bytes: the long lists go last.
        rec(&format!(
            "[needle.printer] name={} uri={u} state={} raster={}dpi media={} formats={} sides={} color={}",
            c.name.replace(' ', "_"), c.state_name(), c.raster_dpi(), c.media_choice(), c.formats.join(","),
            c.sides.join(","), c.color_modes.join(",")
        ));
        if !c.make_and_model.is_empty() { println!("  {} ({})", c.make_and_model, c.info); }
    }
}

// --- print ------------------------------------------------------------------------

/// Text on raster pages: Geist Mono, 10 pt type on 12 pt lines, half-inch margins.
fn text_pages(text: &str, media: &str, dpi: u32) -> Vec<Page> {
    let font = sex_font::resolve_font(true, sex_font::Weight::Regular, false).unwrap_or_else(|| fail("font"));
    let blank = Page::for_media(media, dpi, Color::Gray8).unwrap_or_else(|| Page::for_media("iso_a4_210x297mm", dpi, Color::Gray8).unwrap());
    let (cw, ch) = ((dpi / 12).max(4) as usize, (dpi / 6).max(6) as usize); // 6 pt (0.6 em of 10 pt) by 12 pt
    let margin = (dpi / 2) as usize;
    let cols = ((blank.width as usize).saturating_sub(2 * margin) / cw).max(1);
    let rows = ((blank.height as usize).saturating_sub(2 * margin) / ch).max(1);
    let mut lines: Vec<Vec<char>> = Vec::new();
    for raw in text.split('\n') {
        let l: Vec<char> = raw.trim_end_matches('\r').replace('\t', "    ").chars().collect();
        if l.is_empty() { lines.push(Vec::new()); }
        for chunk in l.chunks(cols) { lines.push(chunk.to_vec()); }
    }
    while lines.len() > 1 && lines.last().is_some_and(|l| l.is_empty()) { lines.pop(); }
    let mut acc = vec![0i32; sex_font::raster::scratch_len(cw, ch)];
    let mut cov = vec![0u8; cw * ch];
    let mut pages = Vec::new();
    for chunk in lines.chunks(rows) {
        let mut p = blank.clone();
        for (r, line) in chunk.iter().enumerate() {
            for (c, &chr) in line.iter().enumerate() {
                if chr == ' ' { continue; }
                cov.fill(0);
                if !sex_font::draw_cell(&font, chr as u32, cw, ch, &mut acc, &mut cov) {
                    sex_font::draw_cell(&font, '?' as u32, cw, ch, &mut acc, &mut cov);
                }
                let (x0, y0) = (margin + c * cw, margin + r * ch);
                for y in 0..ch {
                    let row = (y0 + y) * p.width as usize;
                    for x in 0..cw {
                        let v = cov[y * cw + x];
                        if v > 0 { let px = &mut p.pixels[row + x0 + x]; *px = (*px).min(255 - v); }
                    }
                }
            }
        }
        pages.push(p);
    }
    if pages.is_empty() { pages.push(blank); }
    pages
}

/// A binary PGM (P5) or PPM (P6), 8-bit, as width, height, ARGB.
fn read_pnm(b: &[u8]) -> Option<(usize, usize, Vec<u32>)> {
    let kind = b.get(..2)?;
    let mut fields = Vec::new();
    let mut at = 2;
    while fields.len() < 3 {
        while at < b.len() && (b[at] as char).is_ascii_whitespace() { at += 1; }
        if b.get(at) == Some(&b'#') { while at < b.len() && b[at] != b'\n' { at += 1; } continue; }
        let start = at;
        while at < b.len() && b[at].is_ascii_digit() { at += 1; }
        fields.push(std::str::from_utf8(&b[start..at]).ok()?.parse::<usize>().ok()?);
    }
    at += 1;
    let (w, h, max) = (fields[0], fields[1], fields[2]);
    if max != 255 { return None; }
    let px = match kind { b"P5" => 1, b"P6" => 3, _ => return None };
    let data = b.get(at..at + w * h * px)?;
    Some((w, h, data.chunks(px).map(|c| if px == 1 { 0xFF00_0000 | (c[0] as u32) * 0x01_01_01 } else { 0xFF00_0000 | (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32 }).collect()))
}

const TEST_PAGE: &str = "Needle test page\n\nPrinted from SexOS without a driver: IPP Everywhere, PWG raster.\n\nThe quick brown fox jumps over the lazy dog. 0123456789\n";

#[derive(Debug, Default)]
struct PrintCliArgs {
    uri: String,
    file: String,
    format: Option<String>,
    copies: u16,
    sides: Option<String>,
    color: bool,
    media: Option<String>,
    dpi: Option<u32>,
    pages: Option<Vec<PageRange>>,
    create_job: bool,
}

fn parse_print_args(args: &[String]) -> Result<PrintCliArgs, String> {
    let mut uri: Option<String> = None;
    let mut file: Option<String> = None;
    let mut format: Option<String> = None;
    let mut copies: u16 = 1;
    let mut sides: Option<String> = None;
    let mut color = false;
    let mut media: Option<String> = None;
    let mut dpi: Option<u32> = None;
    let mut pages: Option<Vec<PageRange>> = None;
    let mut create_job = false;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--format" => format = Some(it.next().cloned().ok_or("missing --format value")?),
            "--copies" => {
                let raw = it.next().ok_or("missing --copies value")?;
                let c = raw.parse::<u16>().map_err(|_| format!("invalid --copies: {raw}"))?;
                if c == 0 { return Err("copies must be at least 1".into()); }
                copies = c;
            }
            "--sides" => sides = Some(it.next().cloned().ok_or("missing --sides value")?),
            "--media" => media = Some(it.next().cloned().ok_or("missing --media value")?),
            "--dpi" => {
                let raw = it.next().ok_or("missing --dpi value")?;
                dpi = Some(raw.parse::<u32>().map_err(|_| format!("invalid --dpi: {raw}"))?);
            }
            "--pages" => {
                let raw = it.next().ok_or("missing --pages value")?;
                pages = Some(parse_page_ranges(raw).map_err(|_| format!("invalid --pages: {raw}"))?);
            }
            "--color" => color = true,
            "--create-job" => create_job = true,
            _ if uri.is_none() => uri = Some(a.clone()),
            _ if file.is_none() => file = Some(a.clone()),
            _ => return Err(format!("unexpected argument: {a}")),
        }
    }
    let (Some(uri), Some(file)) = (uri, file) else {
        return Err("missing URI or FILE".into());
    };
    Ok(PrintCliArgs { uri, file, format, copies, sides, color, media, dpi, pages, create_job })
}

fn duplex_from_keyword(kw: Option<&str>) -> DuplexMode {
    match kw {
        Some("two-sided-long-edge") => DuplexMode::TwoSidedLongEdge,
        Some("two-sided-short-edge") => DuplexMode::TwoSidedShortEdge,
        _ => DuplexMode::OneSided,
    }
}

fn print(args: &[String]) {
    let parsed = parse_print_args(args).unwrap_or_else(|e| {
        eprintln!("needle print: {e}");
        usage()
    });
    let url = printer_url(&parsed.uri);
    let mut client = Client::new(&parsed.uri, "needle");
    let c = get_caps(&url, &mut client);
    let media = parsed.media.clone().unwrap_or_else(|| c.media_choice().to_string());
    let (name, bytes) = if parsed.file == "--test-page" {
        ("Needle test page".to_string(), TEST_PAGE.as_bytes().to_vec())
    } else {
        (parsed.file.rsplit('/').next().unwrap_or(&parsed.file).to_string(), std::fs::read(&parsed.file).unwrap_or_else(|e| fail(&format!("can't read {}: {e}", parsed.file))))
    };

    let dpi = c.raster_dpi_for(parsed.dpi);
    let mut req = PrintRequest::new(name);
    req.copies = parsed.copies;
    req.duplex = duplex_from_keyword(parsed.sides.as_deref());
    req.color = if parsed.color { ColorMode::Color } else { ColorMode::Monochrome };
    req.media = Some(media.clone());
    req.target_dpi = Some(dpi);
    req.page_ranges = parsed.pages.clone();
    req.prefer_create_job = parsed.create_job;

    let plan = if let Some(ref f) = parsed.format {
        job::negotiate_and_build(&c, DocumentInput::Raw { mime: f, bytes: &bytes }, &req)
    } else if pdf::is_pdf(&bytes) {
        job::negotiate_and_build(&c, DocumentInput::Pdf(&bytes), &req)
    } else if let Some(kind) = sex_image::sniff(&bytes) {
        if kind == sex_image::Format::Jpeg && c.supports("image/jpeg") {
            job::negotiate_and_build(&c, DocumentInput::Jpeg(&bytes), &req)
        } else {
            let img = sex_image::decode(&bytes, &sex_image::Limits::PHOTO).unwrap_or_else(|e| fail(&format!("picture: {e:?}")));
            job::negotiate_and_build(&c, DocumentInput::ArgbImage { width: img.width as u32, height: img.height as u32, pixels: &img.pixels }, &req)
        }
    } else if let Some((w, h, px)) = read_pnm(&bytes) {
        job::negotiate_and_build(&c, DocumentInput::ArgbImage { width: w as u32, height: h as u32, pixels: &px }, &req)
    } else {
        let text = String::from_utf8_lossy(&bytes);
        if c.raster_format().is_some() {
            let pages = text_pages(&text, &media, dpi);
            job::negotiate_and_build(&c, DocumentInput::RasterPages(pages), &req)
        } else {
            job::negotiate_and_build(&c, DocumentInput::PlainText(&text), &req)
        }
    }
    .unwrap_or_else(|e| fail(&format!("{e}")));

    let mut o: JobOptions = plan.job_options.clone();
    if parsed.format.is_some() {
        o.format = parsed.format.unwrap();
    }
    // Preserve literal explicit --sides when printer didn't advertise sides list.
    if parsed.sides.is_some() && c.sides.is_empty() {
        o.sides = parsed.sides;
    }

    if c.supports_validate_job() {
        match ipp_call(&url, &client.validate_job(&o)) {
            Ok(m) if !m.is_success() => fail(&format!("printer refused the job: {} {}", ipp::status::name(m.code), ipp::status_message(&m).unwrap_or(""))),
            Err(e) => fail(&e),
            Ok(_) => {}
        }
    }

    let fmt = o.format.clone();
    let size = plan.document.len();
    let pages = plan.page_count;
    let m = if plan.use_create_job {
        let cj = ipp_call(&url, &client.create_job(&o)).unwrap_or_else(|e| fail(&e));
        if !cj.is_success() { fail(&format!("Create-Job: {} {}", ipp::status::name(cj.code), ipp::status_message(&cj).unwrap_or(""))); }
        let created = ipp::jobs(&cj).into_iter().next().unwrap_or_else(|| fail("Create-Job gave no job id"));
        let sd = ipp_call(&url, &client.send_document(created.id, &fmt, true, plan.document)).unwrap_or_else(|e| fail(&e));
        if !sd.is_success() { fail(&format!("Send-Document: {} {}", ipp::status::name(sd.code), ipp::status_message(&sd).unwrap_or(""))); }
        sd
    } else {
        let pj = ipp_call(&url, &client.print_job(&o, plan.document)).unwrap_or_else(|e| fail(&e));
        if !pj.is_success() { fail(&format!("Print-Job: {} {}", ipp::status::name(pj.code), ipp::status_message(&pj).unwrap_or(""))); }
        pj
    };

    let mut job = ipp::jobs(&m).into_iter().next().unwrap_or_else(|| fail("the printer gave no job id"));
    rec(&format!("[needle.sent] id={} format={fmt} bytes={size} pages={pages} media={} dpi={}", job.id, plan.media, plan.dpi));
    let until = Instant::now() + Duration::from_secs(120);
    while !job.finished() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(500));
        if let Ok(r) = ipp_call(&url, &client.get_job_attributes(job.id)) {
            if let Some(j) = ipp::jobs(&r).into_iter().next() { job = j; }
        }
    }
    rec(&format!("[needle.job] id={} state={} reasons={}", job.id, job.state_name(), job.reasons.join(",")));
    if job.state != 9 && job.finished() { std::process::exit(1); }
}

fn jobs(uri: &str) {
    let url = printer_url(uri);
    let mut client = Client::new(uri, "needle");
    let want = ["job-id", "job-state", "job-name", "job-state-reasons", "job-uri"];
    let mut m = ipp_call(&url, &client.get_jobs("all", &want)).unwrap_or_else(|e| fail(&e));
    if !m.is_success() { m = ipp_call(&url, &client.get_jobs("completed", &want)).unwrap_or_else(|e| fail(&e)); }
    let js = ipp::jobs(&m);
    for j in &js { rec(&format!("[needle.job] id={} state={} name={}", j.id, j.state_name(), j.name.replace(' ', "_"))); }
    rec(&format!("[needle.jobs] count={}", js.len()));
}

fn cancel(uri: &str, id: &str) {
    let url = printer_url(uri);
    let id: i32 = id.parse().unwrap_or_else(|_| usage());
    let m = ipp_call(&url, &Client::new(uri, "needle").cancel_job(id)).unwrap_or_else(|e| fail(&e));
    rec(&format!("[needle.cancel] id={id} status={}", ipp::status::name(m.code)));
    if !m.is_success() { std::process::exit(1); }
}

// --- scan -------------------------------------------------------------------------

#[derive(Debug, Default)]
struct ScanCliArgs {
    root: String,
    out: Option<String>,
    dir: Option<String>,
    source: InputSourcePref,
    duplex: bool,
    color: bool,
    dpi: u32,
    format: Option<String>,
}

fn parse_scan_args(args: &[String]) -> Result<ScanCliArgs, String> {
    let mut root: Option<String> = None;
    let mut out: Option<String> = None;
    let mut dir: Option<String> = None;
    let mut source = InputSourcePref::Auto;
    let mut duplex = false;
    let mut color = false;
    let mut dpi = 150u32;
    let mut format: Option<String> = None;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--color" => color = true,
            "--duplex" => duplex = true,
            "--dir" => {
                dir = Some(it.next().ok_or("missing --dir value")?.clone());
            }
            "--dpi" => {
                let raw = it.next().ok_or("missing --dpi value")?;
                dpi = raw.parse::<u32>().map_err(|_| format!("invalid --dpi: {raw}"))?;
            }
            "--source" => {
                let raw = it.next().ok_or("missing --source value")?;
                source = match raw.to_ascii_lowercase().as_str() {
                    "platen" | "flatbed" => InputSourcePref::Platen,
                    "adf" | "feeder" => InputSourcePref::Feeder,
                    "auto" => InputSourcePref::Auto,
                    _ => return Err(format!("invalid --source: {raw}")),
                };
            }
            "--format" => {
                let raw = it.next().ok_or("missing --format value")?;
                format = Some(raw.to_ascii_lowercase());
            }
            _ if root.is_none() => root = Some(a.clone()),
            _ if out.is_none() => out = Some(a.clone()),
            _ => return Err(format!("unexpected argument: {a}")),
        }
    }
    let Some(root) = root else { return Err("missing scanner URL".into()); };
    Ok(ScanCliArgs { root, out, dir, source, duplex, color, dpi, format })
}

fn default_scan_out_path(ext: &str) -> String {
    let base_dir = if Path::new("/pictures").is_dir() {
        "/pictures/Scans"
    } else {
        "Pictures/Scans"
    };
    for idx in 1..=9999 {
        let candidate = format!("{base_dir}/scan-{idx:03}.{ext}");
        if !Path::new(&candidate).exists() {
            return candidate;
        }
    }
    format!("{base_dir}/scan.{ext}")
}

fn scan(args: &[String]) {
    let parsed = parse_scan_args(args).unwrap_or_else(|e| {
        eprintln!("needle scan: {e}");
        usage()
    });
    let base = Url::parse(&parsed.root).unwrap_or_else(|| fail(&format!("not a scanner address: {}", parsed.root)));
    let out = if let Some(dir) = parsed.dir.as_deref() {
        let ext = match parsed.format.as_deref() {
            Some("jpg" | "jpeg" | "image/jpeg") => "jpg",
            Some("pdf" | "application/pdf") => "pdf",
            _ => "png",
        };
        let leaf = parsed
            .out
            .as_deref()
            .and_then(|o| Path::new(o).file_name())
            .and_then(|f| f.to_str())
            .filter(|f| !f.is_empty() && *f != "." && *f != "..")
            .map(str::to_string)
            .unwrap_or_else(|| format!("scan-001.{ext}"));
        format!("{}/{leaf}", dir.trim_end_matches('/'))
    } else {
        parsed.out.unwrap_or_else(|| {
            let ext = match parsed.format.as_deref() {
                Some("jpg" | "jpeg" | "image/jpeg") => "jpg",
                Some("pdf" | "application/pdf") => "pdf",
                _ => "png",
            };
            default_scan_out_path(ext)
        })
    };
    let ext = out.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let want = match parsed.format.as_deref() {
        Some("jpg" | "jpeg" | "image/jpeg") => "image/jpeg",
        Some("pdf" | "application/pdf") => "application/pdf",
        Some("png" | "image/png") => "image/png",
        _ => match ext.as_str() { "jpg" | "jpeg" => "image/jpeg", "pdf" => "application/pdf", _ => "image/png" },
    };
    let at = |path: String| Url { path, ..base.clone() };
    let r = fetch(&at(escl::capabilities_path(&base.path)), "GET", None, b"").unwrap_or_else(|e| fail(&e));
    if r.status != 200 { fail(&format!("ScannerCapabilities: HTTP {}", r.status)); }
    let caps = Capabilities::parse(&String::from_utf8_lossy(&r.body)).unwrap_or_else(|_| fail("ScannerCapabilities is not readable XML"));
    let s = ScanSettings::choose_with(&caps, parsed.source, parsed.duplex, want, !parsed.color, parsed.dpi)
        .unwrap_or_else(|e| fail(&format!("the scanner offers no matching input ({e:?})")));
    println!("Scanning on {} ({}, {} dpi, {})", caps.make_and_model, s.input_source, s.resolution, s.format);
    let r = fetch(&at(escl::jobs_path(&base.path)), "POST", Some("text/xml"), s.to_xml().as_bytes()).unwrap_or_else(|e| fail(&e));
    if r.status != 201 && r.status != 200 { fail(&format!("ScanJobs: HTTP {}", r.status)); }
    let job = r.header("location").and_then(|l| base.join(l)).unwrap_or_else(|| fail("the scanner gave no job location"));
    let mut pages: Vec<(String, Vec<u8>)> = Vec::new();
    let mut busy = 0;
    loop {
        let r = fetch(&Url { path: escl::next_document_path(&job.path), ..job.clone() }, "GET", None, b"").unwrap_or_else(|e| fail(&e));
        match r.status {
            200 => {
                let ctype = r.header("content-type").unwrap_or(&s.format).to_string();
                if !escl::is_valid_image_or_pdf(&ctype, &r.body) {
                    let _ = fetch(&Url { path: escl::delete_job_path(&job.path), ..job.clone() }, "DELETE", None, b"");
                    fail(&format!("scanned document failed {ctype} payload validation"));
                }
                pages.push((ctype, r.body));
            }
            404 | 410 => break,
            503 if busy < 60 => { busy += 1; std::thread::sleep(Duration::from_millis(500)); continue; }
            other => fail(&format!("NextDocument: HTTP {other}")),
        }
        if s.input_source == "Platen" || pages.len() >= 500 { break; }
    }
    let _ = fetch(&Url { path: escl::delete_job_path(&job.path), ..job.clone() }, "DELETE", None, b"");
    if pages.is_empty() { fail("the scanner returned no pages"); }
    if let Some(parent) = Path::new(&out).parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut total = 0;
    for (i, (_ctype, data)) in pages.iter().enumerate() {
        let name = if i == 0 { out.clone() } else { match out.rsplit_once('.') { Some((b, e)) => format!("{b}-{}.{e}", i + 1), None => format!("{out}-{}", i + 1) } };
        let bytes = if ext == "pgm" {
            let img = sex_image::decode(data, &sex_image::Limits::PHOTO).unwrap_or_else(|e| fail(&format!("scanned page: {e:?}")));
            let mut b = format!("P5\n{} {}\n255\n", img.width, img.height).into_bytes();
            b.extend(img.pixels.iter().map(|v| (((v >> 16) & 255) * 77 + ((v >> 8) & 255) * 150 + (v & 255) * 29 >> 8) as u8));
            b
        } else {
            data.clone()
        };
        std::fs::write(&name, &bytes).unwrap_or_else(|e| fail(&format!("can't write {name}: {e}")));
        total += bytes.len();
        println!("wrote {name}");
    }
    rec(&format!("[needle.scan] pages={} bytes={total} format={} out={out}", pages.len(), s.format));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { usage() };
    let rest = &args[1..];
    match cmd.as_str() {
        "discover" => discover(rest.first().map(|s| s.as_str())),
        "printers" => printers(rest),
        "print" => print(rest),
        "jobs" => jobs(rest.first().unwrap_or_else(|| usage())),
        "cancel" if rest.len() == 2 => cancel(&rest[0], &rest[1]),
        "scan" => scan(rest),
        _ => usage(),
    }
    let _ = std::io::stdout().flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_print_and_scan_argument_parsing() {
        let args: Vec<String> = [
            "ipp://10.0.2.2:631/ipp/print",
            "report.pdf",
            "--copies", "3",
            "--sides", "two-sided-long-edge",
            "--color",
            "--dpi", "300",
            "--pages", "1-2,5",
            "--create-job",
        ].iter().map(|s| s.to_string()).collect();
        let p = parse_print_args(&args).unwrap();
        assert_eq!(p.copies, 3);
        assert!(p.color);
        assert!(p.create_job);
        assert_eq!(p.dpi, Some(300));
        assert_eq!(p.pages.as_ref().unwrap().len(), 2);

        let sargs: Vec<String> = [
            "http://10.0.2.2:8080/eSCL",
            "scan-001.jpg",
            "--dir", "@/pictures/Scans",
            "--source", "adf",
            "--duplex",
            "--color",
            "--dpi", "600",
            "--format", "jpeg",
        ].iter().map(|s| s.to_string()).collect();
        let s = parse_scan_args(&sargs).unwrap();
        assert_eq!(s.source, InputSourcePref::Feeder);
        assert!(s.duplex);
        assert!(s.color);
        assert_eq!(s.dpi, 600);
        assert_eq!(s.format.as_deref(), Some("jpeg"));
        assert_eq!(s.dir.as_deref(), Some("@/pictures/Scans"));
        assert_eq!(s.out.as_deref(), Some("scan-001.jpg"));
    }
}
