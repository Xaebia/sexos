// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Real in-process loopback integration suite proving:
//! mDNS/DNS-SD discovery (with TXT parsing & TTL cache) -> IPP Everywhere
//! Get-Printer-Attributes -> capability negotiation -> Print-Job / Create-Job+Send-Document
//! -> Get-Job-Attributes / Cancel-Job -> PWG raster verification -> eSCL AirScan
//! ScannerCapabilities -> ScanJobs -> NextDocument -> DELETE -> PNG/JPEG verification.

use sex_print::caps::{PrinterCaps, REQUESTED};
use sex_print::dnssd::{self, DiscoveryCache, Packet};
use sex_print::escl::{self, Capabilities, InputSourcePref, ScanSettings};
use sex_print::http;
use sex_print::ipp::{self, Client, Group, Message, Value};
use sex_print::job::{self, DocumentInput, PrintRequest};
use sex_print::pdf;
use sex_print::raster::{self, Color, Page};
use sex_print::spool_queue::DuplexMode;
use sex_print::url::Url;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn minimal_valid_png() -> Vec<u8> {
    // 1x1 RGB PNG (valid signature + IHDR + IDAT + IEND)
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xDE,
        0x00, 0x00, 0x00, 0x0C, b'I', b'D', b'A', b'T',
        0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00,
        0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0,
        0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D',
        0xAE, 0x42, 0x60, 0x82,
    ]
}

fn minimal_valid_jpeg() -> Vec<u8> {
    vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xD9]
}

#[derive(Clone, Debug)]
struct RecordedJob {
    id: i32,
    state: i32,
    name: String,
    format: String,
    data: Vec<u8>,
}

struct MockPrinterState {
    uri: String,
    ops_seen: Vec<u16>,
    jobs: Vec<RecordedJob>,
}

struct MockPrinter {
    port: u16,
    state: Arc<Mutex<MockPrinterState>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockPrinter {
    fn start(supports_pdf: bool, create_job_only: bool) -> Self {
        Self::start_with_fixture("ipp_gpa_response.bin", supports_pdf, create_job_only)
    }

    fn start_with_fixture(fixture_name: &str, supports_pdf: bool, create_job_only: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let uri = format!("ipp://127.0.0.1:{port}/ipp/print");
        let state = Arc::new(Mutex::new(MockPrinterState {
            uri: uri.clone(),
            ops_seen: Vec::new(),
            jobs: Vec::new(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let st = state.clone();
        let sp = stop.clone();
        let gpa_bytes = fixture(fixture_name);

        let handle = thread::spawn(move || {
            let gpa_template = Message::decode(&gpa_bytes).unwrap();
            while !sp.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let (method, _path, _hdrs, body) = read_http_request(&mut stream);
                        if method != "POST" {
                            write_http_response(&mut stream, 405, "text/plain", &[], b"Method Not Allowed");
                            continue;
                        }
                        let req = Message::decode(&body).unwrap();
                        let reply = handle_ipp_request(&st, &gpa_template, supports_pdf, create_job_only, &req);
                        write_http_response(&mut stream, 200, "application/ipp", &[], &reply.encode());
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self { port, state, stop, handle: Some(handle) }
    }

    fn uri(&self) -> String {
        format!("ipp://127.0.0.1:{}/ipp/print", self.port)
    }
}

impl Drop for MockPrinter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_ipp_request(
    state: &Arc<Mutex<MockPrinterState>>,
    gpa_template: &Message,
    supports_pdf: bool,
    create_job_only: bool,
    req: &Message,
) -> Message {
    let mut st = state.lock().unwrap();
    st.ops_seen.push(req.code);
    let mut resp = Message::new(ipp::status::OK, req.request_id);
    resp.version = req.version;
    resp.push(ipp::group::OPERATION, ipp::Attribute::new("attributes-charset", Value::Str(ipp::tag::CHARSET, "utf-8".into())));
    resp.push(ipp::group::OPERATION, ipp::Attribute::new("attributes-natural-language", Value::Str(ipp::tag::LANGUAGE, "en".into())));

    match req.code {
        ipp::op::GET_PRINTER_ATTRIBUTES => {
            let mut printer_group = gpa_template.group(ipp::group::PRINTER).unwrap().clone();
            for attr in &mut printer_group.attributes {
                if attr.name == "printer-uri-supported" {
                    attr.values = vec![Value::uri(&st.uri)];
                } else if attr.name == "document-format-supported" && !supports_pdf {
                    attr.values = vec![Value::mime("image/pwg-raster"), Value::mime("image/urf")];
                } else if attr.name == "operations-supported" && create_job_only {
                    attr.values = vec![
                        Value::Enum(ipp::op::VALIDATE_JOB as i32),
                        Value::Enum(ipp::op::CREATE_JOB as i32),
                        Value::Enum(ipp::op::SEND_DOCUMENT as i32),
                        Value::Enum(ipp::op::CANCEL_JOB as i32),
                        Value::Enum(ipp::op::GET_JOB_ATTRIBUTES as i32),
                        Value::Enum(ipp::op::GET_PRINTER_ATTRIBUTES as i32),
                    ];
                }
            }
            resp.groups.push(printer_group);
        }
        ipp::op::VALIDATE_JOB => {
            let fmt = req.attr("document-format").and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("");
            if !supports_pdf && fmt == "application/pdf" {
                resp.code = ipp::status::DOCUMENT_FORMAT_NOT_SUPPORTED;
            }
        }
        ipp::op::PRINT_JOB => {
            let name = req.attr("job-name").and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("job").to_string();
            let fmt = req.attr("document-format").and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("application/octet-stream").to_string();
            let id = (st.jobs.len() + 1) as i32;
            let job = RecordedJob { id, state: 9, name, format: fmt, data: req.data.clone() };
            resp.groups.push(job_to_group(&st.uri, &job));
            st.jobs.push(job);
        }
        ipp::op::CREATE_JOB => {
            let name = req.attr("job-name").and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("job").to_string();
            let id = (st.jobs.len() + 1) as i32;
            let job = RecordedJob { id, state: 3, name, format: String::new(), data: Vec::new() };
            resp.groups.push(job_to_group(&st.uri, &job));
            st.jobs.push(job);
        }
        ipp::op::SEND_DOCUMENT => {
            let jid = req.attr("job-id").and_then(|a| a.first()).and_then(Value::as_int).unwrap_or(0);
            let fmt = req.attr("document-format").and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("application/octet-stream").to_string();
            let last = req.attr("last-document").and_then(|a| a.first()).and_then(Value::as_bool).unwrap_or(true);
            let uri = st.uri.clone();
            if let Some(job) = st.jobs.iter_mut().find(|j| j.id == jid) {
                job.format = fmt;
                job.data.extend_from_slice(&req.data);
                if last { job.state = 9; }
                let g = job_to_group(&uri, job);
                resp.groups.push(g);
            } else {
                resp.code = ipp::status::NOT_FOUND;
            }
        }
        ipp::op::GET_JOB_ATTRIBUTES => {
            let jid = req.attr("job-id").and_then(|a| a.first()).and_then(Value::as_int).unwrap_or(0);
            let uri = st.uri.clone();
            if let Some(job) = st.jobs.iter().find(|j| j.id == jid) {
                resp.groups.push(job_to_group(&uri, job));
            } else {
                resp.code = ipp::status::NOT_FOUND;
            }
        }
        ipp::op::GET_JOBS => {
            let uri = st.uri.clone();
            let groups: Vec<Group> = st.jobs.iter().map(|j| job_to_group(&uri, j)).collect();
            resp.groups.extend(groups);
        }
        ipp::op::CANCEL_JOB => {
            let jid = req.attr("job-id").and_then(|a| a.first()).and_then(Value::as_int).unwrap_or(0);
            if let Some(job) = st.jobs.iter_mut().find(|j| j.id == jid) {
                if job.state >= 7 {
                    resp.code = ipp::status::NOT_POSSIBLE;
                } else {
                    job.state = 7;
                }
            } else {
                resp.code = ipp::status::NOT_FOUND;
            }
        }
        _ => resp.code = ipp::status::OPERATION_NOT_SUPPORTED,
    }
    resp
}

fn job_to_group(uri: &str, j: &RecordedJob) -> Group {
    let reason = if j.state == 9 { "job-completed-successfully" } else { "none" };
    Group {
        tag: ipp::group::JOB,
        attributes: vec![
            ipp::Attribute::new("job-id", Value::Integer(j.id)),
            ipp::Attribute::new("job-uri", Value::uri(&format!("{uri}/{}", j.id))),
            ipp::Attribute::new("job-state", Value::Enum(j.state)),
            ipp::Attribute::new("job-state-reasons", Value::keyword(reason)),
            ipp::Attribute::new("job-name", Value::name(&j.name)),
        ],
    }
}

struct MockScannerState {
    settings_xml: Vec<String>,
    pages_queue: Vec<(String, Vec<u8>)>,
    busy_once: bool,
    deleted: bool,
}

struct MockScanner {
    port: u16,
    state: Arc<Mutex<MockScannerState>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockScanner {
    fn start(caps_xml: String, pages: Vec<(String, Vec<u8>)>, busy_once: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(Mutex::new(MockScannerState {
            settings_xml: Vec::new(),
            pages_queue: pages,
            busy_once,
            deleted: false,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let st = state.clone();
        let sp = stop.clone();

        let handle = thread::spawn(move || {
            while !sp.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let (method, path, _hdrs, body) = read_http_request(&mut stream);
                        match (method.as_str(), path.as_str()) {
                            ("GET", "/eSCL/ScannerCapabilities") => {
                                write_http_response(&mut stream, 200, "text/xml", &[], caps_xml.as_bytes());
                            }
                            ("POST", "/eSCL/ScanJobs") => {
                                let mut guard = st.lock().unwrap();
                                guard.settings_xml.push(String::from_utf8_lossy(&body).into_owned());
                                write_http_response(
                                    &mut stream,
                                    201,
                                    "text/plain",
                                    &[("Location", "/eSCL/ScanJobs/1")],
                                    b"",
                                );
                            }
                            ("GET", "/eSCL/ScanJobs/1/NextDocument") => {
                                let mut guard = st.lock().unwrap();
                                if guard.busy_once {
                                    guard.busy_once = false;
                                    write_http_response(&mut stream, 503, "text/plain", &[], b"Busy");
                                } else if !guard.pages_queue.is_empty() {
                                    let (ctype, bytes) = guard.pages_queue.remove(0);
                                    write_http_response(&mut stream, 200, &ctype, &[], &bytes);
                                } else {
                                    write_http_response(&mut stream, 404, "text/plain", &[], b"No more pages");
                                }
                            }
                            ("DELETE", "/eSCL/ScanJobs/1") => {
                                st.lock().unwrap().deleted = true;
                                write_http_response(&mut stream, 200, "text/plain", &[], b"");
                            }
                            _ => write_http_response(&mut stream, 404, "text/plain", &[], b"Not Found"),
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self { port, state, stop, handle: Some(handle) }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}/eSCL", self.port)
    }
}

impl Drop for MockScanner {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct MockMdnsResponder {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockMdnsResponder {
    fn start(printer_port: u16, scanner_port: u16) -> Self {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        sock.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
        let port = sock.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let sp = stop.clone();

        let handle = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            while !sp.load(Ordering::Relaxed) {
                let Ok((n, peer)) = sock.recv_from(&mut buf) else { continue };
                let Ok(pkt) = Packet::parse(&buf[..n]) else { continue };
                let p_bytes = dnssd::advertise_service(
                    pkt.id,
                    dnssd::IPP,
                    "Needle Loopback Printer",
                    "loopback-printer.local",
                    printer_port,
                    60,
                    Some([127, 0, 0, 1]),
                    None,
                    &[
                        ("txtvers", "1"),
                        ("rp", "ipp/print"),
                        ("pdl", "application/pdf,image/pwg-raster,image/urf"),
                        ("URF", "V1.4,CP1,W8,SRGB24,RS300"),
                        ("Color", "T"),
                        ("Duplex", "T"),
                        ("ty", "SexOS Loopback MFP"),
                    ],
                );
                let _ = sock.send_to(&p_bytes, peer);
                let s_bytes = dnssd::advertise_service(
                    pkt.id,
                    dnssd::USCAN,
                    "Needle Loopback Scanner",
                    "loopback-scanner.local",
                    scanner_port,
                    60,
                    Some([127, 0, 0, 1]),
                    None,
                    &[
                        ("txtvers", "1"),
                        ("rs", "eSCL"),
                        ("cs", "color,grayscale,binary"),
                        ("pdl", "image/png,image/jpeg,application/pdf"),
                        ("ty", "SexOS Loopback Scanner"),
                        ("Duplex", "T"),
                    ],
                );
                let _ = sock.send_to(&s_bytes, peer);
            }
        });

        Self { port, stop, handle: Some(handle) }
    }
}

impl Drop for MockMdnsResponder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> (String, String, Vec<(String, String)>, Vec<u8>) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end;
    loop {
        let n = stream.read(&mut chunk).unwrap_or(0);
        if n == 0 {
            head_end = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(buf.len());
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            head_end = pos;
            break;
        }
    }
    let head_str = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let mut hdrs = Vec::new();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
            hdrs.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let body_start = (head_end + 4).min(buf.len());
    while buf.len() - body_start < content_len {
        let n = stream.read(&mut chunk).unwrap_or(0);
        if n == 0 { break; }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body = buf[body_start..body_start + content_len.min(buf.len() - body_start)].to_vec();
    (method, path, hdrs, body)
}

fn write_http_response(stream: &mut TcpStream, status: u16, ctype: &str, extra: &[(&str, &str)], body: &[u8]) {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn http_call(url: &Url, method: &str, content_type: Option<&str>, body: &[u8]) -> http::Response {
    let mut s = TcpStream::connect((url.host.as_str(), url.port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(&http::request(method, url, content_type, body)).unwrap();
    let mut data = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = s.read(&mut buf).unwrap();
        if n > 0 { data.extend_from_slice(&buf[..n]); }
        if let Some(resp) = http::parse_response(&data, n == 0).unwrap() {
            return resp;
        }
    }
}

fn ipp_call(url: &Url, msg: &Message) -> Message {
    let resp = http_call(url, "POST", Some("application/ipp"), &msg.encode());
    assert_eq!(resp.status, 200);
    Message::decode(&resp.body).unwrap()
}

#[test]
fn end_to_end_discover_print_verify_pwg_and_scan_verify_png_jpeg() {
    let printer = MockPrinter::start(true, false);
    let scanner = MockScanner::start(
        String::from_utf8(fixture("escl_capabilities.xml")).unwrap(),
        vec![("image/png".into(), minimal_valid_png())],
        true,
    );
    let mdns = MockMdnsResponder::start(printer.port, scanner.port);

    // 1. Discover via DNS-SD/mDNS and ingest into DiscoveryCache.
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
    sock.send_to(&dnssd::browse_query(0x4e64, true), ("127.0.0.1", mdns.port)).unwrap();

    let mut cache = DiscoveryCache::new();
    let mut buf = [0u8; 4096];
    for _ in 0..4 {
        if let Ok((n, peer)) = sock.recv_from(&mut buf) {
            if let Ok(pkt) = Packet::parse(&buf[..n]) {
                // LAN multicast policy rejects loopback/public IPs; explicit loopback peer test allows 127.0.0.1.
                if pkt.is_response() {
                    let mut lan_only = DiscoveryCache::new();
                    lan_only.ingest_packet(&pkt, 10_000);
                    assert!(lan_only.services(10_000).is_empty(), "LAN multicast mode must reject loopback 127.0.0.1");
                }
                cache.ingest_packet_from_peer(&pkt, 10_000, peer.ip().is_loopback());
            }
        }
        if !cache.printers(10_000).is_empty() && !cache.scanners(10_000).is_empty() {
            break;
        }
    }
    let printer_svc = {
        let printers = cache.printers(10_000);
        assert_eq!(printers.len(), 1);
        assert_eq!(printers[0].service.uri(), printer.uri());
        assert_eq!(printers[0].service.ty(), Some("SexOS Loopback MFP"));
        printers[0].service.clone()
    };
    let scanner_svc = {
        let scanners = cache.scanners(10_000);
        assert_eq!(scanners.len(), 1);
        assert_eq!(scanners[0].service.uri(), scanner.url());
        assert_eq!(scanners[0].service.rs(), Some("eSCL"));
        assert_eq!(scanners[0].service.cs(), ["color", "grayscale", "binary"]);
        scanners[0].service.clone()
    };
    assert_eq!(cache.resolve_local_host("loopback-printer.local", 10_000), Some((Some([127, 0, 0, 1]), None)));

    // 2. IPP Everywhere: Get-Printer-Attributes -> Negotiate -> Validate-Job -> Print-Job -> Get-Job-Attributes.
    let printer_url = Url::parse(&printer_svc.uri()).unwrap();
    let mut client = Client::new(&printer_svc.uri(), "needle");
    let gpa = ipp_call(&printer_url, &client.get_printer_attributes(REQUESTED));
    assert!(gpa.is_success());
    let caps = PrinterCaps::from_response(&gpa);

    // Build a 1-page grayscale image with dark ink to print via PWG Raster.
    let mut page = Page::for_media("iso_a4_210x297mm", 75, Color::Gray8).unwrap();
    for y in 40..80 {
        for x in 40..120 {
            let idx = y * page.width as usize + x;
            page.pixels[idx] = 0;
        }
    }
    let mut req = PrintRequest::new("e2e-page.pwg");
    req.duplex = DuplexMode::TwoSidedLongEdge;
    req.target_dpi = Some(75);
    let plan = job::negotiate_and_build(&caps, DocumentInput::RasterPages(vec![page]), &req).unwrap();
    assert_eq!(plan.format, "image/pwg-raster");
    assert!(!plan.use_create_job);

    let val_resp = ipp_call(&printer_url, &client.validate_job(&plan.job_options));
    assert!(val_resp.is_success());

    let pj_resp = ipp_call(&printer_url, &client.print_job(&plan.job_options, plan.document));
    assert!(pj_resp.is_success());
    let submitted = ipp::jobs(&pj_resp).into_iter().next().unwrap();
    assert_eq!(submitted.id, 1);

    let status_resp = ipp_call(&printer_url, &client.get_job_attributes(submitted.id));
    assert!(status_resp.is_success());
    assert_eq!(ipp::jobs(&status_resp)[0].state, 9);

    // Verify the printer received valid IPP binary payload & decompressible PWG raster with ink.
    {
        let st = printer.state.lock().unwrap();
        assert_eq!(st.jobs.len(), 1);
        assert_eq!(st.jobs[0].format, "image/pwg-raster");
        assert!(st.jobs[0].data.starts_with(b"RaS2"));
        let hdr = &st.jobs[0].data[4..4 + raster::PWG_HEADER_LEN];
        let u32_at = |off: usize| u32::from_be_bytes(hdr[off..off + 4].try_into().unwrap());
        let width = u32_at(372) as usize;
        let height = u32_at(376) as usize;
        let bpl = u32_at(392) as usize;
        let bpp = (u32_at(388) / 8) as usize;
        assert_eq!((width, height, bpp), (620, 877, 3));
        let compressed = &st.jobs[0].data[4 + raster::PWG_HEADER_LEN..];
        let decoded_pixels = raster::decompress(compressed, bpl, bpp, height, 255).unwrap();
        let dark = decoded_pixels.chunks_exact(bpp).filter(|px| px[0] < 64).count();
        assert_eq!(dark, 40 * 80);
    }

    // 3. eSCL AirScan: GET ScannerCapabilities -> POST ScanJobs -> GET NextDocument (with 503 retry) -> DELETE.
    let scanner_base = Url::parse(&scanner_svc.uri()).unwrap();
    let cap_resp = http_call(&Url { path: escl::capabilities_path(&scanner_base.path), ..scanner_base.clone() }, "GET", None, b"");
    assert_eq!(cap_resp.status, 200);
    let scan_caps = Capabilities::parse(&String::from_utf8_lossy(&cap_resp.body)).unwrap();
    let settings = ScanSettings::choose_with(&scan_caps, InputSourcePref::Platen, false, "image/png", false, 300).unwrap();
    assert_eq!(settings.input_source, "Platen");
    assert_eq!(settings.resolution, 300);
    assert_eq!(settings.color_mode, "RGB24");

    let job_resp = http_call(
        &Url { path: escl::jobs_path(&scanner_base.path), ..scanner_base.clone() },
        "POST",
        Some("text/xml"),
        settings.to_xml().as_bytes(),
    );
    assert_eq!(job_resp.status, 201);
    let job_url = scanner_base.join(job_resp.header("location").unwrap()).unwrap();

    // First NextDocument returns 503 busy; retry succeeds with PNG.
    let next1 = http_call(&Url { path: escl::next_document_path(&job_url.path), ..job_url.clone() }, "GET", None, b"");
    assert_eq!(next1.status, 503);
    let next2 = http_call(&Url { path: escl::next_document_path(&job_url.path), ..job_url.clone() }, "GET", None, b"");
    assert_eq!(next2.status, 200);
    assert!(escl::is_valid_image_or_pdf("image/png", &next2.body));
    let next3 = http_call(&Url { path: escl::next_document_path(&job_url.path), ..job_url.clone() }, "GET", None, b"");
    assert_eq!(next3.status, 404);
    let del = http_call(&Url { path: escl::delete_job_path(&job_url.path), ..job_url.clone() }, "DELETE", None, b"");
    assert_eq!(del.status, 200);
    assert!(scanner.state.lock().unwrap().deleted);
}

#[test]
fn end_to_end_create_job_send_document_and_adf_duplex_jpeg_scan() {
    let printer = MockPrinter::start(true, true);
    let printer_url = Url::parse(&printer.uri()).unwrap();
    let mut client = Client::new(&printer.uri(), "needle");

    let gpa = ipp_call(&printer_url, &client.get_printer_attributes(REQUESTED));
    let caps = PrinterCaps::from_response(&gpa);
    assert!(caps.supports_create_job());

    let pdf_doc = pdf::text_to_pdf("Hello via Create-Job + Send-Document\n", "iso_a4_210x297mm");
    let mut req = PrintRequest::new("memo.pdf");
    req.prefer_create_job = true;
    let plan = job::negotiate_and_build(&caps, DocumentInput::Pdf(&pdf_doc), &req).unwrap();
    assert!(plan.use_create_job);

    let cj = ipp_call(&printer_url, &client.create_job(&plan.job_options));
    assert!(cj.is_success());
    let created = ipp::jobs(&cj).into_iter().next().unwrap();

    let sd = ipp_call(&printer_url, &client.send_document(created.id, &plan.format, true, plan.document.clone()));
    assert!(sd.is_success());
    assert_eq!(ipp::jobs(&sd)[0].state, 9);

    // Cancel on completed job must fail with client-error-not-possible.
    let cancel = ipp_call(&printer_url, &client.cancel_job(created.id));
    assert_eq!(cancel.code, ipp::status::NOT_POSSIBLE);

    {
        let st = printer.state.lock().unwrap();
        assert!(st.ops_seen.contains(&ipp::op::CREATE_JOB));
        assert!(st.ops_seen.contains(&ipp::op::SEND_DOCUMENT));
        assert_eq!(st.jobs[0].data, pdf_doc);
    }

    // ADF multi-page duplex JPEG scan.
    let adf_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<scan:ScannerCapabilities xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03" xmlns:pwg="http://www.pwg.org/schemas/2010/12/sm">
 <pwg:Version>2.63</pwg:Version>
 <pwg:MakeAndModel>SexOS Duplex Feeder</pwg:MakeAndModel>
 <scan:Adf>
  <scan:AdfSimplexInputCaps>
   <scan:MaxWidth>2550</scan:MaxWidth><scan:MaxHeight>3300</scan:MaxHeight>
   <scan:ColorModes><scan:ColorMode>RGB24</scan:ColorMode></scan:ColorModes>
   <scan:DocumentFormats><pwg:DocumentFormat>image/jpeg</pwg:DocumentFormat></scan:DocumentFormats>
   <scan:DiscreteResolutions><scan:DiscreteResolution><scan:XResolution>300</scan:XResolution><scan:YResolution>300</scan:YResolution></scan:DiscreteResolution></scan:DiscreteResolutions>
  </scan:AdfSimplexInputCaps>
  <scan:AdfDuplexInputCaps>
   <scan:MaxWidth>2550</scan:MaxWidth><scan:MaxHeight>3300</scan:MaxHeight>
   <scan:ColorModes><scan:ColorMode>RGB24</scan:ColorMode><scan:ColorMode>Grayscale8</scan:ColorMode></scan:ColorModes>
   <scan:DocumentFormats><pwg:DocumentFormat>image/jpeg</pwg:DocumentFormat><pwg:DocumentFormat>application/pdf</pwg:DocumentFormat></scan:DocumentFormats>
   <scan:DiscreteResolutions><scan:DiscreteResolution><scan:XResolution>300</scan:XResolution><scan:YResolution>300</scan:YResolution></scan:DiscreteResolution></scan:DiscreteResolutions>
  </scan:AdfDuplexInputCaps>
 </scan:Adf>
</scan:ScannerCapabilities>"#;
    let jpg1 = minimal_valid_jpeg();
    let jpg2 = minimal_valid_jpeg();
    let scanner = MockScanner::start(
        adf_xml.to_string(),
        vec![("image/jpeg".into(), jpg1.clone()), ("image/jpeg".into(), jpg2.clone())],
        false,
    );
    let base = Url::parse(&scanner.url()).unwrap();
    let caps_resp = http_call(&Url { path: escl::capabilities_path(&base.path), ..base.clone() }, "GET", None, b"");
    let scan_caps = Capabilities::parse(&String::from_utf8_lossy(&caps_resp.body)).unwrap();
    assert!(scan_caps.supports_duplex());
    let settings = ScanSettings::choose_with(&scan_caps, InputSourcePref::Feeder, true, "image/jpeg", false, 300).unwrap();
    assert_eq!(settings.input_source, "Feeder");
    assert!(settings.duplex);
    assert!(settings.to_xml().contains("<scan:Duplex>true</scan:Duplex>"));

    let jr = http_call(&Url { path: escl::jobs_path(&base.path), ..base.clone() }, "POST", Some("text/xml"), settings.to_xml().as_bytes());
    assert_eq!(jr.status, 201);
    let job_url = base.join(jr.header("location").unwrap()).unwrap();
    let p1 = http_call(&Url { path: escl::next_document_path(&job_url.path), ..job_url.clone() }, "GET", None, b"");
    let p2 = http_call(&Url { path: escl::next_document_path(&job_url.path), ..job_url.clone() }, "GET", None, b"");
    let p3 = http_call(&Url { path: escl::next_document_path(&job_url.path), ..job_url.clone() }, "GET", None, b"");
    assert_eq!((p1.status, p2.status, p3.status), (200, 200, 404));
    assert!(escl::is_valid_image_or_pdf("image/jpeg", &p1.body));
    assert!(escl::is_valid_image_or_pdf("image/jpeg", &p2.body));
}

#[test]
fn e2e_hardware_replay_brother_mfc_ipp_everywhere() {
    // Replays an RFC 8011 / PWG 5100.14-faithful synthetic Brother MFC-L2750DW IPP/2.0
    // Get-Printer-Attributes trace (incl. nested `media-col-default` collection) over loopback TCP.
    let printer = MockPrinter::start_with_fixture("hw_replay_brother_mfc_gpa_response.bin", true, false);
    let printer_url = Url::parse(&printer.uri()).unwrap();
    let mut client = Client::new(&printer.uri(), "needle");

    let gpa = ipp_call(&printer_url, &client.get_printer_attributes(REQUESTED));
    assert!(gpa.is_success());
    let caps = PrinterCaps::from_response(&gpa);
    assert_eq!(caps.name, "Brother MFC-L2750DW series");
    assert_eq!(caps.make_and_model, "Brother MFC-L2750DW series");
    assert_eq!(caps.media_default, "na_letter_8.5x11in");
    assert_eq!(caps.raster_sheet_back, "rotated");
    assert!(!caps.color);
    assert!(caps.duplex());
    assert!(caps.supports_create_job());

    // Submit both a PDF and a negotiated 300-DPI monochrome duplex PWG Raster job.
    let pdf_doc = pdf::text_to_pdf("Hardware replay PDF job", "na_letter_8.5x11in");
    let pdf_req = PrintRequest::new("hw-replay.pdf");
    let pdf_plan = job::negotiate_and_build(&caps, DocumentInput::Pdf(&pdf_doc), &pdf_req).unwrap();
    assert_eq!(pdf_plan.format, "application/pdf");
    let r1 = ipp_call(&printer_url, &client.print_job(&pdf_plan.job_options, pdf_plan.document));
    assert!(r1.is_success());

    let mut page = Page::for_media("na_letter_8.5x11in", 300, Color::Rgb8).unwrap();
    for x in 100..220 {
        page.pixels[(100 * page.width as usize + x) * 3] = 0;
    }
    let mut r_req = PrintRequest::new("hw-replay.pwg");
    r_req.duplex = DuplexMode::TwoSidedLongEdge;
    r_req.target_dpi = Some(300);
    let r_plan = job::negotiate_and_build(&caps, DocumentInput::RasterPages(vec![page]), &r_req).unwrap();
    assert_eq!(r_plan.format, "image/pwg-raster");
    assert_eq!(r_plan.color_mode.as_deref(), Some("monochrome"));
    let cj = ipp_call(&printer_url, &client.create_job(&r_plan.job_options));
    assert!(cj.is_success());
    let jid = ipp::jobs(&cj)[0].id;
    let sd = ipp_call(&printer_url, &client.send_document(jid, &r_plan.format, true, r_plan.document));
    assert!(sd.is_success());
    assert_eq!(ipp::jobs(&sd)[0].state, 9);

    let st = printer.state.lock().unwrap();
    assert_eq!(st.jobs.len(), 2);
    assert_eq!(st.jobs[0].format, "application/pdf");
    assert_eq!(st.jobs[1].format, "image/pwg-raster");
    assert_eq!(&st.jobs[1].data[..4], b"RaS2");
}
