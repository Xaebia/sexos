//! SexOS: a blocking HTTP/1.1 client for git's smart HTTP protocol, on std's `TcpStream`.
//!
//! On std's Hermit target (SexOS's `x86_64-sex-std.json`) `https://` turns the connected
//! socket into TLS with sex-std's `sys_tls_start`: SexOS's network service runs the TLS
//! session and checks the certificate against the system's roots, and the socket keeps
//! carrying plain bytes. Elsewhere only `http://` works (tests against a local server).
//!
//! One connection per request (`Connection: close`). A POST body is collected in memory
//! while git writes it and sent with a `Content-Length` when the response is first read,
//! which is the order the transport uses (write the request, then read headers, then the
//! body). Responses may be `Content-Length`, `chunked`, or end at close. Redirects (301,
//! 302, 303, 307, 308) are followed up to 5 times under git's rules (same or safer scheme,
//! the request's tail kept) and the new base URL is reported to the transport.
use std::{
    any::Any,
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use gix_error::Result;

use crate::client::blocking_io::http::{self, redirect, traits::PostBodyDataKind, GetResponse, Http, PostResponse};

/// SexOS: when set (`git --trace`), each step of a request is written to stderr as
/// `trace: http ...`, so a gate can see where a request stops.
pub static TRACE: AtomicBool = AtomicBool::new(false);

macro_rules! trace {
    ($($a:tt)*) => {
        if TRACE.load(Ordering::Relaxed) {
            eprintln!("trace: http {}", format_args!($($a)*));
        }
    };
}

/// The `http-client-sexos` back end.
#[derive(Default)]
pub struct Remote {
    config: http::Options,
    redirected_base_url: Option<String>,
}

#[cfg(target_os = "hermit")]
#[allow(unsafe_code)]
unsafe extern "C" {
    // sex-std (crates/sex-std/src/sys.rs): TLS to `host` on a connected socket.
    fn sys_tls_start(fd: i32, host: *const u8, len: usize) -> i32;
}

fn io_err(e: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::other(e)
}

/// A parsed `http(s)://host[:port]/path` URL.
struct Target {
    tls: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse(url: &str) -> io::Result<Target> {
    let (tls, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(io_err(format!("not an http(s) URL: {url}")));
    };
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    // Credentials in the URL are the transport's business (it sends Authorization).
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    let (host, port) = if let Some(h) = authority.strip_prefix('[') {
        let (h, rest) = h.split_once(']').ok_or_else(|| io_err("bad IPv6 host"))?;
        (h.to_string(), rest.strip_prefix(':').map(str::parse).transpose().map_err(io_err)?)
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), Some(p.parse().map_err(io_err)?)),
            None => (authority.to_string(), None),
        }
    };
    let port = port.unwrap_or(if tls { 443 } else { 80 });
    Ok(Target { tls, host, port, path: path.to_string() })
}

fn connect(t: &Target) -> io::Result<TcpStream> {
    let stream = TcpStream::connect((t.host.as_str(), t.port))?;
    if t.tls {
        #[cfg(target_os = "hermit")]
        #[allow(unsafe_code)]
        {
            use std::os::hermit::io::AsRawFd;
            match unsafe { sys_tls_start(stream.as_raw_fd(), t.host.as_ptr(), t.host.len()) } {
                0 => {}
                -129 => return Err(io_err(format!("the certificate of {} isn't trusted", t.host))),
                e => return Err(io_err(format!("TLS to {} failed ({e})", t.host))),
            }
        }
        #[cfg(not(target_os = "hermit"))]
        return Err(io_err("https needs the SexOS build (TLS by SexOS's network service)"));
    }
    Ok(stream)
}

/// What the server answered: status, header lines (without the status line) and the
/// stream positioned at the body.
struct Answer {
    status: u16,
    headers: Vec<String>,
    body: Body,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find_map(|l| {
            let (n, v) = l.split_once(':')?;
            n.trim().eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }
}

fn exchange(url: &str, method: &str, headers: &[String], body: Option<&[u8]>) -> io::Result<Answer> {
    let t = parse(url)?;
    trace!("{method} {url}: connecting to {}:{}", t.host, t.port);
    let mut stream = connect(&t)?;
    trace!("connected");
    let host = if (t.tls && t.port == 443) || (!t.tls && t.port == 80) {
        t.host.clone()
    } else {
        format!("{}:{}", t.host, t.port)
    };
    let mut req = format!("{method} {} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n", t.path);
    for h in headers {
        req.push_str(h);
        req.push_str("\r\n");
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    let mut out = Vec::with_capacity(req.len() + body.map_or(0, <[u8]>::len));
    out.extend_from_slice(req.as_bytes());
    if let Some(b) = body {
        out.extend_from_slice(b);
    }
    stream.write_all(&out)?;
    stream.flush()?;
    trace!("sent {} bytes", out.len());
    let mut r = BufReader::with_capacity(64 * 1024, stream);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io_err(format!("bad HTTP status line from {}: {:?}", t.host, line.trim_end())))?;
    let mut headers = Vec::new();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        let l = line.trim_end_matches(['\r', '\n']);
        if l.is_empty() {
            break;
        }
        headers.push(l.to_string());
    }
    let mut a = Answer { status, headers, body: Body { r: None, left: Left::Close, buf: Vec::new(), pos: 0, total: 0 } };
    let chunked = a.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let left = if method == "HEAD" || status == 204 || status == 304 {
        Left::Bytes(0)
    } else if chunked {
        Left::Chunk(0, false)
    } else if let Some(n) = a.header("content-length").and_then(|v| v.parse().ok()) {
        Left::Bytes(n)
    } else {
        Left::Close
    };
    trace!("HTTP {status}, {} header lines, chunked={chunked}", a.headers.len());
    a.body = Body { r: Some(r), left, buf: Vec::new(), pos: 0, total: 0 };
    Ok(a)
}

enum Left {
    /// Bytes until the body ends.
    Bytes(u64),
    /// Bytes left in the current chunk, and whether the last chunk was read.
    Chunk(u64, bool),
    /// Until the server closes.
    Close,
}

/// A response body: reads through `Content-Length`, `chunked` or close framing.
pub struct Body {
    r: Option<BufReader<TcpStream>>,
    left: Left,
    buf: Vec<u8>,
    pos: usize,
    /// Body bytes read so far (for `trace`).
    total: u64,
}

impl Body {
    fn raw(&mut self, max: usize) -> io::Result<Vec<u8>> {
        let Some(r) = self.r.as_mut() else { return Ok(Vec::new()) };
        loop {
            let want = match &mut self.left {
                Left::Bytes(0) => return Ok(Vec::new()),
                Left::Bytes(n) => (*n).min(max as u64) as usize,
                Left::Close => max,
                Left::Chunk(_, true) => return Ok(Vec::new()),
                Left::Chunk(0, done) => {
                    let mut line = String::new();
                    r.read_line(&mut line)?;
                    if line == "\r\n" || line == "\n" {
                        line.clear();
                        r.read_line(&mut line)?;
                    }
                    let size = line.trim().split(';').next().unwrap_or("");
                    let n = u64::from_str_radix(size, 16).map_err(|_| io_err(format!("bad chunk size {line:?}")))?;
                    if n == 0 {
                        // Trailers up to the empty line.
                        loop {
                            line.clear();
                            if r.read_line(&mut line)? == 0 || line.trim().is_empty() {
                                break;
                            }
                        }
                        *done = true;
                        trace!("body ended after {} bytes (last chunk)", self.total);
                        return Ok(Vec::new());
                    }
                    self.left = Left::Chunk(n, false);
                    continue;
                }
                Left::Chunk(n, false) => (*n).min(max as u64) as usize,
            };
            let mut v = vec![0; want];
            let got = r.read(&mut v)?;
            if got == 0 {
                trace!("body ended after {} bytes (connection closed)", self.total);
                return match self.left {
                    Left::Close => Ok(Vec::new()),
                    _ => Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the server closed the connection mid-response")),
                };
            }
            v.truncate(got);
            self.total += got as u64;
            match &mut self.left {
                Left::Bytes(n) | Left::Chunk(n, _) => *n -= got as u64,
                Left::Close => {}
            }
            return Ok(v);
        }
    }
}

impl Read for Body {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let b = self.fill_buf()?;
        let n = b.len().min(out.len());
        out[..n].copy_from_slice(&b[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for Body {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.buf.len() {
            self.buf = self.raw(64 * 1024)?;
            self.pos = 0;
        }
        Ok(&self.buf[self.pos..])
    }
    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.buf.len());
    }
}

/// One request: its URL and headers, the POST body git writes, and (once sent) the answer.
struct Exchange {
    url: String,
    base_url: String,
    headers: Vec<String>,
    post: Option<Vec<u8>>,
    answer: Option<io::Result<(Vec<String>, Body)>>,
    follow_redirects: bool,
    redirected_base_url: Arc<Mutex<Option<String>>>,
}

impl Exchange {
    /// Sends the request the first time anything is read, following redirects.
    fn send(&mut self) {
        if self.answer.is_some() {
            return;
        }
        let result = (|| {
            let mut url = self.url.clone();
            let mut base = self.base_url.clone();
            for _ in 0..=5 {
                let method = if self.post.is_some() { "POST" } else { "GET" };
                let a = exchange(&url, method, &self.headers, self.post.as_deref())?;
                if matches!(a.status, 301 | 302 | 303 | 307 | 308) && self.follow_redirects {
                    let loc = a.header("location").ok_or_else(|| io_err("redirect without a Location"))?.to_string();
                    let loc = if loc.starts_with('/') {
                        let t = parse(&url)?;
                        format!("{}://{}:{}{}", if t.tls { "https" } else { "http" }, t.host, t.port, loc)
                    } else {
                        loc
                    };
                    if !redirect::scheme_is_safe(&loc, &url) {
                        return Err(io_err(format!("refusing a redirect from {url} to {loc}")));
                    }
                    // SexOS: never forward Authorization credentials across origins (scheme/host/port).
                    if let (Ok(from), Ok(to)) = (parse(&url), parse(&loc)) {
                        if from.tls != to.tls
                            || from.port != to.port
                            || !from.host.eq_ignore_ascii_case(&to.host)
                        {
                            self.headers.retain(|h| {
                                !h.split_once(':').is_some_and(|(n, _)| n.trim().eq_ignore_ascii_case("authorization"))
                            });
                        }
                    }
                    base = redirect::base_url(&loc, &base, url.clone()).map_err(|e| io_err(e.to_string()))?;
                    *self.redirected_base_url.lock().unwrap() = Some(base.clone());
                    url = loc;
                    continue;
                }
                if a.status >= 400 {
                    let kind = match a.status {
                        401 | 403 => io::ErrorKind::PermissionDenied,
                        404 => io::ErrorKind::NotFound,
                        _ => io::ErrorKind::Other,
                    };
                    return Err(io::Error::new(kind, format!("{url}: the server answered HTTP {}", a.status)));
                }
                if !(200..300).contains(&a.status) {
                    return Err(io_err(format!("{url}: unexpected HTTP {}", a.status)));
                }
                return Ok((a.headers, a.body));
            }
            Err(io_err("too many redirects"))
        })();
        self.answer = Some(result);
    }
}

type Shared = Arc<Mutex<Exchange>>;

/// The response headers, one `Name: value` per line, read after the request is sent.
pub struct Headers {
    shared: Shared,
    text: Option<io::Cursor<Vec<u8>>>,
}

impl Headers {
    fn text(&mut self) -> io::Result<&mut io::Cursor<Vec<u8>>> {
        if self.text.is_none() {
            let mut ex = self.shared.lock().unwrap();
            ex.send();
            match ex.answer.as_ref().expect("sent") {
                Ok((h, _)) => {
                    let mut t = h.join("\n").into_bytes();
                    t.push(b'\n');
                    self.text = Some(io::Cursor::new(t));
                }
                Err(e) => return Err(io::Error::new(e.kind(), e.to_string())),
            }
        }
        Ok(self.text.as_mut().expect("set"))
    }
}

impl Read for Headers {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.text()?.read(buf)
    }
}

impl BufRead for Headers {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.text()?.fill_buf()
    }
    fn consume(&mut self, amt: usize) {
        if let Some(t) = self.text.as_mut() {
            t.consume(amt)
        }
    }
}

/// The response body; the request is sent on the first read.
pub struct ResponseBody {
    shared: Shared,
    buf: Vec<u8>,
    pos: usize,
}

impl BufRead for ResponseBody {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.buf.len() {
            let mut ex = self.shared.lock().unwrap();
            ex.send();
            match ex.answer.as_mut().expect("sent") {
                Ok((_, body)) => {
                    let b = body.fill_buf()?.to_vec();
                    body.consume(b.len());
                    self.buf = b;
                    self.pos = 0;
                }
                Err(e) => return Err(io::Error::new(e.kind(), e.to_string())),
            }
        }
        Ok(&self.buf[self.pos..])
    }
    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.buf.len());
    }
}

impl Read for ResponseBody {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let b = self.fill_buf()?;
        let n = b.len().min(out.len());
        out[..n].copy_from_slice(&b[..n]);
        self.consume(n);
        Ok(n)
    }
}

/// What git writes as the POST body: kept until the response is read.
pub struct PostBody {
    shared: Shared,
}

impl Write for PostBody {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut ex = self.shared.lock().unwrap();
        if ex.answer.is_some() {
            return Err(io_err("the request was already sent"));
        }
        ex.post.get_or_insert_with(Vec::new).extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Remote {
    fn start(
        &mut self,
        url: &str,
        base_url: &str,
        headers: impl IntoIterator<Item = impl AsRef<str>>,
        post: bool,
    ) -> Shared {
        let mut hs: Vec<String> = headers.into_iter().map(|h| h.as_ref().to_string()).collect();
        hs.extend(self.config.extra_headers.iter().cloned());
        let redirected = Arc::new(Mutex::new(None));
        let url = redirect::swap_tails(self.redirected_base_url.as_deref(), base_url, url.to_string());
        Arc::new(Mutex::new(Exchange {
            url,
            base_url: self.redirected_base_url.clone().unwrap_or_else(|| base_url.to_string()),
            headers: hs,
            post: post.then(Vec::new),
            answer: None,
            follow_redirects: !matches!(self.config.follow_redirects, http::options::FollowRedirects::None),
            redirected_base_url: redirected,
        }))
    }

    fn note_redirect(&mut self, shared: &Shared) {
        if let Some(b) = shared.lock().unwrap().redirected_base_url.lock().unwrap().clone() {
            self.redirected_base_url = Some(b);
        }
    }
}

impl Http for Remote {
    type Headers = Headers;
    type ResponseBody = ResponseBody;
    type PostBody = PostBody;

    fn get(
        &mut self,
        url: &str,
        base_url: &str,
        headers: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<GetResponse<Self::Headers, Self::ResponseBody>> {
        let shared = self.start(url, base_url, headers, false);
        // A GET is sent now, so failures (404, 401, no network) surface here.
        let failed = {
            let mut ex = shared.lock().unwrap();
            ex.send();
            ex.answer.as_ref().and_then(|a| a.as_ref().err()).map(|e| (e.kind(), e.to_string()))
        };
        self.note_redirect(&shared);
        if let Some((kind, text)) = failed {
            let class = match kind {
                io::ErrorKind::PermissionDenied => gix_error::Class::PermissionDenied,
                _ => gix_error::Class::Retryable,
            };
            return Err(gix_error::Error::from_error(gix_error::ClassificationMarker::with_source(
                class,
                io::Error::new(kind, text),
            )));
        }
        Ok(GetResponse {
            headers: Headers { shared: shared.clone(), text: None },
            body: ResponseBody { shared, buf: Vec::new(), pos: 0 },
        })
    }

    fn post(
        &mut self,
        url: &str,
        base_url: &str,
        headers: impl IntoIterator<Item = impl AsRef<str>>,
        _body: PostBodyDataKind,
    ) -> Result<PostResponse<Self::Headers, Self::ResponseBody, Self::PostBody>> {
        let shared = self.start(url, base_url, headers, true);
        Ok(PostResponse {
            post_body: PostBody { shared: shared.clone() },
            headers: Headers { shared: shared.clone(), text: None },
            body: ResponseBody { shared, buf: Vec::new(), pos: 0 },
        })
    }

    fn configure(&mut self, config: &dyn Any) -> Result {
        if let Some(config) = config.downcast_ref::<http::Options>() {
            self.config = config.clone();
        }
        Ok(())
    }

    fn redirected_base_url(&self) -> Option<String> {
        self.redirected_base_url.clone()
    }
}

