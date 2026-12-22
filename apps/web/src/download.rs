// SPDX-License-Identifier: GPL-3.0-only
//! Downloads. A page load whose answer is not a page (`Content-Disposition:
//! attachment`, or a type the browser doesn't show) goes to `Downloads/` in Files as
//! it arrives, with its progress in the bar, instead of into memory. `about:downloads`
//! lists them; each opens from there.

use super::{http_mux::MuxExchange, net, state_file, Browser, Pending};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_app::files;
use sex_html::parse::StreamingParser;
use sex_web::download_history::{self, Record};
use sex_web::download_pause::Transfer;
use sex_web::download_promotion::{self, Step};
use sex_web::download_resume::{self, Record as Resume};

const DIR: &str = "Downloads";
/// Largest download.
const DOWNLOAD_MAX: usize = 4 << 30;
fn part_name(path: &str) -> String { alloc::format!("{DIR}/.kaleidoscope-{}.part", &path[DIR.len() + 1..]) }
fn legacy_part_name(path: &str) -> String { alloc::format!("{DIR}/.{}.part", &path[DIR.len() + 1..]) }
const TICKET_DIR: &str = "Kaleidoscope/empty-parts";
fn ticket_name(path: &str) -> String { alloc::format!("{TICKET_DIR}/{}.ticket", &path[DIR.len() + 1..]) }
fn resume_part(window: &mut sex_app::Window, path: &str) -> String {
    let owned = part_name(path);
    if files::size(window, owned.as_bytes()).is_ok() { owned } else { legacy_part_name(path) }
}
fn part_offset(window: &mut sex_app::Window, r: &Resume) -> Option<u64> {
    let part = resume_part(window, &r.path);
    let n = files::size(window, part.as_bytes()).ok()?;
    if n == 0 || n >= r.total { return None; }
    let mut byte = [0];
    if files::read_at(window, part.as_bytes(), 0, &mut byte).ok() != Some(1)
        || files::read_at(window, part.as_bytes(), n - 1, &mut byte).ok() != Some(1) { return None; }
    Some(n)
}

/// Types the browser shows itself; anything else is saved.
fn shown(content_type: &str) -> bool {
    let t = content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    t.is_empty() || t.starts_with("text/") || t.starts_with("image/") || t.ends_with("+xml") || t.ends_with("/xml")
        || matches!(t.as_str(), "application/xhtml+xml" | "application/json" | "application/javascript")
}

/// Whether an answer with these headers is a download.
pub fn is_download(head: &sex_fetch::Head) -> bool {
    head.status < 300 && (head.is_attachment() || !shown(head.get("content-type").unwrap_or("")))
}

/// A safe file name for the download: the header's `filename*=` / `filename=`, else the
/// address's last part, else `download`. Blocks `..`, slashes, control chars, and reserved names.
pub fn file_name(head: &sex_fetch::Head, url: &str) -> String {
    let raw = head.content_disposition_filename().unwrap_or_else(|| {
        let path = sex_html::url::fragment(url).0.split('?').next().unwrap_or("");
        String::from(path.rsplit('/').next().unwrap_or(""))
    });
    sex_web::downloads::sanitize_filename(&raw)
}

use sex_web::sex_html;

/// A finished download: its file and size.
pub use sex_web::download_history::Record as Done;
/// A failed transfer retained only for this browser window, with an explicit retry.
pub struct Failure { pub name: String, pub url: String, pub why: String }

enum Control { Continue, TogglePause, Cancel, Close }

impl Browser {
    /// Escape stops a transfer; Ctrl+Shift+J pauses or resumes the live flow.
    /// Close reaches the normal loop after cleanup; other input is held in order.
    fn download_control(&mut self) -> Control {
        let Some(event) = self.window.poll() else { return Control::Continue };
        match event {
            sex_app::Event::Key(key) if key.code == 0x01 && !key.control => Control::Cancel,
            sex_app::Event::Key(key) if key.code == 0x24 && key.control && key.shift => Control::TogglePause,
            sex_app::Event::Close => {
                self.download_events.clear();
                self.download_events.push(sex_app::Event::Close);
                Control::Close
            }
            sex_app::Event::Pointer(p) if matches!(p.kind, sex_pdx::app_pointer::Kind::Move) => Control::Continue,
            other @ (sex_app::Event::Key(_) | sex_app::Event::Pointer(_)) if self.download_events.len() < 32 => {
                self.download_events.push(other);
                Control::Continue
            }
            _ => Control::Continue,
        }
    }

    /// Load the person's finished transfers before the first page opens. A private
    /// window never calls this, and private-tab records are excluded from saves.
    pub(super) fn load_downloads(&mut self) {
        const PATH: &str = "Kaleidoscope/downloads.tsv";
        let loaded = state_file::read(&mut self.window, PATH, download_history::MAX_FILE)
            .and_then(|s| download_history::decode(&s).ok())
            .or_else(|| state_file::read(&mut self.window, "Kaleidoscope/downloads.tsv.previous", download_history::MAX_FILE)
                .and_then(|s| download_history::decode(&s).ok()))
            .unwrap_or_default();
        web_record!("[web.download.history.loaded] count={}", loaded.len());
        self.downloads = loaded;
        self.download_resumes = state_file::read(&mut self.window, "Kaleidoscope/resumable.tsv", download_resume::MAX_FILE)
            .and_then(|s| download_resume::decode(&s).ok())
            .or_else(|| state_file::read(&mut self.window, "Kaleidoscope/resumable.tsv.previous", download_resume::MAX_FILE)
                .and_then(|s| download_resume::decode(&s).ok()))
            .unwrap_or_default();
        self.download_resumes.retain(|r| part_offset(&mut self.window, r).is_some());
        web_record!("[web.download.resume.loaded] count={}", self.download_resumes.len());
        // A durable ticket written before CREATE proves which empty part was
        // ours. Unknown names, including our own prefix without a ticket,
        // remain available for recovery.
        let mut cleaned = 0usize;
        if let Ok(entries) = files::list(&mut self.window, TICKET_DIR.as_bytes()) {
            for e in entries {
                if e.dir || !e.name.ends_with(b".ticket") { continue; }
                let stem = &e.name[..e.name.len() - 7];
                let mut name = Vec::from(&b".kaleidoscope-"[..]);
                name.extend_from_slice(stem);
                name.extend_from_slice(b".part");
                let mut ticket = Vec::from(TICKET_DIR.as_bytes());
                ticket.push(b'/'); ticket.extend_from_slice(&e.name);
                let bounded = e.size == name.len() as u64 || e.size == (name.len() + 1) as u64;
                let mut value = vec![0u8; if bounded { e.size as usize } else { 0 }];
                let valid = bounded
                    && files::read(&mut self.window, &ticket, &mut value).ok() == Some(e.size as usize)
                    && (value == name || value.last() == Some(&b'\n') && value[..value.len() - 1] == name);
                if !valid { continue; }
                let mut part = Vec::from(&b"Downloads/"[..]); part.extend_from_slice(&name);
                let size = files::size(&mut self.window, &part).ok();
                let eligible = download_resume::empty_orphan_part(&name, false, 0, true, &self.download_resumes);
                if size == Some(0) && eligible
                    && files::remove(&mut self.window, &part).is_ok() { cleaned += 1; }
                if size != Some(0) || !eligible || files::size(&mut self.window, &part).is_err() {
                    let _ = files::remove(&mut self.window, &ticket);
                }
            }
        }
        web_record!("[web.download.empty_parts.cleaned] count={}", cleaned);
    }

    fn keep_resumes(&mut self) -> bool {
        let _ = files::mkdir(&mut self.window, b"Kaleidoscope");
        state_file::replace(&mut self.window, "Kaleidoscope/resumable.tsv", download_resume::encode(&self.download_resumes).as_bytes())
    }

    fn drop_resume(&mut self, url: &str) {
        if !self.download_resumes.iter().any(|r| r.url == url) { return; }
        let old: Vec<_> = self.download_resumes.iter().filter(|r| r.url == url).filter_map(|r| {
            let part = resume_part(&mut self.window, &r.path);
            part_offset(&mut self.window, r).map(|_| part)
        }).collect();
        self.download_resumes.retain(|r| r.url != url);
        for part in old { let _ = files::remove(&mut self.window, part.as_bytes()); }
        let _ = self.keep_resumes();
    }

    fn keep_downloads(&mut self) {
        let _ = files::mkdir(&mut self.window, b"Kaleidoscope");
        let text = download_history::encode(&self.downloads);
        let kept = state_file::replace(&mut self.window, "Kaleidoscope/downloads.tsv", text.as_bytes());
        web_record!("[web.download.history.saved] count={} kept={}", self.downloads.iter().filter(|d| !d.private).count(), kept as u8);
    }

    /// Clear the list, not the person's downloaded files or resumable transfers.
    pub(super) fn clear_download_history(&mut self) {
        if self.url != "about:downloads" { return; }
        if self.jarbox == super::profile::Jarbox::Private {
            // A standalone private window never loaded the ordinary profile.
            // In mixed tabs, keep its ordinary rows visible and untouched.
            let old = self.downloads.iter().filter(|d| d.private).count();
            self.downloads.retain(|d| !d.private);
            self.download_failures.clear();
            web_record!("[web.download.history.cleared] count={} kept=1 private=1", old);
            self.open("about:downloads", false);
            return;
        }
        let old = self.downloads.len();
        let replaced = state_file::replace(&mut self.window, "Kaleidoscope/downloads.tsv", b"v1\n");
        // The normal recovery copy contains the old list. A deliberate clear
        // must retire it too, or a later damaged live file could restore it.
        let previous = b"Kaleidoscope/downloads.tsv.previous";
        let retired = replaced && (files::size(&mut self.window, previous).is_err()
            || files::remove(&mut self.window, previous).is_ok() && files::sync(&mut self.window).is_ok());
        if retired {
            self.downloads.clear();
            self.download_failures.clear();
            web_record!("[web.download.history.cleared] count={} kept=1", old);
            self.open("about:downloads", false);
        } else {
            web_record!("[web.download.history.cleared] count={} kept=0", old);
            self.download_status = Some(String::from("Could not clear download history; try again."));
            self.draw();
        }
    }

    /// Forget one panel row after the replacement and its recovery copy are retired.
    /// The downloaded file remains in Files. The index is from the current panel only.
    pub(super) fn forget_download(&mut self, index: usize) {
        if self.url != "about:downloads" || index >= self.downloads.len() { return; }
        let mut kept = self.downloads.clone();
        let forgotten = kept.remove(index);
        if self.jarbox == super::profile::Jarbox::Private && !forgotten.private {
            web_record!("[web.download.history.forget.blocked] path={}", forgotten.path);
            self.download_status = Some(String::from("Switch to a normal tab to remove saved history."));
            self.draw();
            return;
        }
        // Private rows live only in this process. A private window has not
        // loaded the normal profile, so saving `kept` here would erase it.
        if forgotten.private {
            self.downloads = kept;
            web_record!("[web.download.history.forgot] path={} kept=1 private=1", forgotten.path);
            self.open("about:downloads", false);
            return;
        }
        let text = download_history::encode(&kept);
        let replaced = state_file::replace(&mut self.window, "Kaleidoscope/downloads.tsv", text.as_bytes());
        // A deliberate removal must not reappear if the live record is damaged.
        let previous = b"Kaleidoscope/downloads.tsv.previous";
        let retired = replaced && (files::size(&mut self.window, previous).is_err()
            || files::remove(&mut self.window, previous).is_ok() && files::sync(&mut self.window).is_ok());
        if retired {
            self.downloads = kept;
            web_record!("[web.download.history.forgot] path={} kept=1", forgotten.path);
            self.open("about:downloads", false);
        } else {
            web_record!("[web.download.history.forgot] path={} kept=0", forgotten.path);
            self.download_status = Some(String::from("Could not remove that history item; try again."));
            self.draw();
        }
    }

    /// Loads `url` for showing as a page: like `fetch`, but an answer that is a download
    /// streams to Files instead (then `Ok(None)`).
    pub(super) fn fetch_or_download(&mut self, url: &str, inline: &mut Option<(Pending, net::Exchange)>) -> Result<Option<(String, core::ops::Range<usize>)>, &'static [u8]> {
        let mut resume = if self.jarbox == super::profile::Jarbox::Private { None }
            else { self.download_resumes.iter().find(|r| r.url == url).cloned() };
        'request: loop {
            let range = resume.as_ref().and_then(|r| part_offset(&mut self.window, r).map(|n| alloc::format!("bytes={n}-")));
            if resume.is_some() && range.is_none() { self.drop_resume(url); resume = None; }
            let headers_owned: Vec<(String, String)> = match (&resume, &range) {
                (Some(r), Some(range)) => {
                    let mut h = vec![(String::from("Range"), range.clone())];
                    if !r.etag.is_empty() {
                        h.push((String::from("If-Range"), r.etag.clone()));
                    }
                    h
                }
                _ => Vec::new(),
            };
            let headers: Vec<(&str, &str)> = headers_owned.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            let mut p = Pending::new(0, "GET", url, &headers, &[], DOWNLOAD_MAX, None);
            let mut auth_retried = false;
            loop {
            let mut ex = self.send_mux(&mut p, true)?;
            // Wait for the head.
            let head = loop {
                let done = ex.poll(&mut self.window, &mut self.http_mux).map_err(net::message)?;
                if let Some(h) = ex.head(&self.http_mux) { break h; }
                if done { return Err(net::message(net::Error::Failed)); }
                if ex.idle(&self.http_mux) > 64 { super::pause() } else if ex.idle(&self.http_mux) > 0 { sex_pdx::sys_yield() }
            };
            if let Some(alt) = head.get("alt-svc") {
                self.http_mux.observe_alt_svc(&p.url, alt);
            }
            if (head.status == 401 || head.status == 407) && !auth_retried && self.in_frame.is_none() {
                let proxy = head.status == 407;
                let challenge = head.get(if proxy { "proxy-authenticate" } else { "www-authenticate" }).unwrap_or("");
                let realm = super::pwa_auth::parse_auth_realm(challenge);
                ex.cancel(&mut self.window, &mut self.http_mux);
                let cached_auth = self.pwa_auth.borrow().cached_auth_header(&p.url, &realm, proxy)
                    .map(|(hk, hv)| (String::from(hk), String::from(hv)));
                let hdr = cached_auth.or_else(|| self.prompt_http_auth(&p.url, &realm, proxy));
                if let Some((hk, hv)) = hdr {
                    auth_retried = true;
                    p.headers.retain(|(k, _)| !k.eq_ignore_ascii_case(&hk));
                    p.headers.push((hk, hv));
                    continue;
                }
            }
            if let Some(r) = &resume {
                let offset = range.as_ref().and_then(|s| s.strip_prefix("bytes=")).and_then(|s| s.strip_suffix('-')).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                if head.status == 206 && download_resume::appendable(&head, r, offset) && p.url == r.url {
                    if let Ok(t) = sex_fetch::Url::parse(&p.url) {
                        let mut jar = self.jar.borrow_mut();
                        for c in head.all("set-cookie") { jar.store(&t, c, super::wall()); }
                    }
                    web_record!("[web.download.resume] path={} offset={} total={}", r.path, offset, r.total);
                    let name = file_name(&head, &p.url);
                    self.save_stream(ex, &head, &name, &p.url, Some(r.clone()))?;
                    return Ok(None);
                }
                self.drop_resume(url);
                resume = None;
                if head.status != 200 || p.url != url {
                    ex.cancel(&mut self.window, &mut self.http_mux);
                    web_record!("[web.download.resume.restart] reason=range_response");
                    continue 'request;
                }
                web_record!("[web.download.resume.restart] reason=full_response");
            }
            if head.status == 206 { ex.cancel(&mut self.window, &mut self.http_mux); return Err(b"The server sent an unexpected partial response."); }
            let ty = head.get("content-type").unwrap_or("").trim();
            if self.in_frame.is_none() && (200..300).contains(&head.status)
                && !ty.is_empty() && sex_web::media_source::media_type_supported(ty)
                && !head.all("content-disposition").any(|d| d.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("attachment"))
            {
                if head.get("content-length").and_then(|s| s.trim().parse::<u64>().ok()).is_some_and(|n| n > super::MEDIA_MAX as u64) {
                    ex.cancel(&mut self.window, &mut self.http_mux);
                    return Err(net::message(net::Error::TooLarge));
                }
                let url = p.url.clone();
                let escaped = url.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;").replace('>', "&gt;");
                let tag = if ty.get(..6).is_some_and(|t| t.eq_ignore_ascii_case("audio/")) { "audio" } else { "video" };
                self.buf = alloc::format!("<title>Media</title><body style='margin:0;background:#161616'><{tag} src=\"{escaped}\" controls autoplay></{tag}></body>").into_bytes();
                p.kind = Some(sex_shields::Kind::Media);
                p.max = super::MEDIA_MAX;
                ex.limit_body(p.max);
                if let Some(h1) = ex.into_http1_exchange() {
                    *inline = Some((p, h1));
                }
                return Ok(Some((url, 0..self.buf.len())));
            }
            if head.is_redirect() || !is_download(&head) {
                let is_html = !head.is_redirect()
                    && (200..300).contains(&head.status)
                    && (ty.is_empty() || ty.to_ascii_lowercase().contains("html"));
                if is_html && ex.is_streamable(&self.http_mux) && ex.chunked_body().is_none() {
                    // Incrementally stream HTML bytes into StreamingParser while collecting body.
                    let mut parser = StreamingParser::new();
                    let mut raw_body: Vec<u8> = Vec::new();
                    let mut chunk = Vec::new();
                    loop {
                        chunk.clear();
                        let _ = ex.stream(&mut chunk, &mut self.http_mux);
                        if !chunk.is_empty() {
                            if raw_body.len().saturating_add(chunk.len()) > super::SOURCE_MAX {
                                ex.cancel(&mut self.window, &mut self.http_mux);
                                return Err(net::message(net::Error::TooLarge));
                            }
                            raw_body.extend_from_slice(&chunk);
                            parser.push_bytes(&chunk);
                        }
                        if ex.poll(&mut self.window, &mut self.http_mux).map_err(net::message)? {
                            chunk.clear();
                            let _ = ex.stream(&mut chunk, &mut self.http_mux);
                            if !chunk.is_empty() && raw_body.len().saturating_add(chunk.len()) <= super::SOURCE_MAX {
                                raw_body.extend_from_slice(&chunk);
                                parser.push_bytes(&chunk);
                            }
                            break;
                        }
                        if ex.idle(&self.http_mux) > 64 { super::pause() } else if ex.idle(&self.http_mux) > 0 { sex_pdx::sys_yield() }
                    }
                    // Same rule as landed(): a framed third-party page sets no cookies.
                    let kind = p.kind.unwrap_or(sex_shields::Kind::Other);
                    if let Some(t) = sex_fetch::Url::parse(&p.url).ok()
                        .filter(|t| p.script.is_none() && super::cookie_ok(&self.shields, &self.top_url(kind), t, kind)) {
                        let mut jar = self.jar.borrow_mut();
                        for c in head.all("set-cookie") { jar.store(&t, c, super::wall()); }
                    }
                    self.streamed_dom = Some(parser.finish());
                    self.buf = raw_body;
                    return Ok(Some((core::mem::take(&mut p.url), 0..self.buf.len())));
                }
                // A page (or a hop): read it whole, within the page limit.
                while !ex.poll(&mut self.window, &mut self.http_mux).map_err(net::message)? {
                    if ex.received() > super::SOURCE_MAX + sex_fetch::HEAD_MAX + (super::SOURCE_MAX >> 3) + 4096 { ex.cancel(&mut self.window, &mut self.http_mux); return Err(net::message(net::Error::TooLarge)); }
                    if ex.idle(&self.http_mux) > 64 { super::pause() } else if ex.idle(&self.http_mux) > 0 { sex_pdx::sys_yield() }
                }
                let r = ex.finish(&mut self.http_mux).map_err(net::message)?;
                match self.landed(&mut p, r) {
                    None => continue,
                    Some(Ok(l)) => {
                        if l.status >= 400 { return Err(b"The site answered with an error."); }
                        self.buf = l.body;
                        return Ok(Some((l.url, 0..self.buf.len())));
                    }
                    Some(Err(e)) => return Err(e),
                }
            }
            // A download: its cookies count, then the body goes to a file.
            if let Ok(t) = sex_fetch::Url::parse(&p.url) {
                let mut jar = self.jar.borrow_mut();
                for c in head.all("set-cookie") { jar.store(&t, c, super::wall()); }
            }
            let name = file_name(&head, &p.url);
            self.save_stream(ex, &head, &name, &p.url, None)?;
            return Ok(None);
            }
        }
    }

    /// Streams the rest of `ex` (HTTP/1.1 or HTTP/2) into `Downloads/NAME` (a free name), showing progress.
    /// The bytes go to `Downloads/.kaleidoscope-NAME.part` and take the real name only once whole, so
    /// nothing (the Organizer, Loom, another program) ever sees half a download as a file.
    fn save_stream(&mut self, mut ex: MuxExchange, head: &sex_fetch::Head, name: &str, url: &str, resume: Option<Resume>) -> Result<(), &'static [u8]> {
        let _ = files::mkdir(&mut self.window, DIR.as_bytes());
        let path = resume.as_ref().map(|r| r.path.clone()).unwrap_or_else(|| self.free_name(name));
        let part = if resume.is_some() { resume_part(&mut self.window, &path) } else { part_name(&path) };
        let ticket = if resume.is_none() && self.jarbox != super::profile::Jarbox::Private {
            let _ = files::mkdir(&mut self.window, b"Kaleidoscope");
            let _ = files::mkdir(&mut self.window, TICKET_DIR.as_bytes());
            let path = ticket_name(&path);
            if files::write(&mut self.window, path.as_bytes(), &part.as_bytes()[DIR.len() + 1..]).is_err()
                || files::sync(&mut self.window).is_err() {
                ex.cancel(&mut self.window, &mut self.http_mux);
                self.failed_download(name, url, b"Can't prepare a durable download.");
                return Err(b"Can't prepare a durable download.");
            }
            Some(path)
        } else { None };
        if resume.is_none() && files::write(&mut self.window, part.as_bytes(), &[]).is_err() {
            ex.cancel(&mut self.window, &mut self.http_mux);
            let _ = files::remove(&mut self.window, part.as_bytes());
            if let Some(ticket) = &ticket { let _ = files::remove(&mut self.window, ticket.as_bytes()); }
            self.failed_download(name, url, b"Can't save in Downloads.");
            return Err(b"Can't save in Downloads.");
        }
        let start = resume.as_ref().and_then(|_| files::size(&mut self.window, part.as_bytes()).ok()).unwrap_or(0);
        let resumable = if self.jarbox == super::profile::Jarbox::Private { None }
            else { resume.clone().or_else(|| download_resume::eligible(head, url, &path)) };
        let initial_total = resumable.as_ref().map(|r| r.total)
            .or_else(|| head.get("content-length").and_then(|s| s.trim().parse::<u64>().ok()));
        let began_ms = sex_pdx::get_ticks();
        let queue_id = self.download_queue.start(url, name, initial_total, None, began_ms);
        if start > 0 {
            let _ = self.download_queue.apply_server_response(
                queue_id,
                head.status,
                head.get("content-length").and_then(|s| s.trim().parse::<u64>().ok()),
                head.if_range_validator().is_some(),
            );
            let _ = self.download_queue.on_chunk(queue_id, &vec![0u8; 0], began_ms);
        }
        web_record!("[web.download.start] id={} path={} url={} offset={}", queue_id, path, url, start);
        let mut cancelled = false;
        let mut interrupted = false;
        let mut written = start;
        let result = (|| -> Result<(u64, u64), &'static [u8]> {
        let began = sex_pdx::get_ticks();
        let mut transfer = Transfer::from_offset(DOWNLOAD_MAX as u64, start).ok_or(b"Download exceeds its size limit." as &'static [u8])?;
        let mut total: Option<u64> = initial_total;
        let mut chunk: Vec<u8> = Vec::new();
        let mut shown_at = 0u64;
        let mut streamed = false;
        loop {
            match self.download_control() {
                Control::Cancel => {
                    ex.cancel(&mut self.window, &mut self.http_mux);
                    let _ = self.download_queue.cancel(queue_id);
                    cancelled = true;
                    return Err(b"Download cancelled.");
                }
                Control::Close => {
                    ex.cancel(&mut self.window, &mut self.http_mux);
                    interrupted = true;
                    return Err(b"Download interrupted.");
                }
                Control::TogglePause => {
                    let paused = transfer.toggle();
                    if paused {
                        let _ = self.download_queue.pause(queue_id);
                    } else {
                        let _ = self.download_queue.resume(queue_id, sex_pdx::get_ticks());
                        ex.resume_after_pause();
                    }
                    self.download_status = Some(if paused {
                        alloc::format!("Paused at {} KB  {}  ·  Ctrl+Shift+J resumes  ·  Esc cancels", transfer.written() >> 10, name)
                    } else {
                        alloc::format!("Resuming {} at {} KB", name, transfer.written() >> 10)
                    });
                    self.draw();
                    web_record!("[web.download.pause] paused={} bytes={}", paused as u8, transfer.written());
                }
                Control::Continue => {}
            }
            if transfer.paused() { let _ = sex_pdx::sys_wait_self_ticks(16); continue; }
            let done = match ex.poll(&mut self.window, &mut self.http_mux) { Ok(d) => d, Err(e) => { interrupted = true; return Err(net::message(e)); } };
            if let Some(t) = ex.stream(&mut chunk, &mut self.http_mux) {
                streamed = true;
                total = resumable.as_ref().map(|r| r.total).or(t);
                if !chunk.is_empty() {
                    let Some(offset) = transfer.write_offset(chunk.len()) else { ex.cancel(&mut self.window, &mut self.http_mux); return Err(b"Download exceeds its size limit."); };
                    if files::write_at(&mut self.window, part.as_bytes(), offset, &chunk).map_or(true, |n| n < chunk.len()) {
                        ex.cancel(&mut self.window, &mut self.http_mux);
                        return Err(b"Files is full: the download stopped.");
                    }
                    let _ = self.download_queue.on_chunk(queue_id, &chunk, sex_pdx::get_ticks());
                    transfer.committed(chunk.len());
                    written = transfer.written();
                    chunk.clear();
                }
            }
            let now = sex_pdx::get_ticks();
            if now >= shown_at + 250 {
                shown_at = now;
                self.download_status = Some(match total { Some(t) if t > 0 => alloc::format!("Downloading {}%  {}  ·  Ctrl+Shift+J pauses  ·  Esc cancels", transfer.written() * 100 / t, name), _ => alloc::format!("Downloading {} KB  {}  ·  Ctrl+Shift+J pauses  ·  Esc cancels", transfer.written() >> 10, name) });
                self.draw();
                web_record!("[web.download.progress] bytes={} total={}", transfer.written(), total.map_or(-1, |t| t as i64));
            }
            if done { break; }
            if ex.idle(&self.http_mux) > 64 { super::pause() } else if ex.idle(&self.http_mux) > 0 { sex_pdx::sys_yield() }
        }
        if !streamed {
            // Compressed or chunked: the body comes whole (writing at resumed offset if 206).
            let r = ex.finish(&mut self.http_mux).map_err(net::message)?;
            let Some(offset) = transfer.write_offset(r.body.len()) else { return Err(b"Download exceeds its size limit."); };
            if files::write_at(&mut self.window, part.as_bytes(), offset, &r.body).map_or(true, |n| n < r.body.len()) {
                return Err(b"Files is full: the download stopped.");
            }
            let _ = self.download_queue.on_chunk(queue_id, &r.body, sex_pdx::get_ticks());
            transfer.committed(r.body.len());
        }
        if total.is_some_and(|expected| transfer.written() != expected) {
            interrupted = true;
            return Err(b"Download ended before all bytes arrived.");
        }
        let check = self.check_file(&part, transfer.written());
        let promoted = download_promotion::promote(|step| {
            let result = match step {
                Step::SyncPart | Step::SyncName => files::sync(&mut self.window),
                Step::Rename => files::rename(&mut self.window, part.as_bytes(), path.as_bytes()),
            };
            if result.is_ok() {
                let stage = match step { Step::SyncPart => "part", Step::Rename => "rename", Step::SyncName => "name" };
                web_record!("[web.download.promote] step={} path={}", stage, path);
            }
            result
        });
        match promoted {
            Ok(()) => {}
            Err((Step::SyncPart, _)) => return Err(b"Could not make the download bytes durable."),
            Err((Step::Rename, _)) => return Err(b"Can't save in Downloads."),
            Err((Step::SyncName, _)) => return Err(b"The file may be in Downloads, but its save could not be confirmed."),
        }
        if files::size(&mut self.window, path.as_bytes()).ok() != Some(transfer.written())
            || (transfer.written() <= 64 << 20 && (check == 0 || self.check_file(&path, transfer.written()) != check)) {
            return Err(b"The saved download did not match its staged bytes.");
        }
        web_record!("[web.download.done] path={} bytes={} ticks={} fnv={:016x}", path, transfer.written(), sex_pdx::get_ticks() - began, check);
        Ok((transfer.written(), check))
        })();
        self.download_status = None;
        if let Some(ticket) = &ticket { let _ = files::remove(&mut self.window, ticket.as_bytes()); }
        match result {
            Ok((wrote, _)) => {
                let _ = self.download_queue.finish(queue_id);
                if resumable.is_some() {
                    self.download_resumes.retain(|r| r.url != url);
                    let _ = self.keep_resumes();
                }
                self.download_failures.retain(|f| f.url != url);
                let private = self.jarbox == super::profile::Jarbox::Private;
                let mut magic = [0u8; 16];
                let magic_len = files::read_at(&mut self.window, path.as_bytes(), 0, &mut magic).unwrap_or(0);
                let from_internet = sex_web::downloads::is_executable_or_script(&path, Some(&magic[..magic_len]));
                if from_internet {
                    web_record!("[web.download.quarantined] path={} attr=\"{}\"", path, sex_web::downloads::INTERNET_QUARANTINE_ATTR);
                    if !private {
                        let _ = files::mkdir(&mut self.window, b"Kaleidoscope");
                        let _ = files::mkdir(&mut self.window, b"Kaleidoscope/quarantine");
                        let stem = path.strip_prefix("Downloads/").unwrap_or(&path);
                        let meta_path = alloc::format!("Kaleidoscope/quarantine/{stem}.meta");
                        let meta = alloc::format!("{}\nurl={url}\n", sex_web::downloads::INTERNET_QUARANTINE_ATTR);
                        let _ = files::write(&mut self.window, meta_path.as_bytes(), meta.as_bytes());
                    }
                }
                self.downloads.push(Record { path, bytes: wrote, url: String::from(url), private, from_internet });
                if self.downloads.len() > download_history::MAX_RECORDS { self.downloads.remove(0); }
                if !private { self.keep_downloads(); }
                Ok(())
            }
            Err(why) => {
                if !cancelled {
                    let msg = core::str::from_utf8(why).unwrap_or("Download stopped");
                    let _ = self.download_queue.fail(queue_id, sex_web::downloads::DownloadError::Network(String::from(msg)));
                }
                let kept = !cancelled && interrupted && written > 0 && resumable.as_ref().is_some_and(|r| written < r.total)
                    && files::sync(&mut self.window).is_ok() && {
                        self.download_resumes.retain(|r| r.url != url);
                        self.download_resumes.push(resumable.clone().unwrap());
                        if self.download_resumes.len() > download_resume::MAX_RECORDS { self.download_resumes.remove(0); }
                        self.keep_resumes()
                    };
                if !kept { let _ = files::remove(&mut self.window, part.as_bytes()); self.drop_resume(url); }
                else { web_record!("[web.download.resume.kept] path={} bytes={}", path, written); }
                if cancelled {
                    let clean = files::size(&mut self.window, part.as_bytes()).is_err();
                    web_record!("[web.download.cancelled] path={} cleaned={}", path, clean as u8);
                    self.failed_download(name, url, why);
                    return Ok(());
                }
                self.failed_download(name, url, why);
                Err(why)
            }
        }
    }

    fn failed_download(&mut self, name: &str, url: &str, why: &'static [u8]) {
        self.download_status = None;
        let why = core::str::from_utf8(why).unwrap_or("Download stopped");
        web_record!("[web.download.failed] name={} reason={}", name, why);
        if self.download_failures.len() == 32 { self.download_failures.remove(0); }
        self.download_failures.push(Failure {
            name: name.chars().take(120).collect(),
            url: if url.len() <= 2048 && (url.starts_with("https://") || url.starts_with("http://")) { String::from(url) } else { String::new() },
            why: why.chars().take(120).collect(),
        });
    }

    /// Reads the saved file back and gives its FNV-1a 64 hash, so what landed on disk
    /// can be checked against what was sent (files up to 64 MB; 0 for larger ones).
    fn check_file(&mut self, path: &str, size: u64) -> u64 {
        if size > 64 << 20 { return 0; }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut buf = alloc::vec![0u8; 1 << 20];
        let mut at = 0u64;
        while at < size {
            let n = match files::read_at(&mut self.window, path.as_bytes(), at, &mut buf) { Ok(0) | Err(_) => break, Ok(n) => n };
            for b in &buf[..n] { h ^= *b as u64; h = h.wrapping_mul(0x0100_0000_01b3); }
            at += n as u64;
        }
        if at != size { return 0; }
        h
    }

    /// `Downloads/name`, or `name (1)`, `name (2)` and on when taken.
    fn free_name(&mut self, name: &str) -> String {
        sex_web::downloads::resolve_collision_path(DIR, name, sex_pdx::get_ticks(), |p| {
            files::size(&mut self.window, p.as_bytes()).is_ok()
                || files::size(&mut self.window, part_name(p).as_bytes()).is_ok()
                || files::size(&mut self.window, legacy_part_name(p).as_bytes()).is_ok()
        })
    }

    pub(super) fn check_quarantined_open(&mut self, file: &str) -> Option<String> {
        let mut magic = [0u8; 16];
        let magic_len = files::read_at(&mut self.window, file.as_bytes(), 0, &mut magic).unwrap_or(0);
        let rec_from_internet = self.downloads.iter().find(|d| d.path == file).is_some_and(|d| d.from_internet);
        let confirmed = self.confirmed_downloads.iter().any(|p| p == file);
        if !sex_web::downloads::requires_internet_confirmation(
            file,
            rec_from_internet,
            Some(&magic[..magic_len]),
            confirmed,
        ) {
            return None;
        }
        self.pending_download_confirm = Some(String::from(file));
        web_record!("[web.download.quarantine.prompt] path={} attr=\"{}\"", file, sex_web::downloads::INTERNET_QUARANTINE_ATTR);
        let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;");
        Some(alloc::format!(
            "<!doctype html><meta charset=utf-8><title>Downloads</title><body style='margin:24px;font-family:sans-serif'>\
            <h2>Downloaded program or script</h2>\
            <p><code>{}</code> is marked <b>{}</b>. Opening or running programs downloaded from the internet can harm your system.</p>\
            <p><a href=\"about:downloads?confirm_open=1\">Open anyway</a> &nbsp; <a href=\"about:downloads\">Cancel</a></p></body>",
            esc(file),
            sex_web::downloads::INTERNET_QUARANTINE_ATTR
        ))
    }

    pub(super) fn confirm_open_download(&mut self) {
        if let Some(path) = self.pending_download_confirm.take() {
            if !self.confirmed_downloads.iter().any(|p| p == &path) {
                self.confirmed_downloads.push(path.clone());
            }
            web_record!("[web.download.quarantine.confirmed] path={}", path);
            let target = alloc::format!("@{path}");
            return self.open(&target, false);
        }
        self.open("about:downloads", false);
    }

    pub(super) fn cancel_download(&mut self, id: u64) {
        if let Some(item) = self.download_queue.get(id).cloned() {
            if self.download_queue.cancel(id) {
                self.drop_resume(&item.url);
                web_record!("[web.download.queue.cancelled] id={} file={}", id, item.filename);
            }
        }
        self.open("about:downloads", false);
    }

    pub(super) fn retry_download(&mut self, id: u64) {
        let Some(item) = self.download_queue.get(id).cloned() else { return };
        let url = item.url.clone();
        if self.download_queue.retry(id, sex_pdx::get_ticks()).is_ok() {
            web_record!("[web.download.queue.retry] id={} file={}", id, item.filename);
            self.open(&url, false);
        } else {
            self.open("about:downloads", false);
        }
    }

    /// The `about:downloads` page: live queue, this run's downloads, then what else is in the folder.
    pub(super) fn downloads_page(&mut self) -> String {
        web_record!("[web.download.panel] done={} failed={} queue={}", self.downloads.len(), self.download_failures.len(), self.download_queue.list().len());
        let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;");
        let mut html = String::from("<title>Downloads</title><body style='margin:24px;font-size:15px'><h2>Downloads</h2>");
        if self.jarbox == super::profile::Jarbox::Private {
            html.push_str("<p>Ctrl+Alt+J clears private history in this window; normal saved history and downloaded files stay.</p>");
        } else {
            html.push_str("<p>Ctrl+Alt+J clears this history; downloaded files and resumable transfers stay.</p>");
        }
        if !self.download_queue.list().is_empty() {
            html.push_str("<h3>Transfer queue</h3><ul>");
            for q in self.download_queue.list().iter().rev() {
                let state = match q.state {
                    sex_web::downloads::DownloadState::Active => "active",
                    sex_web::downloads::DownloadState::Paused => "paused",
                    sex_web::downloads::DownloadState::Completed => "completed",
                    sex_web::downloads::DownloadState::Cancelled => "cancelled",
                    sex_web::downloads::DownloadState::Failed => "failed",
                };
                let pct = q.progress_permille().map_or(String::new(), |pm| alloc::format!(" ({}%)", pm / 10));
                let actions = match q.state {
                    sex_web::downloads::DownloadState::Active | sex_web::downloads::DownloadState::Paused =>
                        alloc::format!(" <a href=\"about:downloads?cancel={}\">Cancel</a>", q.id),
                    sex_web::downloads::DownloadState::Failed | sex_web::downloads::DownloadState::Cancelled =>
                        alloc::format!(" <a href=\"about:downloads?retry={}\">Retry</a>", q.id),
                    sex_web::downloads::DownloadState::Completed => String::new(),
                };
                html.push_str(&alloc::format!(
                    "<li><b>{}</b> — [{}]{} {} KB{}</li>",
                    esc(&q.filename),
                    state,
                    pct,
                    q.bytes_received >> 10,
                    actions
                ));
            }
            html.push_str("</ul>");
        }
        if self.downloads.is_empty() { html.push_str("<p>No completed downloads in history yet.</p>"); }
        html.push_str("<ul>");
        let mut here = Vec::with_capacity(self.downloads.len());
        for d in self.downloads.iter() { here.push(files::size(&mut self.window, d.path.as_bytes()).is_ok()); }
        for (index, (d, there)) in self.downloads.iter().zip(here).enumerate().rev() {
            let name = esc(d.path.trim_start_matches("Downloads/"));
            let forget = if self.jarbox == super::profile::Jarbox::Private && !d.private {
                String::new()
            } else {
                alloc::format!(" <a href=\"about:downloads?forget={}\">Remove from history</a>", index)
            };
            let badge = if d.from_internet {
                alloc::format!(" <span style='color:#9c2b2e'>[{}]</span>", sex_web::downloads::INTERNET_QUARANTINE_ATTR)
            } else {
                String::new()
            };
            // Files' Organizer may have placed it in the person's folders (Documents,
            // Pictures...), outside this program's own: say so rather than link nowhere.
            if there {
                html.push_str(&alloc::format!("<li><a href=\"@{}\">{}</a> — {} KB <span style='color:#5f6368'>from {}</span>{}{}</li>", esc(&d.path), name, d.bytes >> 10, esc(&d.url), badge, forget));
            } else {
                html.push_str(&alloc::format!("<li>{} — {} KB <span style='color:#5f6368'>from {}; moved out of Downloads (Files' organize log says where)</span>{}{}</li>", name, d.bytes >> 10, esc(&d.url), badge, forget));
            }
        }
        html.push_str("</ul>");
        if self.jarbox != super::profile::Jarbox::Private && !self.download_resumes.is_empty() {
            html.push_str("<h3>Resume downloads</h3><ul>");
            for r in &self.download_resumes {
                html.push_str(&alloc::format!("<li>{} — <a href=\"{}\">Resume verified download</a></li>", esc(&r.path), esc(&r.url)));
            }
            html.push_str("</ul>");
        }
        if !self.download_failures.is_empty() {
            html.push_str("<h3>Needs attention</h3><ul>");
            for f in self.download_failures.iter().rev() {
                if f.url.is_empty() {
                    html.push_str(&alloc::format!("<li>{} — {}</li>", esc(&f.name), esc(&f.why)));
                } else {
                    html.push_str(&alloc::format!("<li>{} — {} <a href=\"{}\">Try again</a></li>", esc(&f.name), esc(&f.why), esc(&f.url)));
                }
            }
            html.push_str("</ul>");
        }
        if let Ok(list) = files::list(&mut self.window, DIR.as_bytes()) {
            if list.iter().any(|e| !e.name.starts_with(b".")) {
                html.push_str("<h3>In Downloads</h3><ul>");
                // Hidden names are downloads still arriving (`.NAME.part`).
                for e in list.iter().filter(|e| !e.name.starts_with(b".")) {
                    let n = String::from_utf8_lossy(&e.name).into_owned();
                    html.push_str(&alloc::format!("<li><a href=\"@{DIR}/{}\">{}</a></li>", esc(&n), esc(&n)));
                }
                html.push_str("</ul>");
            }
            let partials: Vec<_> = list.iter().filter(|e| !e.dir && e.name.starts_with(b".") && e.name.ends_with(b".part")).collect();
            if !partials.is_empty() {
                html.push_str("<h3>Hidden files to review in Loom</h3><ul>");
                for e in partials {
                    let name = String::from_utf8_lossy(&e.name);
                    html.push_str(&alloc::format!("<li>{} — {} bytes</li>", esc(&name), e.size));
                }
                html.push_str("</ul>");
            }
        }
        html
    }
}
