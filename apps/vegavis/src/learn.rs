// SPDX-License-Identifier: GPL-3.0-only
//! The Soma window's Learn tab: hand text to Soma's learn service and watch the
//! model learn it. The service (`soma learn --serve` beside the bundle) cuts the
//! text into passages, has a local model write and check questions about it, trains
//! a small craft, tests it on questions it kept back and on general knowledge, and
//! makes it live only if it helps. Vegavis sends the text, shows the progress, and
//! adds a craft that passed to the current chat. Nothing here trains or judges.
use std::sync::mpsc::{channel, Receiver, Sender};

use egui::{Color32, RichText};
use vegavis_core::json::{self, obj, Value};

use crate::md::Palette;

/// Where `soma learn --serve` listens by default.
pub const DEFAULT_URL: &str = "http://127.0.0.1:8093";

const GOOD: Color32 = Color32::from_rgb(0x4A, 0xDE, 0x80);
const BAD: Color32 = Color32::from_rgb(0xE5, 0x6B, 0x6F);
const WARN: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);

/// How a run ended, from the service's report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    /// The craft passed its gate and is live in the bundle.
    pub promoted: bool,
    /// The service's one-line reason.
    pub why: String,
    pub craft_name: String,
    pub craft_hash: String,
    /// Share of the kept-back questions answered, before and with the craft.
    pub learned: (f64, f64),
    /// Share of the general-knowledge questions answered, before and with the craft.
    pub general: (f64, f64),
    pub seconds: f64,
    /// Whether the running Zebra took the craft (`None`: the service was not asked to hand it over).
    pub zebra: Option<Result<(), String>>,
}

enum Msg {
    Progress(String),
    Done(Result<Outcome, String>),
}

/// What the tab asks the window to do.
pub enum Ask {
    /// Pick a text file to learn.
    File,
    /// The service address changed: remember it.
    Url(String),
}

#[derive(Default)]
pub struct Learn {
    /// The text to learn.
    pub text: String,
    /// A name for the craft ("" = the service names it from the text).
    pub name: String,
    /// The learn service's address; `Settings::learn` keeps it.
    pub url: String,
    pub progress: String,
    pub last: Option<Result<Outcome, String>>,
    rx: Option<Receiver<Msg>>,
}

/// One progress event of the service in plain words.
pub fn progress_line(e: &Value) -> String {
    let n = |k: &str| e.get(k).and_then(Value::as_u64).unwrap_or(0);
    match e.str_of("phase") {
        "read" => format!("Read the text: {} passages", n("passages")),
        "ask" => format!("Writing and checking questions: passage {} of {}, {} kept", n("done"), n("total"), n("facts")),
        "anchor" => format!("Noting how the model answers everyday questions: {} of {}", n("done"), n("total")),
        "gate-baseline" => format!("Testing the model as it is: {} of {}", n("done"), n("total")),
        "train" => "Trained the craft".to_string(),
        "gate-candidate" => format!("Testing the model with the craft: {} of {}", n("done"), n("total")),
        "done" => "Finished".to_string(),
        other => other.to_string(),
    }
}

/// A run as the service reports it (`GET /v1/learn/ID`): `None` while it is going.
pub fn outcome(job: &Value) -> Option<Result<Outcome, String>> {
    match job.str_of("status") {
        "running" => None,
        "failed" => Some(Err(job.str_of("error").to_string())),
        status => {
            let Some(r) = job.get("report") else { return Some(Err("The service sent no report.".into())) };
            let rate = |side: &str, k: &str| r.get("gate").and_then(|g| g.get(side)).and_then(|s| s.get(k)).and_then(Value::as_f64).unwrap_or(0.0);
            let craft = r.get("craft");
            let zebra = r.get("zebra").map(|z| if z.get("ok").and_then(Value::as_bool) == Some(true) { Ok(()) } else { Err(z.str_of("error").to_string()) });
            Some(Ok(Outcome {
                promoted: status == "promoted",
                why: r.str_of("why").to_string(),
                craft_name: craft.map(|c| c.str_of("name")).unwrap_or("").to_string(),
                craft_hash: craft.map(|c| c.str_of("hash")).unwrap_or("").to_string(),
                learned: (rate("baseline", "learned"), rate("candidate", "learned")),
                general: (rate("baseline", "general"), rate("candidate", "general")),
                seconds: r.get("seconds").and_then(|s| s.get("total")).and_then(Value::as_f64).unwrap_or(0.0),
                zebra,
            }))
        }
    }
}

fn error_of(body: &str, status: u16) -> String {
    let said = json::parse(body.trim()).ok().and_then(|v| v.get("error").map(|e| e.str_of("message").to_string())).unwrap_or_default();
    if said.is_empty() { format!("The learn service answered {status}.") } else { said }
}

/// Starts a run and follows it to its end, a second between looks.
fn run(url: &str, text: &str, name: &str, tx: &Sender<Msg>) -> Result<Outcome, String> {
    let base = format!("{}/v1/learn", url.trim().trim_end_matches('/'));
    let body = obj([("text", text.into()), ("name", name.into())]).to_json();
    let (status, answer) = crate::net::json_call("POST", &base, Some(&body)).map_err(|e| format!("Couldn't reach the learn service at {url}: {e}. Start it with `soma learn --serve -C BUNDLE`."))?;
    if status != 202 { return Err(error_of(&answer, status)); }
    let id = json::parse(answer.trim()).ok().map(|v| v.str_of("id").to_string()).filter(|i| !i.is_empty()).ok_or("The learn service sent no run id.")?;
    let mut seen = 0;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(if cfg!(test) { 20 } else { 1000 }));
        let (status, answer) = crate::net::json_call("GET", &format!("{base}/{id}"), None).map_err(|e| format!("Lost the learn service: {e}"))?;
        if status != 200 { return Err(error_of(&answer, status)); }
        let job = json::parse(answer.trim()).map_err(|_| "The learn service sent something that isn't JSON.".to_string())?;
        let events = job.get("events").and_then(Value::as_array).unwrap_or(&[]);
        if events.len() > seen {
            seen = events.len();
            let _ = tx.send(Msg::Progress(progress_line(&events[seen - 1])));
        }
        if let Some(r) = outcome(&job) { return r; }
    }
}

impl Learn {
    pub fn busy(&self) -> bool { self.rx.is_some() }

    /// Sends the text to the service, off the window's thread.
    pub fn start(&mut self) {
        if self.busy() || self.text.trim().is_empty() { return; }
        let (tx, rx) = channel();
        let (url, text, name) = (if self.url.trim().is_empty() { DEFAULT_URL.to_string() } else { self.url.clone() }, self.text.clone(), self.name.trim().to_string());
        self.progress = "Sending the text".into();
        self.last = None;
        self.rx = Some(rx);
        std::thread::spawn(move || { let r = run(&url, &text, &name, &tx); let _ = tx.send(Msg::Done(r)); });
    }

    /// Takes what the run sent since the last frame. `Some` once, when a run ends.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<Result<Outcome, String>> {
        let rx = self.rx.as_ref()?;
        loop {
            match rx.try_recv() {
                Ok(Msg::Progress(line)) => self.progress = line,
                Ok(Msg::Done(r)) => { self.rx = None; self.last = Some(r.clone()); return Some(r); }
                Err(std::sync::mpsc::TryRecvError::Empty) => { ctx.request_repaint_after(std::time::Duration::from_millis(200)); return None; }
                Err(_) => { self.rx = None; let r = Err("The run stopped unexpectedly.".to_string()); self.last = Some(r.clone()); return Some(r); }
            }
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, p: &Palette) -> Option<Ask> {
        let mut ask = None;
        ui.label(RichText::new("Paste notes, a document or code. A local model writes questions about it, a small craft is trained, and it goes live only if it answers questions it never saw in training without getting worse at everyday ones. History rolls it back.").size(12.5).color(p.dim));
        ui.add_space(4.0);
        egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
            ui.add_enabled(!self.busy(), egui::TextEdit::multiline(&mut self.text).hint_text("The text to learn").desired_width(f32::INFINITY).desired_rows(9));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Name").size(12.5).color(p.dim));
            ui.add_enabled(!self.busy(), egui::TextEdit::singleline(&mut self.name).hint_text("team-handbook").desired_width(170.0));
            if ui.add_enabled(!self.busy(), egui::Button::new("Open a File\u{2026}")).on_hover_text("Learn a text file").clicked() { ask = Some(Ask::File); }
            ui.label(RichText::new("Service").size(12.5).color(p.dim));
            let r = ui.add_enabled(!self.busy(), egui::TextEdit::singleline(&mut self.url).hint_text(DEFAULT_URL).desired_width(190.0)).on_hover_text("Soma's learn service: soma learn --serve -C BUNDLE");
            if r.lost_focus() { ask = Some(Ask::Url(self.url.trim().to_string())); }
            let words = self.text.split_whitespace().count();
            if ui.add_enabled(!self.busy() && words >= 40, egui::Button::new(RichText::new("Learn This").strong())).on_hover_text(if words < 40 { "Too short to learn from: give it a few paragraphs" } else { "Takes a few minutes; the chat stays usable" }).clicked() { self.start(); }
        });
        ui.add_space(4.0);
        if self.busy() {
            ui.horizontal(|ui| { ui.spinner(); ui.label(RichText::new(format!("{}\u{2026}", self.progress)).color(p.text)); });
        }
        match &self.last {
            Some(Ok(o)) => {
                let pct = |x: f64| format!("{:.0}%", x * 100.0);
                let (mark, color, head) = if o.promoted { ("\u{2714}", GOOD, format!("Learned in {:.0} s: {} is live", o.seconds, o.craft_name)) } else { ("\u{2716}", WARN, format!("Not kept ({:.0} s): the craft didn't pass its test, so nothing changed", o.seconds)) };
                ui.label(RichText::new(format!("{mark}  {head}")).color(color));
                ui.label(RichText::new(format!("Questions kept back from training: {} before, {} with the craft  \u{00B7}  everyday questions: {} before, {} with the craft", pct(o.learned.0), pct(o.learned.1), pct(o.general.0), pct(o.general.1))).size(12.5).color(p.text));
                if !o.promoted && !o.why.is_empty() { ui.label(RichText::new(&o.why).size(12.0).color(p.dim)); }
                match &o.zebra {
                    Some(Ok(())) => { ui.label(RichText::new("Zebra has the craft: this chat uses it from the next question.").size(12.0).color(p.dim)); }
                    Some(Err(e)) => { ui.label(RichText::new(format!("Zebra didn't take the craft ({e}). Restart it with --crafts on the bundle's crafts folder.")).size(12.0).color(WARN)); }
                    None if o.promoted => { ui.label(RichText::new("Restart Zebra with --crafts on the bundle's crafts folder, or set [zebra] url in learn.toml to hand crafts over by itself.").size(12.0).color(p.dim)); }
                    None => {}
                }
            }
            Some(Err(e)) => { ui.label(RichText::new(format!("\u{2716}  {e}")).color(BAD)); }
            None => {}
        }
        ask
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    const PROMOTED: &str = r#"{"id":"learn-1","status":"promoted","error":"","events":[{"phase":"read","passages":8},{"phase":"ask","done":8,"total":8,"facts":40},{"phase":"done","outcome":"promoted"}],
        "report":{"outcome":"promoted","why":"held-out answers 0.00 -> 0.75","seconds":{"total":212.4},"craft":{"name":"learn-notes","version":"0.1.0","hash":"blake3:abc"},
        "gate":{"baseline":{"learned":0.0,"general":0.875},"candidate":{"learned":0.75,"general":0.85}},"zebra":{"ok":true,"loaded":true}}}"#;

    #[test]
    fn reports_read_as_outcomes() {
        let o = outcome(&json::parse(PROMOTED).unwrap()).unwrap().unwrap();
        assert!(o.promoted && o.craft_name == "learn-notes" && o.craft_hash == "blake3:abc");
        assert_eq!((o.learned, o.general, o.seconds, o.zebra.clone()), ((0.0, 0.75), (0.875, 0.85), 212.4, Some(Ok(()))));
        assert!(outcome(&json::parse(r#"{"status":"running","events":[]}"#).unwrap()).is_none());
        assert_eq!(outcome(&json::parse(r#"{"status":"failed","error":"only 3 verified facts"}"#).unwrap()), Some(Err("only 3 verified facts".into())));
        let no = outcome(&json::parse(r#"{"status":"discarded","report":{"why":"general: dropped 0.1500","seconds":{"total":90},"craft":{"name":"learn-x"},"gate":{"baseline":{"learned":0,"general":0.9},"candidate":{"learned":0.7,"general":0.75}}}}"#).unwrap()).unwrap().unwrap();
        assert!(!no.promoted && no.craft_hash.is_empty() && no.zebra.is_none() && no.why.contains("general"));
    }

    #[test]
    fn progress_reads_in_plain_words() {
        let line = |t: &str| progress_line(&json::parse(t).unwrap());
        assert_eq!(line(r#"{"phase":"ask","done":3,"total":8,"facts":13}"#), "Writing and checking questions: passage 3 of 8, 13 kept");
        assert_eq!(line(r#"{"phase":"gate-candidate","done":5,"total":48}"#), "Testing the model with the craft: 5 of 48");
        assert_eq!(line(r#"{"phase":"read","passages":8}"#), "Read the text: 8 passages");
    }

    /// A stand-in learn service: takes the text, says "running" once, then the report.
    fn service(answers: Vec<(&'static str, String)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            let mut got = Vec::new();
            for (status, body) in answers {
                let (mut s, _) = l.accept().unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let n = s.read(&mut chunk).unwrap();
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf).to_string();
                    if let Some(at) = text.find("\r\n\r\n") {
                        let len = text[..at].lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                        if buf.len() >= at + 4 + len { got.push(text); break; }
                    }
                    if n == 0 { got.push(text); break; }
                }
                write!(s, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
            got
        });
        (url, h)
    }

    fn finish(l: &mut Learn) -> Result<Outcome, String> {
        let ctx = egui::Context::default();
        let t = std::time::Instant::now();
        loop {
            if let Some(r) = l.poll(&ctx) { return r; }
            assert!(t.elapsed() < std::time::Duration::from_secs(20), "the run never ended");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[test]
    fn a_run_is_sent_followed_and_reported() {
        let (url, h) = service(vec![
            ("202 Accepted", r#"{"id":"learn-1","status":"running","events":[]}"#.into()),
            ("200 OK", r#"{"id":"learn-1","status":"running","events":[{"phase":"ask","done":1,"total":8,"facts":5}]}"#.into()),
            ("200 OK", PROMOTED.into()),
        ]);
        let mut l = Learn { text: "Tarn Ridge was founded by \"Ingrid\".".into(), name: " notes ".into(), url, ..Default::default() };
        l.start();
        assert!(l.busy());
        let o = finish(&mut l).unwrap();
        assert!(o.promoted && !l.busy() && l.last == Some(Ok(o)));
        let got = h.join().unwrap();
        assert!(got[0].starts_with("POST /v1/learn ") && got[0].ends_with(r#"{"text":"Tarn Ridge was founded by \"Ingrid\".","name":"notes"}"#), "{}", got[0]);
        assert!(got[1].starts_with("GET /v1/learn/learn-1 ") && got[2].starts_with("GET /v1/learn/learn-1 "));
    }

    #[test]
    fn a_busy_or_missing_service_says_why() {
        let (url, h) = service(vec![("409 Conflict", r#"{"error":{"message":"a run is already going"}}"#.into())]);
        let mut l = Learn { text: "some text".into(), url, ..Default::default() };
        l.start();
        assert_eq!(finish(&mut l), Err("a run is already going".into()));
        h.join().unwrap();
        // Nobody listens here.
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let mut l = Learn { text: "some text".into(), url: format!("http://{free}"), ..Default::default() };
        l.start();
        let e = finish(&mut l).unwrap_err();
        assert!(e.contains("Couldn't reach the learn service") && e.contains("soma learn --serve"), "{e}");
    }
}
