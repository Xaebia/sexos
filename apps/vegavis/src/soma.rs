// SPDX-License-Identifier: GPL-3.0-only
//! The Soma window: open a `.soma` bundle (a spine, its crafts and handbooks, and the
//! epochs that record how it grew), check it is exactly what its documents say with
//! `soma-core`, and choose which crafts the current chat uses. Zebra applies a mounted
//! craft per request (`crafts: [{id, scale}]`, by the craft's verified hash); nothing
//! is fused into the model.
//!
//! Five tabs: **Learn** (hand text to Soma's learn service; a craft that passes its
//! test goes live and joins the chat, see `learn.rs`), **Crafts** (the live epoch's crafts and receipts, tick to use in a chat),
//! **History** (every epoch, what switching to one would change, Roll Back and Make
//! Live, the journal), **Routing** (a prompt through the router with every craft's
//! score and why it lost, plus recent turns from the experience log) and **Evals**
//! (scores by epoch, every receipt with its gate terms, and verdicts on real turns).
//! The only write is switching the live epoch: `soma-core` verifies the target in
//! full, rewrites manifest.toml under the bundle's lock and adds a journal line.
use std::sync::mpsc::{channel, Receiver};

use egui::{Align, Color32, Layout, RichText, Vec2};
use soma_core::bundle::{self, Bundle, Craft, Receipt};
use soma_core::epoch::{self, EpochSummary, JournalEntry};
use soma_core::experience;
use soma_core::host::Dir;
use soma_core::route::{self, Pick};
use soma_core::value::Value;
use vegavis_core::chat::CraftMount;

use crate::md::Palette;

const GOOD: Color32 = Color32::from_rgb(0x4A, 0xDE, 0x80);
const BAD: Color32 = Color32::from_rgb(0xE5, 0x6B, 0x6F);
const WARN: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);

pub struct View {
    pub bundle: Bundle,
    /// Every epoch, newest first.
    pub epochs: Vec<EpochSummary>,
    pub journal: Vec<JournalEntry>,
    /// The manifest's hash for the live epoch matches its file.
    pub live_ok: bool,
    /// Chat turns from the bundle's experience log, oldest first (the last [`MAX_TURNS`]).
    pub turns: Vec<Turn>,
    /// The gate terms of every receipt of the live crafts, by receipt path.
    pub gates: Vec<GateTerms>,
    /// Craft names by hash, from every epoch (a turn may name a craft no longer live).
    names: Vec<(String, String)>,
}

/// One chat turn the experience log recorded, with the verifier's verdict on it.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub ts: String,
    pub session: String,
    pub epoch: Option<u64>,
    pub prompt: String,
    /// Hashes of the crafts that were mounted.
    pub crafts: Vec<String>,
    /// `None` when no verifier has judged it.
    pub passed: Option<bool>,
}

/// What a receipt's gate demanded, and why it failed when it did.
#[derive(Clone, Debug, PartialEq)]
pub struct GateTerms {
    pub path: String,
    pub min_delta: f64,
    pub max_regression: f64,
    pub verifier: String,
    pub sandbox: String,
    /// Empty when the numbers pass the gate.
    pub reasons: Vec<String>,
}

/// How many recent turns the window reads.
pub const MAX_TURNS: usize = 400;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    #[default]
    Crafts,
    History,
    Routing,
    Evals,
    Learn,
}

impl Tab {
    pub const ALL: [Tab; 5] = [Tab::Crafts, Tab::History, Tab::Routing, Tab::Evals, Tab::Learn];
    pub fn label(self) -> &'static str {
        match self { Tab::Crafts => "Crafts", Tab::History => "History", Tab::Routing => "Routing", Tab::Evals => "Evals", Tab::Learn => "Learn" }
    }
    pub fn parse(s: &str) -> Option<Tab> { Tab::ALL.into_iter().find(|t| t.label().eq_ignore_ascii_case(s)) }
}

/// A change to the live epoch waiting for its confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flip {
    /// Make this epoch live.
    To(u64),
    /// Go back to the epoch that was live before the last switch.
    Back,
}

#[derive(Default)]
pub struct Soma {
    pub open: bool,
    pub tab: Tab,
    /// The folder typed or chosen; `Settings::soma` keeps the last one opened.
    pub path: String,
    pub state: Option<Result<View, String>>,
    /// The folder `state` was read from.
    loaded: String,
    /// Verification runs off the window's thread: big craft weights take a while to hash.
    pending: Option<Receiver<Result<View, String>>>,
    /// The switch waiting for "Make Live" or "Roll Back" to be confirmed.
    confirm: Option<Flip>,
    /// The epoch the History tab shows in detail.
    pub selected: Option<u64>,
    /// What went wrong the last time an epoch was made live (the bundle stays as it was).
    note: String,
    /// "Which crafts would this prompt use?"
    pub probe: String,
    picks: Option<Vec<Pick>>,
    /// The Learn tab: text on its way to Soma's learn service.
    pub learn: crate::learn::Learn,
    /// Where the last frame drew the buttons that change the live epoch (tests click them).
    pub(crate) hot: Vec<(&'static str, egui::Rect)>,
}

/// What the window asks the app to do.
pub enum Action {
    /// The chat's crafts changed (mark it unsaved).
    CraftsChanged,
    /// Remember this bundle folder in Settings.
    Remember(String),
    /// Ask for a folder through Loom.
    Choose,
    /// Ask for a text file to learn through Loom.
    LearnFile,
    /// Remember the learn service's address in Settings.
    LearnUrl(String),
}

/// `blake3:65afb293…`: enough to tell hashes apart on screen.
pub fn short_hash(h: &str) -> String {
    match h.strip_prefix("blake3:") { Some(x) if x.len() > 8 => format!("{}\u{2026}", &x[..8]), _ => h.into() }
}

/// Opens and verifies the bundle at `path`, with its whole epoch history, its
/// experience log and the gate terms of its receipts.
pub fn read(path: &str) -> Result<View, String> {
    let fs = Dir::new(path);
    let bundle = bundle::open(&fs)?;
    let h = epoch::history(&fs)?;
    let mut epochs = h.epochs;
    epochs.reverse();
    let mut names: Vec<(String, String)> = Vec::new();
    for c in epochs.iter().flat_map(|e| &e.crafts) {
        if !names.iter().any(|(h, _)| *h == c.hash) { names.push((c.hash.clone(), c.name.clone())); }
    }
    let gates = bundle.crafts.iter().flat_map(|c| &c.receipts).filter_map(|r| gate_terms(&fs, r)).collect();
    Ok(View { turns: turns(&fs), gates, names, live_ok: h.live_ok, bundle, epochs, journal: epoch::journal(&fs).unwrap_or_default() })
}

/// The turns of the experience log joined with their verdicts. A log that can't be
/// read is shown as empty: it is a record of use, not part of what was verified.
pub fn turns(fs: &Dir) -> Vec<Turn> {
    let all = experience::read(fs, &experience::Filter::default()).unwrap_or_default();
    let mut verdicts: Vec<(&str, bool)> = Vec::new();
    for v in all.iter().filter(|r| r.kind == "verdict") {
        if let Some(r) = &v.reference { verdicts.push((r.as_str(), matches!(v.data.get("passed"), Some(Value::Bool(true))))); }
    }
    let list: Vec<Turn> = all.iter().filter(|r| r.kind == "turn").map(|t| Turn {
        ts: t.ts.clone(),
        session: t.session.clone(),
        epoch: t.epoch,
        prompt: t.data.get("prompt").and_then(Value::str).unwrap_or("").to_string(),
        crafts: t.crafts.clone(),
        passed: verdicts.iter().rev().find(|(r, _)| *r == t.id).map(|(_, p)| *p),
    }).collect();
    let skip = list.len().saturating_sub(MAX_TURNS);
    list.into_iter().skip(skip).collect()
}

fn gate_terms(fs: &Dir, r: &Receipt) -> Option<GateTerms> {
    use soma_core::bundle::Fs;
    let doc = soma_core::value::parse_json(core::str::from_utf8(&fs.read(&r.path).ok()?).ok()?).ok()?;
    let num = |k: &[&str]| doc.at(k).and_then(Value::num).unwrap_or(0.0);
    let (min_delta, max_regression) = (num(&["gate", "policy", "min_delta"]), num(&["gate", "policy", "max_regression"]));
    let flat = |l: &[(String, f64)]| Value::Obj(l.iter().map(|(k, x)| (k.clone(), Value::Float(*x))).collect());
    let (_, reasons) = soma_core::gate::evaluate_gate(&flat(&r.baseline), &flat(&r.candidate), &r.primary_metric, min_delta, max_regression);
    let s = |k: &[&str]| doc.at(k).and_then(Value::str).unwrap_or("").to_string();
    Some(GateTerms { path: r.path.clone(), min_delta, max_regression, verifier: s(&["attestation", "verifier_id"]), sandbox: s(&["attestation", "sandbox", "kind"]), reasons })
}

impl View {
    /// A craft's name from its hash (any epoch's), or the short hash.
    pub fn name_of(&self, hash: &str) -> String {
        self.names.iter().find(|(h, _)| h == hash).map(|(_, n)| n.clone()).unwrap_or_else(|| short_hash(hash))
    }

    pub fn summary(&self, n: u64) -> Option<&EpochSummary> { self.epochs.iter().find(|e| e.n == n) }

    /// The epoch "Roll Back" goes to: the one live before the last switch, else the live one's parent.
    pub fn rollback_target(&self) -> Option<u64> {
        self.bundle.previous_epoch.or_else(|| self.summary(self.bundle.epoch).and_then(|e| e.parent))
    }
}

/// What epoch `to` changes against epoch `from`: crafts added, removed and changed
/// (same name, other version or hash), and every score's move.
#[derive(Debug, Default, PartialEq)]
pub struct Diff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub changed: Vec<String>,
    /// Metric, score in `from` (if any), score in `to` (if any).
    pub scores: Vec<(String, Option<f64>, Option<f64>)>,
}

pub fn diff(from: &EpochSummary, to: &EpochSummary) -> Diff {
    let mut d = Diff::default();
    for c in &to.crafts {
        match from.crafts.iter().find(|x| x.name == c.name) {
            None => d.added.push(format!("{} {}", c.name, c.version)),
            Some(x) if x.hash != c.hash => d.changed.push(format!("{} {} \u{2192} {}", c.name, x.version, c.version)),
            Some(_) => {}
        }
    }
    for c in &from.crafts {
        if !to.crafts.iter().any(|x| x.name == c.name) { d.removed.push(format!("{} {}", c.name, c.version)); }
    }
    for (k, x) in &from.scores { d.scores.push((k.clone(), Some(*x), to.scores.iter().find(|(m, _)| m == k).map(|(_, y)| *y))); }
    for (k, y) in &to.scores {
        if !from.scores.iter().any(|(m, _)| m == k) { d.scores.push((k.clone(), None, Some(*y))); }
    }
    d
}

/// Why a craft was or wasn't picked for a prompt: the router's own rule, spelled out.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub name: String,
    pub mount: String,
    pub score: f64,
    pub hits: String,
    pub picked: bool,
    pub why: String,
}

pub fn explain(crafts: &[Craft], picks: &[Pick], prompt: &str) -> Vec<Verdict> {
    let mut out: Vec<Verdict> = crafts.iter().map(|c| {
        let (score, hits) = if c.mount == "always" { (f64::INFINITY, Vec::new()) } else { route::score(c, prompt, &[]) };
        let picked = picks.iter().any(|p| p.hash == c.hash);
        let why = if picked {
            if c.mount == "always" { "always mounted".into() } else { "picked".into() }
        } else if score <= 0.0 {
            "no keyword or domain in the prompt".into()
        } else if let Some(w) = picks.iter().find(|p| !c.exclusive_group.is_empty() && crafts.iter().any(|x| x.hash == p.hash && x.exclusive_group == c.exclusive_group)) {
            format!("{} won the {} group", w.name, c.exclusive_group)
        } else {
            format!("over the limit of {} on-demand crafts", route::MAX_ON_DEMAND)
        };
        Verdict { name: c.name.clone(), mount: c.mount.clone(), score, hits: hits.join(", "), picked, why }
    }).collect();
    out.sort_by(|a, b| b.picked.cmp(&a.picked).then(b.score.partial_cmp(&a.score).unwrap_or(core::cmp::Ordering::Equal)).then(a.name.cmp(&b.name)));
    out
}

/// Turns and how many passed, of those a verifier judged.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub turns: usize,
    pub judged: usize,
    pub passed: usize,
}

impl Tally {
    fn add(&mut self, t: &Turn) {
        self.turns += 1;
        if let Some(p) = t.passed { self.judged += 1; self.passed += p as usize; }
    }
    pub fn rate(&self) -> Option<f64> { (self.judged > 0).then(|| self.passed as f64 / self.judged as f64) }
}

/// Verdicts per epoch, oldest epoch first.
pub fn by_epoch(turns: &[Turn]) -> Vec<(u64, Tally)> {
    let mut out: Vec<(u64, Tally)> = Vec::new();
    for t in turns {
        let Some(e) = t.epoch else { continue };
        match out.iter_mut().find(|(n, _)| *n == e) { Some((_, x)) => x.add(t), None => { let mut x = Tally::default(); x.add(t); out.push((e, x)); } }
    }
    out.sort_by_key(|(n, _)| *n);
    out
}

/// Verdicts on the turns each craft was mounted for, and on turns with no craft but
/// the always-mounted ones (keyed by an empty hash).
pub fn by_craft(turns: &[Turn], always: &[&str]) -> Vec<(String, Tally)> {
    let mut out: Vec<(String, Tally)> = Vec::new();
    let mut bump = |k: &str, t: &Turn| match out.iter_mut().find(|(h, _)| h == k) { Some((_, x)) => x.add(t), None => { let mut x = Tally::default(); x.add(t); out.push((k.to_string(), x)); } };
    for t in turns {
        let own: Vec<&String> = t.crafts.iter().filter(|h| !always.contains(&h.as_str())).collect();
        if own.is_empty() { bump("", t); }
        for h in &t.crafts { bump(h, t); }
    }
    out
}

/// Makes epoch `n` live (soma-core verifies it in full first), then reads the bundle again.
pub fn activate(path: &str, n: u64) -> Result<View, String> {
    epoch::activate(&Dir::new(path), n, &soma_core::host::now(), "chosen in Vegavis")?;
    read(path)
}

/// Goes back to the epoch that was live before the last switch, then reads the bundle again.
pub fn rollback(path: &str) -> Result<View, String> {
    epoch::rollback(&Dir::new(path), &soma_core::host::now(), "rolled back in Vegavis")?;
    read(path)
}

impl Soma {
    /// Reads `path` again (off the window's thread).
    pub fn load(&mut self, path: &str) {
        let path = path.trim().to_string();
        if path.is_empty() { return; }
        self.path = path.clone();
        self.loaded = path.clone();
        self.selected = None;
        self.spawn(move || read(&path));
    }

    /// Switches the live epoch, off the window's thread.
    fn flip(&mut self, f: Flip) {
        let path = self.loaded.clone();
        self.spawn(move || match f { Flip::To(n) => activate(&path, n), Flip::Back => rollback(&path) }.map_err(|e| format!("\u{0}{e}")));
    }

    fn spawn(&mut self, job: impl FnOnce() -> Result<View, String> + Send + 'static) {
        self.picks = None;
        let (tx, rx) = channel();
        let started = std::thread::Builder::new().name("soma-verify".into()).spawn(move || { let _ = tx.send(job()); });
        match started {
            Ok(_) => { self.pending = Some(rx); }
            Err(e) => self.state = Some(Err(format!("Couldn't start checking the bundle: {e}"))),
        }
    }

    /// Reads `path` on this thread (host screenshots and tests).
    pub fn load_now(&mut self, path: &str) {
        self.path = path.into();
        self.loaded = path.into();
        self.state = Some(read(path));
    }

    /// Host screenshots: make epoch `n` live now, and route a prompt.
    pub fn sample(&mut self, live: Option<u64>, probe: &str) {
        if let Some(n) = live { self.state = Some(activate(&self.loaded, n)); }
        if let (false, Some(Ok(v))) = (probe.is_empty(), &self.state) {
            self.picks = Some(route::route(&v.bundle.crafts, probe, &[], route::MAX_ON_DEMAND));
            self.probe = probe.into();
        }
    }

    pub fn busy(&self) -> bool { self.pending.is_some() }

    /// Where the last frame drew a button that changes the live epoch: `rollback`,
    /// `make-live`, `confirm`.
    #[cfg(test)]
    pub fn hot(&self, name: &str) -> Option<egui::Rect> { self.hot.iter().find(|(n, _)| *n == name).map(|(_, r)| *r) }

    /// `chat` is the current chat's crafts, if a chat is open.
    pub fn ui(&mut self, ctx: &egui::Context, p: &Palette, chat: Option<&mut Vec<CraftMount>>) -> Vec<Action> {
        let mut out = Vec::new();
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(Err(e)) if e.starts_with('\u{0}') => { self.note = format!("Couldn't switch epochs: {}", &e[1..]); self.pending = None; }
                Ok(r) => { if r.is_ok() { out.push(Action::Remember(self.loaded.clone())); } self.note.clear(); self.state = Some(r); self.pending = None; }
                Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
                Err(_) => { self.state = Some(Err("Checking the bundle stopped unexpectedly.".into())); self.pending = None; }
            }
        }
        self.hot.clear();
        if !self.open { return out; }
        let mut open = true;
        let mut chat = chat;
        let mut flip = None;
        // A craft that just passed its test joins this chat, and the bundle is read again to show its new epoch.
        let mut learned = false;
        if let Some(Ok(o)) = self.learn.poll(ctx) {
            if o.promoted {
                learned = true;
                if let Some(list) = chat.as_deref_mut() {
                    if !o.craft_hash.is_empty() && !list.iter().any(|c| c.id == o.craft_hash) {
                        list.retain(|c| c.name != o.craft_name);
                        list.push(CraftMount { id: o.craft_hash.clone(), scale: 1.0, name: o.craft_name.clone() });
                        out.push(Action::CraftsChanged);
                    }
                }
            }
        }
        let state = self.state.take();
        egui::Window::new("Soma").open(&mut open).collapsible(false).resizable(false).default_width(820.0).anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO).show(ctx, |ui| {
            ui.set_width(820.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Bundle").strong());
                let r = ui.add(egui::TextEdit::singleline(&mut self.path).hint_text("A .soma folder: ~/Souls/coder.soma").desired_width(ui.available_width() - 190.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Choose\u{2026}").on_hover_text("Pick the bundle's folder").clicked() { out.push(Action::Choose); }
                let label = if state.is_some() && self.path.trim() == self.loaded { "Verify Again" } else { "Open" };
                if ui.add_enabled(!self.busy() && !self.path.trim().is_empty(), egui::Button::new(label)).clicked() || enter { let path = self.path.clone(); self.load(&path); }
            });
            ui.add_space(4.0);
            if self.busy() {
                ui.horizontal(|ui| { ui.spinner(); ui.label(RichText::new("Checking every hash in the bundle\u{2026}").color(p.dim)); });
                return;
            }
            let Some(state) = &state else {
                ui.label(RichText::new("A bundle is a small spine model plus crafts (adapters that each teach one skill) and handbooks, with a history of epochs. Open one to see what it holds and to use its crafts in a chat.").color(p.dim));
                return;
            };
            let v = match state {
                Ok(v) => v,
                Err(e) => {
                    ui.label(RichText::new(format!("\u{2716}  This bundle didn't verify: {e}")).color(BAD));
                    ui.label(RichText::new("Vegavis won't use crafts from a bundle whose files don't match their hashes.").size(12.0).color(p.dim));
                    return;
                }
            };
            let b = &v.bundle;
            ui.horizontal(|ui| {
                ui.label(RichText::new(&b.name).size(16.0).strong().color(p.text));
                ui.label(RichText::new(format!("epoch {}", b.epoch)).color(p.dim));
                ui.label(RichText::new("\u{2714} verified").color(GOOD)).on_hover_text(format!("Every craft, handbook and receipt matches its hash.\nEpoch hash {}", b.epoch_hash));
                ui.add_space(6.0);
                let q = if b.spine.quantization.is_empty() { String::new() } else { format!("  \u{00B7}  {}", b.spine.quantization) };
                ui.label(RichText::new(format!("Spine {}{q}", b.spine.model_id)).size(12.5).color(p.dim)).on_hover_text(&b.spine.hash);
            });
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                for t in Tab::ALL {
                    let count = match t { Tab::Crafts => b.crafts.len(), Tab::History => v.epochs.len(), Tab::Routing | Tab::Evals | Tab::Learn => 0 };
                    let text = if count > 0 { format!("{}  {count}", t.label()) } else { t.label().to_string() };
                    if ui.add(egui::Button::selectable(self.tab == t, RichText::new(text).size(13.0))).clicked() { self.tab = t; }
                }
            });
            ui.separator();
            match self.tab {
                Tab::Crafts => crafts_tab(ui, p, v, &mut chat, &mut out),
                Tab::History => flip = self.history_tab(ui, p, v),
                Tab::Routing => self.routing_tab(ui, p, v, &mut chat, &mut out),
                Tab::Evals => evals_tab(ui, p, v),
                Tab::Learn => match self.learn.ui(ui, p) {
                    Some(crate::learn::Ask::File) => out.push(Action::LearnFile),
                    Some(crate::learn::Ask::Url(u)) => out.push(Action::LearnUrl(u)),
                    None => {}
                },
            }
            ui.add_space(4.0);
            ui.label(RichText::new("Crafts apply when the chat's server is Zebra and its model is this spine; other servers ignore them.").size(11.5).color(p.dim));
        });
        if self.state.is_none() { self.state = state; }
        if !open { self.open = false; self.confirm = None; }
        if let Some(f) = flip { self.flip(f); }
        if learned && !self.busy() && !self.loaded.is_empty() { let path = self.loaded.clone(); self.load(&path); }
        out
    }

    /// Epochs newest first, the chosen one against the live one, and the journal.
    fn history_tab(&mut self, ui: &mut egui::Ui, p: &Palette, v: &View) -> Option<Flip> {
        let b = &v.bundle;
        let mut flip = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Live: epoch {}", b.epoch)).strong().color(p.text));
            if !v.live_ok { ui.label(RichText::new("manifest hash doesn't match").color(BAD)); }
            if let Some(to) = v.rollback_target() {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.confirm == Some(Flip::Back) {
                        if ui.button("Cancel").clicked() { self.confirm = None; }
                        let r = ui.add(egui::Button::new(RichText::new(format!("Roll Back to Epoch {to}")).color(Color32::BLACK)).fill(WARN));
                        self.hot.push(("confirm", r.rect));
                        if r.clicked() { flip = Some(Flip::Back); self.confirm = None; }
                    } else {
                        let r = ui.button(format!("Roll Back to Epoch {to}\u{2026}")).on_hover_text("Go back to the epoch that was live before the last switch. It is checked in full first, the switch is logged, and nothing is deleted.");
                        self.hot.push(("rollback", r.rect));
                        if r.clicked() { self.confirm = Some(Flip::Back); }
                    }
                });
            }
        });
        if !self.note.is_empty() { ui.label(RichText::new(self.note.as_str()).size(12.0).color(BAD)); }
        ui.add_space(4.0);
        let sel = self.selected.filter(|n| v.summary(*n).is_some()).unwrap_or(b.epoch);
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(300.0);
                egui::ScrollArea::vertical().id_salt("soma-epochs").max_height(300.0).show(ui, |ui| {
                    for e in &v.epochs {
                        let tag = if e.n == b.epoch { ("live", GOOD) } else if !e.problem.is_empty() { ("broken", BAD) } else if b.previous_epoch == Some(e.n) { ("previous", WARN) } else { ("", p.dim) };
                        let r = egui::Frame::new().fill(if e.n == sel { p.accent.gamma_multiply(0.25) } else { ui.visuals().faint_bg_color }).corner_radius(6.0).inner_margin(egui::Margin::symmetric(8, 4)).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(format!("Epoch {}", e.n)).strong().color(p.text));
                                ui.label(RichText::new(tag.0).size(11.5).color(tag.1));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| { ui.label(RichText::new(e.created_at.get(..10).unwrap_or("")).size(11.5).color(p.dim)); });
                            });
                            ui.label(RichText::new(if e.problem.is_empty() { e.reason.as_str() } else { e.problem.as_str() }).size(12.0).color(if e.problem.is_empty() { p.dim } else { BAD }));
                        }).response.interact(egui::Sense::click());
                        if r.clicked() { self.selected = Some(e.n); }
                        ui.add_space(3.0);
                    }
                });
            });
            ui.add_space(12.0);
            ui.vertical(|ui| {
                let Some(e) = v.summary(sel) else { return };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("Epoch {}", e.n)).size(15.0).strong().color(p.text));
                    ui.label(RichText::new(e.created_at.replace('T', " ").trim_end_matches('Z')).size(12.0).color(p.dim));
                    ui.label(RichText::new(short_hash(&e.hash)).monospace().size(11.0).color(p.dim)).on_hover_text(&e.hash);
                });
                ui.label(RichText::new(&e.reason).size(13.0));
                if let Some(par) = e.parent { ui.label(RichText::new(format!("grew from epoch {par}{}", if e.chain_ok { "" } else { ", but the link is broken" })).size(11.5).color(if e.chain_ok { p.dim } else { BAD })); }
                if !e.problem.is_empty() { ui.label(RichText::new(&e.problem).size(12.0).color(BAD)); }
                ui.add_space(6.0);
                if e.n == b.epoch {
                    ui.label(RichText::new("This is the live epoch.").size(12.5).color(GOOD));
                    let crafts: Vec<String> = e.crafts.iter().map(|c| format!("{} {}", c.name, c.version)).collect();
                    ui.label(RichText::new(if crafts.is_empty() { "No crafts: the spine answers alone.".to_string() } else { format!("Crafts: {}", crafts.join(", ")) }).size(12.5));
                    for (k, x) in &e.scores { ui.label(RichText::new(format!("{}  {:.1}%", k.replace('_', " "), x * 100.0)).size(12.5)); }
                } else if let Some(live) = v.summary(b.epoch) {
                    ui.label(RichText::new(format!("Making it live changes, against epoch {}:", live.n)).size(12.5).strong());
                    let d = diff(live, e);
                    if d.added.is_empty() && d.removed.is_empty() && d.changed.is_empty() { ui.label(RichText::new("the same crafts").size(12.5).color(p.dim)); }
                    for c in &d.added { ui.label(RichText::new(format!("+ {c}")).size(12.5).color(GOOD)); }
                    for c in &d.removed { ui.label(RichText::new(format!("\u{2212} {c}")).size(12.5).color(BAD)); }
                    for c in &d.changed { ui.label(RichText::new(format!("~ {c}")).size(12.5).color(WARN)); }
                    ui.add_space(4.0);
                    for (k, a, z) in &d.scores {
                        ui.horizontal(|ui| {
                            let pc = |x: &Option<f64>| x.map(|x| format!("{:.1}%", x * 100.0)).unwrap_or_else(|| "\u{2013}".into());
                            ui.label(RichText::new(format!("{}  {} \u{2192} {}", k.replace('_', " "), pc(a), pc(z))).size(12.5));
                            if let (Some(a), Some(z)) = (a, z) { let dd = (z - a) * 100.0; ui.label(RichText::new(format!("{dd:+.1}")).size(12.5).color(if dd >= 0.0 { GOOD } else { BAD })); }
                        });
                    }
                    ui.add_space(8.0);
                    if self.confirm == Some(Flip::To(e.n)) {
                        ui.horizontal(|ui| {
                            let r = ui.add(egui::Button::new(RichText::new(format!("Make Epoch {} Live", e.n)).color(Color32::BLACK)).fill(WARN));
                            self.hot.push(("confirm", r.rect));
                            if r.clicked() { flip = Some(Flip::To(e.n)); self.confirm = None; }
                            if ui.button("Cancel").clicked() { self.confirm = None; }
                        });
                    } else {
                        let r = ui.add_enabled(e.chain_ok, egui::Button::new("Make Live\u{2026}")).on_hover_text("Switch the bundle to this epoch. It is checked in full first; you can always switch back.");
                        self.hot.push(("make-live", r.rect));
                        if r.clicked() { self.confirm = Some(Flip::To(e.n)); }
                    }
                }
            });
        });
        ui.separator();
        ui.label(RichText::new("Journal").strong());
        egui::ScrollArea::vertical().id_salt("soma-journal").max_height(120.0).show(ui, |ui| {
            egui::Grid::new("soma-journal-grid").striped(true).num_columns(4).spacing([14.0, 3.0]).show(ui, |ui| {
                for j in v.journal.iter().rev() {
                    let col = match j.action.as_str() { "rollback" => WARN, "promote" => GOOD, _ => p.dim };
                    ui.label(RichText::new(j.ts.replace('T', " ").trim_end_matches('Z')).size(11.5).color(p.dim));
                    ui.label(RichText::new(&j.action).size(12.0).color(col));
                    ui.label(RichText::new(match j.from { Some(f) => format!("epoch {f} \u{2192} {}", j.to), None => format!("epoch {}", j.to) }).size(12.0));
                    ui.label(RichText::new(&j.reason).size(12.0).color(p.dim));
                    ui.end_row();
                }
            });
        });
        flip
    }

    /// A prompt through the router, every craft's score, and the log's recent routing.
    fn routing_tab(&mut self, ui: &mut egui::Ui, p: &Palette, v: &View, chat: &mut Option<&mut Vec<CraftMount>>, out: &mut Vec<Action>) {
        let b = &v.bundle;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Try a prompt").strong()).on_hover_text("Which crafts the router would mount for it, and why");
            let r = ui.add(egui::TextEdit::singleline(&mut self.probe).hint_text("Fix this panic_handler in my no_std kernel").desired_width(ui.available_width() - 70.0));
            if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) || ui.button("Route").clicked() {
                self.picks = Some(route::route(&b.crafts, &self.probe, &[], route::MAX_ON_DEMAND));
            }
        });
        if let Some(list) = &self.picks {
            ui.add_space(4.0);
            if list.is_empty() { ui.label(RichText::new("No craft would be mounted: the spine answers alone.").size(12.0).color(p.dim)); }
            egui::Grid::new("soma-route-grid").striped(true).num_columns(5).spacing([14.0, 3.0]).show(ui, |ui| {
                for h in ["", "Craft", "Score", "Hits", "Outcome"] { ui.label(RichText::new(h).size(11.5).color(p.dim)); }
                ui.end_row();
                for x in explain(&b.crafts, list, &self.probe) {
                    ui.label(RichText::new(if x.picked { "\u{2714}" } else { "" }).color(GOOD));
                    ui.label(RichText::new(&x.name).size(12.5).strong().color(if x.picked { p.text } else { p.dim }));
                    ui.label(RichText::new(if x.score.is_infinite() { "always".into() } else { format!("{}", x.score) }).size(12.0));
                    ui.label(RichText::new(&x.hits).size(12.0).color(p.dim));
                    ui.label(RichText::new(&x.why).size(12.0).color(if x.picked { GOOD } else { p.dim }));
                    ui.end_row();
                }
            });
            if !list.is_empty() {
                if let Some(mounts) = chat.as_deref_mut() {
                    if ui.small_button("Use These in This Chat").on_hover_text("Replace this chat's crafts with the router's picks").clicked() {
                        *mounts = list.iter().map(|k| CraftMount { id: k.hash.clone(), scale: k.scale, name: k.name.clone() }).collect();
                        out.push(Action::CraftsChanged);
                    }
                }
            }
        } else {
            ui.label(RichText::new("The router mounts always-on crafts, then up to four on-demand crafts whose keywords (1 point) or domains (2 points) the prompt names, one per exclusive group.").size(12.0).color(p.dim));
        }
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Recent turns").strong());
            ui.label(RichText::new(format!("from the experience log, {} in all", v.turns.len())).size(11.5).color(p.dim));
        });
        if v.turns.is_empty() { ui.label(RichText::new("The log is empty: turns appear once chats run through Soma.").size(12.0).color(p.dim)); return; }
        egui::ScrollArea::vertical().id_salt("soma-turns").max_height(230.0).show(ui, |ui| {
            egui::Grid::new("soma-turns-grid").striped(true).num_columns(5).spacing([12.0, 3.0]).show(ui, |ui| {
                for t in v.turns.iter().rev().take(40) {
                    ui.label(RichText::new(t.ts.get(5..16).unwrap_or("").replace('T', " ")).size(11.5).color(p.dim));
                    ui.label(RichText::new(t.epoch.map(|e| format!("e{e}")).unwrap_or_default()).size(11.5).color(p.dim)).on_hover_text("The live epoch then");
                    let prompt: String = if t.prompt.chars().count() > 46 { format!("{}\u{2026}", t.prompt.chars().take(45).collect::<String>()) } else { t.prompt.clone() };
                    ui.label(RichText::new(prompt).size(12.0)).on_hover_text(&t.prompt);
                    let names: Vec<String> = t.crafts.iter().map(|h| v.name_of(h)).collect();
                    ui.label(RichText::new(if names.is_empty() { "spine only".into() } else { names.join(", ") }).size(12.0).color(if names.is_empty() { p.dim } else { p.text }));
                    let (m, c) = match t.passed { Some(true) => ("\u{2714}", GOOD), Some(false) => ("\u{2716}", BAD), None => ("", p.dim) };
                    ui.label(RichText::new(m).color(c));
                    ui.end_row();
                }
            });
        });
    }
}

/// The live epoch's crafts, their receipts and handbooks; tick one to use it in this chat.
fn crafts_tab(ui: &mut egui::Ui, p: &Palette, v: &View, chat: &mut Option<&mut Vec<CraftMount>>, out: &mut Vec<Action>) {
    let b = &v.bundle;
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("Crafts ({})", b.crafts.len())).strong());
        ui.label(RichText::new(if chat.is_some() { "Tick a craft to use it in this chat." } else { "Open a chat to use crafts in it." }).size(12.0).color(p.dim));
    });
    if b.crafts.is_empty() { ui.label(RichText::new("This epoch holds no crafts.").color(p.dim)); }
    egui::ScrollArea::vertical().id_salt("soma-crafts").max_height(420.0).show(ui, |ui| {
        for c in &b.crafts {
            egui::Frame::new().fill(ui.visuals().faint_bg_color).corner_radius(8.0).inner_margin(egui::Margin::symmetric(10, 6)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let mounted = chat.as_ref().and_then(|m| m.iter().position(|x| x.id == c.hash));
                    let mut on = mounted.is_some();
                    let r = ui.add_enabled(chat.is_some(), egui::Checkbox::new(&mut on, RichText::new(format!("{} {}", c.name, c.version)).strong().color(p.text)));
                    if r.changed() {
                        if let Some(list) = chat.as_deref_mut() {
                            if on { list.push(CraftMount { id: c.hash.clone(), scale: 1.0, name: c.name.clone() }); } else { list.retain(|x| x.id != c.hash); }
                            out.push(Action::CraftsChanged);
                        }
                    }
                    ui.label(RichText::new(&c.kind).size(11.5).color(p.dim));
                    if !c.mount.is_empty() { ui.label(RichText::new(c.mount.replace('_', " ")).size(11.5).color(p.dim)).on_hover_text("How the bundle mounts it by default"); }
                    ui.label(RichText::new(short_hash(&c.hash)).monospace().size(11.0).color(p.dim)).on_hover_text(&c.hash);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let (Some(i), Some(list)) = (mounted, chat.as_deref_mut()) {
                            if ui.add(egui::Slider::new(&mut list[i].scale, 0.0..=2.0).step_by(0.05).text("strength")).on_hover_text("How strongly Zebra applies it (1 = as trained)").changed() { out.push(Action::CraftsChanged); }
                        }
                    });
                });
                let desc = c.doc.get("description").and_then(Value::str).unwrap_or("");
                if !desc.is_empty() { ui.label(RichText::new(desc).size(12.5).color(p.text)); }
                if !(c.domains.is_empty() && c.keywords.is_empty()) { ui.horizontal_wrapped(|ui| {
                    for d in c.domains.iter().chain(&c.keywords) { chip(ui, d, p); }
                    if !c.exclusive_group.is_empty() { ui.label(RichText::new(format!("one per {}", c.exclusive_group)).size(11.0).color(p.dim)).on_hover_text("Only one craft of this group is mounted at a time"); }
                }); }
                for r in &c.receipts { receipt_line(ui, p, r, None); }
            });
            ui.add_space(4.0);
        }
    });
    if !b.handbooks.is_empty() {
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("Handbooks ({})", b.handbooks.len())).strong());
            for (name, dir) in &b.handbooks { chip(ui, name, p).on_hover_text(dir); }
        });
    }
}

/// One receipt: did it pass, on which suite, the primary metric's move, and who measured it.
fn receipt_line(ui: &mut egui::Ui, p: &Palette, r: &Receipt, gate: Option<&GateTerms>) {
    ui.horizontal(|ui| {
        let ok = r.verified.is_ok();
        let (mark, col, tip) = match (&r.verified, r.gate_passed) {
            (Err(e), _) => ("\u{2716}", BAD, format!("This receipt doesn't hold up: {e}")),
            (Ok(()), true) => ("\u{2714}", GOOD, "Passed the gate on its own numbers".to_string()),
            (Ok(()), false) => ("\u{2716}", WARN, "Did not pass the gate".to_string()),
        };
        ui.label(RichText::new(mark).color(col)).on_hover_text(tip);
        ui.label(RichText::new(r.suite.replace('@', " ")).size(12.0));
        let find = |l: &[(String, f64)]| l.iter().find(|(k, _)| *k == r.primary_metric).map(|(_, x)| *x);
        if let (true, Some(b0), Some(c0)) = (ok, find(&r.baseline), find(&r.candidate)) {
            let d = c0 - b0;
            ui.label(RichText::new(format!("{} {:.1}% \u{2192} {:.1}%", r.primary_metric.replace('_', " "), b0 * 100.0, c0 * 100.0)).size(12.0));
            ui.label(RichText::new(format!("{:+.1}", d * 100.0)).size(12.0).color(if d >= 0.0 { GOOD } else { BAD }));
        }
        let (lv, tip) = match r.level.as_str() {
            "self" => (WARN, "Measured by its author; nobody else has re-run it yet"),
            "" => (p.dim, ""),
            _ => (GOOD, "Re-run by someone other than the author"),
        };
        ui.label(RichText::new(if r.level.is_empty() { String::new() } else { format!("{}-verified", r.level.replace('_', " ")) }).size(11.5).color(lv)).on_hover_text(tip);
        if let Some(g) = gate {
            let by = if g.verifier.is_empty() { String::new() } else { format!("by {}", g.verifier) };
            let sb = if g.sandbox.is_empty() || g.sandbox == "none" { String::new() } else { format!(" in {}", g.sandbox) };
            ui.label(RichText::new(format!("{by}{sb}")).size(11.5).color(p.dim));
        }
    });
}

/// Epoch scores over time, every receipt with its gate, and the verifier's verdicts on real turns.
fn evals_tab(ui: &mut egui::Ui, p: &Palette, v: &View) {
    let b = &v.bundle;
    ui.label(RichText::new("Scores by epoch").strong()).on_hover_text("The scores each epoch recorded when it was promoted");
    score_chart(ui, p, v);
    ui.separator();
    ui.label(RichText::new("Receipts of the live crafts").strong());
    egui::ScrollArea::vertical().id_salt("soma-receipts").max_height(170.0).show(ui, |ui| {
        // Receipts that don't hold up or didn't pass come first.
        let mut list: Vec<(&Craft, &Receipt)> = b.crafts.iter().flat_map(|c| c.receipts.iter().map(move |r| (c, r))).collect();
        list.sort_by_key(|(_, r)| r.verified.is_ok() && r.gate_passed);
        for (c, r) in list {
            {
                let g = v.gates.iter().find(|g| g.path == r.path);
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(Vec2::new(110.0, 16.0), Layout::left_to_right(Align::Center), |ui| { ui.set_width(110.0); ui.add(egui::Label::new(RichText::new(&c.name).size(12.5).strong().color(p.text)).truncate()); });
                    receipt_line(ui, p, r, g);
                });
                if let Some(g) = g {
                    let others: Vec<String> = r.baseline.iter().filter(|(k, _)| *k != r.primary_metric).filter_map(|(k, x)| r.candidate.iter().find(|(m, _)| m == k).map(|(_, y)| format!("{} {:.1}% \u{2192} {:.1}%", k.replace('_', " "), x * 100.0, y * 100.0))).collect();
                    let terms = format!("gate: gain \u{2265} {:.1} points, others may drop \u{2264} {:.1}", g.min_delta * 100.0, g.max_regression * 100.0);
                    ui.horizontal(|ui| {
                        ui.add_space(118.0);
                        ui.label(RichText::new(terms).size(11.5).color(p.dim));
                        if !others.is_empty() { ui.label(RichText::new(others.join("  \u{00B7}  ")).size(11.5).color(p.dim)); }
                    });
                    for why in &g.reasons {
                        ui.horizontal(|ui| { ui.add_space(118.0); ui.label(RichText::new(why).size(11.5).color(WARN)); });
                    }
                }
            }
        }
    });
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Verified turns").strong());
        ui.label(RichText::new("what the verifier said about real chats, from the experience log").size(11.5).color(p.dim));
    });
    if v.turns.is_empty() { ui.label(RichText::new("No verdicts yet.").size(12.0).color(p.dim)); return; }
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_width(330.0);
            egui::Grid::new("soma-verdict-epochs").striped(true).num_columns(3).spacing([14.0, 3.0]).show(ui, |ui| {
                for h in ["Epoch", "Passed", ""] { ui.label(RichText::new(h).size(11.5).color(p.dim)); }
                ui.end_row();
                for (n, t) in by_epoch(&v.turns) {
                    ui.label(RichText::new(format!("Epoch {n}{}", if n == b.epoch { " (live)" } else { "" })).size(12.0));
                    tally_cells(ui, p, &t);
                    ui.end_row();
                }
            });
        });
        ui.vertical(|ui| {
            let always: Vec<&str> = b.crafts.iter().filter(|c| c.mount == "always").map(|c| c.hash.as_str()).collect();
            egui::Grid::new("soma-verdict-crafts").striped(true).num_columns(3).spacing([14.0, 3.0]).show(ui, |ui| {
                for h in ["Mounted", "Passed", ""] { ui.label(RichText::new(h).size(11.5).color(p.dim)); }
                ui.end_row();
                let mut rows = by_craft(&v.turns, &always);
                rows.sort_by_key(|(h, _)| (h.is_empty(), v.name_of(h)));
                for (h, t) in rows {
                    ui.label(RichText::new(if h.is_empty() { "no task craft".into() } else { v.name_of(&h) }).size(12.0));
                    tally_cells(ui, p, &t);
                    ui.end_row();
                }
            });
        });
    });
}

fn tally_cells(ui: &mut egui::Ui, p: &Palette, t: &Tally) {
    ui.label(RichText::new(format!("{} of {}", t.passed, t.judged)).size(12.0));
    match t.rate() {
        Some(x) => {
            let (r, painter) = ui.allocate_painter(Vec2::new(90.0, 12.0), egui::Sense::hover());
            let rect = r.rect;
            painter.rect_filled(rect, 3.0, p.code_bg);
            painter.rect_filled(egui::Rect::from_min_size(rect.min, Vec2::new(rect.width() * x as f32, rect.height())), 3.0, if x >= 0.5 { GOOD } else { WARN });
            r.on_hover_text(format!("{:.0}% passed", x * 100.0));
        }
        None => { ui.label(""); }
    }
}

/// Bars for each epoch's scores, oldest on the left; the live epoch is outlined.
fn score_chart(ui: &mut egui::Ui, p: &Palette, v: &View) {
    let mut epochs: Vec<&EpochSummary> = v.epochs.iter().filter(|e| e.problem.is_empty()).collect();
    epochs.reverse();
    let mut metrics: Vec<&str> = Vec::new();
    for e in &epochs { for (k, _) in &e.scores { if !metrics.contains(&k.as_str()) { metrics.push(k); } } }
    if metrics.is_empty() { ui.label(RichText::new("No epoch recorded scores.").size(12.0).color(p.dim)); return; }
    let colors = [Color32::from_rgb(0xF4, 0x72, 0x8C), Color32::from_rgb(0x8B, 0x9C, 0xB3), WARN, GOOD];
    ui.horizontal(|ui| {
        for (i, m) in metrics.iter().enumerate() {
            let (r, painter) = ui.allocate_painter(Vec2::new(10.0, 10.0), egui::Sense::hover());
            painter.rect_filled(r.rect, 2.0, colors[i % colors.len()]);
            ui.label(RichText::new(m.replace('_', " ")).size(11.5).color(p.dim));
            ui.add_space(8.0);
        }
    });
    let h = 110.0;
    let (resp, painter) = ui.allocate_painter(Vec2::new(ui.available_width().min(800.0), h + 18.0), egui::Sense::hover());
    let area = egui::Rect::from_min_size(resp.rect.min, Vec2::new(resp.rect.width(), h));
    let area = area.shrink2(Vec2::new(0.0, 6.0)).translate(Vec2::new(0.0, 6.0));
    for f in [0.0f32, 0.5, 1.0] {
        let y = area.bottom() - f * area.height();
        painter.line_segment([egui::pos2(area.left(), y), egui::pos2(area.right(), y)], egui::Stroke::new(1.0, p.rule));
        painter.text(egui::pos2(area.left() + 2.0, y - 1.0), egui::Align2::LEFT_BOTTOM, format!("{:.0}%", f * 100.0), egui::FontId::proportional(10.0), p.dim);
    }
    let slot = (area.width() - 36.0) / epochs.len() as f32;
    let bar = (slot * 0.7 / metrics.len() as f32).min(26.0);
    for (i, e) in epochs.iter().enumerate() {
        let x0 = area.left() + 36.0 + i as f32 * slot + (slot - bar * metrics.len() as f32) / 2.0;
        for (j, m) in metrics.iter().enumerate() {
            let Some(x) = e.scores.iter().find(|(k, _)| k == m).map(|(_, x)| *x as f32) else { continue };
            let r = egui::Rect::from_min_max(egui::pos2(x0 + j as f32 * bar, area.bottom() - x.clamp(0.0, 1.0) * area.height()), egui::pos2(x0 + (j as f32 + 1.0) * bar - 2.0, area.bottom()));
            painter.rect_filled(r, 2.0, colors[j % colors.len()]);
            painter.text(egui::pos2(r.center().x, r.top() - 1.0), egui::Align2::CENTER_BOTTOM, format!("{:.0}", x * 100.0), egui::FontId::proportional(9.5), p.dim);
        }
        let live = e.n == v.bundle.epoch;
        let label = if live { format!("epoch {} (live)", e.n) } else { format!("epoch {}", e.n) };
        painter.text(egui::pos2(area.left() + 36.0 + (i as f32 + 0.5) * slot, area.bottom() + 3.0), egui::Align2::CENTER_TOP, label, egui::FontId::proportional(11.0), if live { GOOD } else { p.dim });
        if live {
            let r = egui::Rect::from_min_max(egui::pos2(area.left() + 36.0 + i as f32 * slot + 2.0, area.top()), egui::pos2(area.left() + 36.0 + (i as f32 + 1.0) * slot - 2.0, area.bottom()));
            painter.rect_stroke(r, 4.0, egui::Stroke::new(1.0, GOOD.gamma_multiply(0.6)), egui::StrokeKind::Inside);
        }
    }
}

fn chip(ui: &mut egui::Ui, t: &str, p: &Palette) -> egui::Response {
    egui::Frame::new().fill(p.code_bg).corner_radius(6.0).inner_margin(egui::Margin::symmetric(6, 1)).show(ui, |ui| {
        ui.label(RichText::new(t).size(11.0).color(p.dim))
    }).inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn showcase() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/showcase.soma") }

    /// A copy of the sample bundle that is removed afterwards.
    struct Scratch(PathBuf);
    impl Scratch {
        fn new(name: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("vegavis-soma-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            crate::copy_dir(&showcase(), &dir);
            Scratch(dir)
        }
        fn path(&self) -> String { self.0.to_string_lossy().into_owned() }
        fn active_epoch(&self) -> u64 {
            let m = std::fs::read_to_string(self.0.join("manifest.toml")).unwrap();
            m.lines().find_map(|l| l.strip_prefix("active_epoch = ")).unwrap().trim().parse().unwrap()
        }
    }
    impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

    fn palette() -> Palette { Palette { text: Color32::WHITE, dim: Color32::GRAY, accent: Color32::RED, code_bg: Color32::BLACK, rule: Color32::GRAY } }

    /// Drives the Soma window the way a person does: frames of egui with the
    /// pointer events of a click on a button the window drew.
    struct Gui { ctx: egui::Context, t: f64 }
    impl Gui {
        fn new() -> Gui { Gui { ctx: sex_egui::new_context(), t: 0.0 } }
        fn frame(&mut self, s: &mut Soma, events: Vec<egui::Event>) {
            self.t += 0.05;
            let mut out = self.ctx.run_ui(sex_egui::raw_input(1280, 800, 1.0, 1.0, self.t, events), |ui| { s.ui(ui.ctx(), &palette(), None); });
            out.textures_delta.clear();
        }
        fn click(&mut self, s: &mut Soma, name: &str) {
            // The window grows to fit its contents over a few frames, moving its buttons:
            // wait until the button stays put.
            let mut last = None;
            for _ in 0..100 {
                self.frame(s, vec![]);
                let now = s.hot(name);
                if now.is_some() && now == last { break; }
                last = now;
            }
            let at = last.unwrap_or_else(|| panic!("the window drew no {name} button")).center();
            let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            self.frame(s, vec![egui::Event::PointerMoved(at)]);
            self.frame(s, vec![egui::Event::PointerMoved(at), button(true), button(false)]);
        }
        fn settle(&mut self, s: &mut Soma) {
            for _ in 0..400 {
                self.frame(s, vec![]);
                if !s.busy() { return; }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("the epoch switch never finished");
        }
    }

    fn live(s: &Soma) -> u64 { s.state.as_ref().unwrap().as_ref().unwrap().bundle.epoch }

    #[test]
    fn rolling_back_from_the_window_changes_the_live_epoch_on_disk() {
        let b = Scratch::new("gui-rollback");
        assert_eq!(b.active_epoch(), 3);
        let mut s = Soma { open: true, tab: Tab::History, ..Default::default() };
        s.load_now(&b.path());
        let mut g = Gui::new();
        g.click(&mut s, "rollback");
        assert_eq!(b.active_epoch(), 3, "the first click only asks for confirmation");
        g.click(&mut s, "confirm");
        g.settle(&mut s);
        assert_eq!(b.active_epoch(), 4, "{}", s.note);
        assert_eq!(live(&s), 4);
        let j = epoch::journal(&Dir::new(&b.0)).unwrap();
        let last = j.last().unwrap();
        assert_eq!((last.action.as_str(), last.from, last.to, last.reason.as_str()), ("rollback", Some(3), 4, "rolled back in Vegavis"));
        // And back again: the previous epoch is now 3.
        g.click(&mut s, "rollback");
        g.click(&mut s, "confirm");
        g.settle(&mut s);
        assert_eq!((b.active_epoch(), live(&s)), (3, 3));
    }

    #[test]
    fn make_live_on_a_chosen_epoch_from_the_window() {
        let b = Scratch::new("gui-make-live");
        let mut s = Soma { open: true, tab: Tab::History, selected: Some(1), ..Default::default() };
        s.load_now(&b.path());
        let mut g = Gui::new();
        g.click(&mut s, "make-live");
        g.click(&mut s, "confirm");
        g.settle(&mut s);
        assert_eq!((b.active_epoch(), live(&s)), (1, 1));
        let v = s.state.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(v.bundle.crafts.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["rust-nostd"]);
        assert_eq!(v.rollback_target(), Some(3));
    }

    #[test]
    fn a_broken_epoch_is_refused_and_the_bundle_stays_put() {
        let b = Scratch::new("gui-broken");
        // Epoch 4's craft no longer matches its hash: making it live must fail and change nothing.
        std::fs::write(b.0.join("crafts/html-forms.craft/adapters/adapters.safetensors"), [9u8; 64]).unwrap();
        let mut s = Soma { open: true, tab: Tab::History, ..Default::default() };
        s.load_now(&b.path());
        let mut g = Gui::new();
        g.click(&mut s, "rollback");
        g.click(&mut s, "confirm");
        g.settle(&mut s);
        assert_eq!(b.active_epoch(), 3);
        assert!(s.note.starts_with("Couldn't switch epochs"), "{}", s.note);
        assert_eq!(live(&s), 3);
    }

    #[test]
    fn the_showcase_reads_with_history_turns_and_gates() {
        let v = read(&showcase().to_string_lossy()).unwrap();
        assert_eq!((v.bundle.epoch, v.bundle.previous_epoch, v.live_ok), (3, Some(4), true));
        assert_eq!(v.epochs.iter().map(|e| e.n).collect::<Vec<_>>(), [4, 3, 2, 1, 0]);
        assert_eq!(v.journal.last().unwrap().action, "rollback");
        assert_eq!(v.turns.len(), 64);
        assert!(v.turns.iter().all(|t| t.passed.is_some()));
        assert_eq!(v.gates.len(), 6);
        // sexos-drivers gained nothing on the hidden suite: its receipt says so, and why.
        let failed: Vec<&GateTerms> = v.gates.iter().filter(|g| !g.reasons.is_empty()).collect();
        assert_eq!(failed.len(), 1);
        assert!(failed[0].path.contains("sexos-drivers") && failed[0].reasons[0].contains("gained +0.0000"), "{:?}", failed[0]);
        assert_eq!(v.name_of(&v.bundle.crafts[0].hash), v.bundle.crafts[0].name);
    }

    #[test]
    fn diffs_between_epochs() {
        let v = read(&showcase().to_string_lossy()).unwrap();
        let (e2, e4) = (v.summary(2).unwrap(), v.summary(4).unwrap());
        let d = diff(e2, e4);
        assert_eq!(d.added, ["html-forms 0.1.0", "sexos-drivers 0.1.0"]);
        assert!(d.removed.is_empty() && d.changed.is_empty());
        assert_eq!(d.scores[1], ("general_pass_rate".into(), Some(0.80), Some(0.74)));
        let back = diff(e4, e2);
        assert_eq!(back.removed, ["html-forms 0.1.0", "sexos-drivers 0.1.0"]);
    }

    #[test]
    fn routing_explains_every_craft() {
        let v = read(&showcase().to_string_lossy()).unwrap();
        let prompt = "Fix this no_std panic_handler in my sexos pci driver, then add mypy types to the python build script";
        let picks = route::route(&v.bundle.crafts, prompt, &[], route::MAX_ON_DEMAND);
        let x = explain(&v.bundle.crafts, &picks, prompt);
        let row = |n: &str| x.iter().find(|r| r.name == n).unwrap();
        assert!(row("concise").picked && row("concise").why == "always mounted");
        assert!(row("python-typing").picked && row("sexos-drivers").picked);
        assert!(!row("rust-nostd").picked);
        assert_eq!(row("rust-nostd").why, "python-typing won the lang group");
        let none = explain(&v.bundle.crafts, &route::route(&v.bundle.crafts, "hello", &[], 4), "hello");
        assert_eq!(none.iter().filter(|r| !r.picked).map(|r| r.why.as_str()).collect::<Vec<_>>(), ["no keyword or domain in the prompt"; 3]);
    }

    #[test]
    fn verdicts_add_up() {
        let v = read(&showcase().to_string_lossy()).unwrap();
        let e = by_epoch(&v.turns);
        assert_eq!(e.iter().map(|(n, _)| *n).collect::<Vec<_>>(), [1, 2, 3, 4]);
        assert_eq!(e.iter().map(|(_, t)| t.turns).sum::<usize>(), 64);
        let always: Vec<&str> = v.bundle.crafts.iter().filter(|c| c.mount == "always").map(|c| c.hash.as_str()).collect();
        let c = by_craft(&v.turns, &always);
        let bare = c.iter().find(|(h, _)| h.is_empty()).unwrap().1;
        let named: usize = v.turns.iter().filter(|t| t.crafts.iter().any(|h| !always.contains(&h.as_str()))).count();
        assert_eq!(bare.turns + named, 64);
        assert_eq!(Tally { turns: 2, judged: 2, passed: 1 }.rate(), Some(0.5));
        assert_eq!(Tally::default().rate(), None);
    }

    #[test]
    fn every_symbol_the_window_draws_is_in_the_fonts() {
        let ctx = sex_egui::new_context();
        ctx.run_ui(sex_egui::raw_input(64, 64, 1.0, 1.0, 0.0, vec![]), |_| {}).textures_delta.clear();
        let src = include_str!("soma.rs");
        let mut chars: Vec<char> = Vec::new();
        // Escapes like \u{2714} in this file, and literal non-ASCII characters.
        for part in src.split("\\u{").skip(1) {
            if let Some(c) = part.split('}').next().and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32) { if c != '\u{0}' { chars.push(c); } }
        }
        chars.extend(src.chars().filter(|c| !c.is_ascii()));
        chars.sort();
        chars.dedup();
        assert!(chars.len() >= 8, "{chars:?}");
        let missing: Vec<char> = ctx.fonts_mut(|f| chars.iter().copied().filter(|c| !f.has_glyph(&egui::FontId::proportional(12.0), *c)).collect());
        assert!(missing.is_empty(), "no glyph for {missing:?}");
        assert!(!ctx.fonts_mut(|f| f.has_glyph(&egui::FontId::proportional(12.0), char::from_u32(0xE000).unwrap())), "the check can fail");
    }

    #[test]
    fn tabs_parse() {
        assert_eq!(Tab::parse("history"), Some(Tab::History));
        assert_eq!(Tab::parse("Evals"), Some(Tab::Evals));
        assert_eq!(Tab::parse("nope"), None);
    }

    #[test]
    fn hashes_shorten() {
        assert_eq!(short_hash("blake3:65afb293a177fb0e366a4c9e8b3394a7"), "65afb293\u{2026}");
        assert_eq!(short_hash("x"), "x");
    }

    #[test]
    fn a_missing_bundle_says_why() {
        let e = read("/nonexistent/x.soma").err().unwrap();
        assert!(e.contains("manifest.toml"), "{e}");
    }
}
