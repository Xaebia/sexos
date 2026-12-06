// SPDX-License-Identifier: GPL-3.0-only
//! MOSSlanding Noir Glass UI state and all 3 tabs (Voice Cloning, Voice Library, Models & Settings).

use std::path::Path;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Color32, ComboBox, CornerRadius, DragValue, FontId, Frame, Layout, Margin,
    Rect, RichText, ScrollArea, Sense, Slider, Stroke, StrokeKind, TextEdit, Ui, pos2, vec2,
};

use crate::api::WorkerHandle;
use crate::audio::AudioPlayer;
use crate::theme::{
    self, ACCENT, ACCENT_HOVER, BG_CARD, BG_ELEVATED, BG_HOVER, BG_WELL, BG_WINDOW, BORDER,
    BORDER_SUBTLE, GREEN, RED, TEAL, TEXT_MUTED, TEXT_PRIMARY, YELLOW,
};
use crate::types::{
    GeneratedAudio, LANGUAGES, ModelInfo, ServerStatus, SynthesisMode, SynthesizeParams, Tab,
    VoiceSample, WorkerCommand, WorkerEvent,
};
use crate::waveform;

pub const DEFAULT_ENDPOINT: &str = "http://10.0.2.2:8765";

pub struct MossApp {
    worker: Option<WorkerHandle>,
    pub audio: AudioPlayer,
    themed: bool,
    pub tab: Tab,

    endpoint_input: String,
    token_input: String,

    pub status: ServerStatus,
    pub models: Vec<ModelInfo>,
    pub voices: Vec<VoiceSample>,

    pub params: SynthesizeParams,
    lock_duration: bool,
    duration_tokens_val: u32,
    seed_input: String,

    pub generated: Option<GeneratedAudio>,
    pub generating: bool,
    active_job_id: Option<String>,
    job_counter: u64,

    custom_model_input: String,
    upload_path_input: String,
    upload_name_input: String,
    local_audio_files: Vec<String>,

    toast: Option<(String, Instant)>,
    last_poll: Instant,
    last_frame: Instant,
}

impl MossApp {
    /// Creates a live MOSSlanding app connected to `endpoint`.
    pub fn new(endpoint: String, token: Option<String>) -> Self {
        let ep = if endpoint.trim().is_empty() {
            DEFAULT_ENDPOINT.to_owned()
        } else {
            endpoint
        };
        let worker = WorkerHandle::spawn(ep.clone(), token.clone());
        worker.send(WorkerCommand::RefreshAll);

        let now = Instant::now();
        let mut app = Self {
            worker: Some(worker),
            audio: AudioPlayer::new(),
            themed: false,
            tab: Tab::Tts,
            endpoint_input: ep,
            token_input: token.unwrap_or_default(),
            status: ServerStatus {
                status: "idle".into(),
                message: "Connecting to MOSSlanding worker…".into(),
                ..Default::default()
            },
            models: Vec::new(),
            voices: Vec::new(),
            params: SynthesizeParams::default(),
            lock_duration: false,
            duration_tokens_val: 256,
            seed_input: String::new(),
            generated: None,
            generating: false,
            active_job_id: None,
            job_counter: 0,
            custom_model_input: String::new(),
            upload_path_input: String::new(),
            upload_name_input: String::new(),
            local_audio_files: Vec::new(),
            toast: None,
            last_poll: now,
            last_frame: now,
        };
        app.scan_local_audio_files();
        app
    }

    /// Creates a deterministic offline preview instance populated with realistic sample data
    /// for host screenshots and unit tests.
    pub fn demo_preview() -> Self {
        let now = Instant::now();
        let peaks: Vec<f32> = (0..96)
            .map(|i| {
                let t = i as f32 / 96.0;
                let env = (t * std::f32::consts::PI).sin().powf(0.55);
                let mod1 = (i as f32 * 0.42).sin().abs();
                let mod2 = (i as f32 * 1.15 + 0.7).cos().abs();
                (0.14 + env * (0.55 * mod1 + 0.35 * mod2)).clamp(0.08, 0.98)
            })
            .collect();

        let sample_audio = GeneratedAudio {
            wav_bytes: Vec::new(),
            sample_rate: 24_000,
            channels: 1,
            duration_secs: 6.4,
            peaks,
            mono_samples: Vec::new(),
            prompt: "Welcome to MOSSlanding on SexOS. [pause 0.8s] Native Noir Glass voice synthesis, powered by MOSS-TTS.".into(),
            suggested_filename: "moss_take_01.wav".into(),
        };

        let mut audio = AudioPlayer::new();
        audio.duration_secs = sample_audio.duration_secs;
        audio.position_secs = 2.4;

        let mut params = SynthesizeParams::default();
        params.text = sample_audio.prompt.clone();
        params.mode = SynthesisMode::Clone;
        params.voice = Some("narrator_studio.wav".into());
        params.language = "English".into();

        Self {
            worker: None,
            audio,
            themed: false,
            tab: Tab::Tts,
            endpoint_input: DEFAULT_ENDPOINT.into(),
            token_input: String::new(),
            status: ServerStatus {
                status: "ready".into(),
                progress: 100,
                message: "MOSS-TTS-v1.5 ready on Apple Silicon (MPS)".into(),
                model_id: "OpenMOSS-Team/MOSS-TTS-v1.5".into(),
                device: "MPS (Metal)".into(),
                chip: "Apple M5 Max".into(),
                models_dir: "~/Library/Application Support/MOSSlanding/models".into(),
                error: None,
            },
            models: default_catalogue_models(true),
            voices: vec![
                VoiceSample {
                    name: "Narrator Studio".into(),
                    filename: "narrator_studio.wav".into(),
                    size: 482_304,
                },
                VoiceSample {
                    name: "Warm Alto".into(),
                    filename: "warm_alto.wav".into(),
                    size: 318_912,
                },
                VoiceSample {
                    name: "Crisp Broadcast".into(),
                    filename: "crisp_broadcast.flac".into(),
                    size: 612_400,
                },
            ],
            params,
            lock_duration: false,
            duration_tokens_val: 256,
            seed_input: "42".into(),
            generated: Some(sample_audio),
            generating: false,
            active_job_id: None,
            job_counter: 1,
            custom_model_input: "OpenMOSS-Team/MOSS-VoiceGenerator".into(),
            upload_path_input: "/data/reference_voice.wav".into(),
            upload_name_input: "My Studio Voice".into(),
            local_audio_files: vec![
                "/data/reference_voice.wav".into(),
                "/data/podcast_clip.flac".into(),
                "./sample_take.wav".into(),
            ],
            toast: None,
            last_poll: now,
            last_frame: now,
        }
    }

    pub fn set_tab(&mut self, tab: Tab) {
        self.tab = tab;
    }

    fn send_cmd(&self, cmd: WorkerCommand) {
        if let Some(w) = &self.worker {
            w.send(cmd);
        }
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn poll_worker(&mut self) {
        let mut events = Vec::new();
        if let Some(w) = &self.worker {
            while let Some(ev) = w.try_recv() {
                events.push(ev);
            }
        }
        for ev in events {
            match ev {
                WorkerEvent::Status(Ok(st)) => {
                    self.status = st;
                }
                WorkerEvent::Status(Err(err)) => {
                    self.status.status = "offline".into();
                    self.status.message = format!("Worker unreachable: {err}");
                    self.status.error = Some(err);
                }
                WorkerEvent::Models(Ok(list)) => {
                    self.models = list;
                }
                WorkerEvent::Models(Err(err)) => {
                    self.show_toast(format!("Models fetch failed: {err}"));
                }
                WorkerEvent::Voices(Ok(list)) => {
                    self.voices = list;
                }
                WorkerEvent::Voices(Err(err)) => {
                    self.show_toast(format!("Voices fetch failed: {err}"));
                }
                WorkerEvent::Synthesized(Ok(gen)) => {
                    self.generating = false;
                    self.active_job_id = None;
                    self.audio.load(&gen);
                    let dur = gen.duration_secs;
                    self.generated = Some(gen);
                    self.show_toast(format!("Synthesized {dur:.1}s audio"));
                }
                WorkerEvent::Synthesized(Err(err)) => {
                    self.generating = false;
                    self.active_job_id = None;
                    self.show_toast(format!("Synthesis failed: {err}"));
                }
                WorkerEvent::Notice(msg) => {
                    self.show_toast(msg);
                }
                WorkerEvent::Error(err) => {
                    self.show_toast(format!("Error: {err}"));
                }
            }
        }

        if self.worker.is_some() {
            let poll_interval = match self.status.status.as_str() {
                "loading" | "generating" | "idle" => Duration::from_secs(2),
                _ => Duration::from_secs(5),
            };
            if self.last_poll.elapsed() >= poll_interval {
                self.last_poll = Instant::now();
                self.send_cmd(WorkerCommand::PollStatus);
            }
        }
    }

    fn scan_local_audio_files(&mut self) {
        let mut found = Vec::new();
        for dir in [".", "/data", "/data/mosslanding"] {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() {
                        let is_audio = path
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| {
                                matches!(
                                    e.to_ascii_lowercase().as_str(),
                                    "wav" | "mp3" | "m4a" | "flac" | "ogg"
                                )
                            })
                            .unwrap_or(false);
                        if is_audio {
                            found.push(path.to_string_lossy().into_owned());
                        }
                    }
                }
            }
        }
        found.sort();
        found.dedup();
        found.truncate(24);
        self.local_audio_files = found;
    }

    /// Main frame entry point called by `sex_egui::run_ui` or host tests.
    pub fn ui(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let theme_key = egui::Id::NULL.with("moss_themed");
        if !ctx.data(|d| d.get_temp::<bool>(theme_key).unwrap_or(false)) {
            theme::apply_theme(&ctx);
            ctx.data_mut(|d| d.insert_temp(theme_key, true));
            self.themed = true;
        }

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0, 0.1);
        self.last_frame = now;
        self.audio.tick(dt);
        self.poll_worker();

        if let Some((_, at)) = &self.toast {
            if at.elapsed() >= Duration::from_secs(3) {
                self.toast = None;
            }
        }

        if self.audio.is_playing
            || self.generating
            || self.status.status == "loading"
            || self.toast.is_some()
        {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else if self.worker.is_some() {
            ctx.request_repaint_after(Duration::from_millis(500));
        }

        // Fill window background
        let full_rect = ui.max_rect();
        ui.painter().rect_filled(full_rect, 0.0, BG_WINDOW);

        ui.spacing_mut().item_spacing = vec2(8.0, 0.0);
        self.draw_header(ui);
        self.draw_tabs(ui);

        // Scrollable body
        Frame::new()
            .fill(BG_WINDOW)
            .inner_margin(Margin::symmetric(16, 14))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("moss_main_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing = vec2(8.0, 12.0);
                        match self.tab {
                            Tab::Tts => self.draw_tts_tab(ui),
                            Tab::Voices => self.draw_voices_tab(ui),
                            Tab::Settings => self.draw_settings_tab(ui),
                        }
                        ui.add_space(28.0);
                    });
            });

        self.draw_toast(ui, full_rect);
    }

    // ── Header ───────────────────────────────────────────────────────────────

    fn draw_header(&mut self, ui: &mut Ui) {
        Frame::new()
            .fill(BG_CARD)
            .inner_margin(Margin::symmetric(16, 11))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    // Acoustic emblem badge
                    let (emblem_rect, _) =
                        ui.allocate_exact_size(vec2(28.0, 28.0), Sense::hover());
                    let p = ui.painter_at(emblem_rect);
                    p.rect(
                        emblem_rect,
                        CornerRadius::same(7),
                        Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 36),
                        Stroke::new(1.0, ACCENT.gamma_multiply(0.7)),
                        StrokeKind::Inside,
                    );
                    let cx = emblem_rect.center().x;
                    let cy = emblem_rect.center().y;
                    let bars = [(-7.0, 4.5, ACCENT), (-2.3, 8.5, ACCENT_HOVER), (2.3, 6.5, TEAL), (7.0, 3.8, TEAL)];
                    for (dx, h, col) in bars {
                        p.line_segment(
                            [pos2(cx + dx, cy - h), pos2(cx + dx, cy + h)],
                            Stroke::new(2.2, col),
                        );
                    }

                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("MOSSlanding")
                                .font(theme::semibold(15.0))
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("SexOS Noir Voice Studio")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // Live color-coded status badge
                        let (label, bg, fg) = self.status_badge_style();
                        theme::status_pill(ui, &label, bg, fg);

                        // Chip / device pill
                        let hw = match (
                            self.status.chip.trim().is_empty(),
                            self.status.device.trim().is_empty(),
                        ) {
                            (false, false) => {
                                format!("{} · {}", self.status.chip, self.status.device)
                            }
                            (false, true) => self.status.chip.clone(),
                            (true, false) => self.status.device.clone(),
                            (true, true) => "Remote Worker".into(),
                        };
                        theme::outlined_pill(ui, &hw, TEXT_MUTED);
                    });
                });
            });

        let r = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [pos2(r.left(), r.top()), pos2(r.right(), r.top())],
            Stroke::new(1.0, BORDER),
        );
    }

    fn status_badge_style(&self) -> (String, Color32, Color32) {
        if self.generating || self.status.status == "generating" {
            return (
                "Generating…".into(),
                Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 44),
                ACCENT_HOVER,
            );
        }
        match self.status.status.as_str() {
            "ready" => (
                "Ready".into(),
                Color32::from_rgba_unmultiplied(GREEN.r(), GREEN.g(), GREEN.b(), 42),
                GREEN,
            ),
            "loading" => (
                format!("Loading {}%", self.status.progress),
                Color32::from_rgba_unmultiplied(YELLOW.r(), YELLOW.g(), YELLOW.b(), 38),
                YELLOW,
            ),
            "offline" => (
                "Offline".into(),
                Color32::from_rgba_unmultiplied(RED.r(), RED.g(), RED.b(), 40),
                RED,
            ),
            "error" => (
                "Error".into(),
                Color32::from_rgba_unmultiplied(RED.r(), RED.g(), RED.b(), 40),
                RED,
            ),
            _ => ("Idle".into(), BG_ELEVATED, TEXT_MUTED),
        }
    }

    // ── Segmented Tab Bar ────────────────────────────────────────────────────

    fn draw_tabs(&mut self, ui: &mut Ui) {
        Frame::new()
            .fill(BG_CARD)
            .inner_margin(Margin::symmetric(14, 0))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let tabs = [
                        (Tab::Tts, "Voice Cloning"),
                        (Tab::Voices, "Voice Library"),
                        (Tab::Settings, "Models & Settings"),
                    ];
                    for (tab, label) in tabs {
                        let active = self.tab == tab;
                        let (rect, resp) =
                            ui.allocate_exact_size(vec2(138.0, 36.0), Sense::click());
                        let fg = if active {
                            ACCENT_HOVER
                        } else if resp.hovered() {
                            TEXT_PRIMARY
                        } else {
                            TEXT_MUTED
                        };
                        ui.painter().text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            label,
                            theme::semibold(12.5),
                            fg,
                        );
                        if active {
                            let bar = Rect::from_min_max(
                                pos2(rect.left() + 8.0, rect.bottom() - 2.5),
                                pos2(rect.right() - 8.0, rect.bottom()),
                            );
                            ui.painter().rect_filled(bar, CornerRadius::same(2), ACCENT);
                        }
                        if resp.clicked() {
                            self.tab = tab;
                            if tab == Tab::Settings {
                                self.send_cmd(WorkerCommand::RefreshAll);
                            }
                        }
                    }
                });
            });

        let r = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [pos2(r.left(), r.top()), pos2(r.right(), r.top())],
            Stroke::new(1.0, BORDER),
        );
    }

    // ── Tab 1: Voice Cloning ─────────────────────────────────────────────────

    fn draw_tts_tab(&mut self, ui: &mut Ui) {
        // 1. Mode Card
        theme::noir_card(ui, Some("Mode"), |ui| {
            let btn_w = ((ui.available_width() - 12.0) / 3.0).max(80.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for mode in [
                    SynthesisMode::Direct,
                    SynthesisMode::Clone,
                    SynthesisMode::Continue,
                ] {
                    if theme::segment_button(
                        ui,
                        mode.label(),
                        self.params.mode == mode,
                        ACCENT,
                        btn_w,
                    )
                    .clicked()
                    {
                        self.params.mode = mode;
                    }
                }
            });

            ui.label(
                RichText::new(self.params.mode.hint())
                    .size(11.5)
                    .color(TEXT_MUTED),
            );

            if let Some(voice_file) = self.params.voice.clone() {
                let display_name = self
                    .voices
                    .iter()
                    .find(|v| v.filename == voice_file || v.name == voice_file)
                    .map(|v| v.name.clone())
                    .unwrap_or(voice_file);

                Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(
                        ACCENT.r(),
                        ACCENT.g(),
                        ACCENT.b(),
                        24,
                    ))
                    .stroke(Stroke::new(
                        1.0,
                        Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 85),
                    ))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Active Voice:")
                                    .size(11.5)
                                    .color(ACCENT_HOVER),
                            );
                            ui.label(
                                RichText::new(&display_name)
                                    .font(theme::semibold(12.5))
                                    .color(TEXT_PRIMARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::secondary_button(ui, "Clear", true).clicked() {
                                    self.params.voice = None;
                                    self.show_toast("Cleared reference voice");
                                }
                            });
                        });
                    });
            }
        });

        // 2. Text to Speak Card
        theme::noir_card(ui, Some("Text to Speak"), |ui| {
            let edit = TextEdit::multiline(&mut self.params.text)
                .desired_width(f32::INFINITY)
                .desired_rows(4)
                .hint_text("Type or paste text… Supports [pause 1.5s] tags.")
                .margin(Margin::symmetric(10, 8));
            ui.add(edit);

            ui.horizontal(|ui| {
                ui.label(RichText::new("Language").size(12.0).color(TEXT_MUTED));
                let current_lang_label = LANGUAGES
                    .iter()
                    .find(|(val, _)| *val == self.params.language)
                    .map(|(_, lbl)| *lbl)
                    .unwrap_or("Auto-detect");

                ComboBox::from_id_salt("moss_language_select")
                    .selected_text(current_lang_label)
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for (val, lbl) in LANGUAGES {
                            if ui
                                .selectable_label(self.params.language == *val, *lbl)
                                .clicked()
                            {
                                self.params.language = (*val).to_owned();
                            }
                        }
                    });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let count = self.params.text.chars().count();
                    ui.label(
                        RichText::new(format!("{count} characters"))
                            .size(11.0)
                            .color(TEXT_MUTED),
                    );
                });
            });
        });

        // 3. Quality & Duration Card
        theme::noir_card(ui, Some("Quality & Duration"), |ui| {
            let q_w = ((ui.available_width() - 18.0) / 4.0).max(60.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let opts = [(4u8, "4x"), (8, "8x"), (16, "16x"), (32, "32x *")];
                for (q, label) in opts {
                    if theme::segment_button(ui, label, self.params.quality == q, TEAL, q_w)
                        .clicked()
                    {
                        self.params.quality = q;
                    }
                }
            });

            ui.label(
                RichText::new(
                    "32x uses all 32 RVQ codebook layers — highest fidelity with full acoustic detail.",
                )
                .size(11.0)
                .color(TEXT_MUTED),
            );

            ui.horizontal(|ui| {
                ui.label(RichText::new("Max tokens").size(12.0).color(TEXT_MUTED));
                ui.add(
                    DragValue::new(&mut self.params.max_new_tokens)
                        .range(256..=8192)
                        .speed(16.0),
                );
                ui.label(
                    RichText::new("≈ speech length")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );

                ui.add_space(16.0);
                ui.checkbox(&mut self.lock_duration, "Lock duration to");
                ui.add_enabled(
                    self.lock_duration,
                    DragValue::new(&mut self.duration_tokens_val)
                        .range(1..=8192)
                        .speed(8.0),
                );
                ui.label(RichText::new("tokens").size(11.0).color(TEXT_MUTED));
            });
        });

        // 4. Generation Parameters Card
        theme::noir_card(ui, Some("Generation Parameters"), |ui| {
            ui.columns(2, |cols| {
                draw_param_slider(
                    &mut cols[0],
                    "Temperature",
                    &mut self.params.temperature,
                    0.10..=3.00,
                    |v| format!("{v:.2}"),
                );
                draw_param_slider(
                    &mut cols[1],
                    "Top-P",
                    &mut self.params.top_p,
                    0.10..=1.00,
                    |v| format!("{v:.2}"),
                );
            });

            ui.columns(2, |cols| {
                let mut top_k_f = self.params.top_k as f32;
                draw_param_slider(&mut cols[0], "Top-K", &mut top_k_f, 1.0..=200.0, |v| {
                    format!("{}", v.round() as u32)
                });
                self.params.top_k = top_k_f.round().clamp(1.0, 200.0) as u32;

                draw_param_slider(
                    &mut cols[1],
                    "Rep. Penalty",
                    &mut self.params.repetition_penalty,
                    0.80..=2.00,
                    |v| format!("{v:.2}"),
                );
            });

            ui.horizontal(|ui| {
                ui.label(RichText::new("Seed").size(12.0).color(TEXT_MUTED));
                ui.add(
                    TextEdit::singleline(&mut self.seed_input)
                        .desired_width(110.0)
                        .hint_text("Random"),
                );

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::secondary_button(ui, "Reset defaults", true).clicked() {
                        let def = SynthesizeParams::default();
                        self.params.temperature = def.temperature;
                        self.params.top_p = def.top_p;
                        self.params.top_k = def.top_k;
                        self.params.repetition_penalty = def.repetition_penalty;
                        self.params.max_new_tokens = def.max_new_tokens;
                        self.params.quality = def.quality;
                        self.lock_duration = false;
                        self.seed_input.clear();
                        self.show_toast("Parameters reset to defaults");
                    }
                });
            });
        });

        // 5. Output & Transport Card
        theme::noir_card(ui, Some("Output & Transport"), |ui| {
            // Progress bar when loading or generating
            if self.generating || self.status.status == "loading" {
                let frac = if self.status.status == "loading" {
                    (self.status.progress as f32 / 100.0).clamp(0.05, 1.0)
                } else {
                    0.65
                };
                let bar_w = ui.available_width();
                let (rect, _) = ui.allocate_exact_size(vec2(bar_w, 6.0), Sense::hover());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, CornerRadius::same(3), BG_ELEVATED);
                let fill_rect = Rect::from_min_size(rect.min, vec2(rect.width() * frac, rect.height()));
                let col = if self.status.status == "loading" {
                    YELLOW
                } else {
                    ACCENT
                };
                p.rect_filled(fill_rect, CornerRadius::same(3), col);

                let msg = if self.generating {
                    "Synthesizing speech…".to_owned()
                } else if !self.status.message.is_empty() {
                    self.status.message.clone()
                } else {
                    format!("Loading model ({}%)…", self.status.progress)
                };
                ui.label(RichText::new(msg).size(11.5).color(TEXT_MUTED));
            }

            // Interactive waveform when audio is generated
            if let Some(gen) = &self.generated {
                let play_frac = self.audio.progress_fraction();
                let pos = self.audio.position_secs;
                let dur = if self.audio.duration_secs > 0.0 {
                    self.audio.duration_secs
                } else {
                    gen.duration_secs
                };
                if let Some(seek) = waveform::waveform_widget(ui, &gen.peaks, play_frac, pos, dur) {
                    self.audio.seek_fraction(seek);
                }
            }

            // Model status dot bar
            Frame::new()
                .fill(BG_ELEVATED)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let dot_color = match self.status.status.as_str() {
                            "ready" => GREEN,
                            "loading" => YELLOW,
                            "generating" => ACCENT,
                            "offline" | "error" => RED,
                            _ => TEXT_MUTED,
                        };
                        let (dot_r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                        ui.painter().circle_filled(dot_r.center(), 4.0, dot_color);

                        let msg = if !self.status.message.is_empty() {
                            self.status.message.as_str()
                        } else if !self.status.model_id.is_empty() {
                            self.status.model_id.as_str()
                        } else {
                            "Waiting for MOSSlanding worker…"
                        };
                        ui.label(RichText::new(msg).size(12.0).color(TEXT_MUTED));
                    });
                });

            // Action row
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                if self.generating {
                    if theme::danger_button(ui, "Cancel", true).clicked() {
                        if let Some(job_id) = self.active_job_id.take() {
                            self.send_cmd(WorkerCommand::CancelJob { job_id });
                        }
                        self.generating = false;
                        self.show_toast("Synthesis cancelled");
                    }
                } else {
                    let can_speak = !self.params.text.trim().is_empty();
                    if theme::primary_button(ui, "Speak", can_speak).clicked() {
                        self.trigger_synthesize();
                    }
                }

                if let Some(gen) = self.generated.clone() {
                    let play_label = if self.audio.is_playing {
                        "Pause"
                    } else {
                        "Play"
                    };
                    if theme::green_button(ui, play_label, true).clicked() {
                        self.audio.toggle_play();
                    }
                    if theme::secondary_button(ui, "Save", true).clicked() {
                        self.save_audio(&gen);
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{:.1}s · {} Hz",
                                gen.duration_secs, gen.sample_rate
                            ))
                            .font(FontId::monospace(11.0))
                            .color(TEXT_MUTED),
                        );
                    });
                }
            });
        });
    }

    fn trigger_synthesize(&mut self) {
        if self.params.text.trim().is_empty() {
            self.show_toast("Enter text to synthesize first");
            return;
        }
        self.audio.stop();
        self.job_counter += 1;
        let job_id = format!("sexos-job-{}", self.job_counter);
        let mut req = self.params.clone();
        req.duration_tokens = if self.lock_duration {
            Some(self.duration_tokens_val)
        } else {
            None
        };
        req.seed = self.seed_input.trim().parse::<u64>().ok();
        req.job_id = job_id.clone();

        self.generating = true;
        self.active_job_id = Some(job_id);
        self.send_cmd(WorkerCommand::Synthesize(req));
    }

    fn save_audio(&mut self, gen: &GeneratedAudio) {
        let base_dir = if std::fs::create_dir_all("/data/mosslanding").is_ok() {
            "/data/mosslanding"
        } else {
            "."
        };
        let stem = Path::new(&gen.suggested_filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("take");
        let wav_path = format!("{base_dir}/{stem}.wav");
        let txt_path = format!("{base_dir}/{stem}.txt");

        match std::fs::write(&wav_path, &gen.wav_bytes) {
            Ok(()) => {
                let _ = std::fs::write(&txt_path, &gen.prompt);
                self.show_toast(format!("Saved {wav_path} + {stem}.txt"));
            }
            Err(err) => {
                self.show_toast(format!("Save failed: {err}"));
            }
        }
    }

    // ── Tab 2: Voice Library ─────────────────────────────────────────────────

    fn draw_voices_tab(&mut self, ui: &mut Ui) {
        // 1. Add Voice Sample Card
        theme::noir_card(ui, Some("Add Voice Sample"), |ui| {
            Frame::new()
                .fill(BG_WELL)
                .stroke(Stroke::new(
                    1.2,
                    Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 100),
                ))
                .corner_radius(CornerRadius::same(9))
                .inner_margin(Margin::symmetric(14, 12))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(
                        RichText::new("Import a Reference Voice Sample")
                            .font(theme::semibold(13.0))
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("WAV, MP3, M4A, FLAC, OGG — 5–30 seconds of clean speech works best.")
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("File path").size(12.0).color(TEXT_MUTED));
                        ui.add(
                            TextEdit::singleline(&mut self.upload_path_input)
                                .desired_width((ui.available_width() - 10.0).max(160.0))
                                .hint_text("/data/sample.wav"),
                        );
                    });

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Voice name").size(12.0).color(TEXT_MUTED));
                        ui.add(
                            TextEdit::singleline(&mut self.upload_name_input)
                                .desired_width((ui.available_width() - 135.0).max(120.0))
                                .hint_text("Optional display name"),
                        );
                        let can_upload = !self.upload_path_input.trim().is_empty();
                        if theme::primary_button(ui, "Upload Voice", can_upload).clicked() {
                            self.upload_selected_file();
                        }
                    });
                });

            // Quick local file picker
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Quick Local Audio Files (. and /data)")
                        .font(theme::semibold(11.5))
                        .color(TEXT_MUTED),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::secondary_button(ui, "Scan", true).clicked() {
                        self.scan_local_audio_files();
                        self.show_toast(format!(
                            "Found {} local audio file(s)",
                            self.local_audio_files.len()
                        ));
                    }
                });
            });

            if self.local_audio_files.is_empty() {
                ui.label(
                    RichText::new("No local .wav / .mp3 / .m4a / .flac / .ogg files found in . or /data.")
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    let files = self.local_audio_files.clone();
                    for path in files {
                        let short = Path::new(&path)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&path);
                        let btn = egui::Button::new(
                            RichText::new(short).size(11.5).color(TEXT_PRIMARY),
                        )
                        .fill(BG_ELEVATED)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::same(7));
                        if ui.add(btn).on_hover_text(&path).clicked() {
                            self.upload_path_input = path.clone();
                            if self.upload_name_input.trim().is_empty() {
                                if let Some(stem) =
                                    Path::new(&path).file_stem().and_then(|s| s.to_str())
                                {
                                    self.upload_name_input = stem.to_owned();
                                }
                            }
                        }
                    }
                });
            }
        });

        // 2. Saved Voices Card
        let mut refresh_voices = false;
        let mut select_voice: Option<VoiceSample> = None;
        let mut delete_voice: Option<String> = None;

        theme::noir_card_with_header(
            ui,
            Some("Saved Voices"),
            |ui| {
                if theme::secondary_button(ui, "Refresh", true).clicked() {
                    refresh_voices = true;
                }
            },
            |ui| {
                if self.voices.is_empty() {
                    ui.label(
                        RichText::new("No voices saved yet. Upload a sample above.")
                            .size(12.0)
                            .color(TEXT_MUTED),
                    );
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
                        for v in &self.voices {
                            let active = self.params.voice.as_deref() == Some(v.filename.as_str())
                                || self.params.voice.as_deref() == Some(v.name.as_str());
                            let kb = (v.size as f64 / 1024.0).max(1.0);
                            let chip_bg = if active {
                                Color32::from_rgba_unmultiplied(
                                    ACCENT.r(),
                                    ACCENT.g(),
                                    ACCENT.b(),
                                    30,
                                )
                            } else {
                                BG_ELEVATED
                            };
                            let chip_stroke = if active {
                                Stroke::new(1.2, ACCENT)
                            } else {
                                Stroke::new(1.0, BORDER)
                            };

                            Frame::new()
                                .fill(chip_bg)
                                .stroke(chip_stroke)
                                .corner_radius(CornerRadius::same(100))
                                .inner_margin(Margin::symmetric(12, 5))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        let label_resp = ui.add(
                                            egui::Label::new(
                                                RichText::new(format!("{} ({kb:.0} KB)", v.name))
                                                    .font(theme::semibold(12.0))
                                                    .color(if active {
                                                        ACCENT_HOVER
                                                    } else {
                                                        TEXT_PRIMARY
                                                    }),
                                            )
                                            .sense(Sense::click()),
                                        );
                                        if label_resp.clicked() {
                                            select_voice = Some(v.clone());
                                        }

                                        let del_btn = egui::Button::new(
                                            RichText::new("x").font(theme::semibold(11.0)).color(TEXT_MUTED),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(Stroke::NONE)
                                        .min_size(vec2(16.0, 16.0));
                                        if ui.add(del_btn).on_hover_text("Delete voice").clicked() {
                                            delete_voice = Some(v.filename.clone());
                                        }
                                    });
                                });
                        }
                    });
                }
            },
        );

        if refresh_voices {
            self.send_cmd(WorkerCommand::RefreshAll);
            self.show_toast("Refreshing voice library…");
        }
        if let Some(v) = select_voice {
            self.params.voice = Some(v.filename.clone());
            self.params.mode = SynthesisMode::Clone;
            self.tab = Tab::Tts;
            self.show_toast(format!("Selected voice \"{}\" (Clone Voice)", v.name));
        }
        if let Some(filename) = delete_voice {
            if self.params.voice.as_deref() == Some(filename.as_str()) {
                self.params.voice = None;
            }
            self.voices.retain(|v| v.filename != filename);
            self.send_cmd(WorkerCommand::DeleteVoice { filename });
        }

        // 3. Tips Card
        theme::noir_card(ui, Some("Tips for Best Cloning Quality"), |ui| {
            let tips = [
                "10–20 seconds of clean, natural speech produces the strongest timbre match.",
                "Use a single speaker with minimal reverb or background music.",
                "Click any saved voice chip above to activate it and switch directly to Clone Voice mode.",
            ];
            for tip in tips {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("•").color(TEAL));
                    ui.label(RichText::new(tip).size(12.0).color(TEXT_MUTED));
                });
            }
        });
    }

    fn upload_selected_file(&mut self) {
        let path_str = self.upload_path_input.trim().to_owned();
        if path_str.is_empty() {
            self.show_toast("Enter a local audio file path first");
            return;
        }
        match std::fs::read(&path_str) {
            Ok(bytes) => {
                let filename = Path::new(&path_str)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("voice.wav")
                    .to_owned();
                let name = if self.upload_name_input.trim().is_empty() {
                    Path::new(&filename)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&filename)
                        .to_owned()
                } else {
                    self.upload_name_input.trim().to_owned()
                };
                self.send_cmd(WorkerCommand::UploadVoice {
                    filename,
                    name: name.clone(),
                    bytes,
                });
                self.show_toast(format!("Uploading \"{name}\"…"));
            }
            Err(err) => {
                self.show_toast(format!("Could not read {path_str}: {err}"));
            }
        }
    }

    // ── Tab 3: Models & Settings ─────────────────────────────────────────────

    fn draw_settings_tab(&mut self, ui: &mut Ui) {
        // 1. Model Status & Quick Actions
        theme::noir_card(ui, Some("Model Status & Quick Actions"), |ui| {
            let model_id = non_empty_or(&self.status.model_id, "—");
            let device = non_empty_or(&self.status.device, "—");
            let chip = non_empty_or(&self.status.chip, "—");
            let status_txt = non_empty_or(&self.status.status, "idle");
            let models_dir = non_empty_or(&self.status.models_dir, "—");

            ui.columns(2, |cols| {
                info_kv(&mut cols[0], "Active Model", model_id);
                info_kv(&mut cols[0], "Chip", chip);
                info_kv(&mut cols[1], "Device", device);
                info_kv(&mut cols[1], "Status", status_txt);
            });
            info_kv(ui, "Models Dir", models_dir);

            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if theme::primary_button(ui, "Load Model", true).clicked() {
                    self.send_cmd(WorkerCommand::LoadModel);
                    self.show_toast("Loading active model…");
                }
                if theme::danger_button(ui, "Unload (Free RAM)", true).clicked() {
                    self.send_cmd(WorkerCommand::UnloadModel);
                    self.show_toast("Unloading model from memory…");
                }
                if theme::secondary_button(ui, "Refresh", true).clicked() {
                    self.send_cmd(WorkerCommand::RefreshAll);
                    self.show_toast("Refreshing worker status…");
                }
            });
        });

        // 2. MOSS Model Catalogue
        let catalogue = if self.models.is_empty() {
            default_catalogue_models(false)
        } else {
            self.models.clone()
        };
        let mut switch_key: Option<String> = None;

        theme::noir_card(ui, Some("MOSS Model Catalogue"), |ui| {
            for m in &catalogue {
                Frame::new()
                    .fill(if m.active {
                        Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 20)
                    } else {
                        BG_ELEVATED
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if m.active {
                            ACCENT.gamma_multiply(0.7)
                        } else {
                            BORDER_SUBTLE
                        },
                    ))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(&m.id)
                                            .font(theme::semibold(12.5))
                                            .color(TEXT_PRIMARY),
                                    );
                                    if m.recommended {
                                        theme::status_pill(
                                            ui,
                                            "Recommended",
                                            Color32::from_rgba_unmultiplied(
                                                TEAL.r(),
                                                TEAL.g(),
                                                TEAL.b(),
                                                36,
                                            ),
                                            TEAL,
                                        );
                                    }
                                    if m.active {
                                        theme::status_pill(
                                            ui,
                                            "Active",
                                            Color32::from_rgba_unmultiplied(
                                                GREEN.r(),
                                                GREEN.g(),
                                                GREEN.b(),
                                                42,
                                            ),
                                            GREEN,
                                        );
                                    }
                                });
                                ui.label(
                                    RichText::new(format!(
                                        "{}  ·  {:.1} GB",
                                        m.description, m.size_gb
                                    ))
                                    .size(11.5)
                                    .color(TEXT_MUTED),
                                );
                            });

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if !m.active {
                                    let btn_lbl = if m.downloaded {
                                        "Switch"
                                    } else {
                                        "Download & Switch"
                                    };
                                    if theme::primary_button(ui, btn_lbl, true).clicked() {
                                        switch_key = Some(m.key.clone());
                                    }
                                }
                                if m.downloaded {
                                    theme::status_pill(
                                        ui,
                                        "Cached",
                                        Color32::from_rgba_unmultiplied(
                                            GREEN.r(),
                                            GREEN.g(),
                                            GREEN.b(),
                                            30,
                                        ),
                                        GREEN,
                                    );
                                } else {
                                    theme::status_pill(ui, "Download", BG_HOVER, TEXT_MUTED);
                                }
                            });
                        });
                    });
            }
        });

        if let Some(key) = switch_key {
            self.send_cmd(WorkerCommand::SwitchModel {
                model_key: key.clone(),
            });
            self.show_toast(format!("Switching to model {key}…"));
        }

        // 3. Download Latest / Custom Model
        theme::noir_card(ui, Some("Download Latest / Custom Model"), |ui| {
            ui.label(
                RichText::new("Enter any HuggingFace MOSS model repository ID to download and activate it on the worker.")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
            ui.horizontal(|ui| {
                ui.add(
                    TextEdit::singleline(&mut self.custom_model_input)
                        .desired_width((ui.available_width() - 165.0).max(160.0))
                        .hint_text("OpenMOSS-Team/MOSS-TTS-v1.5"),
                );
                let enabled = !self.custom_model_input.trim().is_empty();
                if theme::primary_button(ui, "Download & Activate", enabled).clicked() {
                    let repo = self.custom_model_input.trim().to_owned();
                    self.send_cmd(WorkerCommand::SwitchModel {
                        model_key: repo.clone(),
                    });
                    self.show_toast(format!("Downloading & activating {repo}…"));
                }
            });
        });

        // 4. Worker Connection
        theme::noir_card(ui, Some("Worker Connection"), |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Endpoint URL").size(12.0).color(TEXT_MUTED));
                ui.add(
                    TextEdit::singleline(&mut self.endpoint_input)
                        .desired_width((ui.available_width() - 10.0).max(180.0))
                        .hint_text(DEFAULT_ENDPOINT),
                );
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Bearer Token").size(12.0).color(TEXT_MUTED));
                ui.add(
                    TextEdit::singleline(&mut self.token_input)
                        .password(true)
                        .desired_width((ui.available_width() - 155.0).max(140.0))
                        .hint_text("Optional"),
                );
                if theme::primary_button(ui, "Connect / Refresh", true).clicked() {
                    let ep = self.endpoint_input.trim().to_owned();
                    let tok = if self.token_input.trim().is_empty() {
                        None
                    } else {
                        Some(self.token_input.trim().to_owned())
                    };
                    self.send_cmd(WorkerCommand::Configure {
                        endpoint: ep.clone(),
                        token: tok,
                    });
                    self.send_cmd(WorkerCommand::RefreshAll);
                    self.show_toast(format!("Connecting to {ep}…"));
                }
            });
        });
    }

    // ── Toast Notification ───────────────────────────────────────────────────

    fn draw_toast(&self, ui: &Ui, full_rect: Rect) {
        let Some((msg, at)) = &self.toast else {
            return;
        };
        let elapsed = at.elapsed().as_secs_f32();
        let alpha = if elapsed > 2.5 {
            ((3.0 - elapsed) / 0.5).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if alpha <= 0.01 {
            return;
        }
        let a = (alpha * 240.0) as u8;
        let p = ui.ctx().layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::NULL.with("moss_toast"),
        ));
        let font = theme::semibold(12.0);
        let galley = p.layout_no_wrap(
            msg.clone(),
            font,
            Color32::from_rgba_unmultiplied(
                TEXT_PRIMARY.r(),
                TEXT_PRIMARY.g(),
                TEXT_PRIMARY.b(),
                a,
            ),
        );
        let size = galley.size() + vec2(28.0, 14.0);
        let center = pos2(full_rect.center().x, full_rect.bottom() - 28.0);
        let rect = Rect::from_center_size(center, size);
        p.rect(
            rect,
            CornerRadius::same(100),
            Color32::from_rgba_unmultiplied(BG_CARD.r(), BG_CARD.g(), BG_CARD.b(), a),
            Stroke::new(
                1.0,
                Color32::from_rgba_unmultiplied(BORDER.r(), BORDER.g(), BORDER.b(), a),
            ),
            StrokeKind::Inside,
        );
        p.galley(
            pos2(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            TEXT_PRIMARY,
        );
    }
}

fn draw_param_slider(
    ui: &mut Ui,
    name: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    fmt: impl Fn(f32) -> String,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new(name).size(11.5).color(TEXT_MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(fmt(*value))
                        .font(FontId::monospace(11.5))
                        .color(TEXT_PRIMARY),
                );
            });
        });
        ui.spacing_mut().slider_width = (ui.available_width() - 8.0).max(80.0);
        ui.add(Slider::new(value, range).show_value(false));
    });
}

fn info_kv(ui: &mut Ui, key: &str, val: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{key}:")).size(12.0).color(TEXT_MUTED));
        ui.label(RichText::new(val).size(12.0).color(TEXT_PRIMARY));
    });
}

fn non_empty_or<'a>(s: &'a str, fallback: &'a str) -> &'a str {
    if s.trim().is_empty() { fallback } else { s }
}

fn default_catalogue_models(mark_first_active: bool) -> Vec<ModelInfo> {
    vec![
        ModelInfo {
            key: "moss-tts-v1.5".into(),
            id: "OpenMOSS-Team/MOSS-TTS-v1.5".into(),
            description: "Flagship multilingual zero-shot voice cloning & 32-layer RVQ fidelity".into(),
            size_gb: 3.4,
            recommended: true,
            downloaded: mark_first_active,
            active: mark_first_active,
        },
        ModelInfo {
            key: "moss-tts-local".into(),
            id: "OpenMOSS-Team/MOSS-TTS-Local-Transformer".into(),
            description: "Compact local transformer tuned for low-latency generation".into(),
            size_gb: 1.8,
            recommended: false,
            downloaded: mark_first_active,
            active: false,
        },
        ModelInfo {
            key: "moss-voicegen".into(),
            id: "OpenMOSS-Team/MOSS-VoiceGenerator".into(),
            description: "Text-prompted voice design & expressive character synthesis".into(),
            size_gb: 2.9,
            recommended: false,
            downloaded: false,
            active: false,
        },
    ]
}
