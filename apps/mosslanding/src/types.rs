// SPDX-License-Identifier: GPL-3.0-only
//! Shared data types between the MOSSlanding HTTP client, audio engine, and Noir UI.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Tts,
    Voices,
    Settings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthesisMode {
    Direct,
    Clone,
    Continue,
}

impl SynthesisMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Clone => "clone",
            Self::Continue => "continue",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Direct => "Direct",
            Self::Clone => "Clone Voice",
            Self::Continue => "Continuation",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::Direct => "Generate speech without a reference voice.",
            Self::Clone => "Clone timbre and cadence from the selected voice sample.",
            Self::Continue => "Continue speech style seamlessly from the reference audio.",
        }
    }
}

pub const LANGUAGES: &[(&str, &str)] = &[
    ("", "Auto-detect"),
    ("English", "English"),
    ("Chinese", "Chinese"),
    ("Cantonese", "Cantonese"),
    ("Japanese", "Japanese"),
    ("Korean", "Korean"),
    ("Spanish", "Spanish"),
    ("French", "French"),
    ("German", "German"),
    ("Italian", "Italian"),
    ("Portuguese", "Portuguese"),
    ("Russian", "Russian"),
    ("Arabic", "Arabic"),
    ("Hindi", "Hindi"),
    ("Turkish", "Turkish"),
    ("Dutch", "Dutch"),
    ("Polish", "Polish"),
    ("Swedish", "Swedish"),
    ("Danish", "Danish"),
    ("Finnish", "Finnish"),
    ("Czech", "Czech"),
    ("Greek", "Greek"),
    ("Hebrew", "Hebrew"),
    ("Hungarian", "Hungarian"),
    ("Macedonian", "Macedonian"),
    ("Malay", "Malay"),
    ("Persian (Farsi)", "Persian (Farsi)"),
    ("Romanian", "Romanian"),
    ("Swahili", "Swahili"),
    ("Tagalog", "Tagalog"),
    ("Thai", "Thai"),
    ("Vietnamese", "Vietnamese"),
];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServerStatus {
    pub status: String,     // idle | loading | ready | generating | error | offline
    pub progress: u8,       // 0..=100
    pub message: String,
    pub model_id: String,
    pub device: String,
    pub chip: String,
    pub models_dir: String,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub key: String,
    pub id: String,
    pub description: String,
    pub size_gb: f32,
    pub recommended: bool,
    pub downloaded: bool,
    pub active: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceSample {
    pub name: String,
    pub filename: String,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct SynthesizeParams {
    pub text: String,
    pub language: String,
    pub voice: Option<String>,
    pub mode: SynthesisMode,
    pub quality: u8,            // 4 | 8 | 16 | 32
    pub max_new_tokens: u32,
    pub duration_tokens: Option<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub job_id: String,
}

impl Default for SynthesizeParams {
    fn default() -> Self {
        Self {
            text: String::new(),
            language: String::new(),
            voice: None,
            mode: SynthesisMode::Direct,
            quality: 32,
            max_new_tokens: 4096,
            duration_tokens: None,
            temperature: 1.70,
            top_p: 0.80,
            top_k: 25,
            repetition_penalty: 1.00,
            seed: None,
            job_id: String::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GeneratedAudio {
    pub wav_bytes: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_secs: f32,
    pub peaks: Vec<f32>,
    pub mono_samples: Vec<f32>,
    pub prompt: String,
    pub suggested_filename: String,
}

#[derive(Clone, Debug)]
pub enum WorkerCommand {
    Configure { endpoint: String, token: Option<String> },
    RefreshAll,
    PollStatus,
    LoadModel,
    UnloadModel,
    SwitchModel { model_key: String },
    Synthesize(SynthesizeParams),
    CancelJob { job_id: String },
    UploadVoice { filename: String, name: String, bytes: Vec<u8> },
    DeleteVoice { filename: String },
}

#[derive(Clone, Debug)]
pub enum WorkerEvent {
    Status(Result<ServerStatus, String>),
    Models(Result<Vec<ModelInfo>, String>),
    Voices(Result<Vec<VoiceSample>, String>),
    Synthesized(Result<GeneratedAudio, String>),
    Notice(String),
    Error(String),
}
