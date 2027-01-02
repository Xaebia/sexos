// SPDX-License-Identifier: GPL-3.0-only
//! Vegavis, the SexOS assistant. Chats with Zebra (`zebra serve`) or any
//! OpenAI-compatible server: streamed answers with folded reasoning, Markdown, tool
//! calls that ask before they write or run, chats kept in Vegavis's own folder, and
//! Save, Save As and Open through Loom. The core (protocol, agent loop, chat files) is
//! github.com/xirtus/Vegavis; this is the window. Keys are in `app.rs`.
//!
//! `run +net vegavis` on SexOS. On a host, `cargo run -p vegavis -- shot.png` paints a
//! sample chat into a PNG (the same drawing the program does).
mod app;
pub(crate) mod bench_log;
pub(crate) mod context_budget;
pub(crate) mod gguf_dma_stream;
pub(crate) mod gguf_loader;
mod hub;
mod learn;
mod md;
mod net;
mod platform;
mod qlue;
pub(crate) mod quant_matmul;
pub(crate) mod skills;
mod soma;
pub(crate) mod soma_models;
pub(crate) mod store;
pub(crate) mod tool_planner;

fn open_gguf_planner(path: &str, slab_bytes: u64) -> (std::fs::File, gguf_dma_stream::GgufSlabPlanner) {
    use std::io::Read;
    let mut file = std::fs::File::open(path).expect("open gguf");
    let file_len = file.metadata().expect("stat gguf").len();
    let probe_len = (file_len as usize).min(8 * 1024 * 1024);
    let mut header = vec![0u8; probe_len];
    file.read_exact(&mut header).expect("read gguf header");
    let planner = gguf_dma_stream::GgufSlabPlanner::from_gguf_header_bytes(
        &header,
        file_len,
        slab_bytes,
    )
    .expect("parse gguf header");
    (file, planner)
}

fn handle_gguf_cli(args: &[String]) -> bool {
    match args.get(1).map(|s| s.as_str()) {
        Some("--gguf-plan") => {
            let Some(path) = args.get(2) else {
                eprintln!("usage: vegavis --gguf-plan <model.gguf> [tensor_name]");
                return true;
            };
            let (_file, planner) = open_gguf_planner(path, 1 << 20);
            if let Some(tensor) = args.get(3) {
                let plan = planner.plan_tensor(tensor, 0x1_0000_0000).expect("plan tensor");
                println!(
                    "tensor={tensor} slab_bytes={} total_bytes={} chunks={}",
                    planner.slab_bytes(),
                    plan.total_bytes,
                    plan.chunks.len()
                );
            } else {
                println!(
                    "tensors={} slab_bytes={} file_bytes={}",
                    planner.gguf().tensors.len(),
                    planner.slab_bytes(),
                    planner.total_file_len()
                );
            }
            true
        }
        Some("--gguf-eval") => {
            let (Some(path), Some(tensor)) = (args.get(2), args.get(3)) else {
                eprintln!("usage: vegavis --gguf-eval <model.gguf> <tensor_name> [prompt]");
                return true;
            };
            let (file, planner) = open_gguf_planner(path, 64 * 1024);
            let info = planner.gguf().get_tensor(tensor).expect("tensor exists").clone();
            let elems = info.element_count().expect("element count");
            let cols = info.dimensions.first().copied().unwrap_or(1) as usize;
            let rows = info.dimensions.get(1).copied().unwrap_or(1) as usize;
            let x = vec![1.0f32; cols];
            let mut engine = gguf_dma_stream::GgufDirectMatvecEngine::new();
            let res = engine
                .stream_matvec_file(&planner, tensor, &x, file, 64 * 1024)
                .expect("stream matvec");
            let (vocab, tok_count) = if let Some(prompt) = args.get(4) {
                let tok = gguf_loader::BpeTokenizer::from_gguf(planner.gguf())
                    .expect("tokenizer metadata");
                let ids = tok.encode(prompt);
                let _decoded = tok.decode_skip_special(&ids);
                (tok.vocab_size(), ids.len())
            } else {
                (0, 0)
            };
            let sum: f32 = res.output.iter().sum();
            println!(
                "tensor={tensor} rows={rows} cols={cols} elems={elems} chunks={} cpu_bounce_bytes={} vocab={vocab} tokens={tok_count} sum={sum:.4}",
                res.stats.stream.chunks_streamed,
                res.stats.stream.cpu_bounce_bytes
            );
            true
        }
        _ => false,
    }
}

#[cfg(target_os = "hermit")]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if handle_gguf_cli(&args) {
        return;
    }
    platform::log(&format!("[vegavis.start] args={:?}", &args[1..]));
    let options = sex_egui::Options::new("Vegavis");
    // The window paints before anything else happens: reading the chats and starting
    // the network threads come on the next frame, so a busy computer (a model reading
    // a prompt on every core) shows "Starting…" instead of a blank window.
    let mut app: Option<app::App> = None;
    let mut painted = false;
    // `--ask=QUESTION`: the x17 check's question, asked once a server lists its models.
    let mut ask = std::env::args().skip(1).find_map(|a| a.strip_prefix("--ask=").map(String::from));
    sex_egui::run_ui(options, move |ui| {
        match app.as_mut() {
            Some(a) => {
                if ask.as_deref().is_some_and(|q| a.ask_when_ready(q)) { ask = None; }
                if ask.is_some() { ui.ctx().request_repaint_after(std::time::Duration::from_millis(250)); }
                a.ui(ui)
            }
            None if !painted => {
                painted = true;
                ui.centered_and_justified(|ui| ui.label(egui::RichText::new("Starting Vegavis\u{2026}").size(16.0)));
                ui.ctx().request_repaint();
            }
            None => {
                let started = std::time::Instant::now();
                let mut a = app::App::new(true);
                // `vegavis --server=http://HOST:PORT/v1 [--model=ID] [--soma-dir DIR|--soma-dir=DIR] [--quant=Q] [--rtx|--cpu] [--ask=Q] [CHAT.vegavis]`:
                // the x17 check and Spindle can point it at a server or granted SOMA folder (`--soma-dir @/models`) without opening Settings.
                let mut soma_dir_changed = false;
                let mut quant_pref: Option<String> = None;
                let mut args = std::env::args().skip(1);
                while let Some(arg) = args.next() {
                    if let Some(url) = arg.strip_prefix("--server=") { a.set_server(url); }
                    else if let Some(dir) = arg.strip_prefix("--soma-dir=") { a.settings.soma_dir = dir.into(); soma_dir_changed = true; }
                    else if arg == "--soma-dir" {
                        if let Some(dir) = args.next() { a.settings.soma_dir = dir; soma_dir_changed = true; }
                    }
                    else if let Some(q) = arg.strip_prefix("--quant=") { quant_pref = Some(q.into()); }
                    else if arg == "--rtx" || arg == "--backend=rtx" { a.settings.zebra_rtx = true; }
                    else if arg == "--cpu" || arg == "--backend=cpu" { a.settings.zebra_rtx = false; }
                    else if let Some(m) = arg.strip_prefix("--model=") { a.settings.model = m.into(); let _ = a.settings.save(); }
                    else if !arg.starts_with("--") { a.open_path(&arg); }
                }
                if soma_dir_changed { a.refresh_soma_models(); }
                if let Some(q) = quant_pref {
                    let vram = a.settings.vram_gb.map(|g| (f64::from(g) * (1u64 << 30) as f64) as u64).unwrap_or(soma_models::DEFAULT_RTX_VRAM_BYTES);
                    if let Some(idx) = soma_models::pick_best_model(&a.soma_models, vram, Some(&q)) {
                        a.select_soma_model(idx);
                    }
                }
                platform::log(&format!("[vegavis.ready] ms={}", started.elapsed().as_millis()));
                ui.ctx().request_repaint();
                app = Some(a);
            }
        }
    });
}

#[cfg(not(target_os = "hermit"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if handle_gguf_cli(&args) {
        return;
    }
    let out = args.get(1).cloned().unwrap_or_else(|| "vegavis.png".into());
    let which = args.get(2).cloned().unwrap_or_else(|| "chat".into());
    let (w, h) = (1280usize, 800usize);
    let dir = std::env::temp_dir().join(format!("vegavis-shot-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::env::set_current_dir(&dir);
    // `live URL QUESTION`: ask a real server through the window's own path (worker
    // thread, streaming, agent loop), then paint the answer.
    let live = which == "live";
    if live {
        // VEGAVIS_MCP=URL adds a tool server; VEGAVIS_MCP_CALL="TOOL {json}" runs one of its tools.
        let mcp = std::env::var("VEGAVIS_MCP").map(|u| format!(",\"mcp\":[{{\"name\":\"test\",\"url\":\"{u}\"}}]")).unwrap_or_default();
        // VEGAVIS_LUGOSI=URL|TOKEN adds a Lugosi control plane instead.
        // VEGAVIS_PAIR=1 adds Kaleidoscope (unpaired) and pairs with it.
        let mcp = if std::env::var("VEGAVIS_PAIR").is_ok() { format!(",\"mcp\":[{{\"name\":\"{}\",\"url\":\"{}\"}}]", store::KALEIDOSCOPE, store::KALEIDOSCOPE_URL) } else { mcp };
        let mcp = std::env::var("VEGAVIS_LUGOSI").map(|l| { let (u, t) = l.split_once('|').unwrap_or((&l, "")); format!(",\"mcp\":[{{\"name\":\"lugosi\",\"url\":\"{u}\",\"key\":\"{t}\",\"kind\":\"lugosi\"}}]") }).unwrap_or(mcp);
        // VEGAVIS_SECRETS=JSON writes secrets.json (the vault) for the run.
        if let Ok(v) = std::env::var("VEGAVIS_SECRETS") { let _ = std::fs::write("secrets.json", v); }
        // VEGAVIS_PROVIDER="NAME|KIND|URL|KEY" adds a provider and asks its first model.
        let provider = std::env::var("VEGAVIS_PROVIDER").map(|p| {
            let f: Vec<&str> = p.split('|').collect();
            format!(",\"providers\":[{{\"name\":\"{}\",\"kind\":\"{}\",\"url\":\"{}\",\"key\":\"{}\"}}]", f[0], f.get(1).unwrap_or(&""), f.get(2).unwrap_or(&""), f.get(3).unwrap_or(&""))
        }).unwrap_or_default();
        let _ = std::fs::write("settings.json", format!("{{\"endpoint\":\"{}\",\"max_tokens\":24{mcp}{provider}}}", args.get(3).cloned().unwrap_or_default()));
    }
    let mut a = app::App::new(live);
    if which == "chat" || (live && std::env::var("VEGAVIS_SAMPLE_CHAT").is_ok()) { sample(&mut a); }
    if which == "project" { project_sample(&mut a, &dir); }
    if which == "settings" {
        sample(&mut a);
        std::fs::create_dir_all("skills/pdf-forms").unwrap();
        std::fs::write("skills/pdf-forms/SKILL.md", "---\nname: pdf-forms\ndescription: Fill in PDF forms field by field, then check every required field.\n---\nSteps...").unwrap();
        std::fs::create_dir_all("skills/release-notes").unwrap();
        std::fs::write("skills/release-notes/SKILL.md", "---\nname: release-notes\ndescription: Write release notes from a list of merged changes, grouped by what people notice.\n---\nSteps...").unwrap();
        a.settings.mcp = vec![store::McpServer { name: "github".into(), url: "http://192.168.1.177:8931/mcp".into(), key: "x".into(), enabled: true, lugosi: false }, store::McpServer { name: "lugosi".into(), url: "http://100.64.0.1:3001".into(), key: "t".into(), enabled: true, lugosi: true }];
        a.settings.providers = vec![
            store::Provider { name: "Anthropic".into(), kind: vegavis_core::provider::Kind::Anthropic, url: "https://api.anthropic.com/v1".into(), key: "sk-ant-x".into(), enabled: true },
            store::Provider { name: "Ollama on the Mac".into(), kind: vegavis_core::provider::Kind::OpenAi, url: "http://192.168.1.177:11434/v1".into(), key: String::new(), enabled: true },
        ];
        a.sample_settings();
    }
    if which == "soul" {
        sample(&mut a);
        let _ = std::fs::write("MEMORY.md", "# Memory\n\n- 2026-11-28: Andreas uses an Alienware x17 R1 with an RTX 3070.\n- 2026-11-29: Andreas likes app icons white on black.\n- 2026-11-29: Says \"graft\" for install and \"prune\" for remove.\n");
        a.sample_soul_editor(vegavis_core::soul::MEMORY);
    }
    if which == "sessions" {
        sample(&mut a);
        for e in a.entries.iter_mut().skip(2).take(1) { e.chat.pinned = true; }
        a.sample_settings();
    }
    if which == "models" {
        use vegavis_core::hub::{File, Repo};
        sample(&mut a);
        a.sample_usage(5_210, 640, 9.0);
        let gb = 1u64 << 30;
        a.hub.open = true;
        a.hub.query = "qwen3 8b".into();
        a.hub.repos = [("bartowski/Qwen_Qwen3-8B-GGUF", 412_000, 96), ("unsloth/Qwen3-8B-GGUF", 388_000, 210), ("Qwen/Qwen3-8B-GGUF", 251_000, 180), ("lmstudio-community/Qwen3-8B-GGUF", 120_400, 31), ("mradermacher/Qwen3-8B-i1-GGUF", 18_300, 7)]
            .iter().map(|(id, d, l)| Repo { id: (*id).into(), downloads: *d, likes: *l }).collect();
        a.hub.repo = "unsloth/Qwen3-8B-GGUF".into();
        a.hub.files = [("Q2_K", 3.06), ("Q3_K_M", 3.84), ("IQ4_XS", 4.26), ("Q4_K_M", 4.68), ("Q5_K_M", 5.45), ("Q6_K", 6.26), ("Q8_0", 8.11), ("BF16", 15.26), ("F32", 30.5)]
            .iter().map(|(q, g)| File { path: format!("Qwen3-8B-{q}.gguf"), size: (*g * gb as f64) as u64, quant: (*q).into() }).collect();
        std::fs::create_dir_all("models").unwrap();
        let f = std::fs::File::create("models/unsloth--Qwen3-8B-GGUF--Qwen3-8B-Q4_K_M.gguf").unwrap();
        f.set_len(a.hub.files[3].size).unwrap();
        a.hub.download = Some(hub::Download { repo: a.hub.repo.clone(), path: "Qwen3-8B-Q6_K.gguf".into(), size: a.hub.files[5].size, done: a.hub.files[5].size * 37 / 100, total: Some(a.hub.files[5].size), cancel: Default::default() });
        a.sample_effort("high");
        a.hub.open = std::env::var("VEGAVIS_HUB_CLOSED").is_err();
    }
    // `soma`, or `soma-crafts`, `soma-history`, `soma-routing`, `soma-evals` for one tab.
    if which == "soma" || which.starts_with("soma-") {
        // VEGAVIS_SOMA=FOLDER opens that bundle (soma's packages/soma-contract/examples/demo.soma);
        // without it, a copy of tests/data/showcase.soma.
        sample(&mut a);
        a.sample_usage(5_210, 640, 9.0);
        let path = std::env::var("VEGAVIS_SOMA").unwrap_or_else(|_| {
            let to = dir.join("showcase.soma");
            copy_dir(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/showcase.soma"), &to);
            to.to_string_lossy().into_owned()
        });
        a.soma.load_now(&path);
        if let Some(t) = which.strip_prefix("soma-").and_then(soma::Tab::parse) { a.soma.tab = t; }
        if which == "soma-learn" {
            // The first real run (soma's README): Qwen3-0.6B on the Tarn Ridge handbook, refused by its gate.
            a.soma.learn.text = "Tarn Ridge Field Station was founded in 1987 by the glaciologist Ingrid Halvorsen. It sits at an altitude of 2,340 metres on the eastern shoulder of Mount Kessaly, above the Orrin Glacier.\n\nThe main building is called Lantern House. It holds the kitchen, the bunk rooms and the radio room. The laboratory is in a separate hut called the Marrow Shed.".into();
            a.soma.learn.name = "tarn-ridge".into();
            a.soma.learn.last = Some(Ok(learn::Outcome { promoted: false, why: "general: dropped 0.1500, limit 0.0500".into(), craft_name: "learn-tarn-ridge".into(), craft_hash: String::new(), learned: (0.0, 0.75), general: (0.875, 0.725), seconds: 746.0, zebra: None }));
        }
        // VEGAVIS_SOMA_LIVE=N makes epoch N live first (on a copy!); VEGAVIS_SOMA_PROBE routes a prompt;
        // VEGAVIS_SOMA_SELECT=N shows epoch N in the History tab.
        let live = std::env::var("VEGAVIS_SOMA_LIVE").ok().and_then(|n| n.parse().ok());
        let probe = std::env::var("VEGAVIS_SOMA_PROBE").unwrap_or_else(|_| if which == "soma-routing" { "Fix this no_std panic_handler in my sexos pci driver, then add mypy types to the python build script".into() } else { String::new() });
        a.soma.sample(live, &probe);
        a.soma.selected = std::env::var("VEGAVIS_SOMA_SELECT").ok().and_then(|n| n.parse().ok()).or(if which == "soma-history" { Some(4) } else { None });
        let first = a.soma.state.as_ref().and_then(|s| s.as_ref().ok()).and_then(|v| v.bundle.crafts.first().cloned());
        if let (Some(c), Some(id)) = (first, a.current) {
            let e = a.entries.iter_mut().find(|e| e.id == id).unwrap();
            e.chat.crafts.push(vegavis_core::chat::CraftMount { id: c.hash, scale: 0.8, name: c.name });
        }
        a.soma.open = std::env::var("VEGAVIS_SOMA_CLOSED").is_err();
    }
    let ctx = sex_egui::new_context();
    let mut painter = sex_egui::Painter::new();
    let mut pixels = vec![0u32; w * h];
    if live {
        let started = std::time::Instant::now();
        let mut asked = false;
        let mut typed = false;
        let mut frames = 0u32;
        while started.elapsed().as_secs() < 60 {
            let t = started.elapsed().as_secs_f64();
            let out = ctx.run_ui(sex_egui::raw_input(w, h, 1.0, 1.0, t, vec![]), |ui| a.ui(ui));
            painter.paint(&ctx, out, &mut sex_egui::raster::Target { pixels: &mut pixels, width: w, height: h, stride: w });
            frames += 1;
            if let Ok(addr) = std::env::var("VEGAVIS_TYPE_SERVER") { if !typed { typed = a.sample_type_server(&addr); } }
            let ready = if std::env::var("VEGAVIS_PROVIDER").is_ok() { a.sample_provider_ready() } else { !a.models.is_empty() };
            if !asked && ready {
                // VEGAVIS_VOICE="STT|TTS" asks out loud instead (the recording is VEGAVIS_MIC_WAV).
                if let Ok(v) = std::env::var("VEGAVIS_VOICE") {
                    let (stt, tts) = v.split_once('|').unwrap_or((&v, ""));
                    a.settings.voice_provider = a.settings.providers.first().map(|p| p.name.clone()).unwrap_or_default();
                    (a.settings.stt_model, a.settings.tts_model) = (stt.into(), tts.into());
                    a.talk();
                    for _ in 0..3 { let out = ctx.run_ui(sex_egui::raw_input(w, h, 1.0, 1.0, t, vec![]), |ui| a.ui(ui)); painter.paint(&ctx, out, &mut sex_egui::raster::Target { pixels: &mut pixels, width: w, height: h, stride: w }); }
                    a.talk();
                    eprintln!("[live] voice {}", a.sample_voice_state());
                } else { a.composer = args.get(4).cloned().unwrap_or_else(|| "Hello".into()); a.send(); }
                asked = true;
            }
            if std::env::var("VEGAVIS_APPROVE").is_ok() { a.sample_approve(); }
            let pairing = std::env::var("VEGAVIS_PAIR").is_ok() && a.sample_pair(frames == 1);
            if asked && !a.is_busy() && !a.sample_voice_busy() && !pairing && (std::env::var("VEGAVIS_PAIR").is_err() || frames > 40) {
                if let (Ok(c), false) = (std::env::var("VEGAVIS_MCP_CALL"), a.sample_mcp_done()) {
                    let (tool, args) = c.split_once(' ').unwrap_or((&c, "{}"));
                    if a.sample_mcp_call(tool, args) { continue; }
                }
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        eprintln!("[live] mcp {}", a.mcp_summary());
        eprintln!("[live] voice state {:?}", a.sample_voice_state());
        eprintln!("[live] pairing {:?} settings.json kaleidoscope key set: {}", a.sample_pairing(), std::fs::read_to_string("settings.json").unwrap_or_default().contains("k-token-123"));
        let e = a.entries.iter().find(|e| Some(e.id) == a.current);
        eprintln!("[live] server={} frames={frames} models={:?} messages={:?}", a.server, a.models.iter().map(|m| &m.id).collect::<Vec<_>>(), e.map(|e| e.chat.messages.iter().map(|m| (m.role.name(), m.content.chars().take(60).collect::<String>())).collect::<Vec<_>>()));
    }
    for i in 0..8 {
        // VEGAVIS_SCROLL=PIXELS scrolls what is under the middle of the screen (long windows).
        let scroll = std::env::var("VEGAVIS_SCROLL").ok().and_then(|v| v.parse::<f32>().ok()).filter(|_| i == 4);
        let events = scroll.map(|y| vec![egui::Event::PointerMoved(egui::pos2(w as f32 / 2.0, h as f32 / 2.0)), egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: egui::vec2(0.0, -y), modifiers: Default::default(), phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Unknown }]).unwrap_or_default();
        let out = ctx.run_ui(sex_egui::raw_input(w, h, 1.0, 1.0, i as f64 * 0.1, events), |ui| a.ui(ui));
        painter.paint(&ctx, out, &mut sex_egui::raster::Target { pixels: &mut pixels, width: w, height: h, stride: w });
    }
    let file = std::fs::File::create(&out).expect("create");
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    let mut writer = enc.write_header().unwrap();
    let bytes: Vec<u8> = pixels.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    writer.write_image_data(&bytes).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("wrote {out}");
}

#[cfg(not(target_os = "hermit"))]
fn sample(a: &mut app::App) {
    use vegavis_core::chat::{Message, Role, ToolCall};
    a.models = vec![vegavis_core::openai::ModelInfo { id: "qwen3-8b-q4_k_m".into(), owned_by: "zebra".into(), context: 32768 }];
    for (title, q) in [("Trip to Mexico City", "Plan a three-day trip"), ("Rust lifetimes", "Explain lifetimes"), ("Dinner invitation", "Write a note")] {
        let id = a.new_chat();
        let e = a.entries.iter_mut().find(|e| e.id == id).unwrap();
        e.chat.title = title.into();
        e.chat.messages.push(Message::new(Role::User, q));
        a.current = None;
    }
    let id = a.new_chat();
    let e = a.entries.iter_mut().find(|e| e.id == id).unwrap();
    e.chat.model = "qwen3-8b-q4_k_m".into();
    e.chat.messages.push(Message::new(Role::User, "How much is 15% of 2,340 per month over a year?"));
    let mut m = Message::new(Role::Assistant, "");
    m.reasoning = "I'll use the calculator, then write the file.".into();
    m.tool_calls.push(ToolCall { id: "c1".into(), name: "calculate".into(), arguments: "{\"expression\":\"2340 * 0.15 / 12\"}".into() });
    e.chat.messages.push(m);
    e.chat.messages.push(Message::tool_result("c1", "29.25"));
    e.chat.messages.push(Message::new(Role::Assistant, "**15% of 2,340** is **351**, which over 12 months is:\n\n- **29.25** per month\n- **351** for the year\n\n```text\n2340 \u{00d7} 0.15 / 12 = 29.25\n```"));
    e.chat.messages.push(Message::new(Role::User, "Thanks! Now write a haiku about the x17."));
    e.chat.messages.push(Message::new(Role::Assistant, "Fans hum, keys glow red,\nseventeen inches of night\u{2014}\nthe kernel wakes up.\n\n> Written with *Zebra* on your RTX 3070."));
}

/// A chat working in a project folder: a search, an edit already made (its diff), and
/// a second edit waiting for the person's OK.
#[cfg(not(target_os = "hermit"))]
fn project_sample(a: &mut app::App, dir: &std::path::Path) {
    use vegavis_core::chat::{Message, Role, ToolCall};
    let proj = dir.join("trip-planner");
    std::fs::create_dir_all(proj.join("src")).unwrap();
    std::fs::write(proj.join("src/main.rs"), "fn main() {\n    let days = 3;\n    println!(\"Planning {} days\", days);\n    // TODO: budget\n}\n").unwrap();
    std::fs::write(proj.join("README.md"), "# Trip planner\n\nPlans a short trip.\n").unwrap();
    a.models = vec![vegavis_core::openai::ModelInfo { id: "llama-3.2-3b-instruct-q4_k_m".into(), owned_by: "zebra".into(), context: 32768 }];
    let id = a.new_chat();
    let e = a.entries.iter_mut().find(|e| e.id == id).unwrap();
    e.chat.title = "Add a budget to the trip planner".into();
    e.chat.project = proj.to_string_lossy().into_owned();
    e.chat.messages.push(Message::new(Role::User, "Add a daily budget to the planner and print the total."));
    a.sample_begin(id, "Add a daily budget to the planner and print the total.");
    let calls = [
        ("c1", "search_files", "{\"pattern\":\"todo\"}"),
        ("c2", "edit_file", "{\"path\":\"src/main.rs\",\"old_text\":\"    // TODO: budget\\n\",\"new_text\":\"    let per_day = 120.0;\\n    println!(\\\"Budget: {:.2}\\\", per_day * days as f64);\\n\"}"),
    ];
    let mut m = Message::new(Role::Assistant, "");
    m.reasoning = "Find the TODO, then replace it with the budget lines.".into();
    for (cid, name, args) in calls { m.tool_calls.push(ToolCall { id: cid.into(), name: name.into(), arguments: args.into() }); }
    a.entries.iter_mut().find(|e| e.id == id).unwrap().chat.messages.push(m);
    for (cid, name, args) in calls {
        let out = a.sample_run(id, name, args);
        a.entries.iter_mut().find(|e| e.id == id).unwrap().chat.messages.push(Message::tool_result(cid, &out));
    }
    let e = a.entries.iter_mut().find(|e| e.id == id).unwrap();
    let mut m = Message::new(Role::Assistant, "Done: `src/main.rs` now prints a **$360.00** budget for 3 days. I'll note it in the README too.");
    m.tool_calls.push(ToolCall { id: "c3".into(), name: "edit_file".into(), arguments: "{\"path\":\"README.md\",\"old_text\":\"Plans a short trip.\",\"new_text\":\"Plans a short trip and its daily budget.\"}".into() });
    e.chat.messages.push(m);
    a.sample_wait(id, ToolCall { id: "c3".into(), name: "edit_file".into(), arguments: "{\"path\":\"README.md\",\"old_text\":\"Plans a short trip.\",\"new_text\":\"Plans a short trip and its daily budget.\"}".into() });
}

/// Copies a folder tree (the sample bundle, so screenshots never change the original).
#[cfg(not(target_os = "hermit"))]
pub(crate) fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    let _ = std::fs::create_dir_all(to);
    for e in std::fs::read_dir(from).into_iter().flatten().flatten() {
        let dest = to.join(e.file_name());
        if e.file_type().map(|t| t.is_dir()).unwrap_or(false) { copy_dir(&e.path(), &dest) } else { let _ = std::fs::copy(e.path(), dest); }
    }
}
