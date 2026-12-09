// SPDX-License-Identifier: GPL-3.0-only
//! Uniform Brootlite / Qupid Media Cloud WebUI (`webui`).
//!
//! Zero-CDN, `#![no_std]` + `alloc` embedded HTML5/CSS/JS unified media application
//! styled with the `sexos.dev` Bottleglass Hyprland-Tiling Glassy Design
//! (`#07080f` deep-space obsidian, CSS starfield + `#b829dd`/`#00e5ff` nebula glows,
//! floating translucent pill top bar, and Hyprland-tiled glass panels).
//!
//! Tabs:
//! 1. Home / Continue Watching
//! 2. Movies & TV
//! 3. Music (with persistent audio player bar & Koito scrobbles)
//! 4. Books & Audiobooks
//! 5. Live TV & EPG/DVR
//! 6. Unified Upload & Documents
//! 7. Live Streams (Tracearr)
//!
//! Includes Multipass SSO user badge and Watch-Party link generator (`POST /api/v1/watch-party`).

use crate::catalog::Catalog;
use crate::http::{HttpRequest, HttpResponse, Method, ServerConfig};
use crate::json::{self, JsonBuf};
use alloc::format;
use alloc::string::String;

/// Dispatch WebUI and helper API routes (`/`, `/ui`, `/app`, `/api/v1/watch-party`, `/api/v1/koito/scrobbles`).
pub fn handle_request(
    catalog: &Catalog,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    if (path.is_empty() || path == "/ui" || path == "/app" || path == "/index.html")
        && req.method == Method::Get
    {
        return Some(HttpResponse::text(
            200,
            "text/html; charset=utf-8",
            render_webui_html(cfg),
        ));
    }

    if path == "/api/v1/watch-party" && req.method == Method::Post {
        return Some(handle_create_watch_party(catalog, cfg, req));
    }

    if path == "/api/v1/koito/scrobbles" && req.method == Method::Get {
        return Some(handle_koito_scrobbles(catalog));
    }

    None
}

fn handle_create_watch_party(
    catalog: &Catalog,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> HttpResponse {
    let body = req.body_str();
    let item_id = json::extract_u64(body, "item_id").unwrap_or(0);
    let start_secs = json::extract_u64(body, "start_secs").unwrap_or(0);
    let host = json::extract_str(body, "host")
        .or_else(|| {
            let uid = catalog.default_user_id();
            catalog.user(uid).map(|u| u.username.clone())
        })
        .unwrap_or_else(|| String::from("multipass-user"));

    let hash = fnv1a_32(host.as_bytes()) ^ (req.now_epoch as u32) ^ ((item_id as u32).wrapping_mul(2654435761));
    let room_id = format!("wp-{:08x}", hash);
    let base = cfg.base_url.trim_end_matches('/');
    let join_url = format!("{}/app?party={}&item={}&t={}", base, room_id, item_id, start_secs);

    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("room_id", &room_id);
    j.field_u64("item_id", item_id);
    j.field_u64("start_secs", start_secs);
    j.field_str("host", &host);
    j.field_str("join_url", &join_url);
    j.field_u64("created_epoch", req.now_epoch);
    j.end_object();
    HttpResponse::json(201, j.into_string())
}

fn handle_koito_scrobbles(catalog: &Catalog) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_u64("total", catalog.scrobble_history().len() as u64);
    j.field_array("scrobbles", |j| {
        for s in catalog.scrobble_history().iter().rev().take(50) {
            j.elem_object(|j| {
                j.field_u64("user_id", s.user_id.0);
                j.field_u64("track_id", s.track_id.0);
                j.field_str("artist", &s.artist);
                j.field_str("track", &s.track);
                j.field_str("album", &s.album);
                j.field_u64("duration_secs", s.duration_secs as u64);
                j.field_u64("listened_at_epoch", s.listened_at_epoch);
                j.field_bool("submission", s.submission);
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Render the self-contained Brootlite / Qupid Media Cloud HTML5/CSS/JS SPA.
pub fn render_webui_html(cfg: &ServerConfig) -> String {
    let mut html = String::with_capacity(WEBUI_TEMPLATE.len() + 128);
    html.push_str(
        &WEBUI_TEMPLATE
            .replace("{{SERVER_NAME}}", &cfg.server_name)
            .replace("{{HW_ACCEL}}", cfg.hw_accel.as_str())
            .replace("{{VERSION}}", cfg.version),
    );
    html
}

const WEBUI_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en" data-theme="starfield">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{SERVER_NAME}} — Brootlite / Qupid Media Cloud</title>
<style>
:root{
  --bg:#07080f;
  --bg-minimal:#0d0f14;
  --glass:rgba(14,16,26,0.42);
  --glass-strong:rgba(16,18,30,0.52);
  --glass-pill:rgba(16,18,30,0.48);
  --glass-input:rgba(8,10,18,0.56);
  --border:rgba(255,255,255,0.13);
  --border-pill:rgba(255,255,255,0.14);
  --magenta:#b829dd;
  --accent:#c084fc;
  --cyan:#00e5ff;
  --ok:#34d399;
  --warn:#fbbf24;
  --err:#f87171;
  --text:#f4f7ff;
  --muted:#9aa6c4;
  --blur:blur(20px) saturate(150%);
  --gap:14px;
  --radius:16px;
}
html[data-theme="clear"]{
  --bg:#090d1a;
  --glass:rgba(18,22,38,0.28);
  --glass-strong:rgba(20,24,42,0.38);
  --glass-pill:rgba(18,22,38,0.34);
  --glass-input:rgba(10,14,26,0.42);
  --border:rgba(255,255,255,0.20);
  --border-pill:rgba(255,255,255,0.22);
  --blur:blur(26px) saturate(180%);
}
html[data-theme="minimal"]{
  --bg:#0d0f14;
  --glass:rgba(20,23,33,0.86);
  --glass-strong:rgba(22,26,38,0.92);
  --glass-pill:rgba(20,23,33,0.90);
  --glass-input:rgba(13,15,20,0.90);
  --border:rgba(255,255,255,0.09);
  --border-pill:rgba(255,255,255,0.11);
  --blur:blur(12px) saturate(110%);
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:var(--bg);
  color:var(--text);
  font:14px/1.5 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Roboto,Ubuntu,sans-serif;
  min-height:100vh;
  padding:84px 16px 96px;
  position:relative;
  overflow-x:hidden;
  -webkit-font-smoothing:antialiased;
}
body::before,body::after{
  content:"";
  position:fixed;
  inset:0;
  pointer-events:none;
  z-index:-1;
  transition:opacity .3s ease;
}
/* Crisp pure-CSS cosmic starfield */
body::before{
  background-image:
    radial-gradient(1.2px 1.2px at 18px 26px,rgba(255,255,255,.85),transparent 65%),
    radial-gradient(1px 1px at 94px 112px,rgba(0,229,255,.72),transparent 65%),
    radial-gradient(1.5px 1.5px at 176px 54px,rgba(255,255,255,.65),transparent 65%),
    radial-gradient(1px 1px at 248px 186px,rgba(192,132,252,.78),transparent 65%),
    radial-gradient(1.2px 1.2px at 62px 218px,rgba(255,255,255,.55),transparent 65%),
    radial-gradient(1px 1px at 292px 84px,rgba(255,255,255,.75),transparent 65%),
    radial-gradient(1.4px 1.4px at 142px 264px,rgba(0,229,255,.58),transparent 65%),
    radial-gradient(1px 1px at 346px 242px,rgba(255,255,255,.6),transparent 65%);
  background-size:373px 293px;
  opacity:.72;
}
/* Soft magenta & cyan nebula glows */
body::after{
  background:
    radial-gradient(62% 52% at 12% 14%,rgba(184,41,221,0.24),transparent 62%),
    radial-gradient(56% 48% at 88% 18%,rgba(0,229,255,0.18),transparent 60%),
    radial-gradient(52% 48% at 78% 88%,rgba(184,41,221,0.18),transparent 62%),
    radial-gradient(48% 44% at 18% 84%,rgba(0,229,255,0.14),transparent 60%);
  opacity:1;
}
html[data-theme="clear"] body::before{opacity:.14}
html[data-theme="clear"] body::after{
  background:
    radial-gradient(68% 58% at 18% 18%,rgba(0,229,255,0.26),transparent 60%),
    radial-gradient(64% 56% at 84% 24%,rgba(184,41,221,0.28),transparent 60%),
    radial-gradient(58% 52% at 52% 88%,rgba(99,102,241,0.22),transparent 62%);
}
html[data-theme="minimal"] body::before,
html[data-theme="minimal"] body::after{opacity:0}

/* Floating translucent pill top bar */
header.top-pill{
  position:fixed;
  top:14px;
  left:50%;
  transform:translateX(-50%);
  width:min(1408px,calc(100% - 28px));
  z-index:40;
  display:flex;
  align-items:center;
  gap:10px;
  padding:8px 12px 8px 14px;
  border-radius:999px;
  background:var(--glass-pill);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border-pill);
  box-shadow:0 12px 36px rgba(0,0,0,0.42),inset 0 1px 0 rgba(255,255,255,0.10);
}
.brand{
  display:inline-flex;
  align-items:center;
  gap:9px;
  font-weight:700;
  font-size:13px;
  letter-spacing:.25px;
  white-space:nowrap;
  padding:5px 11px 5px 8px;
  border-radius:999px;
  background:rgba(255,255,255,0.05);
  border:1px solid rgba(255,255,255,0.10);
}
.brand-dot{
  width:10px;height:10px;border-radius:50%;
  background:linear-gradient(135deg,var(--magenta),var(--cyan));
  box-shadow:0 0 12px var(--cyan),0 0 20px rgba(184,41,221,0.7);
}
nav.tabs{
  display:flex;
  align-items:center;
  gap:4px;
  overflow-x:auto;
  scrollbar-width:none;
  flex:1;
  min-width:0;
}
nav.tabs::-webkit-scrollbar{display:none}
nav.tabs button{
  background:transparent;
  border:1px solid transparent;
  color:var(--muted);
  padding:6px 11px;
  border-radius:999px;
  cursor:pointer;
  font-weight:600;
  font-size:12px;
  white-space:nowrap;
  transition:all .16s ease;
}
nav.tabs button:hover{
  color:var(--text);
  background:rgba(255,255,255,0.06);
  border-color:rgba(255,255,255,0.12);
}
nav.tabs button.active{
  background:linear-gradient(135deg,rgba(184,41,221,0.28),rgba(0,229,255,0.18));
  color:#fff;
  border-color:rgba(0,229,255,0.42);
  box-shadow:0 0 16px rgba(0,229,255,0.18),inset 0 1px 0 rgba(255,255,255,0.16);
}
.top-actions{display:flex;align-items:center;gap:8px;flex-shrink:0}
.theme-pill{
  display:inline-flex;align-items:center;gap:6px;
  padding:6px 11px;border-radius:999px;
  background:rgba(255,255,255,0.06);
  border:1px solid rgba(255,255,255,0.14);
  color:var(--text);font-size:12px;font-weight:600;
  cursor:pointer;white-space:nowrap;transition:all .16s ease;
}
.theme-pill:hover{
  border-color:rgba(0,229,255,0.45);
  box-shadow:0 0 14px rgba(0,229,255,0.18);
}
.theme-pill kbd{
  font:700 10px/1 ui-monospace,SFMono-Regular,monospace;
  padding:2px 5px;border-radius:5px;
  background:rgba(0,229,255,0.14);
  color:var(--cyan);
  border:1px solid rgba(0,229,255,0.32);
}
.mp-pill{
  display:inline-flex;align-items:center;gap:7px;
  padding:3px 11px 3px 4px;border-radius:999px;
  background:rgba(184,41,221,0.14);
  border:1px solid rgba(192,132,252,0.38);
  color:#f3e8ff;font-size:12px;font-weight:600;white-space:nowrap;
}
.mp-avatar{
  width:24px;height:24px;border-radius:50%;
  display:inline-flex;align-items:center;justify-content:center;
  font-size:11px;font-weight:800;color:#07080f;
  background:linear-gradient(135deg,var(--cyan),var(--magenta));
  box-shadow:0 0 10px rgba(0,229,255,0.35);
}

/* Main Hyprland-tiled container */
main{
  max-width:1408px;
  margin:0 auto;
  display:flex;
  flex-direction:column;
  gap:var(--gap);
}
.tile{
  background:var(--glass);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);
  border-radius:var(--radius);
  box-shadow:0 8px 28px rgba(0,0,0,0.32),inset 0 1px 0 rgba(255,255,255,0.08);
  transition:border-color .18s ease,box-shadow .18s ease,transform .18s ease;
}
.tile:hover{
  border-color:rgba(0,229,255,0.32);
  box-shadow:0 12px 34px rgba(0,0,0,0.40),0 0 22px rgba(0,229,255,0.10),0 0 18px rgba(184,41,221,0.08),inset 0 1px 0 rgba(255,255,255,0.14);
}
.command-bar{
  display:flex;
  align-items:center;
  gap:12px;
  flex-wrap:wrap;
  padding:10px 14px;
}
.search{flex:1;min-width:240px}
.search input{
  width:100%;
  background:var(--glass-input);
  border:1px solid var(--border);
  color:var(--text);
  padding:8px 14px;
  border-radius:999px;
  outline:none;
  font-size:13px;
  transition:border-color .16s ease,box-shadow .16s ease;
}
.search input:focus{
  border-color:var(--cyan);
  box-shadow:0 0 0 3px rgba(0,229,255,0.14);
}
.btn{
  background:rgba(255,255,255,0.06);
  color:var(--text);
  border:1px solid var(--border);
  padding:7px 14px;
  border-radius:999px;
  cursor:pointer;
  font-weight:600;
  font-size:12.5px;
  transition:all .16s ease;
}
.btn:hover{
  border-color:rgba(0,229,255,0.45);
  color:#fff;
  box-shadow:0 0 14px rgba(0,229,255,0.18);
}
.btn-accent{
  background:linear-gradient(135deg,var(--magenta),#9333ea 55%,rgba(0,229,255,0.85));
  color:#fff;
  border-color:rgba(255,255,255,0.22);
  box-shadow:0 4px 18px rgba(184,41,221,0.32);
}
.btn-accent:hover{
  filter:brightness(1.1);
  box-shadow:0 6px 22px rgba(0,229,255,0.28),0 0 18px rgba(184,41,221,0.38);
}
.badge{
  display:inline-flex;align-items:center;gap:6px;
  padding:4px 10px;border-radius:999px;
  font-size:11.5px;font-weight:600;
  background:rgba(255,255,255,0.06);
  border:1px solid var(--border);
  color:var(--text);
}
.badge-ok{border-color:rgba(52,211,153,0.45);color:var(--ok);background:rgba(52,211,153,0.10)}
.badge-hw{border-color:rgba(0,229,255,0.42);color:var(--cyan);background:rgba(0,229,255,0.10)}
.badge-mp{border-color:rgba(192,132,252,0.45);color:var(--accent);background:rgba(184,41,221,0.14)}

.tab-pane{display:none;flex-direction:column;gap:var(--gap)}
.tab-pane.active{display:flex}

.hero{
  background:linear-gradient(135deg,rgba(184,41,221,0.18),rgba(0,229,255,0.09) 55%,var(--glass));
  padding:20px 22px;
  display:flex;
  flex-wrap:wrap;
  justify-content:space-between;
  align-items:center;
  gap:16px;
}
.hero-title{font-size:21px;font-weight:800;letter-spacing:-.2px}
.hero-sub{color:var(--muted);margin-top:4px;font-size:13px}

.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:var(--gap)}
.stat{
  background:var(--glass);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);
  border-radius:var(--radius);
  padding:15px 16px;
  box-shadow:0 8px 24px rgba(0,0,0,0.28),inset 0 1px 0 rgba(255,255,255,0.08);
  transition:border-color .18s ease,box-shadow .18s ease,transform .18s ease;
}
.stat:hover{
  border-color:rgba(184,41,221,0.45);
  box-shadow:0 10px 28px rgba(0,0,0,0.36),0 0 20px rgba(184,41,221,0.16);
  transform:translateY(-1px);
}
.stat .k{font-size:11px;text-transform:uppercase;color:var(--muted);letter-spacing:.7px;font-weight:600}
.stat .v{
  font-size:24px;font-weight:800;margin-top:5px;
  background:linear-gradient(135deg,#fff,var(--cyan) 65%,var(--accent));
  -webkit-background-clip:text;background-clip:text;color:transparent;
}

.panel-tile{padding:18px}
.panel-tile h2{
  font-size:15px;font-weight:700;letter-spacing:.15px;
  margin-bottom:14px;
  display:flex;align-items:center;justify-content:space-between;gap:10px;
}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:var(--gap)}
.card{
  background:rgba(255,255,255,0.035);
  border:1px solid rgba(255,255,255,0.11);
  border-radius:14px;
  padding:14px;
  display:flex;flex-direction:column;gap:8px;
  transition:all .18s ease;
}
.card:hover{
  border-color:rgba(0,229,255,0.44);
  background:rgba(0,229,255,0.05);
  box-shadow:0 8px 24px rgba(0,229,255,0.10),0 0 16px rgba(184,41,221,0.10);
  transform:translateY(-2px);
}
.card .title{font-weight:700;font-size:14px}
.card .sub{color:var(--muted);font-size:12px}
.progress{height:4px;background:rgba(255,255,255,0.09);border-radius:999px;overflow:hidden;margin-top:2px}
.progress>div{height:100%;background:linear-gradient(90deg,var(--magenta),var(--cyan));box-shadow:0 0 10px var(--cyan)}

.table-wrap{overflow-x:auto;border-radius:12px;border:1px solid rgba(255,255,255,0.09)}
table{width:100%;border-collapse:collapse;background:rgba(8,10,18,0.32)}
th,td{text-align:left;padding:10px 13px;border-bottom:1px solid rgba(255,255,255,0.07);font-size:13px}
tr:last-child td{border-bottom:none}
tbody tr:hover{background:rgba(0,229,255,0.05)}
th{
  color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.6px;
  background:rgba(255,255,255,0.04);
}
.upload-zone{
  border:1.5px dashed rgba(0,229,255,0.38);
  border-radius:var(--radius);
  padding:28px;
  text-align:center;
  background:linear-gradient(135deg,rgba(184,41,221,0.08),rgba(0,229,255,0.05));
}
.upload-zone input,.upload-zone select{
  background:var(--glass-input);
  border:1px solid var(--border);
  color:var(--text);
  padding:9px 12px;
  border-radius:10px;
  margin:4px;
  outline:none;
}
.upload-zone input:focus,.upload-zone select:focus{border-color:var(--cyan)}

/* Floating Bottleglass audio player dock */
.player-bar{
  position:fixed;
  left:50%;
  bottom:14px;
  transform:translateX(-50%);
  width:min(1408px,calc(100% - 28px));
  z-index:35;
  background:var(--glass-strong);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border-pill);
  border-radius:999px;
  padding:9px 16px;
  display:flex;
  align-items:center;
  gap:14px;
  box-shadow:0 12px 36px rgba(0,0,0,0.48),inset 0 1px 0 rgba(255,255,255,0.12);
}
.player-track{min-width:190px}
.player-track .t{font-weight:700;font-size:13px}
.player-track .a{font-size:11px;color:var(--muted)}
.player-bar input[type=range]{flex:1;accent-color:var(--cyan)}
.toast{
  position:fixed;right:20px;bottom:84px;
  background:var(--glass-strong);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid rgba(0,229,255,0.45);
  color:var(--text);
  padding:10px 16px;border-radius:999px;font-size:13px;display:none;z-index:50;
  box-shadow:0 10px 30px rgba(0,0,0,0.45),0 0 18px rgba(0,229,255,0.22);
}
</style>
</head>
<body>
<header class="top-pill">
  <div class="brand"><span class="brand-dot"></span><span>Brootlite / Qupid Media Cloud</span></div>
  <nav class="tabs" id="tabNav">
    <button class="active" data-tab="home">Home</button>
    <button data-tab="video">Movies &amp; TV</button>
    <button data-tab="music">Music &amp; Koito</button>
    <button data-tab="books">Books</button>
    <button data-tab="livetv">Live TV</button>
    <button data-tab="upload">Upload &amp; Docs</button>
    <button data-tab="tracearr">Live Streams (Tracearr)</button>
  </nav>
  <div class="top-actions">
    <button class="theme-pill" id="btnThemeToggle" title="Cycle Bottleglass theme (T)">
      <span id="themeLabel">Bottleglass Starfield</span> <kbd>T</kbd>
    </button>
    <span class="mp-pill" id="multipassBadge"><span class="mp-avatar">AD</span>Multipass: admin</span>
  </div>
</header>

<main>
  <div class="tile command-bar">
    <div class="search"><input id="globalSearch" type="search" placeholder="Search movies, shows, FLAC, books, channels, docs..."></div>
    <span class="badge badge-hw">HW: {{HW_ACCEL}}</span>
    <button class="btn" id="btnWatchParty">Watch Party</button>
    <button class="btn btn-accent" onclick="switchTab('upload')">+ Upload Media</button>
    <button class="btn" onclick="refreshAll()">Refresh</button>
  </div>

  <section id="tab-home" class="tab-pane active">
    <div class="tile hero">
      <div>
        <div class="hero-title">{{SERVER_NAME}}</div>
        <div class="hero-sub">Unified SexOS Media Cloud &bull; Jellyfin + OpenSubsonic + Koito + OPDS 2.0 + Audiobookshelf + Dispatcharr DVR + Tracearr ({{VERSION}})</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <span class="badge badge-ok">CoW Reflink Ready</span>
        <span class="badge badge-mp">Zero-CDN SPA</span>
      </div>
    </div>
    <div class="stats" id="summaryStats"></div>
    <div class="tile panel-tile">
      <h2>Continue Watching</h2>
      <div class="grid" id="continueGrid"></div>
    </div>
    <div class="tile panel-tile">
      <h2>Recent Ingest &amp; CoW-Reflink Activity</h2>
      <div class="table-wrap">
        <table><thead><tr><th>Title</th><th>Class</th><th>Source</th><th>Container</th><th>Path</th></tr></thead><tbody id="recentIngestBody"></tbody></table>
      </div>
    </div>
  </section>

  <section id="tab-video" class="tab-pane">
    <div class="tile panel-tile">
      <h2>Movies &amp; TV Library</h2>
      <div class="grid" id="videoGrid"></div>
    </div>
  </section>

  <section id="tab-music" class="tab-pane">
    <div class="tile panel-tile">
      <h2>Music Tracks</h2>
      <div class="grid" id="musicGrid"></div>
    </div>
    <div class="tile panel-tile">
      <h2>Koito Scrobble Feed</h2>
      <div class="table-wrap">
        <table><thead><tr><th>Track</th><th>Artist</th><th>Album</th><th>Status</th></tr></thead><tbody id="scrobbleBody"></tbody></table>
      </div>
    </div>
  </section>

  <section id="tab-books" class="tab-pane">
    <div class="tile panel-tile">
      <h2>Books, Comics &amp; Audiobooks</h2>
      <div class="grid" id="booksGrid"></div>
    </div>
  </section>

  <section id="tab-livetv" class="tab-pane">
    <div class="tile panel-tile">
      <h2>Live TV Channels &amp; Now/Next EPG <span class="badge badge-hw" id="tunerBadge">Tuners: 0/4</span></h2>
      <div class="grid" id="channelsGrid"></div>
    </div>
    <div class="tile panel-tile">
      <h2>Scheduled &amp; Active DVR Recordings</h2>
      <div class="table-wrap">
        <table><thead><tr><th>Title</th><th>Channel</th><th>State</th><th>Output</th></tr></thead><tbody id="dvrBody"></tbody></table>
      </div>
    </div>
  </section>

  <section id="tab-upload" class="tab-pane">
    <div class="tile upload-zone">
      <div style="font-weight:700;font-size:16px;margin-bottom:6px">Unified Media &amp; Document Upload</div>
      <div style="color:var(--muted);margin-bottom:12px">Auto-classifies Movies, Episodes, FLAC/MP3, Photos, EPUB/CBZ/PDF, Audiobooks &amp; Documents</div>
      <input id="upFilename" type="text" placeholder="Filename (e.g. Dune.2024.2160p.HEVC.mkv)">
      <select id="upCategory"><option value="">Auto-Detect</option><option value="movie">Movie</option><option value="episode">Episode</option><option value="music">Music</option><option value="photo">Photo</option><option value="book">Book</option><option value="audiobook">Audiobook</option><option value="document">Document</option></select>
      <button class="btn btn-accent" id="btnUploadSubmit">Ingest File</button>
    </div>
    <div class="tile panel-tile">
      <h2>Documents</h2>
      <div class="grid" id="docsGrid"></div>
    </div>
    <div class="tile panel-tile">
      <h2>Photos &amp; Home Videos</h2>
      <div class="grid" id="photosGrid"></div>
    </div>
  </section>

  <section id="tab-tracearr" class="tab-pane">
    <div class="stats" id="tracearrStats"></div>
    <div class="tile panel-tile">
      <h2>Live Active Stream Sessions</h2>
      <div class="table-wrap">
        <table><thead><tr><th>User</th><th>Device</th><th>Item</th><th>Method / HW</th><th>Bitrate</th><th>Bandwidth</th></tr></thead><tbody id="sessionsBody"></tbody></table>
      </div>
    </div>
    <div class="tile panel-tile">
      <h2>Watch-Time Leaderboard</h2>
      <div class="table-wrap">
        <table><thead><tr><th>User</th><th>Watch Time</th><th>Sessions</th><th>Direct Play</th><th>Transcodes</th></tr></thead><tbody id="leaderboardBody"></tbody></table>
      </div>
    </div>
  </section>
</main>

<div class="player-bar">
  <button class="btn btn-accent" id="btnPlayPause">Play</button>
  <div class="player-track"><div class="t" id="playerTitle">No track selected</div><div class="a" id="playerArtist">Select a track in Music tab</div></div>
  <input id="playerSeek" type="range" min="0" max="100" value="0">
  <button class="btn" id="btnScrobble">Scrobble (Koito)</button>
</div>
<div class="toast" id="toast"></div>

<script>
const $=id=>document.getElementById(id);
const THEMES=[
  {id:'starfield',label:'Bottleglass Starfield'},
  {id:'clear',label:'Pure Clear Blur'},
  {id:'minimal',label:'Minimal Dark'}
];
let themeIdx=0;
function applyTheme(idx){
  themeIdx=((idx%THEMES.length)+THEMES.length)%THEMES.length;
  const t=THEMES[themeIdx];
  document.documentElement.setAttribute('data-theme',t.id);
  const lbl=$('themeLabel');if(lbl)lbl.textContent=t.label;
  try{localStorage.setItem('sexos.bottleglass.theme',t.id);}catch{}
}
(function initTheme(){
  try{
    const saved=localStorage.getItem('sexos.bottleglass.theme');
    const found=THEMES.findIndex(t=>t.id===saved);
    applyTheme(found>=0?found:0);
  }catch{applyTheme(0);}
})();
$('btnThemeToggle').onclick=()=>{applyTheme(themeIdx+1);toast('Theme: '+THEMES[themeIdx].label);};
document.addEventListener('keydown',e=>{
  if((e.key==='t'||e.key==='T')&&!e.metaKey&&!e.ctrlKey&&!e.altKey){
    const tag=(document.activeElement&&document.activeElement.tagName)||'';
    if(tag!=='INPUT'&&tag!=='TEXTAREA'&&tag!=='SELECT'){
      applyTheme(themeIdx+1);toast('Theme: '+THEMES[themeIdx].label);
    }
  }
});

let currentTrack=null,playing=false;
function toast(msg){const t=$('toast');t.textContent=msg;t.style.display='block';clearTimeout(t._tm);t._tm=setTimeout(()=>t.style.display='none',3200);}
function switchTab(name){
  document.querySelectorAll('#tabNav button').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.toggle('active',p.id==='tab-'+name));
}
document.querySelectorAll('#tabNav button').forEach(b=>b.onclick=()=>switchTab(b.dataset.tab));

async function getJson(url){try{const r=await fetch(url);return r.ok?await r.json():null;}catch{return null;}}

function playTrack(id,title,artist){
  currentTrack={id,title,artist};playing=true;
  $('playerTitle').textContent=title;$('playerArtist').textContent=artist;$('btnPlayPause').textContent='Pause';
  toast('Now playing: '+title);
}
$('btnPlayPause').onclick=()=>{if(!currentTrack)return;playing=!playing;$('btnPlayPause').textContent=playing?'Pause':'Play';};
$('btnScrobble').onclick=async()=>{
  if(!currentTrack){toast('Select a track first');return;}
  await fetch('/rest/scrobble.view?id='+currentTrack.id+'&submission=true&f=json');
  toast('Scrobbled '+currentTrack.title+' to Koito');refreshAll();
};
$('btnWatchParty').onclick=async()=>{
  const r=await fetch('/api/v1/watch-party',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({item_id:1,start_secs:0,host:'admin'})});
  if(r.ok){const d=await r.json();if(navigator.clipboard)navigator.clipboard.writeText(d.join_url).catch(()=>{});toast('Watch Party ready: '+d.room_id);}
};
$('btnUploadSubmit').onclick=async()=>{
  const filename=$('upFilename').value.trim();if(!filename){toast('Enter a filename');return;}
  const category=$('upCategory').value;
  const r=await fetch('/api/v1/upload',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename,category,size_bytes:4096})});
  if(r.ok){const d=await r.json();toast('Ingested '+d.title+' as '+d.class);$('upFilename').value='';refreshAll();}
  else toast('Upload rejected');
};

async function refreshAll(){
  const [sum,items,resume,ing,iptv,dvr,sess,hist,docs,photos,scrob]=await Promise.all([
    getJson('/api/v1/library/summary'),
    getJson('/Users/1/Items'),
    getJson('/Users/1/Items/Resume'),
    getJson('/api/v1/ingest/history'),
    getJson('/api/v1/iptv/channels'),
    getJson('/api/v1/dvr/recordings'),
    getJson('/api/v1/analytics/sessions'),
    getJson('/api/v1/analytics/history'),
    getJson('/api/v1/documents'),
    getJson('/api/v1/photos'),
    getJson('/api/v1/koito/scrobbles')
  ]);
  if(sum){
    $('summaryStats').innerHTML=[
      ['Movies',sum.movies],['Series / Eps',sum.series+' / '+sum.episodes],['Music Tracks',sum.tracks],
      ['Books / Audio',sum.books+' / '+sum.audiobooks],['Photos / Docs',sum.photos+' / '+sum.documents],['Live Channels',sum.live_channels]
    ].map(([k,v])=>`<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
  }
  if(resume&&resume.Items){
    $('continueGrid').innerHTML=resume.Items.length?resume.Items.map(it=>`<div class="card"><div class="title">${it.Name}</div><div class="sub">${it.Type}</div><div class="progress"><div style="width:45%"></div></div></div>`).join(''):'<div class="sub">No in-progress items yet.</div>';
  }
  if(ing&&ing.records){
    $('recentIngestBody').innerHTML=ing.records.map(r=>`<tr><td>${r.title}</td><td><span class="badge">${r.class}</span></td><td>${r.source}</td><td>${r.container}</td><td style="color:var(--muted)">${r.path}</td></tr>`).join('')||'<tr><td colspan="5" style="color:var(--muted)">No ingest records yet.</td></tr>';
  }
  if(items&&items.Items){
    const vids=items.Items.filter(i=>i.Type==='Movie'||i.Type==='Series'||i.Type==='Episode');
    $('videoGrid').innerHTML=vids.map(i=>`<div class="card"><div class="title">${i.Name}</div><div class="sub">${i.Type} &bull; ID ${i.Id}</div></div>`).join('')||'<div class="sub">No movies or TV shows indexed.</div>';
    const tracks=items.Items.filter(i=>i.Type==='Audio');
    $('musicGrid').innerHTML=tracks.map(i=>`<div class="card"><div class="title">${i.Name}</div><div class="sub">Audio Track</div><button class="btn" onclick="playTrack('${i.Id}','${i.Name.replace(/'/g,'')}','Library')">Play</button></div>`).join('')||'<div class="sub">No music tracks indexed.</div>';
    const bks=items.Items.filter(i=>i.Type==='Book'||i.Type==='AudioBook');
    $('booksGrid').innerHTML=bks.map(i=>`<div class="card"><div class="title">${i.Name}</div><div class="sub">${i.Type}</div></div>`).join('')||'<div class="sub">No books or audiobooks indexed.</div>';
  }
  if(scrob&&scrob.scrobbles){
    $('scrobbleBody').innerHTML=scrob.scrobbles.map(s=>`<tr><td>${s.track}</td><td>${s.artist}</td><td>${s.album}</td><td><span class="badge badge-ok">${s.submission?'Scrobbled':'Now Playing'}</span></td></tr>`).join('')||'<tr><td colspan="4" style="color:var(--muted)">No scrobbles yet.</td></tr>';
  }
  if(iptv){
    $('tunerBadge').textContent='Tuners: '+iptv.active_tuners+'/'+iptv.tuner_count;
    $('channelsGrid').innerHTML=(iptv.channels||[]).map(c=>`<div class="card"><div class="title">${c.guide_number} &middot; ${c.name}</div><div class="sub">${c.group||'General'} ${c.hd?'&bull; HD':''}</div><div class="sub">Now: ${c.now?c.now.title:'Live Stream'}</div></div>`).join('')||'<div class="sub">No IPTV channels loaded.</div>';
  }
  if(dvr&&dvr.recordings){
    $('dvrBody').innerHTML=dvr.recordings.map(r=>`<tr><td>${r.title}</td><td>${r.guide_number}</td><td><span class="badge badge-mp">${r.state}</span></td><td style="color:var(--muted)">${r.output_path}</td></tr>`).join('')||'<tr><td colspan="4" style="color:var(--muted)">No DVR recordings scheduled.</td></tr>';
  }
  if(docs&&docs.documents){
    $('docsGrid').innerHTML=docs.documents.map(d=>`<div class="card"><div class="title">${d.title}</div><div class="sub">${d.format.toUpperCase()} &bull; ${d.author}</div></div>`).join('')||'<div class="sub">No documents uploaded yet.</div>';
  }
  if(photos&&photos.photos){
    $('photosGrid').innerHTML=photos.photos.map(p=>`<div class="card"><div class="title">${p.title}</div><div class="sub">${p.album} &bull; ${p.width}x${p.height}</div></div>`).join('')||'<div class="sub">No photos uploaded yet.</div>';
  }
  if(sess){
    $('tracearrStats').innerHTML=[
      ['Active Streams',sess.active_count],['Total Bandwidth',(sess.total_bandwidth_kbps/1000).toFixed(1)+' Mbps'],
      ['Direct Play',sess.direct_play_count],['Remux',sess.remux_count],['HW Transcodes',sess.transcode_count]
    ].map(([k,v])=>`<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('sessionsBody').innerHTML=(sess.sessions||[]).map(s=>`<tr><td>${s.username}</td><td>${s.device_name}</td><td>${s.item_title}</td><td><span class="badge badge-hw">${s.method}</span></td><td>${s.bitrate_kbps} kbps</td><td>${s.bandwidth_kbps} kbps</td></tr>`).join('')||'<tr><td colspan="6" style="color:var(--muted)">No active stream sessions.</td></tr>';
  }
  if(hist&&hist.leaderboard){
    $('leaderboardBody').innerHTML=hist.leaderboard.map(l=>`<tr><td>${l.username}</td><td>${Math.round(l.total_watch_secs/60)} min</td><td>${l.sessions_count}</td><td>${l.direct_play_count}</td><td>${l.transcode_count}</td></tr>`).join('')||'<tr><td colspan="5" style="color:var(--muted)">No watch history recorded yet.</td></tr>';
  }
}
refreshAll();
</script>
</body>
</html>
"##;
