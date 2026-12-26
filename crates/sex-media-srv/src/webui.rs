// SPDX-License-Identifier: GPL-3.0-only
//! Uniform Brootlite / Qupid Media Cloud WebUI (`webui`).
//!
//! Zero-CDN, `#![no_std]` + `alloc` embedded HTML5/CSS/JS unified media application
//! matching the SexOS dark-mode design language (`#0d0f14` surface, `#c084fc` accent).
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

use crate::catalog::{Catalog, UserId};
use crate::http::{HttpRequest, HttpResponse, Method, ServerConfig};
use crate::json::{self, JsonBuf};
use alloc::format;
use alloc::string::String;

fn require_user(catalog: &Catalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    req.auth_token()
        .and_then(|t| catalog.user_by_token(&t))
        .ok_or_else(|| HttpResponse::unauthorized("authentication required"))
}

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
        let uid = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_create_watch_party(catalog, cfg, uid, req));
    }

    if path == "/api/v1/koito/scrobbles" && req.method == Method::Get {
        let uid = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_koito_scrobbles(catalog, uid));
    }

    None
}

fn handle_create_watch_party(
    catalog: &Catalog,
    cfg: &ServerConfig,
    caller_uid: UserId,
    req: &HttpRequest,
) -> HttpResponse {
    let body = req.body_str();
    let item_id = json::extract_u64(body, "item_id").unwrap_or(0);
    let start_secs = json::extract_u64(body, "start_secs").unwrap_or(0);
    // Bind Watch-Party host strictly to the authenticated caller (never default_user_id()).
    let host = catalog
        .user(caller_uid)
        .map(|u| u.username.clone())
        .unwrap_or_else(|| format!("user-{}", caller_uid.0));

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

fn handle_koito_scrobbles(catalog: &Catalog, caller_uid: UserId) -> HttpResponse {
    let is_admin = catalog.is_admin(caller_uid);
    let visible: alloc::vec::Vec<_> = catalog
        .scrobble_history()
        .iter()
        .filter(|s| is_admin || s.user_id == caller_uid)
        .collect();
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_u64("total", visible.len() as u64);
    j.field_array("scrobbles", |j| {
        for s in visible.iter().rev().take(50) {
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

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

/// Render the self-contained Brootlite / Qupid Media Cloud HTML5/CSS/JS SPA.
pub fn render_webui_html(cfg: &ServerConfig) -> String {
    let safe_name = escape_html(&cfg.server_name);
    let safe_version = escape_html(cfg.version);
    let mut html = String::with_capacity(WEBUI_TEMPLATE.len() + 128);
    html.push_str(
        &WEBUI_TEMPLATE
            .replace("{{SERVER_NAME}}", &safe_name)
            .replace("{{HW_ACCEL}}", cfg.hw_accel.as_str())
            .replace("{{VERSION}}", &safe_version),
    );
    html
}

const WEBUI_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{SERVER_NAME}} — Brootlite / Qupid Media Cloud</title>
<style>
:root{--bg:#0d0f14;--panel:#151923;--panel2:#1b2030;--border:#262d40;--accent:#c084fc;--accent2:#38bdf8;--ok:#34d399;--warn:#fbbf24;--err:#f87171;--text:#f1f5f9;--muted:#94a3b8}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Ubuntu,sans-serif;min-height:100vh;padding-bottom:84px}
header{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:14px;padding:12px 20px;background:rgba(13,15,20,.92);backdrop-filter:blur(10px);border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px;letter-spacing:.2px}
.brand-dot{width:12px;height:12px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 0 12px var(--accent)}
.search{flex:1;max-width:420px}
.search input{width:100%;background:var(--panel);border:1px solid var(--border);color:var(--text);padding:8px 12px;border-radius:8px;outline:none}
.search input:focus{border-color:var(--accent)}
.spacer{flex:1}
.btn{background:var(--panel2);color:var(--text);border:1px solid var(--border);padding:7px 12px;border-radius:8px;cursor:pointer;font-weight:600;font-size:13px;transition:.15s}
.btn:hover{border-color:var(--accent);color:var(--accent)}
.btn-accent{background:var(--accent);color:#0d0f14;border-color:var(--accent)}
.btn-accent:hover{filter:brightness(1.1);color:#0d0f14}
.badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:var(--panel2);border:1px solid var(--border)}
.badge-mp{border-color:rgba(192,132,252,.45);color:var(--accent)}
.badge-ok{border-color:rgba(52,211,153,.4);color:var(--ok)}
.badge-hw{border-color:rgba(56,189,248,.4);color:var(--accent2)}
nav.tabs{display:flex;gap:6px;padding:10px 20px;overflow-x:auto;border-bottom:1px solid var(--border);background:var(--panel)}
nav.tabs button{background:transparent;border:1px solid transparent;color:var(--muted);padding:8px 14px;border-radius:8px;cursor:pointer;font-weight:600;white-space:nowrap}
nav.tabs button.active{background:rgba(192,132,252,.14);color:var(--accent);border-color:rgba(192,132,252,.35)}
main{max-width:1360px;margin:0 auto;padding:20px}
.tab-pane{display:none}
.tab-pane.active{display:block}
.hero{background:linear-gradient(135deg,rgba(192,132,252,.16),rgba(56,189,248,.08) 60%,var(--panel));border:1px solid var(--border);border-radius:14px;padding:22px;margin-bottom:20px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:16px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:22px}
.stat{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px}
.stat .k{font-size:11px;text-transform:uppercase;color:var(--muted);letter-spacing:.6px}
.stat .v{font-size:24px;font-weight:700;margin-top:4px;color:var(--accent)}
h2{font-size:16px;margin:18px 0 12px;display:flex;align-items:center;justify-content:space-between}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:8px;transition:.15s}
.card:hover{border-color:rgba(192,132,252,.5);transform:translateY(-1px)}
.card .title{font-weight:700;font-size:14px}
.card .sub{color:var(--muted);font-size:12px}
.progress{height:4px;background:var(--panel2);border-radius:4px;overflow:hidden}
.progress>div{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2))}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden}
th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--border);font-size:13px}
th{color:var(--muted);font-size:11px;text-transform:uppercase;background:var(--panel2)}
.upload-zone{border:2px dashed rgba(192,132,252,.4);border-radius:14px;padding:28px;text-align:center;background:rgba(192,132,252,.05);margin-bottom:18px}
.upload-zone input,.upload-zone select{background:var(--panel2);border:1px solid var(--border);color:var(--text);padding:8px 10px;border-radius:8px;margin:4px}
.player-bar{position:fixed;left:0;right:0;bottom:0;z-index:30;background:rgba(21,25,35,.96);backdrop-filter:blur(12px);border-top:1px solid var(--border);padding:10px 20px;display:flex;align-items:center;gap:14px}
.player-track{min-width:190px}
.player-track .t{font-weight:700;font-size:13px}
.player-track .a{font-size:11px;color:var(--muted)}
.player-bar input[type=range]{flex:1;accent-color:var(--accent)}
.toast{position:fixed;right:20px;bottom:92px;background:var(--panel2);border:1px solid var(--accent);color:var(--text);padding:10px 14px;border-radius:10px;font-size:13px;display:none;z-index:40}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="brand-dot"></span><span>Brootlite / Qupid Media Cloud</span></div>
  <div class="search"><input id="globalSearch" type="search" placeholder="Search movies, shows, FLAC, books, channels, docs..."></div>
  <div class="spacer"></div>
  <span class="badge badge-hw">HW: {{HW_ACCEL}}</span>
  <button class="btn" id="btnWatchParty">Watch Party</button>
  <span class="badge badge-mp" id="multipassBadge">Multipass: admin</span>
</header>

<nav class="tabs" id="tabNav">
  <button class="active" data-tab="home">Home / Continue Watching</button>
  <button data-tab="video">Movies &amp; TV</button>
  <button data-tab="music">Music &amp; Koito</button>
  <button data-tab="books">Books &amp; Audiobooks</button>
  <button data-tab="livetv">Live TV &amp; EPG/DVR</button>
  <button data-tab="upload">Unified Upload &amp; Docs</button>
  <button data-tab="tracearr">Live Streams (Tracearr)</button>
</nav>

<main>
  <section id="tab-home" class="tab-pane active">
    <div class="hero">
      <div>
        <div style="font-size:20px;font-weight:800">{{SERVER_NAME}}</div>
        <div style="color:var(--muted);margin-top:4px">Unified SexOS Media Cloud &bull; Jellyfin + OpenSubsonic + Koito + OPDS 2.0 + Audiobookshelf + Dispatcharr DVR + Tracearr ({{VERSION}})</div>
      </div>
      <div style="display:flex;gap:8px">
        <button class="btn btn-accent" onclick="switchTab('upload')">+ Upload Media</button>
        <button class="btn" onclick="refreshAll()">Refresh</button>
      </div>
    </div>
    <div class="stats" id="summaryStats"></div>
    <h2>Continue Watching</h2>
    <div class="grid" id="continueGrid"></div>
    <h2>Recent Ingest &amp; CoW-Reflink Activity</h2>
    <table><thead><tr><th>Title</th><th>Class</th><th>Source</th><th>Container</th><th>Path</th></tr></thead><tbody id="recentIngestBody"></tbody></table>
  </section>

  <section id="tab-video" class="tab-pane">
    <h2>Movies &amp; TV Library</h2>
    <div class="grid" id="videoGrid"></div>
  </section>

  <section id="tab-music" class="tab-pane">
    <h2>Music Tracks</h2>
    <div class="grid" id="musicGrid"></div>
    <h2>Koito Scrobble Feed</h2>
    <table><thead><tr><th>Track</th><th>Artist</th><th>Album</th><th>Status</th></tr></thead><tbody id="scrobbleBody"></tbody></table>
  </section>

  <section id="tab-books" class="tab-pane">
    <h2>Books, Comics &amp; Audiobooks</h2>
    <div class="grid" id="booksGrid"></div>
  </section>

  <section id="tab-livetv" class="tab-pane">
    <h2>Live TV Channels &amp; Now/Next EPG <span class="badge" id="tunerBadge">Tuners: 0/4</span></h2>
    <div class="grid" id="channelsGrid"></div>
    <h2>Scheduled &amp; Active DVR Recordings</h2>
    <table><thead><tr><th>Title</th><th>Channel</th><th>State</th><th>Output</th></tr></thead><tbody id="dvrBody"></tbody></table>
  </section>

  <section id="tab-upload" class="tab-pane">
    <div class="upload-zone">
      <div style="font-weight:700;font-size:16px;margin-bottom:6px">Unified Media &amp; Document Upload</div>
      <div style="color:var(--muted);margin-bottom:12px">Auto-classifies Movies, Episodes, FLAC/MP3, Photos, EPUB/CBZ/PDF, Audiobooks &amp; Documents</div>
      <input id="upFilename" type="text" placeholder="Filename (e.g. Dune.2024.2160p.HEVC.mkv)">
      <select id="upCategory"><option value="">Auto-Detect</option><option value="movie">Movie</option><option value="episode">Episode</option><option value="music">Music</option><option value="photo">Photo</option><option value="book">Book</option><option value="audiobook">Audiobook</option><option value="document">Document</option></select>
      <button class="btn btn-accent" id="btnUploadSubmit">Ingest File</button>
    </div>
    <h2>Documents</h2>
    <div class="grid" id="docsGrid"></div>
    <h2>Photos &amp; Home Videos</h2>
    <div class="grid" id="photosGrid"></div>
  </section>

  <section id="tab-tracearr" class="tab-pane">
    <div class="stats" id="tracearrStats"></div>
    <h2>Live Active Stream Sessions</h2>
    <table><thead><tr><th>User</th><th>Device</th><th>Item</th><th>Method / HW</th><th>Bitrate</th><th>Bandwidth</th></tr></thead><tbody id="sessionsBody"></tbody></table>
    <h2>Watch-Time Leaderboard</h2>
    <table><thead><tr><th>User</th><th>Watch Time</th><th>Sessions</th><th>Direct Play</th><th>Transcodes</th></tr></thead><tbody id="leaderboardBody"></tbody></table>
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
    $('scrobbleBody').innerHTML=scrob.scrobbles.map(s=>`<tr><td>${s.track}</td><td>${s.artist}</td><td>${s.album}</td><td>${s.submission?'Scrobbled':'Now Playing'}</td></tr>`).join('')||'<tr><td colspan="4" style="color:var(--muted)">No scrobbles yet.</td></tr>';
  }
  if(iptv){
    $('tunerBadge').textContent='Tuners: '+iptv.active_tuners+'/'+iptv.tuner_count;
    $('channelsGrid').innerHTML=(iptv.channels||[]).map(c=>`<div class="card"><div class="title">${c.guide_number} &middot; ${c.name}</div><div class="sub">${c.group||'General'} ${c.hd?'&bull; HD':''}</div><div class="sub">Now: ${c.now?c.now.title:'Live Stream'}</div></div>`).join('')||'<div class="sub">No IPTV channels loaded.</div>';
  }
  if(dvr&&dvr.recordings){
    $('dvrBody').innerHTML=dvr.recordings.map(r=>`<tr><td>${r.title}</td><td>${r.guide_number}</td><td><span class="badge">${r.state}</span></td><td>${r.output_path}</td></tr>`).join('')||'<tr><td colspan="4" style="color:var(--muted)">No DVR recordings scheduled.</td></tr>';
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
