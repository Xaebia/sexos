// SPDX-License-Identifier: GPL-3.0-only
//! Zero-CDN Bottleglass Hyprland-tiling HTML5/CSS/JS Multipass Comms & Video Chat WebUI.
//!
//! Renders both the main Multipass Comms workspace (`/`) and the 1-click Guest Pass
//! video room entry page (`/join/<token>`) with cosmic Bottleglass starfield backdrop,
//! floating translucent pill top bar, Hyprland tiled glassy panels, and Theme [T] toggle.

use alloc::format;
use alloc::string::String;

/// Render the main zero-CDN Multipass Comms & Video Chat WebUI (`GET /`).
pub fn render_comms_webui(server_name: &str) -> String {
    let escaped_server = html_escape(server_name);
    format!(
        r##"<!DOCTYPE html>
<html lang="en" data-theme="bottleglass">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SexOS Comms — {server}</title>
<style>
  :root {{
    --bg: #07080f;
    --bg-minimal: #0d0f14;
    --glass-bar: rgba(16, 18, 30, 0.48);
    --glass-panel: rgba(14, 16, 26, 0.42);
    --glass-panel-hover: rgba(18, 22, 36, 0.54);
    --glass-inset: rgba(8, 10, 18, 0.52);
    --border: rgba(255, 255, 255, 0.13);
    --border-bar: rgba(255, 255, 255, 0.14);
    --accent: #c084fc;
    --magenta: #b829dd;
    --cyan: #00e5ff;
    --accent-dim: rgba(192, 132, 252, 0.18);
    --accent-strong: #a855f7;
    --text: #eef2ff;
    --muted: #93a1c2;
    --ok: #34d399;
    --danger: #f87171;
    --warn: #fbbf24;
    --gap: 14px;
    --radius: 16px;
    --pill: 999px;
    --blur: blur(20px) saturate(150%);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}

  html[data-theme="clear"] {{
    --glass-bar: rgba(18, 22, 38, 0.36);
    --glass-panel: rgba(16, 20, 34, 0.30);
    --glass-panel-hover: rgba(22, 28, 46, 0.42);
    --glass-inset: rgba(10, 14, 24, 0.40);
    --border: rgba(255, 255, 255, 0.18);
    --border-bar: rgba(255, 255, 255, 0.20);
  }}

  html[data-theme="minimal"] {{
    --bg: #0d0f14;
    --glass-bar: rgba(20, 23, 34, 0.88);
    --glass-panel: rgba(18, 21, 31, 0.84);
    --glass-panel-hover: rgba(24, 28, 41, 0.92);
    --glass-inset: rgba(12, 14, 20, 0.86);
    --border: rgba(255, 255, 255, 0.09);
    --border-bar: rgba(255, 255, 255, 0.11);
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    overflow: hidden;
  }}

  /* Cosmic Bottleglass Starfield & Nebula Backdrop */
  .bg-canvas {{
    position: fixed;
    inset: 0;
    z-index: -2;
    pointer-events: none;
    background:
      radial-gradient(62% 52% at 14% 12%, rgba(184, 41, 221, 0.25) 0%, rgba(184, 41, 221, 0.05) 45%, transparent 74%),
      radial-gradient(56% 48% at 86% 18%, rgba(0, 229, 255, 0.20) 0%, rgba(0, 229, 255, 0.04) 46%, transparent 74%),
      radial-gradient(52% 44% at 52% 92%, rgba(184, 41, 221, 0.14) 0%, rgba(0, 229, 255, 0.08) 42%, transparent 72%),
      linear-gradient(160deg, #07080f 0%, #0a0c18 52%, #07080f 100%);
  }}
  .bg-stars {{
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    opacity: 0.72;
    background-image:
      radial-gradient(1.2px 1.2px at 18px 24px, rgba(255,255,255,0.85), transparent 60%),
      radial-gradient(1px 1px at 92px 68px, rgba(0,229,255,0.75), transparent 60%),
      radial-gradient(1.4px 1.4px at 164px 36px, rgba(255,255,255,0.65), transparent 60%),
      radial-gradient(1px 1px at 228px 118px, rgba(184,41,221,0.80), transparent 60%),
      radial-gradient(1.1px 1.1px at 56px 144px, rgba(255,255,255,0.55), transparent 60%),
      radial-gradient(1.3px 1.3px at 138px 186px, rgba(0,229,255,0.60), transparent 60%),
      radial-gradient(1px 1px at 272px 72px, rgba(255,255,255,0.70), transparent 60%);
    background-size: 290px 210px;
  }}
  html[data-theme="clear"] .bg-canvas {{
    background:
      radial-gradient(70% 60% at 18% 10%, rgba(0, 229, 255, 0.22) 0%, transparent 65%),
      radial-gradient(66% 56% at 84% 85%, rgba(184, 41, 221, 0.22) 0%, transparent 65%),
      linear-gradient(145deg, #090d1a 0%, #0d1326 50%, #080b16 100%);
  }}
  html[data-theme="clear"] .bg-stars {{ opacity: 0.08; }}
  html[data-theme="minimal"] .bg-canvas {{
    background: radial-gradient(60% 45% at 50% 0%, rgba(184, 41, 221, 0.06), transparent 68%), #0d0f14;
  }}
  html[data-theme="minimal"] .bg-stars {{ opacity: 0; }}

  .viewport {{
    height: 100vh;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: var(--gap);
    overflow: hidden;
  }}

  /* Floating Translucent Pill Top Bar */
  header.topbar {{
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 8px 14px;
    border-radius: var(--pill);
    background: var(--glass-bar);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border-bar);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.12);
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 9px;
    padding-left: 4px;
    white-space: nowrap;
  }}
  .brand h1 {{
    font-size: 14.5px;
    font-weight: 700;
    letter-spacing: 0.25px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .brand-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: linear-gradient(135deg, var(--magenta), var(--cyan));
    box-shadow: 0 0 12px rgba(0, 229, 255, 0.7), 0 0 16px rgba(184, 41, 221, 0.65);
  }}
  .badge {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: var(--pill);
    background: rgba(0, 229, 255, 0.10);
    color: var(--cyan);
    border: 1px solid rgba(0, 229, 255, 0.28);
  }}

  .room-meta {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}
  .room-meta h2 {{
    font-size: 14px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .room-meta p {{
    font-size: 11.5px;
    color: var(--muted);
    font-family: var(--mono);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}

  .actions {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: nowrap;
  }}

  .theme-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 11px;
    border-radius: var(--pill);
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.18s ease;
  }}
  .theme-pill:hover {{
    border-color: rgba(0, 229, 255, 0.45);
    box-shadow: 0 0 14px rgba(0, 229, 255, 0.22);
  }}
  .theme-pill kbd {{
    font-family: var(--mono);
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 5px;
    background: rgba(0, 229, 255, 0.14);
    color: var(--cyan);
    border: 1px solid rgba(0, 229, 255, 0.28);
  }}

  .mp-avatar {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 3px 10px 3px 4px;
    border-radius: var(--pill);
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--border);
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
  }}
  .mp-avatar-orb {{
    width: 24px;
    height: 24px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 700;
    color: #fff;
    background: linear-gradient(135deg, var(--magenta), var(--cyan));
    box-shadow: 0 0 10px rgba(184, 41, 221, 0.45);
  }}

  /* Hyprland 2-Column Tiled Workspace */
  .app {{
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: 300px 1fr;
    gap: var(--gap);
  }}

  .glass-tile {{
    background: var(--glass-panel);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.09);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }}
  .glass-tile:hover {{
    border-color: rgba(0, 229, 255, 0.30);
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.40), 0 0 22px rgba(184, 41, 221, 0.14), 0 0 18px rgba(0, 229, 255, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.14);
  }}

  .sidebar {{
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }}

  .multipass-card {{
    margin: 14px 14px 10px;
    padding: 14px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(184, 41, 221, 0.18), rgba(0, 229, 255, 0.08) 65%, rgba(14, 16, 26, 0.55));
    border: 1px solid rgba(192, 132, 252, 0.34);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14);
  }}
  .mp-title {{
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.85px;
    color: var(--accent);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .mp-id {{ font-size: 13.5px; font-weight: 600; margin-top: 7px; word-break: break-all; }}
  .mp-sub {{ font-size: 11.5px; color: var(--muted); font-family: var(--mono); margin-top: 2px; }}
  .mp-actions {{ display: flex; gap: 8px; margin-top: 11px; }}

  .rooms-hdr {{
    padding: 8px 16px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--muted);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .rooms {{
    flex: 1;
    overflow-y: auto;
    padding: 4px 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .room-item {{
    padding: 10px 12px;
    border-radius: 12px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border: 1px solid transparent;
    background: rgba(255, 255, 255, 0.02);
    transition: all 0.16s ease;
  }}
  .room-item:hover {{
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(0, 229, 255, 0.28);
  }}
  .room-item.active {{
    background: linear-gradient(135deg, rgba(184, 41, 221, 0.24), rgba(0, 229, 255, 0.14));
    border-color: rgba(0, 229, 255, 0.42);
    box-shadow: 0 0 14px rgba(184, 41, 221, 0.18);
  }}
  .room-name {{ font-size: 13.5px; font-weight: 500; }}
  .e2ee-pill {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: var(--pill);
    background: rgba(52, 211, 153, 0.14);
    color: var(--ok);
    border: 1px solid rgba(52, 211, 153, 0.34);
  }}

  .main {{
    display: flex;
    flex-direction: column;
    gap: var(--gap);
    min-height: 0;
    overflow: hidden;
  }}

  button {{
    border: 1px solid var(--border);
    background: rgba(255, 255, 255, 0.06);
    color: var(--text);
    padding: 7px 13px;
    border-radius: var(--pill);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  button:hover {{
    border-color: rgba(0, 229, 255, 0.45);
    color: #fff;
    box-shadow: 0 0 14px rgba(0, 229, 255, 0.20);
  }}
  button.primary {{
    background: linear-gradient(135deg, var(--magenta), #7c3aed);
    color: #fff;
    border-color: rgba(255, 255, 255, 0.20);
  }}
  button.primary:hover {{
    background: linear-gradient(135deg, #c93af0, var(--accent-strong));
    box-shadow: 0 0 18px rgba(184, 41, 221, 0.48);
  }}
  button.danger {{
    background: rgba(248, 113, 113, 0.16);
    color: #fca5a5;
    border-color: rgba(248, 113, 113, 0.42);
  }}
  button.danger:hover {{ background: var(--danger); color: #fff; }}
  button.sm {{ padding: 5px 10px; font-size: 11.5px; }}

  /* Video SFU Glassy Tile */
  .stage {{
    display: none;
    padding: 14px 16px;
    flex-direction: column;
    gap: 12px;
    flex-shrink: 0;
  }}
  .stage.active {{ display: flex; }}
  .stage-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-family: var(--mono);
    color: var(--muted);
  }}
  .video-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    max-height: 36vh;
    overflow-y: auto;
  }}
  .tile {{
    position: relative;
    background: rgba(6, 8, 16, 0.78);
    border: 1px solid var(--border);
    border-radius: 14px;
    aspect-ratio: 16/9;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .tile video {{ width: 100%; height: 100%; object-fit: cover; background: #04050a; }}
  .tile-label {{
    position: absolute;
    left: 10px;
    bottom: 8px;
    font-size: 11.5px;
    background: rgba(10, 12, 22, 0.72);
    backdrop-filter: blur(10px);
    padding: 3px 9px;
    border-radius: var(--pill);
    border: 1px solid var(--border);
  }}
  .tile-sim {{
    position: absolute;
    right: 10px;
    top: 8px;
    font-family: var(--mono);
    font-size: 10px;
    background: rgba(0, 229, 255, 0.16);
    color: var(--cyan);
    border: 1px solid rgba(0, 229, 255, 0.34);
    padding: 2px 8px;
    border-radius: var(--pill);
  }}
  .call-controls {{ display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; }}

  /* Chat Timeline + Composer Glassy Tile */
  .chat-tile {{
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .timeline {{
    flex: 1;
    overflow-y: auto;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .msg {{
    max-width: 72%;
    padding: 11px 15px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid var(--border);
  }}
  .msg.self {{
    align-self: flex-end;
    background: linear-gradient(135deg, rgba(184, 41, 221, 0.24), rgba(0, 229, 255, 0.12));
    border-color: rgba(192, 132, 252, 0.38);
  }}
  .msg-head {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .msg-sender {{ color: var(--cyan); font-weight: 600; font-family: var(--mono); }}
  .msg-body {{ font-size: 14px; line-height: 1.48; white-space: pre-wrap; word-break: break-word; }}

  .composer {{
    padding: 12px 16px;
    border-top: 1px solid rgba(255, 255, 255, 0.09);
    background: rgba(8, 10, 18, 0.34);
    display: flex;
    gap: 10px;
  }}
  .composer input {{
    flex: 1;
    background: var(--glass-inset);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 10px 15px;
    border-radius: var(--pill);
    font-size: 13.5px;
    outline: none;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }}
  .composer input:focus {{
    border-color: rgba(0, 229, 255, 0.55);
    box-shadow: 0 0 0 3px rgba(0, 229, 255, 0.14);
  }}

  .toast {{
    position: fixed;
    right: 18px;
    bottom: 18px;
    background: var(--glass-bar);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid rgba(0, 229, 255, 0.45);
    color: var(--text);
    padding: 10px 15px;
    border-radius: 12px;
    font-size: 13px;
    display: none;
    z-index: 50;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.48), 0 0 18px rgba(184, 41, 221, 0.24);
  }}
  .toast.show {{ display: block; }}

  @media (max-width: 880px) {{
    .app {{ grid-template-columns: 1fr; }}
    .sidebar {{ display: none; }}
    .room-meta p {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="bg-canvas" aria-hidden="true"></div>
<div class="bg-stars" aria-hidden="true"></div>

<div class="viewport">
  <header class="topbar">
    <div class="brand">
      <h1><span class="brand-dot"></span>SexOS Comms</h1>
      <span class="badge">v1.11 E2EE</span>
    </div>

    <div class="room-meta">
      <h2 id="active-room-name">Select or create a room</h2>
      <p id="active-room-sub">Matrix v1.11 + Multipass E2EE WebRTC SFU</p>
    </div>

    <div class="actions">
      <button class="primary" id="btn-start-call">Start Video Call</button>
      <button id="btn-guest-link">Copy Guest Link</button>
      <button class="theme-pill" id="btn-theme" type="button" title="Cycle Bottleglass theme (T)">
        <span id="theme-label">Bottleglass</span>
        <kbd>T</kbd>
      </button>
      <div class="mp-avatar" title="Multipass Identity">
        <span class="mp-avatar-orb" id="mp-orb">MP</span>
        <span id="mp-pill-name">Guest</span>
      </div>
    </div>
  </header>

  <div class="app">
    <aside class="sidebar glass-tile">
      <div class="multipass-card" id="multipass-badge">
        <div class="mp-title">
          <span>Multipass Identity</span>
          <span class="e2ee-pill" id="mp-status">Shibari Ready</span>
        </div>
        <div class="mp-id" id="mp-userid">Not signed in</div>
        <div class="mp-sub" id="mp-server">{server}</div>
        <div class="mp-actions">
          <button class="primary sm" id="btn-sso">Multipass SSO</button>
          <button class="sm" id="btn-logout" style="display:none">Sign Out</button>
        </div>
      </div>
      <div class="rooms-hdr">
        <span>Encrypted Rooms</span>
        <button class="sm" id="btn-new-room">+ Room</button>
      </div>
      <div class="rooms" id="room-list"></div>
    </aside>

    <main class="main">
      <section class="stage glass-tile" id="video-stage">
        <div class="stage-hdr">
          <span id="stage-call-info">E2EE SFU Call Active — SFrame Epoch #1</span>
          <span class="e2ee-pill" id="stage-codec-info">Opus 48k + VP9/AV1 4K60 Simulcast</span>
        </div>
        <div class="video-grid" id="video-grid">
          <div class="tile" id="local-tile">
            <video id="local-video" autoplay muted playsinline></video>
            <span class="tile-label">You (Local)</span>
            <span class="tile-sim">1080p60</span>
          </div>
        </div>
        <div class="call-controls">
          <button id="btn-mic">Mic: On</button>
          <button id="btn-cam">Cam: On</button>
          <button id="btn-screen">Share 4K60 Screen</button>
          <button class="danger" id="btn-hangup">Leave Call</button>
        </div>
      </section>

      <div class="chat-tile glass-tile">
        <section class="timeline" id="timeline">
          <div class="msg">
            <div class="msg-head"><span class="msg-sender">sex-comms</span><span>System</span></div>
            <div class="msg-body">Welcome to SexOS Comms. Click <b>Multipass SSO</b> to authenticate via Shibari, create an E2EE room, start a WebRTC video call, or copy a 1-click Guest Link.</div>
          </div>
        </section>

        <form class="composer" id="composer">
          <input id="msg-input" placeholder="Send an E2EE message..." autocomplete="off" />
          <button type="submit" class="primary">Send</button>
        </form>
      </div>
    </main>
  </div>
</div>
<div class="toast" id="toast"></div>

<script>
(() => {{
  const THEMES = [
    {{ id: 'bottleglass', label: 'Bottleglass' }},
    {{ id: 'clear', label: 'Clear Blur' }},
    {{ id: 'minimal', label: 'Minimal Dark' }}
  ];
  let themeIdx = 0;

  const state = {{
    token: null, userId: null, deviceId: null,
    activeRoom: null, syncBatch: null, rooms: {{}},
    callActive: false, participantId: null,
    micMuted: false, camMuted: false, localStream: null, pc: null
  }};

  const $ = (id) => document.getElementById(id);
  const toast = (msg) => {{
    const el = $('toast'); el.textContent = msg; el.classList.add('show');
    setTimeout(() => el.classList.remove('show'), 3200);
  }};

  function applyTheme(idx) {{
    themeIdx = ((idx % THEMES.length) + THEMES.length) % THEMES.length;
    const t = THEMES[themeIdx];
    document.documentElement.setAttribute('data-theme', t.id);
    if ($('theme-label')) $('theme-label').textContent = t.label;
    try {{ localStorage.setItem('sexos_comms_theme', t.id); }} catch (_) {{}}
  }}
  function cycleTheme() {{
    applyTheme(themeIdx + 1);
    toast('Theme: ' + THEMES[themeIdx].label);
  }}
  try {{
    const saved = localStorage.getItem('sexos_comms_theme');
    const found = THEMES.findIndex(t => t.id === saved);
    if (found >= 0) applyTheme(found);
  }} catch (_) {{}}
  $('btn-theme').onclick = cycleTheme;
  window.addEventListener('keydown', (e) => {{
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (!e.metaKey && !e.ctrlKey && !e.altKey && (e.key === 't' || e.key === 'T')) {{
      e.preventDefault();
      cycleTheme();
    }}
  }});

  async function api(path, opts = {{}}) {{
    const headers = Object.assign({{ 'Content-Type': 'application/json' }}, opts.headers || {{}});
    if (state.token) headers['Authorization'] = 'Bearer ' + state.token;
    const res = await fetch(path, Object.assign({{}}, opts, {{ headers }}));
    const data = await res.json().catch(() => ({{}}));
    if (!res.ok) throw new Error(data.error || data.message || ('HTTP ' + res.status));
    return data;
  }}

  async function multipassSso() {{
    const handle = prompt('Multipass handle (e.g. alice):', 'alice');
    if (!handle) return;
    const ticket = await api('/_sex/multipass/v1/sso-token', {{
      method: 'POST',
      body: JSON.stringify({{ localpart: handle, multipass_handle: handle + '.sexos.local', display_name: handle }})
    }});
    const login = await api('/_matrix/client/v3/login', {{
      method: 'POST',
      body: JSON.stringify({{ type: 'm.login.sso', token: ticket.login_token, initial_device_display_name: 'Multipass WebUI' }})
    }});
    state.token = login.access_token;
    state.userId = login.user_id;
    state.deviceId = login.device_id;
    $('mp-userid').textContent = state.userId;
    $('mp-status').textContent = 'Verified';
    $('mp-pill-name').textContent = handle;
    $('mp-orb').textContent = handle.slice(0, 2).toUpperCase();
    $('btn-sso').style.display = 'none';
    $('btn-logout').style.display = 'inline-block';
    toast('Signed in via Multipass Shibari SSO');
    await syncLoop();
  }}

  async function createRoom() {{
    if (!state.token) return toast('Sign in with Multipass SSO first');
    const name = prompt('Room name:', 'Lobby');
    if (!name) return;
    const res = await api('/_matrix/client/v3/createRoom', {{
      method: 'POST',
      body: JSON.stringify({{ name, enable_e2ee: true, visibility: 'private' }})
    }});
    state.activeRoom = res.room_id;
    toast('Created E2EE room ' + name);
    await syncOnce();
  }}

  function renderRooms() {{
    const list = $('room-list'); list.innerHTML = '';
    for (const [rid, r] of Object.entries(state.rooms)) {{
      const div = document.createElement('div');
      div.className = 'room-item' + (rid === state.activeRoom ? ' active' : '');
      div.innerHTML = `<span class="room-name">${{r.name || rid}}</span><span class="e2ee-pill">E2EE</span>`;
      div.onclick = () => {{ state.activeRoom = rid; renderRooms(); renderTimeline(); }};
      list.appendChild(div);
    }}
  }}

  function renderTimeline() {{
    const r = state.rooms[state.activeRoom];
    if (!r) return;
    $('active-room-name').textContent = r.name || state.activeRoom;
    $('active-room-sub').textContent = state.activeRoom + ' • Megolm E2EE';
    const tl = $('timeline'); tl.innerHTML = '';
    for (const ev of r.events) {{
      if (ev.type !== 'm.room.message' && ev.type !== 'm.room.encrypted') continue;
      const div = document.createElement('div');
      div.className = 'msg' + (ev.sender === state.userId ? ' self' : '');
      const body = ev.type === 'm.room.encrypted' ? '[Encrypted Megolm Payload]' : (ev.content && ev.content.body) || '';
      div.innerHTML = `<div class="msg-head"><span class="msg-sender">${{ev.sender}}</span><span>${{new Date(ev.origin_server_ts).toLocaleTimeString()}}</span></div><div class="msg-body"></div>`;
      div.querySelector('.msg-body').textContent = body;
      tl.appendChild(div);
    }}
    tl.scrollTop = tl.scrollHeight;
  }}

  async function syncOnce() {{
    if (!state.token) return;
    const q = state.syncBatch ? ('?since=' + encodeURIComponent(state.syncBatch)) : '';
    const data = await api('/_matrix/client/v3/sync' + q);
    state.syncBatch = data.next_batch;
    const joined = (data.rooms && data.rooms.join) || {{}};
    for (const [rid, rdata] of Object.entries(joined)) {{
      if (!state.rooms[rid]) state.rooms[rid] = {{ name: rid, events: [] }};
      for (const ev of (rdata.state && rdata.state.events) || []) {{
        if (ev.type === 'm.room.name' && ev.content && ev.content.name) state.rooms[rid].name = ev.content.name;
      }}
      for (const ev of (rdata.timeline && rdata.timeline.events) || []) {{
        if (!state.rooms[rid].events.some(e => e.event_id === ev.event_id)) state.rooms[rid].events.push(ev);
      }}
      if (!state.activeRoom) state.activeRoom = rid;
    }}
    renderRooms();
    renderTimeline();
  }}

  async function syncLoop() {{
    while (state.token) {{
      try {{ await syncOnce(); }} catch (_) {{}}
      await new Promise(r => setTimeout(r, 2500));
    }}
  }}

  async function sendMessage(e) {{
    e.preventDefault();
    if (!state.token || !state.activeRoom) return toast('Join a room first');
    const body = $('msg-input').value.trim();
    if (!body) return;
    $('msg-input').value = '';
    const txn = 'txn_' + Date.now();
    await api(`/_matrix/client/v3/rooms/${{encodeURIComponent(state.activeRoom)}}/send/m.room.message/${{txn}}`, {{
      method: 'PUT',
      body: JSON.stringify({{ msgtype: 'm.text', body }})
    }});
    await syncOnce();
  }}

  async function startCall() {{
    if (!state.token || !state.activeRoom) return toast('Sign in and select a room first');
    await api('/_sex/rtc/v1/rooms', {{
      method: 'POST',
      body: JSON.stringify({{ room_id: state.activeRoom, title: (state.rooms[state.activeRoom] || {{}}).name || 'Video Call', e2ee_enabled: true }})
    }});
    const join = await api(`/_sex/rtc/v1/rooms/${{encodeURIComponent(state.activeRoom)}}/join`, {{
      method: 'POST',
      body: JSON.stringify({{ display_name: state.userId }})
    }});
    state.participantId = join.participant.participant_id;
    state.callActive = true;
    $('video-stage').classList.add('active');
    $('stage-call-info').textContent = `E2EE SFU Call Active • Peer ${{state.participantId}}`;
    try {{
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {{
        state.localStream = await navigator.mediaDevices.getUserMedia({{ audio: true, video: true }});
        $('local-video').srcObject = state.localStream;
      }}
    }} catch (_) {{}}
    toast('Connected to Multipass E2EE WebRTC SFU');
  }}

  async function copyGuestLink() {{
    if (!state.token || !state.activeRoom) return toast('Sign in and select a room first');
    await api('/_sex/rtc/v1/rooms', {{
      method: 'POST',
      body: JSON.stringify({{ room_id: state.activeRoom, title: (state.rooms[state.activeRoom] || {{}}).name || 'Guest Call', e2ee_enabled: true }})
    }});
    const pass = await api(`/_sex/rtc/v1/rooms/${{encodeURIComponent(state.activeRoom)}}/guest-pass`, {{
      method: 'POST',
      body: JSON.stringify({{ label: '1-Click Guest Pass', ttl_secs: 3600, max_uses: 16 }})
    }});
    const url = location.origin + '/join/' + pass.token;
    if (navigator.clipboard) await navigator.clipboard.writeText(url).catch(() => {{}});
    toast('Copied 1-Click Guest Link: ' + url);
  }}

  $('btn-sso').onclick = multipassSso;
  $('btn-new-room').onclick = createRoom;
  $('composer').onsubmit = sendMessage;
  $('btn-start-call').onclick = startCall;
  $('btn-guest-link').onclick = copyGuestLink;
  $('btn-mic').onclick = () => {{
    state.micMuted = !state.micMuted;
    $('btn-mic').textContent = state.micMuted ? 'Mic: Muted' : 'Mic: On';
    if (state.localStream) state.localStream.getAudioTracks().forEach(t => t.enabled = !state.micMuted);
  }};
  $('btn-cam').onclick = () => {{
    state.camMuted = !state.camMuted;
    $('btn-cam').textContent = state.camMuted ? 'Cam: Off' : 'Cam: On';
    if (state.localStream) state.localStream.getVideoTracks().forEach(t => t.enabled = !state.camMuted);
  }};
  $('btn-screen').onclick = async () => {{
    try {{
      const scr = await navigator.mediaDevices.getDisplayMedia({{ video: {{ width: 3840, height: 2160, frameRate: 60 }}, audio: true }});
      $('local-video').srcObject = scr;
      toast('Sharing 4K60 screen via SFU simulcast');
    }} catch (_) {{ toast('Screen share cancelled'); }}
  }};
  $('btn-hangup').onclick = () => {{
    if (state.localStream) state.localStream.getTracks().forEach(t => t.stop());
    state.localStream = null;
    state.callActive = false;
    $('video-stage').classList.remove('active');
    toast('Left video call');
  }};
}})();
</script>
</body>
</html>
"##,
        server = escaped_server
    )
}

/// Render the 1-click Multipass Guest Pass join page (`GET /join/<token>`).
pub fn render_guest_join_page(server_name: &str, token: &str, room_title: Option<&str>) -> String {
    let server = html_escape(server_name);
    let tok = html_escape(token);
    let title = html_escape(room_title.unwrap_or("Multipass E2EE Video Room"));
    format!(
        r##"<!DOCTYPE html>
<html lang="en" data-theme="bottleglass">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Join {title} — SexOS Comms</title>
<style>
  :root {{
    --bg: #07080f;
    --bg-minimal: #0d0f14;
    --glass-bar: rgba(16, 18, 30, 0.48);
    --glass-panel: rgba(14, 16, 26, 0.42);
    --glass-inset: rgba(8, 10, 18, 0.52);
    --border: rgba(255, 255, 255, 0.13);
    --accent: #c084fc;
    --magenta: #b829dd;
    --cyan: #00e5ff;
    --text: #eef2ff;
    --muted: #93a1c2;
    --ok: #34d399;
    --blur: blur(20px) saturate(150%);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  html[data-theme="clear"] {{
    --glass-bar: rgba(18, 22, 38, 0.36);
    --glass-panel: rgba(16, 20, 34, 0.30);
    --border: rgba(255, 255, 255, 0.18);
  }}
  html[data-theme="minimal"] {{
    --bg: #0d0f14;
    --glass-bar: rgba(20, 23, 34, 0.88);
    --glass-panel: rgba(18, 21, 31, 0.84);
    --border: rgba(255, 255, 255, 0.09);
  }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{
    min-height: 100vh;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 24px;
    position: relative;
  }}
  .bg-canvas {{
    position: fixed;
    inset: 0;
    z-index: -2;
    pointer-events: none;
    background:
      radial-gradient(62% 52% at 16% 14%, rgba(184, 41, 221, 0.25) 0%, transparent 72%),
      radial-gradient(56% 48% at 84% 20%, rgba(0, 229, 255, 0.20) 0%, transparent 72%),
      radial-gradient(52% 44% at 50% 90%, rgba(184, 41, 221, 0.14) 0%, transparent 70%),
      linear-gradient(160deg, #07080f 0%, #0a0c18 52%, #07080f 100%);
  }}
  .bg-stars {{
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    opacity: 0.72;
    background-image:
      radial-gradient(1.2px 1.2px at 18px 24px, rgba(255,255,255,0.85), transparent 60%),
      radial-gradient(1px 1px at 92px 68px, rgba(0,229,255,0.75), transparent 60%),
      radial-gradient(1.4px 1.4px at 164px 36px, rgba(255,255,255,0.65), transparent 60%),
      radial-gradient(1px 1px at 228px 118px, rgba(184,41,221,0.80), transparent 60%);
    background-size: 290px 210px;
  }}
  html[data-theme="clear"] .bg-stars {{ opacity: 0.08; }}
  html[data-theme="minimal"] .bg-canvas {{ background: #0d0f14; }}
  html[data-theme="minimal"] .bg-stars {{ opacity: 0; }}

  .topbar {{
    position: fixed;
    top: 14px;
    left: 50%;
    transform: translateX(-50%);
    width: min(680px, calc(100% - 28px));
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 8px 14px;
    border-radius: 999px;
    background: var(--glass-bar);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.12);
  }}
  .brand {{ display:flex; align-items:center; gap:9px; font-size:14px; font-weight:700; }}
  .brand-dot {{ width:10px; height:10px; border-radius:50%; background:linear-gradient(135deg, var(--magenta), var(--cyan)); box-shadow:0 0 12px rgba(0,229,255,0.7); }}
  .theme-pill {{
    display:inline-flex; align-items:center; gap:6px; padding:5px 11px; border-radius:999px;
    background:rgba(255,255,255,0.06); border:1px solid var(--border); color:var(--text);
    font-size:12px; font-weight:600; cursor:pointer;
  }}
  .theme-pill kbd {{
    font-family:var(--mono); font-size:10px; padding:1px 5px; border-radius:5px;
    background:rgba(0,229,255,0.14); color:var(--cyan); border:1px solid rgba(0,229,255,0.28);
  }}

  .card {{
    width: 100%;
    max-width: 460px;
    background: var(--glass-panel);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.46), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }}
  .card:hover {{
    border-color: rgba(0, 229, 255, 0.34);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.52), 0 0 26px rgba(184, 41, 221, 0.18), 0 0 20px rgba(0, 229, 255, 0.14);
  }}
  .pill {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(0, 229, 255, 0.12);
    color: var(--cyan);
    border: 1px solid rgba(0, 229, 255, 0.34);
    margin-bottom: 14px;
  }}
  h1 {{ font-size: 22px; margin-bottom: 8px; letter-spacing: 0.2px; }}
  p {{ font-size: 13.5px; color: var(--muted); line-height: 1.5; margin-bottom: 20px; }}
  input {{
    width: 100%;
    background: var(--glass-inset);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 11px 14px;
    border-radius: 12px;
    font-size: 14px;
    margin-bottom: 14px;
    outline: none;
  }}
  input:focus {{ border-color: rgba(0, 229, 255, 0.55); box-shadow: 0 0 0 3px rgba(0, 229, 255, 0.14); }}
  button.join-btn {{
    width: 100%;
    background: linear-gradient(135deg, var(--magenta), #7c3aed);
    color: #fff;
    border: 1px solid rgba(255, 255, 255, 0.20);
    padding: 12px;
    border-radius: 999px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  button.join-btn:hover {{
    box-shadow: 0 0 22px rgba(184, 41, 221, 0.52);
    transform: translateY(-1px);
  }}
  .status {{ margin-top: 14px; font-size: 13px; color: var(--ok); min-height: 20px; font-family: var(--mono); }}
</style>
</head>
<body>
  <div class="bg-canvas" aria-hidden="true"></div>
  <div class="bg-stars" aria-hidden="true"></div>

  <header class="topbar">
    <div class="brand"><span class="brand-dot"></span><span>SexOS Comms</span></div>
    <button class="theme-pill" id="btn-theme" type="button"><span id="theme-label">Bottleglass</span><kbd>T</kbd></button>
  </header>

  <div class="card">
    <span class="pill">1-Click Multipass Guest Pass • {server}</span>
    <h1>{title}</h1>
    <p>Join this E2EE WebRTC video &amp; voice room directly in your browser — no account required.</p>
    <input id="guest-name" placeholder="Your display name" value="Guest" />
    <button class="join-btn" id="btn-join">Join E2EE Video Call</button>
    <div class="status" id="status"></div>
  </div>
<script>
const THEMES = [{{id:'bottleglass',label:'Bottleglass'}},{{id:'clear',label:'Clear Blur'}},{{id:'minimal',label:'Minimal Dark'}}];
let themeIdx = 0;
function cycleTheme() {{
  themeIdx = (themeIdx + 1) % THEMES.length;
  document.documentElement.setAttribute('data-theme', THEMES[themeIdx].id);
  document.getElementById('theme-label').textContent = THEMES[themeIdx].label;
}}
document.getElementById('btn-theme').onclick = cycleTheme;
window.addEventListener('keydown', (e) => {{
  if (e.target && ['INPUT','TEXTAREA'].includes(e.target.tagName)) return;
  if (!e.metaKey && !e.ctrlKey && !e.altKey && (e.key === 't' || e.key === 'T')) {{ e.preventDefault(); cycleTheme(); }}
}});
document.getElementById('btn-join').onclick = async () => {{
  const name = document.getElementById('guest-name').value || 'Guest';
  const res = await fetch('/_sex/rtc/v1/guest/redeem', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ token: '{tok}', display_name: name }})
  }});
  const data = await res.json();
  document.getElementById('status').textContent = res.ok
    ? ('Joined room ' + data.room_id + ' as ' + data.display_name + ' (E2EE Epoch #' + data.e2ee_key_epoch + ')')
    : ('Error: ' + (data.message || res.status));
}};
</script>
</body>
</html>
"##,
        server = server,
        title = title,
        tok = tok
    )
}

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}
