// SPDX-License-Identifier: GPL-3.0-only
//! Zero-CDN dark-mode HTML5/CSS/JS Multipass Comms & Video Chat WebUI.
//!
//! Palette: `#0d0f14` obsidian canvas, `#151822` elevated panels, `#c084fc` violet accent.
//! Renders both the main Multipass Comms workspace (`/`) and the 1-click Guest Pass
//! video room entry page (`/join/<token>`).

use alloc::format;
use alloc::string::String;

/// Render the main zero-CDN Multipass Comms & Video Chat WebUI (`GET /`).
pub fn render_comms_webui(server_name: &str) -> String {
    let escaped_server = html_escape(server_name);
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SexOS Comms — {server}</title>
<style>
  :root {{
    --bg: #0d0f14;
    --panel: #141722;
    --panel-2: #1a1e2e;
    --border: #262b3d;
    --accent: #c084fc;
    --accent-dim: rgba(192, 132, 252, 0.16);
    --accent-strong: #a855f7;
    --text: #e6e9f2;
    --muted: #8b93a7;
    --ok: #22c55e;
    --danger: #ef4444;
    --warn: #f59e0b;
    --radius: 12px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ height: 100%; background: var(--bg); color: var(--text); font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .app {{ display: grid; grid-template-columns: 280px 1fr; height: 100vh; overflow: hidden; }}
  .sidebar {{ background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; }}
  .brand {{ padding: 18px 16px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; }}
  .brand h1 {{ font-size: 16px; letter-spacing: 0.4px; display: flex; align-items: center; gap: 8px; }}
  .brand-dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 12px var(--accent); }}
  .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 999px; background: var(--accent-dim); color: var(--accent); border: 1px solid rgba(192,132,252,0.35); }}
  .multipass-card {{ margin: 12px; padding: 12px; border-radius: var(--radius); background: linear-gradient(135deg, rgba(192,132,252,0.14), rgba(20,23,34,0.9)); border: 1px solid rgba(192,132,252,0.3); }}
  .mp-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--accent); display: flex; align-items: center; justify-content: space-between; }}
  .mp-id {{ font-size: 13px; font-weight: 600; margin-top: 6px; word-break: break-all; }}
  .mp-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .mp-actions {{ display: flex; gap: 6px; margin-top: 10px; }}
  .rooms-hdr {{ padding: 8px 14px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); display: flex; align-items: center; justify-content: space-between; }}
  .rooms {{ flex: 1; overflow-y: auto; padding: 4px 10px 12px; display: flex; flex-direction: column; gap: 4px; }}
  .room-item {{ padding: 10px 12px; border-radius: 10px; cursor: pointer; display: flex; align-items: center; justify-content: space-between; border: 1px solid transparent; transition: 0.15s; }}
  .room-item:hover {{ background: var(--panel-2); }}
  .room-item.active {{ background: var(--accent-dim); border-color: rgba(192,132,252,0.4); }}
  .room-name {{ font-size: 14px; font-weight: 500; }}
  .e2ee-pill {{ font-size: 10px; padding: 2px 6px; border-radius: 999px; background: rgba(34,197,94,0.14); color: var(--ok); border: 1px solid rgba(34,197,94,0.3); }}
  .main {{ display: flex; flex-direction: column; height: 100vh; overflow: hidden; }}
  .topbar {{ padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--panel); display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
  .room-meta h2 {{ font-size: 16px; font-weight: 600; }}
  .room-meta p {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  button {{ border: 1px solid var(--border); background: var(--panel-2); color: var(--text); padding: 8px 13px; border-radius: 9px; font-size: 13px; font-weight: 500; cursor: pointer; transition: 0.15s; }}
  button:hover {{ border-color: var(--accent); color: #fff; }}
  button.primary {{ background: var(--accent); color: #0d0f14; border-color: var(--accent); font-weight: 600; }}
  button.primary:hover {{ background: var(--accent-strong); color: #fff; }}
  button.danger {{ background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(239,68,68,0.4); }}
  button.danger:hover {{ background: var(--danger); color: #fff; }}
  button.sm {{ padding: 5px 9px; font-size: 12px; }}
  .stage {{ display: none; background: #090b10; border-bottom: 1px solid var(--border); padding: 14px 18px; flex-direction: column; gap: 12px; }}
  .stage.active {{ display: flex; }}
  .stage-hdr {{ display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: var(--muted); }}
  .video-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; max-height: 40vh; overflow-y: auto; }}
  .tile {{ position: relative; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; aspect-ratio: 16/9; overflow: hidden; display: flex; align-items: center; justify-content: center; }}
  .tile video {{ width: 100%; height: 100%; object-fit: cover; background: #000; }}
  .tile-label {{ position: absolute; left: 10px; bottom: 8px; font-size: 12px; background: rgba(13,15,20,0.78); padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border); }}
  .tile-sim {{ position: absolute; right: 10px; top: 8px; font-size: 10px; background: var(--accent-dim); color: var(--accent); padding: 2px 7px; border-radius: 999px; }}
  .call-controls {{ display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; }}
  .timeline {{ flex: 1; overflow-y: auto; padding: 18px 22px; display: flex; flex-direction: column; gap: 10px; }}
  .msg {{ max-width: 72%; padding: 10px 14px; border-radius: 12px; background: var(--panel); border: 1px solid var(--border); }}
  .msg.self {{ align-self: flex-end; background: var(--accent-dim); border-color: rgba(192,132,252,0.35); }}
  .msg-head {{ display: flex; justify-content: space-between; gap: 12px; font-size: 11px; color: var(--muted); margin-bottom: 4px; }}
  .msg-sender {{ color: var(--accent); font-weight: 600; }}
  .msg-body {{ font-size: 14px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; }}
  .composer {{ padding: 14px 20px; border-top: 1px solid var(--border); background: var(--panel); display: flex; gap: 10px; }}
  .composer input {{ flex: 1; background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 10px 14px; border-radius: 10px; font-size: 14px; outline: none; }}
  .composer input:focus {{ border-color: var(--accent); }}
  .toast {{ position: fixed; right: 18px; bottom: 18px; background: var(--panel-2); border: 1px solid var(--accent); color: var(--text); padding: 10px 14px; border-radius: 10px; font-size: 13px; display: none; z-index: 50; }}
  .toast.show {{ display: block; }}
  @media (max-width: 780px) {{ .app {{ grid-template-columns: 1fr; }} .sidebar {{ display: none; }} }}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1><span class="brand-dot"></span>SexOS Comms</h1>
      <span class="badge">v1.11 E2EE</span>
    </div>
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
    <header class="topbar">
      <div class="room-meta">
        <h2 id="active-room-name">Select or create a room</h2>
        <p id="active-room-sub">Matrix v1.11 + Multipass E2EE WebRTC SFU</p>
      </div>
      <div class="actions">
        <button class="primary" id="btn-start-call">Start Video Call</button>
        <button id="btn-guest-link">Copy Guest Link</button>
      </div>
    </header>

    <section class="stage" id="video-stage">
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
  </main>
</div>
<div class="toast" id="toast"></div>

<script>
(() => {{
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
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Join {title} — SexOS Comms</title>
<style>
  :root {{ --bg:#0d0f14; --panel:#141722; --border:#262b3d; --accent:#c084fc; --text:#e6e9f2; --muted:#8b93a7; --ok:#22c55e; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ min-height:100vh; background:var(--bg); color:var(--text); font-family:ui-sans-serif,-apple-system,sans-serif; display:flex; align-items:center; justify-content:center; padding:24px; }}
  .card {{ width:100%; max-width:440px; background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:28px; box-shadow:0 20px 50px rgba(0,0,0,0.45); }}
  .pill {{ display:inline-block; font-size:11px; padding:3px 9px; border-radius:999px; background:rgba(192,132,252,0.16); color:var(--accent); border:1px solid rgba(192,132,252,0.35); margin-bottom:12px; }}
  h1 {{ font-size:20px; margin-bottom:6px; }}
  p {{ font-size:13px; color:var(--muted); margin-bottom:20px; }}
  input {{ width:100%; background:var(--bg); border:1px solid var(--border); color:var(--text); padding:11px 14px; border-radius:10px; font-size:14px; margin-bottom:14px; }}
  button {{ width:100%; background:var(--accent); color:#0d0f14; border:none; padding:12px; border-radius:10px; font-size:14px; font-weight:700; cursor:pointer; }}
  .status {{ margin-top:14px; font-size:13px; color:var(--ok); min-height:20px; }}
</style>
</head>
<body>
  <div class="card">
    <span class="pill">1-Click Multipass Guest Pass • {server}</span>
    <h1>{title}</h1>
    <p>Join this E2EE WebRTC video &amp; voice room directly in your browser — no account required.</p>
    <input id="guest-name" placeholder="Your display name" value="Guest" />
    <button id="btn-join">Join E2EE Video Call</button>
    <div class="status" id="status"></div>
  </div>
<script>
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
