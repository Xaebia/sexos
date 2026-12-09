// SPDX-License-Identifier: GPL-3.0-only
//! Embedded Zero-CDN Bottleglass Hyprland-Tiling HTML5/JS Web Workspace for SexOS `sex-vault`.
//!
//! Serves a single self-contained, zero-external-dependency SPA styled with the
//! `sexos.dev` Bottleglass Hyprland-Tiling Glassy Design replacing:
//! - Nextcloud Files + Multipass Share Links
//! - Collabora / Quil Cloud Live CRDT Docs & Abacus Sheets
//! - Immich / Gaze Photo Timeline, Smart Search, People & Albums
//! - SMART Drive Health & `SEXFS2` CoW Snapshot Monitor

use alloc::string::String;

/// Static zero-CDN HTML5/CSS/JS workspace document.
pub const WORKSPACE_HTML: &str = r##"<!DOCTYPE html>
<html lang="en" data-theme="starfield">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SexOS Vault — Quil Cloud · Files · Gaze · Health</title>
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
  --fg:#f4f7ff;
  --muted:#9aa6c4;
  --magenta:#b829dd;
  --accent:#c084fc;
  --cyan:#00e5ff;
  --ok:#34d399;
  --warn:#fbbf24;
  --crit:#f87171;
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
  font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Roboto,system-ui,sans-serif;
  background:var(--bg);
  color:var(--fg);
  min-height:100vh;
  display:flex;
  flex-direction:column;
  padding:84px 16px 20px;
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
  justify-content:space-between;
  gap:12px;
  padding:8px 12px 8px 14px;
  border-radius:999px;
  background:var(--glass-pill);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border-pill);
  box-shadow:0 12px 36px rgba(0,0,0,0.42),inset 0 1px 0 rgba(255,255,255,0.10);
}
.brand{
  font-weight:700;
  font-size:13.5px;
  letter-spacing:.25px;
  display:inline-flex;
  align-items:center;
  gap:9px;
  white-space:nowrap;
  padding:4px 10px 4px 8px;
  border-radius:999px;
  background:rgba(255,255,255,0.05);
  border:1px solid rgba(255,255,255,0.10);
}
.brand-dot{
  width:10px;height:10px;border-radius:50%;
  background:linear-gradient(135deg,var(--magenta),var(--cyan));
  box-shadow:0 0 12px var(--cyan),0 0 20px rgba(184,41,221,0.7);
}
.badge{
  font-size:11px;font-weight:600;
  padding:2px 9px;border-radius:999px;
  background:rgba(184,41,221,0.18);
  color:var(--accent);
  border:1px solid rgba(192,132,252,0.42);
}
nav{display:flex;gap:5px;flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none}
nav::-webkit-scrollbar{display:none}
nav button{
  background:transparent;
  border:1px solid transparent;
  color:var(--muted);
  padding:6px 13px;
  border-radius:999px;
  cursor:pointer;
  font-size:12.5px;
  font-weight:600;
  white-space:nowrap;
  transition:all .16s ease;
}
nav button:hover{
  color:var(--fg);
  background:rgba(255,255,255,0.06);
  border-color:rgba(255,255,255,0.12);
}
nav button.active{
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
  color:var(--fg);font-size:12px;font-weight:600;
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

main{
  flex:1;
  max-width:1408px;
  width:100%;
  margin:0 auto;
  display:flex;
  flex-direction:column;
  gap:var(--gap);
}
.tab{display:none;flex-direction:column;gap:var(--gap)}
.tab.active{display:flex}
.grid{display:grid;grid-template-columns:310px 1fr;gap:var(--gap)}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{
  background:var(--glass);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);
  border-radius:var(--radius);
  padding:18px;
  box-shadow:0 8px 28px rgba(0,0,0,0.32),inset 0 1px 0 rgba(255,255,255,0.08);
  transition:border-color .18s ease,box-shadow .18s ease;
}
.card:hover{
  border-color:rgba(0,229,255,0.32);
  box-shadow:0 12px 34px rgba(0,0,0,0.40),0 0 22px rgba(0,229,255,0.10),0 0 18px rgba(184,41,221,0.08),inset 0 1px 0 rgba(255,255,255,0.14);
}
h2{
  font-size:15px;font-weight:700;letter-spacing:.15px;
  margin-bottom:14px;color:var(--fg);
  display:flex;align-items:center;justify-content:space-between;gap:10px;
}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
input,select,textarea{
  background:var(--glass-input);
  color:var(--fg);
  border:1px solid var(--border);
  border-radius:10px;
  padding:8px 12px;
  font:inherit;
  font-size:13px;
  outline:none;
  transition:border-color .16s ease,box-shadow .16s ease;
}
input:focus,select:focus,textarea:focus{
  border-color:var(--cyan);
  box-shadow:0 0 0 3px rgba(0,229,255,0.14);
}
textarea{
  width:100%;
  min-height:360px;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  line-height:1.58;
  resize:vertical;
  border-radius:12px;
  padding:14px;
}
button.btn{
  background:linear-gradient(135deg,var(--magenta),#9333ea 55%,rgba(0,229,255,0.85));
  color:#fff;
  border:1px solid rgba(255,255,255,0.22);
  border-radius:999px;
  padding:7px 14px;
  font-size:12.5px;
  cursor:pointer;
  font-weight:600;
  box-shadow:0 4px 16px rgba(184,41,221,0.30);
  transition:all .16s ease;
}
button.btn:hover{
  filter:brightness(1.1);
  box-shadow:0 6px 22px rgba(0,229,255,0.26),0 0 18px rgba(184,41,221,0.36);
}
button.btn.sec{
  background:rgba(255,255,255,0.06);
  border:1px solid var(--border);
  color:var(--fg);
  box-shadow:none;
}
button.btn.sec:hover{
  border-color:rgba(0,229,255,0.45);
  box-shadow:0 0 14px rgba(0,229,255,0.18);
  filter:none;
}
.list{list-style:none;display:flex;flex-direction:column;gap:8px}
.list li{
  padding:10px 13px;
  background:rgba(255,255,255,0.035);
  border:1px solid rgba(255,255,255,0.10);
  border-radius:12px;
  display:flex;justify-content:space-between;align-items:center;gap:12px;
  font-size:13px;cursor:pointer;
  transition:all .16s ease;
}
.list li:hover{
  border-color:rgba(0,229,255,0.44);
  background:rgba(0,229,255,0.06);
  box-shadow:0 6px 18px rgba(0,229,255,0.10);
  transform:translateY(-1px);
}
.dropzone{
  border:1.5px dashed rgba(0,229,255,0.38);
  border-radius:14px;
  padding:28px;
  text-align:center;
  color:var(--muted);
  background:linear-gradient(135deg,rgba(184,41,221,0.07),rgba(0,229,255,0.05));
  margin-bottom:14px;
  transition:all .16s ease;
}
.dropzone.over{
  border-color:var(--cyan);
  background:rgba(0,229,255,0.12);
  color:var(--fg);
  box-shadow:0 0 24px rgba(0,229,255,0.18);
}
.pills{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:12px}
.pill{
  font-size:12px;font-weight:600;
  padding:4px 11px;border-radius:999px;
  background:rgba(255,255,255,0.06);
  border:1px solid rgba(255,255,255,0.13);
  color:var(--fg);
}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:var(--gap)}
.stat{
  padding:15px 16px;
  background:var(--glass);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border-radius:var(--radius);
  border:1px solid var(--border);
  box-shadow:0 8px 24px rgba(0,0,0,0.28),inset 0 1px 0 rgba(255,255,255,0.08);
  transition:all .18s ease;
}
.stat:hover{
  border-color:rgba(184,41,221,0.45);
  box-shadow:0 10px 28px rgba(0,0,0,0.36),0 0 20px rgba(184,41,221,0.16);
  transform:translateY(-1px);
}
.stat .k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.7px;font-weight:600}
.stat .v{
  font-size:22px;font-weight:800;margin-top:5px;
  background:linear-gradient(135deg,#fff,var(--cyan) 65%,var(--accent));
  -webkit-background-clip:text;background-clip:text;color:transparent;
}
.ok{color:var(--ok)}.warn{color:var(--warn)}.crit{color:var(--crit)}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:var(--cyan)}
footer{
  max-width:1408px;
  width:100%;
  margin:var(--gap) auto 0;
  padding:11px 18px;
  font-size:12px;
  color:var(--muted);
  background:var(--glass);
  backdrop-filter:var(--blur);
  -webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);
  border-radius:999px;
  display:flex;justify-content:space-between;align-items:center;
  box-shadow:inset 0 1px 0 rgba(255,255,255,0.08);
}
</style>
</head>
<body>
<header class="top-pill">
  <div class="brand"><span class="brand-dot"></span>SexOS Vault <span class="badge">Engine 5 · SEXFS2</span></div>
  <nav>
    <button class="active" onclick="showTab('quil',this)">Quil Cloud</button>
    <button onclick="showTab('files',this)">Files &amp; S3</button>
    <button onclick="showTab('gaze',this)">Gaze Photos</button>
    <button onclick="showTab('health',this)">Storage Health</button>
  </nav>
  <div class="top-actions">
    <button class="theme-pill" id="btnThemeToggle" title="Cycle Bottleglass theme (T)">
      <span id="themeLabel">Bottleglass Starfield</span> <kbd>T</kbd>
    </button>
    <span class="mp-pill" id="multipassBadge"><span class="mp-avatar">SV</span>Multipass: admin</span>
  </div>
</header>

<main>
  <!-- 1. QUIL CLOUD COLLABORATIVE DOCS & SHEETS -->
  <section id="tab-quil" class="tab active">
    <div class="grid">
      <div class="card">
        <h2>Documents &amp; Sheets</h2>
        <div class="row">
          <input id="new-doc-title" placeholder="New doc title..." style="flex:1"/>
          <button class="btn" onclick="createDoc()">+ New</button>
        </div>
        <ul id="doc-list" class="list"></ul>
      </div>
      <div class="card">
        <h2>
          <span id="active-doc-title">Select or create a Quil document</span>
          <span class="row" style="margin:0">
            <button class="btn sec" onclick="saveSnapshot()">SEXFS2 Snapshot</button>
            <button class="btn" onclick="shareActiveDoc()">Multipass Share</button>
          </span>
        </h2>
        <div id="presence-bar" class="pills"></div>
        <textarea id="quil-editor" placeholder="Live CRDT Markdown editor..." oninput="syncEditor()"></textarea>
        <div id="quil-status" class="mono" style="margin-top:10px"></div>
      </div>
    </div>
  </section>

  <!-- 2. FILES BROWSER + DRAG-AND-DROP UPLOAD + MULTIPASS SHARES -->
  <section id="tab-files" class="tab">
    <div class="card">
      <h2>
        <span>Vault Files (S3 / WebDAV / SMB3)</span>
        <span class="row" style="margin:0">
          <input id="bucket-name" value="cloud" style="width:120px"/>
          <button class="btn sec" onclick="loadFiles()">Refresh</button>
        </span>
      </h2>
      <div id="dropzone" class="dropzone">Drag &amp; drop files here to upload directly to SEXFS2 Vault</div>
      <ul id="file-list" class="list"></ul>
      <div id="file-share-out" class="mono" style="margin-top:10px"></div>
    </div>
  </section>

  <!-- 3. GAZE PHOTO TIMELINE, SMART SEARCH & ALBUMS -->
  <section id="tab-gaze" class="tab">
    <div class="card">
      <h2>Gaze Photo Cloud (Immich API)</h2>
      <div class="row">
        <input id="gaze-query" placeholder="Smart search photos, cameras, people..." style="flex:1"/>
        <button class="btn" onclick="gazeSmartSearch()">Smart Search</button>
        <button class="btn sec" onclick="loadGaze()">Reload Timeline</button>
      </div>
      <div id="gaze-people" class="pills"></div>
      <div id="gaze-buckets" class="cards"></div>
    </div>
    <div class="card">
      <h2>Albums &amp; Multipass Shares</h2>
      <div class="row">
        <input id="album-name" placeholder="New album name..."/>
        <button class="btn" onclick="createAlbum()">Create Album</button>
      </div>
      <ul id="album-list" class="list"></ul>
    </div>
  </section>

  <!-- 4. SMART STORAGE HEALTH & SEXFS2 SNAPSHOTS -->
  <section id="tab-health" class="tab">
    <div class="cards" id="health-summary"></div>
    <div class="card">
      <h2>NVMe / SATA SMART Fleet &amp; SEXFS2 CoW Snapshots <button class="btn sec" onclick="loadHealth()">Refresh</button></h2>
      <ul id="health-drives" class="list"></ul>
    </div>
  </section>
</main>

<footer>
  <span>SexOS Server Edition · Engine 5 (`sex-vault`)</span>
  <span id="telemetry-footer">Zero-CDN Bottleglass Workspace</span>
</footer>

<script>
const THEMES = [
  {id: 'starfield', label: 'Bottleglass Starfield'},
  {id: 'clear', label: 'Pure Clear Blur'},
  {id: 'minimal', label: 'Minimal Dark'}
];
let themeIdx = 0;
function applyTheme(idx) {
  themeIdx = ((idx % THEMES.length) + THEMES.length) % THEMES.length;
  const t = THEMES[themeIdx];
  document.documentElement.setAttribute('data-theme', t.id);
  const lbl = document.getElementById('themeLabel');
  if (lbl) lbl.textContent = t.label;
  try { localStorage.setItem('sexos.bottleglass.theme', t.id); } catch {}
}
(function initTheme() {
  try {
    const saved = localStorage.getItem('sexos.bottleglass.theme');
    const found = THEMES.findIndex(t => t.id === saved);
    applyTheme(found >= 0 ? found : 0);
  } catch { applyTheme(0); }
})();
document.getElementById('btnThemeToggle').onclick = () => applyTheme(themeIdx + 1);
document.addEventListener('keydown', e => {
  if ((e.key === 't' || e.key === 'T') && !e.metaKey && !e.ctrlKey && !e.altKey) {
    const tag = (document.activeElement && document.activeElement.tagName) || '';
    if (tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') applyTheme(themeIdx + 1);
  }
});

let activeDocId = null;
const peerId = 'web-' + Math.random().toString(16).slice(2, 8);

function showTab(name, btn) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
  if (name === 'quil') loadDocs();
  if (name === 'files') loadFiles();
  if (name === 'gaze') loadGaze();
  if (name === 'health') loadHealth();
}

async function loadDocs() {
  const r = await fetch('/api/quil/docs');
  const data = await r.json();
  const ul = document.getElementById('doc-list');
  ul.innerHTML = '';
  (data.docs || []).forEach(d => {
    const li = document.createElement('li');
    li.textContent = d.title + ' (' + d.kind + ')';
    li.onclick = () => openDoc(d.id);
    ul.appendChild(li);
  });
}

async function createDoc() {
  const title = document.getElementById('new-doc-title').value || 'Untitled';
  const r = await fetch('/api/quil/docs', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({title, owner: peerId, kind: 'document', content: '# ' + title + '\n'})
  });
  const d = await r.json();
  document.getElementById('new-doc-title').value = '';
  await loadDocs();
  if (d.id) openDoc(d.id);
}

async function openDoc(id) {
  activeDocId = id;
  const r = await fetch('/api/quil/docs/' + id);
  const d = await r.json();
  document.getElementById('active-doc-title').textContent = d.title + ' [' + d.id + ']';
  document.getElementById('quil-editor').value = d.content || '';
  await fetch('/api/quil/docs/' + id + '/presence', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({peer_id: peerId, display_name: peerId, cursor: 0})
  }).then(x => x.json()).then(renderPresence);
}

function renderPresence(data) {
  const bar = document.getElementById('presence-bar');
  bar.innerHTML = '';
  (data.presence || []).forEach(p => {
    const s = document.createElement('span');
    s.className = 'pill';
    s.textContent = p.display_name + ' @' + p.cursor;
    bar.appendChild(s);
  });
}

let syncTimer = null;
function syncEditor() {
  if (!activeDocId) return;
  clearTimeout(syncTimer);
  syncTimer = setTimeout(async () => {
    const text = document.getElementById('quil-editor').value;
    const r = await fetch('/api/quil/docs/' + activeDocId + '/ops', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({op: 'replace', text, peer_id: peerId})
    });
    const res = await r.json();
    document.getElementById('quil-status').textContent = 'CRDT synced · ops=' + (res.op_count || 0);
  }, 250);
}

async function saveSnapshot() {
  if (!activeDocId) return;
  const r = await fetch('/api/quil/docs/' + activeDocId + '/snapshot', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({saved_by: peerId})
  });
  const s = await r.json();
  document.getElementById('quil-status').textContent = 'Saved ' + (s.sexfs2_snapshot || '');
}

async function shareActiveDoc() {
  if (!activeDocId) return;
  const r = await fetch('/api/quil/shares', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({resource_id: activeDocId, permission: 'edit', ttl_ms: 86400000})
  });
  const s = await r.json();
  document.getElementById('quil-status').textContent = 'Multipass Share Token: ' + s.token + ' (' + s.permission + ')';
}

async function loadFiles() {
  const bucket = document.getElementById('bucket-name').value || 'cloud';
  const r = await fetch('/api/files?bucket=' + encodeURIComponent(bucket));
  const data = await r.json();
  const ul = document.getElementById('file-list');
  ul.innerHTML = '';
  (data.files || []).forEach(f => {
    const li = document.createElement('li');
    li.innerHTML = '<span>' + f.key + '</span><span class="mono">' + f.size + ' B</span>';
    li.onclick = async () => {
      const sr = await fetch('/api/quil/shares', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({resource_id: bucket + '/' + f.key, permission: 'view', ttl_ms: 86400000})
      });
      const s = await sr.json();
      document.getElementById('file-share-out').textContent = 'Share ' + f.key + ' -> ' + s.token;
    };
    ul.appendChild(li);
  });
}

const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('over'));
dz.addEventListener('drop', async e => {
  e.preventDefault(); dz.classList.remove('over');
  const bucket = document.getElementById('bucket-name').value || 'cloud';
  for (const file of e.dataTransfer.files) {
    const buf = await file.arrayBuffer();
    await fetch('/api/files/' + encodeURIComponent(bucket) + '/' + encodeURIComponent(file.name), {
      method: 'PUT', body: buf
    });
  }
  loadFiles();
});

async function loadGaze() {
  const [tb, pp, al] = await Promise.all([
    fetch('/api/timeline/buckets').then(r => r.json()),
    fetch('/api/people').then(r => r.json()),
    fetch('/api/albums').then(r => r.json())
  ]);
  const bEl = document.getElementById('gaze-buckets');
  bEl.innerHTML = (tb || []).map(b => '<div class="stat"><div class="k">' + b.timeBucket.slice(0,10) + '</div><div class="v">' + b.count + ' items</div></div>').join('') || '<div class="stat">No photos yet</div>';
  document.getElementById('gaze-people').innerHTML = (pp.people || []).map(p => '<span class="pill">' + p.name + ' (' + p.assetCount + ')</span>').join('');
  document.getElementById('album-list').innerHTML = (al.albums || []).map(a => '<li><span>' + a.name + '</span><span class="mono">' + a.assetCount + ' assets</span></li>').join('');
}

async function gazeSmartSearch() {
  const q = document.getElementById('gaze-query').value;
  const r = await fetch('/api/search/smart', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: q, limit: 24})
  });
  const d = await r.json();
  document.getElementById('gaze-buckets').innerHTML = (d.assets || []).map(a => '<div class="stat"><div class="k">Match #' + a.id + '</div><div class="v">' + (a.filename || ('score ' + a.score)) + '</div></div>').join('') || '<div class="stat">No matches</div>';
}

async function createAlbum() {
  const name = document.getElementById('album-name').value || 'Album';
  await fetch('/api/albums', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({name})});
  document.getElementById('album-name').value = '';
  loadGaze();
}

async function loadHealth() {
  const r = await fetch('/api/health/storage');
  const h = await r.json();
  document.getElementById('health-summary').innerHTML =
    '<div class="stat"><div class="k">Fleet Severity</div><div class="v">' + h.severity + '</div></div>' +
    '<div class="stat"><div class="k">Active Alerts</div><div class="v">' + h.alerts + '</div></div>' +
    '<div class="stat"><div class="k">SEXFS2 Snapshots</div><div class="v">' + h.snapshots + '</div></div>' +
    '<div class="stat"><div class="k">S3 Buckets</div><div class="v">' + h.s3_buckets + '</div></div>';
  document.getElementById('health-drives').innerHTML = (h.drives || []).map(d =>
    '<li><span>' + d.device + ' · ' + d.model + '</span><span class="mono">' + d.temp_c + '°C · wear ' + d.wear_remaining_pct + '% · ' + d.severity + '</span></li>'
  ).join('') || '<li>No SMART telemetry samples ingested yet</li>';
}

loadDocs();
</script>
</body>
</html>
"##;

/// Return the embedded zero-CDN HTML5 workspace as a `String`.
pub fn render_workspace_html() -> String {
    String::from(WORKSPACE_HTML)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webui_is_zero_cdn_and_includes_all_four_panels() {
        let html = render_workspace_html();
        assert!(!html.contains("https://"));
        assert!(!html.contains("http://"));
        assert!(html.contains("Quil Cloud"));
        assert!(html.contains("/api/quil/docs"));
        assert!(html.contains("/api/files"));
        assert!(html.contains("/api/search/smart"));
        assert!(html.contains("/api/health/storage"));
        assert!(html.contains("dropzone"));
    }
}
