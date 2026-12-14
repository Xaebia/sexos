// SPDX-License-Identifier: GPL-3.0-only
//! Embedded Zero-CDN Dark-Mode HTML5/JS Web Workspace for SexOS `sex-vault`.
//!
//! Serves a single self-contained, zero-external-dependency SPA replacing:
//! - Nextcloud Files + Multipass Share Links
//! - Collabora / Quil Cloud Live CRDT Docs & Abacus Sheets
//! - Immich / Gaze Photo Timeline, Smart Search, People & Albums
//! - SMART Drive Health & `SEXFS2` CoW Snapshot Monitor

use alloc::string::String;

/// Static zero-CDN HTML5/CSS/JS workspace document.
pub const WORKSPACE_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SexOS Vault — Quil Cloud · Files · Gaze · Health</title>
<style>
:root{--bg:#0d0f14;--panel:#151923;--panel2:#1c2230;--border:#273043;--fg:#e6edf7;--muted:#8a96ad;--accent:#a855f7;--cyan:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--crit:#ef4444;}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg);min-height:100vh;display:flex;flex-direction:column}
header{display:flex;align-items:center;justify-content:space-between;padding:12px 20px;background:var(--panel);border-bottom:1px solid var(--border)}
.brand{font-weight:700;letter-spacing:.4px;display:flex;align-items:center;gap:10px}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;background:rgba(168,85,247,.18);color:var(--accent);border:1px solid rgba(168,85,247,.4)}
nav{display:flex;gap:8px;flex-wrap:wrap}
nav button{background:transparent;border:1px solid var(--border);color:var(--muted);padding:7px 14px;border-radius:8px;cursor:pointer;font-size:13px}
nav button.active,nav button:hover{background:var(--panel2);color:var(--fg);border-color:var(--accent)}
main{flex:1;padding:20px;max-width:1320px;width:100%;margin:0 auto}
.tab{display:none}.tab.active{display:block}
.grid{display:grid;grid-template-columns:280px 1fr;gap:16px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px}
h2{font-size:15px;margin-bottom:12px;color:var(--fg);display:flex;align-items:center;justify-content:space-between}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
input,select,textarea{background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:inherit;font-size:13px}
textarea{width:100%;min-height:320px;font-family:ui-monospace,SFMono-Regular,monospace;line-height:1.5;resize:vertical}
button.btn{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:8px 12px;font-size:13px;cursor:pointer;font-weight:600}
button.btn.sec{background:var(--panel2);border:1px solid var(--border);color:var(--fg)}
.list{list-style:none;display:flex;flex-direction:column;gap:6px}
.list li{padding:8px 10px;background:var(--panel2);border:1px solid var(--border);border-radius:8px;display:flex;justify-content:space-between;align-items:center;font-size:13px;cursor:pointer}
.list li:hover{border-color:var(--cyan)}
.dropzone{border:2px dashed var(--border);border-radius:12px;padding:28px;text-align:center;color:var(--muted);margin-bottom:14px;transition:.15s}
.dropzone.over{border-color:var(--cyan);background:rgba(56,189,248,.08);color:var(--fg)}
.pills{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.pill{font-size:12px;padding:3px 9px;border-radius:99px;background:var(--panel2);border:1px solid var(--border)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}
.stat{padding:12px;background:var(--panel2);border-radius:10px;border:1px solid var(--border)}
.stat .k{font-size:11px;color:var(--muted);text-transform:uppercase}.stat .v{font-size:20px;font-weight:700;margin-top:4px}
.ok{color:var(--ok)}.warn{color:var(--warn)}.crit{color:var(--crit)}
.mono{font-family:ui-monospace,monospace;font-size:12px;color:var(--cyan)}
footer{padding:10px 20px;font-size:12px;color:var(--muted);border-top:1px solid var(--border);display:flex;justify-content:space-between}
</style>
</head>
<body>
<header>
  <div class="brand">SexOS Vault <span class="badge">Engine 5 · SEXFS2</span></div>
  <nav>
    <button class="active" onclick="showTab('quil',this)">Quil Cloud</button>
    <button onclick="showTab('files',this)">Files &amp; S3</button>
    <button onclick="showTab('gaze',this)">Gaze Photos</button>
    <button onclick="showTab('health',this)">Storage Health</button>
  </nav>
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
        <div id="quil-status" class="mono" style="margin-top:8px"></div>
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
    <div class="card" style="margin-bottom:16px">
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
    <div class="cards" id="health-summary" style="margin-bottom:16px"></div>
    <div class="card">
      <h2>NVMe / SATA SMART Fleet &amp; SEXFS2 CoW Snapshots <button class="btn sec" onclick="loadHealth()">Refresh</button></h2>
      <ul id="health-drives" class="list"></ul>
    </div>
  </section>
</main>

<footer>
  <span>SexOS Server Edition · Engine 5 (`sex-vault`)</span>
  <span id="telemetry-footer">Zero-CDN Local Workspace</span>
</footer>

<script>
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
