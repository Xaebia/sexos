// SPDX-License-Identifier: GPL-3.0-only
//! Embedded Unified Swingers WebUI (`sex-acquire`).
//!
//! Zero-CDN, single-document dark-mode HTML5/CSS/JS acquisition workspace uniting:
//! - Active Downloads (qBittorrent / Qui view + VPN Kill-Switch badge)
//! - Search & Indexers (Prowlarr Torznab/Newznab/RSS fan-out)
//! - Wanted & Library (*Arr TV/Movie/Music/Books)
//! - Requests (Seerr + Multipass role quotas & lifecycle)
//! - Subtitles (Bazarr profiles, hash-match scoring, Whisper GPU fallback)
//! - Quality Profiles & Blocklist

use sex_torrent::rpc::Response;

/// Content-Type header for the embedded Swingers WebUI.
pub const WEBUI_CONTENT_TYPE: &str = "text/html; charset=UTF-8";

/// Self-contained zero-CDN Swingers dark-mode HTML5/CSS/JS workspace.
pub const SWINGERS_WEBUI_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Swingers — SexOS Unified Acquisition Engine</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #131722;
    --panel-alt: #1a2030;
    --border: #263046;
    --text: #e6ecf8;
    --muted: #8b98b8;
    --accent: #a855f7;
    --accent-2: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --radius: 10px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 22px;
    background: linear-gradient(90deg, #121623 0%, #191328 100%);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 17px;
    letter-spacing: 0.2px;
  }
  .brand-dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }
  .brand small {
    font-weight: 500;
    font-size: 12px;
    color: var(--muted);
    font-family: var(--mono);
  }
  .vpn-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    font-family: var(--mono);
    border: 1px solid var(--border);
    background: var(--panel-alt);
  }
  .badge.ok { color: #86efac; border-color: rgba(34,197,94,.45); background: rgba(34,197,94,.12); }
  .badge.danger { color: #fca5a5; border-color: rgba(239,68,68,.55); background: rgba(239,68,68,.15); }
  .badge.warn { color: #fcd34d; border-color: rgba(245,158,11,.5); background: rgba(245,158,11,.12); }
  .badge.info { color: #7dd3fc; border-color: rgba(56,189,248,.45); background: rgba(56,189,248,.12); }
  nav.tabs {
    display: flex;
    gap: 6px;
    padding: 10px 22px 0;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    overflow-x: auto;
  }
  nav.tabs button {
    appearance: none;
    background: transparent;
    color: var(--muted);
    border: none;
    border-bottom: 2px solid transparent;
    padding: 10px 14px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
    white-space: nowrap;
  }
  nav.tabs button:hover { color: var(--text); }
  nav.tabs button.active {
    color: var(--text);
    border-bottom-color: var(--accent);
  }
  main {
    max-width: 1360px;
    margin: 0 auto;
    padding: 20px 22px 48px;
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
    margin-bottom: 16px;
  }
  .card h2, .card h3 {
    margin: 0 0 12px;
    font-size: 15px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .stat-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .5px; }
  .stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; font-family: var(--mono); }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  input, select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 13px;
  }
  input.grow { flex: 1 1 260px; }
  button.btn {
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
  }
  button.btn.secondary { background: var(--panel-alt); border: 1px solid var(--border); color: var(--text); }
  button.btn.danger { background: var(--danger); }
  button.btn.sm { padding: 4px 9px; font-size: 12px; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th, td {
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
  }
  th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }
  tr:hover td { background: rgba(255,255,255,.02); }
  .mono { font-family: var(--mono); font-size: 12px; }
  .muted { color: var(--muted); }
  .progress {
    width: 110px;
    height: 7px;
    background: var(--bg);
    border-radius: 99px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .progress > span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); }
  #toast {
    position: fixed;
    right: 18px;
    bottom: 18px;
    background: var(--panel-alt);
    border: 1px solid var(--accent);
    padding: 10px 14px;
    border-radius: 8px;
    display: none;
    font-size: 13px;
    box-shadow: 0 8px 24px rgba(0,0,0,.45);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-dot"></span>
    <span>Swingers</span>
    <small>sex-acquire · qBit + *Arr + Prowlarr + Seerr + Bazarr</small>
  </div>
  <div class="vpn-bar">
    <span id="vpn-badge" class="badge danger">VPN KILL-SWITCH: STRICT · DOWN</span>
    <span id="vpn-region" class="badge info">wg0 · nl-ams-01</span>
    <button class="btn secondary sm" onclick="toggleTunnel()">Toggle Tunnel</button>
    <button class="btn secondary sm" onclick="refreshAll()">Refresh</button>
  </div>
</header>

<nav class="tabs" role="tablist">
  <button class="active" data-tab="downloads" onclick="switchTab('downloads', this)">Active Downloads</button>
  <button data-tab="indexers" onclick="switchTab('indexers', this)">Search &amp; Indexers</button>
  <button data-tab="library" onclick="switchTab('library', this)">Wanted &amp; Library</button>
  <button data-tab="requests" onclick="switchTab('requests', this)">Requests</button>
  <button data-tab="subtitles" onclick="switchTab('subtitles', this)">Subtitles</button>
  <button data-tab="profiles" onclick="switchTab('profiles', this)">Quality Profiles &amp; Blocklist</button>
</nav>

<main>
  <section id="tab-downloads" class="tab-panel active">
    <div class="grid">
      <div class="card"><div class="stat-label">Download Speed</div><div id="st-dl" class="stat-val">0 B/s</div></div>
      <div class="card"><div class="stat-label">Upload Speed</div><div id="st-up" class="stat-val">0 B/s</div></div>
      <div class="card"><div class="stat-label">Active Torrents</div><div id="st-torrents" class="stat-val">0</div></div>
      <div class="card"><div class="stat-label">VPN Blocked Leaks</div><div id="st-blocked" class="stat-val">0</div></div>
    </div>
    <div class="card">
      <h2>Add Magnet / Torrent (qBittorrent WebAPI v2)</h2>
      <div class="row">
        <input id="magnet-input" class="grow mono" placeholder="magnet:?xt=urn:btih:...&dn=Release.Name" />
        <select id="magnet-cat">
          <option value="movies">movies</option>
          <option value="tv">tv</option>
          <option value="music">music</option>
          <option value="books">books</option>
        </select>
        <button class="btn" onclick="addMagnet()">Add Magnet</button>
      </div>
    </div>
    <div class="card">
      <h2>Active Downloads</h2>
      <table>
        <thead><tr><th>Name</th><th>Category</th><th>Size</th><th>Progress</th><th>State</th><th>Actions</th></tr></thead>
        <tbody id="torrents-body"><tr><td colspan="6" class="muted">Loading torrents...</td></tr></tbody>
      </table>
    </div>
  </section>

  <section id="tab-indexers" class="tab-panel">
    <div class="card">
      <h2>Unified Torznab / Newznab / RSS Search Fan-Out</h2>
      <div class="row">
        <select id="search-mode">
          <option value="movie">Movie</option>
          <option value="tvsearch">TV</option>
          <option value="music">Music</option>
          <option value="book">Book</option>
          <option value="search">All</option>
        </select>
        <input id="search-q" class="grow" placeholder="Search title, TVDB/TMDB/IMDB/MusicBrainz..." />
        <button class="btn" onclick="runIndexerSearch()">Fan-Out Search</button>
      </div>
      <div id="search-results" style="margin-top:14px" class="muted">Enter a query to fan out across healthy VPN-guarded indexers.</div>
    </div>
    <div class="card">
      <h2>Configured Indexers (Rate-Limit &amp; Health Backoff)</h2>
      <table>
        <thead><tr><th>Name</th><th>Protocol</th><th>Health</th><th>Rate Window</th><th>Failures</th><th>URL</th></tr></thead>
        <tbody id="indexers-body"><tr><td colspan="6" class="muted">Loading indexers...</td></tr></tbody>
      </table>
    </div>
  </section>

  <section id="tab-library" class="tab-panel">
    <div class="card">
      <h2>Monitored Library (*Arr TV / Movie / Music / Books)</h2>
      <table>
        <thead><tr><th>ID</th><th>Title</th><th>Kind</th><th>Profile</th><th>Root Folder</th><th>Monitored</th></tr></thead>
        <tbody id="library-body"><tr><td colspan="6" class="muted">Loading library...</td></tr></tbody>
      </table>
    </div>
    <div class="card">
      <h2>Wanted / Cutoff-Unmet Queue</h2>
      <table>
        <thead><tr><th>Item</th><th>Kind</th><th>Profile</th><th>Target</th></tr></thead>
        <tbody id="wanted-body"><tr><td colspan="4" class="muted">Loading wanted queue...</td></tr></tbody>
      </table>
    </div>
  </section>

  <section id="tab-requests" class="tab-panel">
    <div class="card">
      <h2>Submit Media Request (Seerr · Multipass Role Quotas)</h2>
      <div class="row">
        <select id="req-user">
          <option value="mp-admin">admin (Admin · Unlimited)</option>
          <option value="mp-bob">bob (PowerUser · Auto-Approve)</option>
          <option value="mp-alice">alice (Member · Approval Required)</option>
        </select>
        <select id="req-kind">
          <option value="movie">Movie</option>
          <option value="tv">TV Season</option>
          <option value="music">Music Album</option>
          <option value="book">Book</option>
        </select>
        <input id="req-title" class="grow" placeholder="Title (e.g. Dune Part Two)" />
        <input id="req-year" style="width:90px" placeholder="Year" />
        <button class="btn" onclick="submitRequest()">Submit Request</button>
      </div>
    </div>
    <div class="card">
      <h2>Requests Lifecycle (Pending → Approved → Searching → Downloading → Available)</h2>
      <table>
        <thead><tr><th>ID</th><th>Title</th><th>Type</th><th>Requester</th><th>Status</th><th>Actions</th></tr></thead>
        <tbody id="requests-body"><tr><td colspan="6" class="muted">Loading requests...</td></tr></tbody>
      </table>
    </div>
  </section>

  <section id="tab-subtitles" class="tab-panel">
    <div class="card">
      <h2>Language Profiles (OpenSubtitles · Subdl · Embedded · Whisper GPU)</h2>
      <table>
        <thead><tr><th>Profile</th><th>Languages</th><th>Min Score</th><th>Format</th><th>Whisper GPU Fallback</th></tr></thead>
        <tbody id="sub-profiles-body"><tr><td colspan="5" class="muted">Loading subtitle profiles...</td></tr></tbody>
      </table>
    </div>
    <div class="card">
      <h2>Subtitle Jobs &amp; Sidecar Placement (.srt / .vtt)</h2>
      <table>
        <thead><tr><th>Media Path</th><th>Language</th><th>Provider</th><th>Score</th><th>Status</th><th>Sidecar</th></tr></thead>
        <tbody id="sub-tasks-body"><tr><td colspan="6" class="muted">Loading subtitle tasks...</td></tr></tbody>
      </table>
    </div>
  </section>

  <section id="tab-profiles" class="tab-panel">
    <div class="card">
      <h2>Quality Profiles &amp; Custom Format Scoring</h2>
      <table>
        <thead><tr><th>Profile</th><th>Cutoff Tier</th><th>Upgrade Allowed</th><th>Min Seeders</th><th>Custom Formats</th></tr></thead>
        <tbody id="profiles-body"><tr><td colspan="5" class="muted">Loading profiles...</td></tr></tbody>
      </table>
    </div>
    <div class="card">
      <h2>Blocklist</h2>
      <div id="blocklist-body" class="muted">Loading blocklist...</div>
    </div>
  </section>
</main>

<div id="toast"></div>

<script>
let vpnUp = false;

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3200);
}

function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}

function fmtBytes(n) {
  if (!n) return '0 B';
  const u = ['B','KiB','MiB','GiB','TiB'];
  let i = 0; while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return n.toFixed(i ? 1 : 0) + ' ' + u[i];
}

async function apiJson(path, opts) {
  const r = await fetch(path, opts);
  const txt = await r.text();
  try { return { ok: r.ok, status: r.status, data: JSON.parse(txt) }; }
  catch { return { ok: r.ok, status: r.status, data: txt }; }
}

async function refreshAll() {
  const [st, xfer, tors, idx, lib, reqs, subs, profs] = await Promise.all([
    apiJson('/api/acquire/status'),
    apiJson('/api/v2/transfer/info'),
    apiJson('/api/v2/torrents/info'),
    apiJson('/api/acquire/indexers'),
    apiJson('/api/acquire/library'),
    apiJson('/api/acquire/requests'),
    apiJson('/api/acquire/subtitles'),
    apiJson('/api/acquire/profiles'),
  ]);

  if (st.ok && st.data) {
    vpnUp = !!st.data.tunnel_live;
    const vb = document.getElementById('vpn-badge');
    vb.className = 'badge ' + (vpnUp ? 'ok' : 'danger');
    vb.textContent = 'VPN KILL-SWITCH: ' + (st.data.kill_switch || 'STRICT') + ' · ' + (vpnUp ? 'TUNNEL UP' : 'FAIL-CLOSED');
    document.getElementById('vpn-region').textContent = (st.data.interface || 'wg0') + ' · ' + (st.data.region || 'nl-ams-01');
    document.getElementById('st-blocked').textContent = st.data.blocked_total ?? 0;
  }

  if (xfer.ok && xfer.data) {
    document.getElementById('st-dl').textContent = fmtBytes(xfer.data.dl_info_speed || 0) + '/s';
    document.getElementById('st-up').textContent = fmtBytes(xfer.data.up_info_speed || 0) + '/s';
  }

  if (tors.ok && Array.isArray(tors.data)) {
    document.getElementById('st-torrents').textContent = tors.data.length;
    const tb = document.getElementById('torrents-body');
    tb.innerHTML = tors.data.length ? tors.data.map(t => `
      <tr>
        <td class="mono">${t.name}</td>
        <td><span class="badge info">${t.category || '-'}</span></td>
        <td class="mono">${fmtBytes(t.size)}</td>
        <td><div class="progress"><span style="width:${Math.round((t.progress||0)*100)}%"></span></div></td>
        <td><span class="badge ok">${t.state}</span></td>
        <td>
          <button class="btn secondary sm" onclick="torAct('pause','${t.hash}')">Pause</button>
          <button class="btn secondary sm" onclick="torAct('resume','${t.hash}')">Resume</button>
          <button class="btn danger sm" onclick="torAct('delete','${t.hash}')">Del</button>
        </td>
      </tr>`).join('') : '<tr><td colspan="6" class="muted">No active torrents.</td></tr>';
  }

  if (idx.ok && Array.isArray(idx.data)) {
    document.getElementById('indexers-body').innerHTML = idx.data.map(i => `
      <tr>
        <td>${i.name}</td>
        <td class="mono">${i.protocol}</td>
        <td><span class="badge ${i.health === 'healthy' ? 'ok' : 'warn'}">${i.health}</span></td>
        <td class="mono">${i.queries_in_window}/${i.rate_limit_per_min} rpm</td>
        <td class="mono">${i.consecutive_failures}</td>
        <td class="mono muted">${i.base_url}</td>
      </tr>`).join('') || '<tr><td colspan="6" class="muted">No indexers configured.</td></tr>';
  }

  if (lib.ok && lib.data) {
    const items = lib.data.items || [];
    const wanted = lib.data.wanted || [];
    document.getElementById('library-body').innerHTML = items.map(it => `
      <tr>
        <td class="mono">${it.id}</td>
        <td>${it.title}</td>
        <td><span class="badge info">${it.media_kind}</span></td>
        <td class="mono">${it.quality_profile}</td>
        <td class="mono muted">${it.root_folder}</td>
        <td>${it.monitored ? 'Yes' : 'No'}</td>
      </tr>`).join('') || '<tr><td colspan="6" class="muted">Library is empty.</td></tr>';
    document.getElementById('wanted-body').innerHTML = wanted.map(w => `
      <tr>
        <td>${w.title}</td>
        <td><span class="badge warn">${w.media_kind}</span></td>
        <td class="mono">${w.quality_profile}</td>
        <td class="mono">${w.season ? 'S' + w.season + 'E' + w.episode : 'Cutoff / Missing'}</td>
      </tr>`).join('') || '<tr><td colspan="4" class="muted">All monitored items meet cutoff.</td></tr>';
  }

  if (reqs.ok && reqs.data) {
    const list = reqs.data.requests || [];
    document.getElementById('requests-body').innerHTML = list.map(r => `
      <tr>
        <td class="mono">${r.id}</td>
        <td>${r.title} ${r.year ? '(' + r.year + ')' : ''}</td>
        <td><span class="badge info">${r.media_type}</span></td>
        <td class="mono">${r.requester_name} (${r.requester_role})</td>
        <td><span class="badge ${r.status === 'available' ? 'ok' : r.status === 'denied' ? 'danger' : 'warn'}">${r.status}</span></td>
        <td>${r.status === 'pending' ? `<button class="btn sm" onclick="approveReq(${r.id})">Approve</button>` : '-'}</td>
      </tr>`).join('') || '<tr><td colspan="6" class="muted">No requests yet.</td></tr>';
  }

  if (subs.ok && subs.data) {
    const ps = subs.data.profiles || [];
    const ts = subs.data.tasks || [];
    document.getElementById('sub-profiles-body').innerHTML = ps.map(p => `
      <tr>
        <td>${p.name}</td>
        <td class="mono">${(p.languages || []).join(', ')}</td>
        <td class="mono">${p.min_score}</td>
        <td class="mono">.${p.preferred_format}</td>
        <td><span class="badge ${p.whisper_gpu_fallback ? 'ok' : 'warn'}">${p.whisper_gpu_fallback ? 'Enabled (' + p.whisper_model + ')' : 'Off'}</span></td>
      </tr>`).join('');
    document.getElementById('sub-tasks-body').innerHTML = ts.map(t => `
      <tr>
        <td class="mono">${t.media_path}</td>
        <td class="mono">${t.language}</td>
        <td class="mono">${t.provider || '-'}</td>
        <td class="mono">${t.score}${t.hash_matched ? ' (HASH)' : ''}</td>
        <td><span class="badge ok">${t.status}</span></td>
        <td class="mono muted">${t.sidecar_path || 'embedded'}</td>
      </tr>`).join('') || '<tr><td colspan="6" class="muted">No subtitle tasks yet.</td></tr>';
  }

  if (profs.ok && profs.data) {
    const ps = profs.data.profiles || [];
    document.getElementById('profiles-body').innerHTML = ps.map(p => `
      <tr>
        <td>${p.name}</td>
        <td class="mono">${p.cutoff}</td>
        <td>${p.upgrade_allowed ? 'Yes' : 'No'}</td>
        <td class="mono">${p.min_seeders}</td>
        <td class="mono">${p.custom_formats}</td>
      </tr>`).join('');
    document.getElementById('blocklist-body').textContent =
      'Blocked hashes: ' + (profs.data.blocklist_count ?? 0);
  }
}

async function toggleTunnel() {
  const action = vpnUp ? 'down' : 'up';
  const r = await apiJson('/api/acquire/vpn/tunnel?action=' + action, { method: 'POST' });
  toast(r.ok ? 'VPN tunnel -> ' + action.toUpperCase() : 'Failed to toggle VPN');
  refreshAll();
}

async function addMagnet() {
  const urls = document.getElementById('magnet-input').value.trim();
  const cat = document.getElementById('magnet-cat').value;
  if (!urls) return;
  const body = 'urls=' + encodeURIComponent(urls) + '&category=' + encodeURIComponent(cat);
  const r = await fetch('/api/v2/torrents/add', { method: 'POST', headers: {'Content-Type': 'application/x-www-form-urlencoded'}, body });
  toast(r.ok ? 'Torrent added' : 'Failed to add torrent');
  document.getElementById('magnet-input').value = '';
  refreshAll();
}

async function torAct(act, hash) {
  const body = 'hashes=' + encodeURIComponent(hash);
  await fetch('/api/v2/torrents/' + act, { method: 'POST', headers: {'Content-Type': 'application/x-www-form-urlencoded'}, body });
  toast('Torrent ' + act + 'd');
  refreshAll();
}

async function runIndexerSearch() {
  const q = document.getElementById('search-q').value.trim();
  const mode = document.getElementById('search-mode').value;
  const r = await apiJson('/api/acquire/indexers/search?mode=' + encodeURIComponent(mode) + '&q=' + encodeURIComponent(q), { method: 'POST' });
  const box = document.getElementById('search-results');
  if (!r.ok) {
    box.innerHTML = '<span class="badge danger">Blocked: ' + (r.data.error || r.data) + '</span>';
    return;
  }
  const planned = r.data.planned || [];
  box.innerHTML = planned.length
    ? planned.map(p => `<div class="mono" style="margin:4px 0"><span class="badge ok">${p.indexer}</span> ${p.url}</div>`).join('')
    : '<span class="muted">No eligible indexers available (rate-limited or backed off).</span>';
  refreshAll();
}

async function submitRequest() {
  const user = document.getElementById('req-user').value;
  const kind = document.getElementById('req-kind').value;
  const title = document.getElementById('req-title').value.trim();
  const year = document.getElementById('req-year').value.trim();
  if (!title) return;
  const qs = `user=${encodeURIComponent(user)}&kind=${encodeURIComponent(kind)}&title=${encodeURIComponent(title)}&year=${encodeURIComponent(year)}`;
  const r = await apiJson('/api/acquire/requests?' + qs, { method: 'POST' });
  toast(r.ok ? 'Request submitted (' + r.data.status + ')' : 'Request rejected: ' + (r.data.error || r.status));
  document.getElementById('req-title').value = '';
  refreshAll();
}

async function approveReq(id) {
  const r = await apiJson('/api/acquire/requests/approve?id=' + id + '&approver=mp-admin', { method: 'POST' });
  toast(r.ok ? 'Request #' + id + ' approved' : 'Approval failed');
  refreshAll();
}

refreshAll();
</script>
</body>
</html>
"##;

/// Builds an HTTP 200 `Response` serving the embedded Swingers WebUI.
pub fn render_webui_response() -> Response {
    Response::new(
        200,
        WEBUI_CONTENT_TYPE,
        SWINGERS_WEBUI_HTML.as_bytes().to_vec(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webui_is_zero_cdn_and_contains_all_six_tabs() {
        assert!(!SWINGERS_WEBUI_HTML.contains("https://cdn."));
        assert!(!SWINGERS_WEBUI_HTML.contains("unpkg.com"));
        assert!(!SWINGERS_WEBUI_HTML.contains("googleapis.com"));
        for tab in [
            "Active Downloads",
            "Search &amp; Indexers",
            "Wanted &amp; Library",
            "Requests",
            "Subtitles",
            "Quality Profiles &amp; Blocklist",
        ] {
            assert!(
                SWINGERS_WEBUI_HTML.contains(tab),
                "missing tab in Swingers WebUI: {}",
                tab
            );
        }
        let resp = render_webui_response();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body.len(), SWINGERS_WEBUI_HTML.len());
    }
}
