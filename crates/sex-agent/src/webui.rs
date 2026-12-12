// SPDX-License-Identifier: GPL-3.0-only
//! Zero-CDN dark-mode HTML5/CSS/JS workspace panel for `sex-agent`.

/// Returns the self-contained dark-mode HTML5 workspace panel for `sex-agent`.
pub const fn render_dashboard_html() -> &'static str {
    DASHBOARD_HTML
}

const DASHBOARD_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sex-agent — SexOS Server Edition Control Panel</title>
<style>
:root{
  --bg:#0b0d12;--panel:#131722;--panel2:#191f2e;--border:#262f45;
  --text:#e6ebf5;--muted:#8a96b0;--accent:#c084fc;--cyan:#38bdf8;
  --green:#34d399;--amber:#fbbf24;--red:#f87171;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  --sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:14px;line-height:1.45;padding:20px}
header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;padding-bottom:16px;border-bottom:1px solid var(--border);margin-bottom:20px}
.brand{display:flex;align-items:center;gap:10px}
.dot{width:10px;height:10px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
h1{font-size:18px;font-weight:700;letter-spacing:.3px}
.sub{color:var(--muted);font-size:12px;font-family:var(--mono)}
.toolbar{display:flex;gap:8px;flex-wrap:wrap}
button{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 12px;font-size:12px;font-weight:600;cursor:pointer;transition:border-color .15s,background .15s}
button:hover{border-color:var(--accent);background:#20273a}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:12px}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:8px}
.card-title{font-size:14px;font-weight:700;color:var(--accent);text-transform:uppercase;letter-spacing:.6px}
.badge{font-family:var(--mono);font-size:11px;padding:2px 8px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);color:var(--cyan)}
.badge.ok{color:var(--green);border-color:#1e4d3b}
.badge.warn{color:var(--amber);border-color:#5b4616}
.badge.frozen{color:var(--cyan);border-color:#1b4965}
.badge.err{color:var(--red);border-color:#5c2323}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #1d2436;vertical-align:middle}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase}
.mono{font-family:var(--mono)}
.bar-wrap{width:100%;height:8px;background:#0f131d;border-radius:4px;overflow:hidden;border:1px solid var(--border)}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--cyan),var(--accent));transition:width .25s}
.row-actions{display:flex;gap:6px}
.btn-xs{padding:3px 8px;font-size:11px}
.empty{color:var(--muted);font-size:12px;font-style:italic;padding:8px 0}
footer{margin-top:20px;color:var(--muted);font-size:11px;font-family:var(--mono);display:flex;justify-content:space-between}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="dot" id="live-dot"></span>
    <div>
      <h1>sex-agent <span style="color:var(--accent)">Engine 6 &amp; 8</span></h1>
      <div class="sub">Eliza/Tether/Soma Gateway &middot; Dograh Voice &middot; Pollers &middot; Local GPU AI &middot; Radicle Seed &middot; drag-vmm DeepFreeze</div>
    </div>
  </div>
  <div class="toolbar">
    <button onclick="refresh()">Refresh</button>
    <button onclick="postAction('/api/pollers/tick')">Tick Pollers</button>
    <button onclick="postAction('/api/vmm/tick')">Sweep Idle VMs</button>
  </div>
</header>

<main class="grid">
  <section class="card">
    <div class="card-head">
      <span class="card-title">Agent Gateway &amp; narhorn-bridge</span>
      <span class="badge ok" id="gw-badge">0 active</span>
    </div>
    <div id="gw-body"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <span class="card-title">Cron Pollers &amp; Denim Idle</span>
      <span class="badge" id="poll-badge">idle</span>
    </div>
    <div id="poll-body"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <span class="card-title">Local GPU AI Dispatcher</span>
      <span class="badge" id="ai-badge">0 jobs</span>
    </div>
    <div id="ai-body"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <span class="card-title">Dograh Voice &amp; Whisper Queue</span>
      <span class="badge" id="voice-badge">0 queued</span>
    </div>
    <div id="voice-body"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <span class="card-title">Radicle Seed Node</span>
      <span class="badge" id="rad-badge">zima</span>
    </div>
    <div id="rad-body"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <span class="card-title">drag-vmm DeepFreeze Controller</span>
      <span class="badge frozen" id="vmm-badge">0 running</span>
    </div>
    <div id="vmm-body"></div>
  </section>
</main>

<footer>
  <span>SexOS Server Edition &middot; #![no_std] + alloc &middot; zero-CDN UI</span>
  <span id="last-sync">syncing...</span>
</footer>

<script>
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function postAction(url){
  try{await fetch(url,{method:'POST'});await refresh();}catch(e){console.error(e);}
}
async function refresh(){
  try{
    const r=await fetch('/api/status');
    const d=await r.json();
    renderGateway(d.gateway);
    renderPollers(d.pollers);
    renderAi(d.local_ai);
    renderVoice(d.voice);
    renderRadicle(d.radicle);
    renderVmm(d.vmm);
    document.getElementById('last-sync').textContent='updated '+new Date().toLocaleTimeString();
  }catch(e){
    document.getElementById('live-dot').style.background='var(--red)';
  }
}
function renderGateway(g){
  document.getElementById('gw-badge').textContent=g.active+' active / '+g.total;
  if(!g.sessions.length){document.getElementById('gw-body').innerHTML='<div class="empty">No active sessions</div>';return;}
  let h='<table><thead><tr><th>Session</th><th>Backend</th><th>Policy</th><th>Tokens</th><th>State</th></tr></thead><tbody>';
  for(const s of g.sessions){
    h+=`<tr><td class="mono">${esc(s.id)}</td><td>${esc(s.backend)}</td><td class="mono">${esc(s.policy)}</td><td class="mono">${s.used_tokens}/${s.max_tokens}</td><td><span class="badge ${s.state==='active'?'ok':'warn'}">${esc(s.state)}</span></td></tr>`;
  }
  document.getElementById('gw-body').innerHTML=h+'</tbody></table>';
}
function renderPollers(p){
  const b=document.getElementById('poll-badge');
  b.textContent='Denim: '+p.denim_hint+' ('+p.sleep_ms+'ms)';
  if(!p.pollers.length){document.getElementById('poll-body').innerHTML='<div class="empty">No pollers registered</div>';return;}
  let h='<table><thead><tr><th>Name</th><th>Kind</th><th>Runs</th><th>Emitted</th><th>Dedup</th></tr></thead><tbody>';
  for(const x of p.pollers){
    h+=`<tr><td>${esc(x.name)}</td><td class="mono">${esc(x.kind)}</td><td class="mono">${x.runs}</td><td class="mono">${x.emitted}</td><td class="mono">${x.dedup_hits}</td></tr>`;
  }
  document.getElementById('poll-body').innerHTML=h+'</tbody></table>';
}
function renderAi(a){
  document.getElementById('ai-badge').textContent=a.jobs.length+' jobs';
  let h='';
  for(const dev of a.devices){
    const pct=dev.total_vram_mb>0?Math.min(100,Math.round(((dev.used_vram_mb+dev.reserved_vram_mb)/dev.total_vram_mb)*100)):0;
    h+=`<div style="margin-bottom:8px"><div style="display:flex;justify-content:space-between;font-size:12px"><span class="mono">${esc(dev.backend)} &middot; ${esc(dev.name)}</span><span class="mono">${dev.total_vram_mb>0?(dev.used_vram_mb+'/'+dev.total_vram_mb+' MiB'):'CPU'}</span></div>`;
    if(dev.total_vram_mb>0)h+=`<div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div>`;
    h+='</div>';
  }
  if(a.jobs.length){
    h+='<table><thead><tr><th>Job</th><th>Kind</th><th>Backend</th><th>Status</th></tr></thead><tbody>';
    for(const j of a.jobs){
      h+=`<tr><td class="mono">${esc(j.id)}</td><td>${esc(j.kind)}</td><td class="mono">${esc(j.backend)}</td><td><span class="badge">${esc(j.status)}</span></td></tr>`;
    }
    h+='</tbody></table>';
  }
  document.getElementById('ai-body').innerHTML=h;
}
function renderVoice(v){
  document.getElementById('voice-badge').textContent=v.queued_jobs+' queued / '+v.sessions+' calls';
  if(!v.jobs.length){document.getElementById('voice-body').innerHTML='<div class="empty">Whisper queue empty</div>';return;}
  let h='<table><thead><tr><th>Job</th><th>Target</th><th>Lang</th><th>Status</th></tr></thead><tbody>';
  for(const j of v.jobs){
    h+=`<tr><td class="mono">${esc(j.job_id)}</td><td class="mono">${esc(j.target)}</td><td class="mono">${esc(j.language)}</td><td><span class="badge">${esc(j.status)}</span></td></tr>`;
  }
  document.getElementById('voice-body').innerHTML=h+'</tbody></table>';
}
function renderRadicle(r){
  document.getElementById('rad-badge').textContent=r.alias+' ('+r.repos.length+')';
  if(!r.repos.length){document.getElementById('rad-body').innerHTML='<div class="empty">No repos indexed</div>';return;}
  let h='<table><thead><tr><th>Repo</th><th>RID</th><th>Delegates</th><th>Refs</th></tr></thead><tbody>';
  for(const x of r.repos){
    h+=`<tr><td class="mono">${esc(x.name)}</td><td class="mono" style="font-size:11px">${esc(x.rid)}</td><td class="mono">${x.delegates}</td><td class="mono">${x.refs}</td></tr>`;
  }
  document.getElementById('rad-body').innerHTML=h+'</tbody></table>';
}
function renderVmm(v){
  document.getElementById('vmm-badge').textContent=v.running+' running / '+v.deep_frozen+' frozen';
  if(!v.vms.length){document.getElementById('vmm-body').innerHTML='<div class="empty">No microVMs registered</div>';return;}
  let h='<table><thead><tr><th>VM</th><th>Workload</th><th>State</th><th>Denim</th><th>Action</th></tr></thead><tbody>';
  for(const x of v.vms){
    const cls=x.state==='running'?'ok':(x.state==='deep-frozen'?'frozen':'warn');
    h+=`<tr><td class="mono">${esc(x.name)}</td><td>${esc(x.workload)}</td><td><span class="badge ${cls}">${esc(x.state)}</span></td><td class="mono">${x.compressed_kb} KiB</td><td class="row-actions"><button class="btn-xs" onclick="postAction('/api/vmm/${encodeURIComponent(x.id)}/wake')">Wake</button><button class="btn-xs" onclick="postAction('/api/vmm/${encodeURIComponent(x.id)}/freeze')">Freeze</button></td></tr>`;
  }
  document.getElementById('vmm-body').innerHTML=h+'</tbody></table>';
}
refresh();
setInterval(refresh,5000);
</script>
</body>
</html>
"#;
