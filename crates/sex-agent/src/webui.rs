// SPDX-License-Identifier: GPL-3.0-only
//! Zero-CDN Bottleglass Hyprland-tiling HTML5/CSS/JS workspace panel for `sex-agent`.

/// Returns the self-contained Bottleglass Hyprland-tiling HTML5 workspace panel for `sex-agent`.
pub const fn render_dashboard_html() -> &'static str {
    DASHBOARD_HTML
}

const DASHBOARD_HTML: &str = r#"<!DOCTYPE html>
<html lang="en" data-theme="bottleglass">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sex-agent — SexOS Server Edition Control Panel</title>
<style>
:root{
  --bg:#07080f;--bg-minimal:#0d0f14;
  --glass-bar:rgba(16,18,30,0.48);--glass-panel:rgba(14,16,26,0.42);
  --glass-panel-hover:rgba(18,22,36,0.54);--glass-inset:rgba(8,10,18,0.52);
  --border:rgba(255,255,255,0.13);--border-bar:rgba(255,255,255,0.14);
  --text:#eef2ff;--muted:#93a1c2;--accent:#c084fc;--magenta:#b829dd;--cyan:#00e5ff;
  --green:#34d399;--amber:#fbbf24;--red:#f87171;
  --gap:14px;--radius:16px;--pill:999px;--blur:blur(20px) saturate(150%);
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  --sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
}
html[data-theme="clear"]{
  --glass-bar:rgba(18,22,38,0.36);--glass-panel:rgba(16,20,34,0.30);
  --glass-panel-hover:rgba(22,28,46,0.42);--glass-inset:rgba(10,14,24,0.40);
  --border:rgba(255,255,255,0.18);--border-bar:rgba(255,255,255,0.20);
}
html[data-theme="minimal"]{
  --bg:#0d0f14;--glass-bar:rgba(20,23,34,0.88);--glass-panel:rgba(18,21,31,0.84);
  --glass-panel-hover:rgba(24,28,41,0.92);--glass-inset:rgba(12,14,20,0.86);
  --border:rgba(255,255,255,0.09);--border-bar:rgba(255,255,255,0.11);
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{min-height:100%}
body{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:14px;line-height:1.45;position:relative;overflow-x:hidden}
.bg-canvas{
  position:fixed;inset:0;z-index:-2;pointer-events:none;
  background:
    radial-gradient(62% 52% at 14% 12%,rgba(184,41,221,0.24) 0%,rgba(184,41,221,0.05) 45%,transparent 74%),
    radial-gradient(56% 48% at 86% 18%,rgba(0,229,255,0.20) 0%,rgba(0,229,255,0.04) 46%,transparent 74%),
    radial-gradient(52% 44% at 52% 92%,rgba(184,41,221,0.14) 0%,rgba(0,229,255,0.08) 42%,transparent 72%),
    linear-gradient(160deg,#07080f 0%,#0a0c18 52%,#07080f 100%);
}
.bg-stars{
  position:fixed;inset:0;z-index:-1;pointer-events:none;opacity:0.72;
  background-image:
    radial-gradient(1.2px 1.2px at 18px 24px,rgba(255,255,255,0.85),transparent 60%),
    radial-gradient(1px 1px at 92px 68px,rgba(0,229,255,0.75),transparent 60%),
    radial-gradient(1.4px 1.4px at 164px 36px,rgba(255,255,255,0.65),transparent 60%),
    radial-gradient(1px 1px at 228px 118px,rgba(184,41,221,0.80),transparent 60%),
    radial-gradient(1.1px 1.1px at 56px 144px,rgba(255,255,255,0.55),transparent 60%),
    radial-gradient(1.3px 1.3px at 138px 186px,rgba(0,229,255,0.60),transparent 60%),
    radial-gradient(1px 1px at 272px 72px,rgba(255,255,255,0.70),transparent 60%);
  background-size:290px 210px;
}
html[data-theme="clear"] .bg-canvas{
  background:
    radial-gradient(70% 60% at 18% 10%,rgba(0,229,255,0.22) 0%,transparent 65%),
    radial-gradient(66% 56% at 84% 85%,rgba(184,41,221,0.22) 0%,transparent 65%),
    linear-gradient(145deg,#090d1a 0%,#0d1326 50%,#080b16 100%);
}
html[data-theme="clear"] .bg-stars{opacity:0.08}
html[data-theme="minimal"] .bg-canvas{background:radial-gradient(60% 45% at 50% 0%,rgba(184,41,221,0.06),transparent 68%),#0d0f14}
html[data-theme="minimal"] .bg-stars{opacity:0}

.shell{max-width:1420px;margin:0 auto;padding:14px 14px 32px;display:flex;flex-direction:column;gap:var(--gap)}

header.topbar{
  position:sticky;top:14px;z-index:40;
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:8px 14px;border-radius:var(--pill);
  background:var(--glass-bar);backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border-bar);
  box-shadow:0 12px 32px rgba(0,0,0,0.42),inset 0 1px 0 rgba(255,255,255,0.12);
}
.brand{display:flex;align-items:center;gap:10px;padding-left:4px;white-space:nowrap}
.dot{width:10px;height:10px;border-radius:50%;background:var(--green);box-shadow:0 0 12px var(--green)}
h1{font-size:15px;font-weight:700;letter-spacing:.25px;display:flex;align-items:center;gap:8px}
.engine-chip{font-family:var(--mono);font-size:11px;font-weight:600;padding:2px 8px;border-radius:var(--pill);background:rgba(184,41,221,0.18);color:var(--accent);border:1px solid rgba(192,132,252,0.34)}

.view-tabs{display:flex;align-items:center;gap:4px;overflow-x:auto;scrollbar-width:none}
.view-tabs::-webkit-scrollbar{display:none}
.view-tabs button{
  background:transparent;color:var(--muted);border:1px solid transparent;border-radius:var(--pill);
  padding:6px 12px;font-size:12px;font-weight:600;cursor:pointer;white-space:nowrap;transition:all .18s ease;
}
.view-tabs button:hover{color:var(--text);background:rgba(255,255,255,0.07);border-color:rgba(255,255,255,0.12)}
.view-tabs button.active{
  color:#fff;background:linear-gradient(135deg,rgba(184,41,221,0.34),rgba(0,229,255,0.22));
  border-color:rgba(0,229,255,0.42);box-shadow:0 0 14px rgba(184,41,221,0.26);
}

.toolbar{display:flex;align-items:center;gap:8px;flex-wrap:nowrap}
button{
  background:rgba(255,255,255,0.06);color:var(--text);border:1px solid var(--border);
  border-radius:var(--pill);padding:6px 12px;font-size:12px;font-weight:600;cursor:pointer;
  transition:all .18s ease;white-space:nowrap;
}
button:hover{border-color:rgba(0,229,255,0.45);box-shadow:0 0 14px rgba(0,229,255,0.20);color:#fff}
.theme-pill{display:inline-flex;align-items:center;gap:6px}
.theme-pill kbd{font-family:var(--mono);font-size:10px;padding:1px 5px;border-radius:5px;background:rgba(0,229,255,0.14);color:var(--cyan);border:1px solid rgba(0,229,255,0.28)}

.mp-avatar{display:inline-flex;align-items:center;gap:7px;padding:3px 10px 3px 4px;border-radius:var(--pill);background:rgba(255,255,255,0.06);border:1px solid var(--border);font-size:12px;font-weight:600}
.mp-avatar-orb{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;font-family:var(--mono);font-size:10px;font-weight:700;color:#fff;background:linear-gradient(135deg,var(--magenta),var(--cyan));box-shadow:0 0 10px rgba(184,41,221,0.45)}

.sub-ribbon{
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;
  padding:10px 16px;border-radius:var(--radius);
  background:var(--glass-panel);backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);box-shadow:0 8px 26px rgba(0,0,0,0.28),inset 0 1px 0 rgba(255,255,255,0.08);
}
.sub{color:var(--muted);font-size:12px;font-family:var(--mono)}
.ribbon-actions{display:flex;gap:8px;flex-wrap:wrap}

.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(410px,1fr));gap:var(--gap)}
.card{
  background:var(--glass-panel);backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px;
  display:flex;flex-direction:column;gap:12px;
  box-shadow:0 10px 30px rgba(0,0,0,0.34),inset 0 1px 0 rgba(255,255,255,0.09);
  transition:border-color .2s ease,box-shadow .2s ease,background .2s ease;
}
.card:hover{
  background:var(--glass-panel-hover);border-color:rgba(0,229,255,0.32);
  box-shadow:0 12px 36px rgba(0,0,0,0.40),0 0 22px rgba(184,41,221,0.14),0 0 18px rgba(0,229,255,0.12),inset 0 1px 0 rgba(255,255,255,0.14);
}
.card.hidden{display:none}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:8px}
.card-title{font-size:13px;font-weight:700;color:var(--cyan);text-transform:uppercase;letter-spacing:.7px}
.badge{font-family:var(--mono);font-size:11px;font-weight:600;padding:3px 9px;border-radius:var(--pill);background:rgba(255,255,255,0.05);border:1px solid var(--border);color:var(--cyan)}
.badge.ok{color:var(--green);border-color:rgba(52,211,153,0.42);background:rgba(52,211,153,0.12)}
.badge.warn{color:var(--amber);border-color:rgba(251,191,36,0.45);background:rgba(251,191,36,0.12)}
.badge.frozen{color:var(--cyan);border-color:rgba(0,229,255,0.40);background:rgba(0,229,255,0.12)}
.badge.err{color:var(--red);border-color:rgba(248,113,113,0.48);background:rgba(248,113,113,0.14)}

table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid rgba(255,255,255,0.07);vertical-align:middle}
th{color:var(--muted);font-weight:600;font-size:10.5px;text-transform:uppercase;letter-spacing:.6px}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover td{background:rgba(0,229,255,0.04)}
.mono{font-family:var(--mono)}
.bar-wrap{width:100%;height:8px;background:var(--glass-inset);border-radius:var(--pill);overflow:hidden;border:1px solid var(--border);margin-top:4px}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--magenta),var(--cyan));box-shadow:0 0 10px rgba(0,229,255,0.45);transition:width .25s}
.row-actions{display:flex;gap:6px}
.btn-xs{padding:3px 9px;font-size:11px;border-radius:8px}
.empty{color:var(--muted);font-size:12px;font-style:italic;padding:8px 0}

footer{
  padding:10px 16px;border-radius:var(--radius);
  background:var(--glass-panel);backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);
  border:1px solid var(--border);color:var(--muted);font-size:11.5px;font-family:var(--mono);
  display:flex;justify-content:space-between;align-items:center;
}
@media(max-width:960px){
  header.topbar{border-radius:20px;flex-wrap:wrap}
  .grid{grid-template-columns:1fr}
}
</style>
</head>
<body>
<div class="bg-canvas" aria-hidden="true"></div>
<div class="bg-stars" aria-hidden="true"></div>

<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class="dot" id="live-dot"></span>
      <h1>sex-agent <span class="engine-chip">Engine 6 &amp; 8</span></h1>
    </div>

    <nav class="view-tabs" role="tablist">
      <button class="active" onclick="filterGroup('all',this)">All Panels</button>
      <button onclick="filterGroup('agents',this)">Agents &amp; Voice</button>
      <button onclick="filterGroup('compute',this)">GPU &amp; Pollers</button>
      <button onclick="filterGroup('infra',this)">Seed &amp; VMM</button>
    </nav>

    <div class="toolbar">
      <button class="theme-pill" id="btn-theme" onclick="cycleTheme()" title="Cycle Bottleglass theme (T)">
        <span id="theme-label">Bottleglass</span>
        <kbd>T</kbd>
      </button>
      <div class="mp-avatar" title="Multipass Identity">
        <span class="mp-avatar-orb">MP</span>
        <span>ops</span>
      </div>
    </div>
  </header>

  <div class="sub-ribbon">
    <div class="sub">Eliza/Tether/Soma Gateway &middot; Dograh Voice &middot; Pollers &middot; Local GPU AI &middot; Radicle Seed &middot; drag-vmm DeepFreeze</div>
    <div class="ribbon-actions">
      <button onclick="refresh()">Refresh</button>
      <button onclick="postAction('/api/pollers/tick')">Tick Pollers</button>
      <button onclick="postAction('/api/vmm/tick')">Sweep Idle VMs</button>
    </div>
  </div>

  <main class="grid">
    <section class="card" data-group="agents">
      <div class="card-head">
        <span class="card-title">Agent Gateway &amp; narhorn-bridge</span>
        <span class="badge ok" id="gw-badge">0 active</span>
      </div>
      <div id="gw-body"></div>
    </section>

    <section class="card" data-group="compute">
      <div class="card-head">
        <span class="card-title">Cron Pollers &amp; Denim Idle</span>
        <span class="badge" id="poll-badge">idle</span>
      </div>
      <div id="poll-body"></div>
    </section>

    <section class="card" data-group="compute">
      <div class="card-head">
        <span class="card-title">Local GPU AI Dispatcher</span>
        <span class="badge" id="ai-badge">0 jobs</span>
      </div>
      <div id="ai-body"></div>
    </section>

    <section class="card" data-group="agents">
      <div class="card-head">
        <span class="card-title">Dograh Voice &amp; Whisper Queue</span>
        <span class="badge" id="voice-badge">0 queued</span>
      </div>
      <div id="voice-body"></div>
    </section>

    <section class="card" data-group="infra">
      <div class="card-head">
        <span class="card-title">Radicle Seed Node</span>
        <span class="badge" id="rad-badge">zima</span>
      </div>
      <div id="rad-body"></div>
    </section>

    <section class="card" data-group="infra">
      <div class="card-head">
        <span class="card-title">drag-vmm DeepFreeze Controller</span>
        <span class="badge frozen" id="vmm-badge">0 running</span>
      </div>
      <div id="vmm-body"></div>
    </section>
  </main>

  <footer>
    <span>SexOS Server Edition &middot; #![no_std] + alloc &middot; zero-CDN Bottleglass UI</span>
    <span id="last-sync">syncing...</span>
  </footer>
</div>

<script>
const THEMES=[{id:'bottleglass',label:'Bottleglass'},{id:'clear',label:'Clear Blur'},{id:'minimal',label:'Minimal Dark'}];
let themeIdx=0;
function applyTheme(idx){
  themeIdx=((idx%THEMES.length)+THEMES.length)%THEMES.length;
  document.documentElement.setAttribute('data-theme',THEMES[themeIdx].id);
  const lbl=document.getElementById('theme-label');
  if(lbl)lbl.textContent=THEMES[themeIdx].label;
  try{localStorage.setItem('sexos_agent_theme',THEMES[themeIdx].id);}catch(_){}
}
function cycleTheme(){applyTheme(themeIdx+1);}
(()=>{
  try{
    const s=localStorage.getItem('sexos_agent_theme');
    const i=THEMES.findIndex(t=>t.id===s);
    if(i>=0)applyTheme(i);
  }catch(_){}
  window.addEventListener('keydown',e=>{
    if(e.target&&['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))return;
    if(!e.metaKey&&!e.ctrlKey&&!e.altKey&&(e.key==='t'||e.key==='T')){e.preventDefault();cycleTheme();}
  });
})();
function filterGroup(grp,btn){
  document.querySelectorAll('.view-tabs button').forEach(b=>b.classList.remove('active'));
  if(btn)btn.classList.add('active');
  document.querySelectorAll('main.grid .card').forEach(c=>{
    c.classList.toggle('hidden',grp!=='all'&&c.dataset.group!==grp);
  });
}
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
