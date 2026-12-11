// SPDX-License-Identifier: GPL-3.0-only
//! Sleek zero-CDN frosted-glass dark-mode WebUI (`/`) for `sex-debrid`.
//!
//! Displays:
//! - Live VPN Kill-Switch badge (tunnel status, interface/exit IP, blocked leak counter)
//! - RoxxyHub / Stremio API key & addon manifest copy boxes
//! - Active sequential HTTP byte-range streams with visual piece buffer bar
//! - Cached torrents table with LRU quota bar, Denim power-state badge, and
//!   1-click "Promote to Brootlite Library" (`SEXFS2` CoW reflink) button

use alloc::format;
use alloc::string::String;
use core::fmt::Write;

use crate::guard::VpnTunnelState;
use crate::http::{json_escape, HttpResponse};
use crate::DebridEngine;

pub fn render_dashboard(engine: &DebridEngine) -> HttpResponse {
    let api_key = engine
        .auth
        .primary_token()
        .map(|t| t.token.as_str())
        .unwrap_or("");
    let public_url = engine.config.public_url.trim_end_matches('/');
    let stremio_url = format!("{}/stremio/{}/manifest.json", public_url, api_key);
    let rd_url = format!("{}/rest/1.0", public_url);

    let (vpn_class, vpn_label, vpn_detail) = match &engine.vpn.state {
        VpnTunnelState::Up { interface, exit_ip } => (
            "badge-up",
            "VPN KILL-SWITCH: PROTECTED",
            format!("{} • {}", interface, exit_ip),
        ),
        VpnTunnelState::Down { reason } => (
            "badge-down",
            if engine.vpn.strict {
                "VPN KILL-SWITCH: FAIL-CLOSED"
            } else {
                "VPN DOWN (PERMISSIVE)"
            },
            format!("{} • {} blocked", reason, engine.vpn.blocked_attempts),
        ),
        VpnTunnelState::Unknown => (
            "badge-warn",
            if engine.vpn.strict {
                "VPN KILL-SWITCH: LOCKED"
            } else {
                "VPN: UNVERIFIED"
            },
            format!("{} blocked attempts", engine.vpn.blocked_attempts),
        ),
    };

    let used_bytes = engine.cache.used_bytes();
    let max_bytes = engine.cache.max_bytes.max(1);
    let quota_pct = ((used_bytes.saturating_mul(100)) / max_bytes).min(100);
    let denim_hint = engine.denim_power_hint();

    let mut streams_html = String::new();
    if engine.streams.is_empty() {
        streams_html.push_str(
            "<div class=\"empty\">No active streams — Denim power hint: <code>AggressiveIdle</code></div>",
        );
    } else {
        for s in engine.streams.values() {
            let cached = engine.cache.get(&s.info_hash);
            let buckets = s.buffer_bitmap(
                &|p| cached.map(|c| c.has_piece(p)).unwrap_or(false),
                24,
            );
            let mut segs = String::new();
            for pct in buckets {
                let cls = if pct >= 90 {
                    "seg-full"
                } else if pct > 0 {
                    "seg-part"
                } else {
                    "seg-empty"
                };
                let _ = write!(segs, "<span class=\"seg {}\" title=\"{}%\"></span>", cls, pct);
            }
            let _ = write!(
                streams_html,
                "<div class=\"stream-card\"><div class=\"stream-head\"><strong>{}</strong><span class=\"pill\">Seeks: {} • Served: {}</span></div><div class=\"buffer-bar\" aria-label=\"Sequential piece buffer\">{}</div><div class=\"meta\">Cursor: {} / {} • Read-ahead: 16 MiB (Head 4 MiB + Tail 2 MiB pinned)</div></div>",
                html_escape(&s.filename),
                s.seek_count,
                fmt_bytes(s.bytes_served),
                segs,
                fmt_bytes(s.cursor),
                fmt_bytes(s.span.length),
            );
        }
    }

    let mut cache_rows = String::new();
    if engine.cache.is_empty() {
        cache_rows.push_str(
            "<tr><td colspan=\"5\" class=\"empty\">Cache is empty — add a magnet via RoxxyHub, Brootlite, or Real-Debrid API.</td></tr>",
        );
    } else {
        for (_, item) in engine.cache.iter() {
            let fid = item.primary_video_file().map(|f| f.id).unwrap_or(1);
            let promo_btn = if item.promoted_to_library {
                String::from("<span class=\"pill ok\">Promoted (CoW)</span>")
            } else {
                format!(
                    "<button class=\"btn-promote\" onclick=\"promote('{}', {})\">Promote to Brootlite Library</button>",
                    html_escape(&item.info_hash),
                    fid
                )
            };
            let _ = write!(
                cache_rows,
                "<tr><td><strong>{}</strong><div class=\"hash\">{}</div></td><td>{}</td><td>{}%</td><td>{}</td><td>{}</td></tr>",
                html_escape(&item.name),
                html_escape(&item.info_hash),
                fmt_bytes(item.total_bytes),
                item.progress_pct(),
                if item.pinned { "Pinned" } else { "LRU" },
                promo_btn,
            );
        }
    }

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sex-debrid • Local Debrid Engine</title>
<style>
:root{{--bg:#09090f;--glass:rgba(24,22,36,0.72);--border:rgba(255,255,255,0.11);--accent:#d946ef;--accent2:#38bdf8;--text:#f4f4f8;--muted:#9ca3af;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;}}
*{{box-sizing:border-box;margin:0;padding:0;}}
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:radial-gradient(circle at 18% 12%,rgba(217,70,239,0.22),transparent 42%),radial-gradient(circle at 82% 18%,rgba(56,189,248,0.16),transparent 40%),var(--bg);color:var(--text);min-height:100vh;padding:24px;}}
.wrap{{max-width:1120px;margin:0 auto;display:grid;gap:18px;}}
.glass{{background:var(--glass);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);border:1px solid var(--border);border-radius:16px;padding:18px 20px;box-shadow:0 12px 36px rgba(0,0,0,0.4);}}
header{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;}}
h1{{font-size:1.35rem;letter-spacing:-0.02em;display:flex;align-items:center;gap:10px;}}
h2{{font-size:0.95rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--muted);margin-bottom:12px;}}
.badge{{padding:6px 12px;border-radius:999px;font-size:0.78rem;font-weight:700;border:1px solid var(--border);display:inline-flex;align-items:center;gap:8px;}}
.badge-up{{background:rgba(34,197,94,0.16);color:#86efac;border-color:rgba(34,197,94,0.35);}}
.badge-down{{background:rgba(239,68,68,0.18);color:#fca5a5;border-color:rgba(239,68,68,0.4);}}
.badge-warn{{background:rgba(245,158,11,0.18);color:#fde68a;border-color:rgba(245,158,11,0.4);}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;}}
.copy-row{{display:flex;gap:8px;margin-top:6px;}}
input.ro{{flex:1;background:rgba(0,0,0,0.35);border:1px solid var(--border);border-radius:10px;padding:8px 10px;color:var(--text);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.82rem;}}
button{{background:linear-gradient(135deg,var(--accent),#9333ea);color:#fff;border:none;border-radius:10px;padding:8px 12px;font-size:0.8rem;font-weight:600;cursor:pointer;}}
button:hover{{filter:brightness(1.1);}}
.btn-promote{{background:linear-gradient(135deg,#0ea5e9,#6366f1);padding:6px 10px;font-size:0.76rem;}}
.quota-track{{height:10px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;margin:8px 0;}}
.quota-fill{{height:100%;background:linear-gradient(90deg,var(--accent2),var(--accent));}}
.stream-card{{padding:12px;border:1px solid var(--border);border-radius:12px;background:rgba(0,0,0,0.25);margin-bottom:10px;}}
.stream-head{{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;}}
.buffer-bar{{display:grid;grid-template-columns:repeat(24,1fr);gap:3px;height:14px;margin-bottom:8px;}}
.seg{{border-radius:3px;}}
.seg-full{{background:var(--ok);}}
.seg-part{{background:var(--warn);}}
.seg-empty{{background:rgba(255,255,255,0.1);}}
.pill{{font-size:0.74rem;padding:3px 8px;border-radius:999px;background:rgba(255,255,255,0.08);color:var(--muted);}}
.pill.ok{{background:rgba(34,197,94,0.18);color:#86efac;}}
.meta,.hash,.empty{{font-size:0.78rem;color:var(--muted);}}
.hash{{font-family:ui-monospace,monospace;font-size:0.72rem;margin-top:2px;}}
table{{width:100%;border-collapse:collapse;font-size:0.86rem;}}
th,td{{text-align:left;padding:10px 8px;border-bottom:1px solid rgba(255,255,255,0.06);}}
th{{color:var(--muted);font-weight:600;font-size:0.76rem;text-transform:uppercase;}}
</style>
</head>
<body>
<div class="wrap">
  <header class="glass">
    <div>
      <h1>sex-debrid <span class="pill">Denim: {denim}</span></h1>
      <div class="meta">Pure-Rust Local Debrid Engine • Real-Debrid v1.0 • TorBox • AllDebrid • Stremio</div>
    </div>
    <div class="badge {vpn_class}" title="{vpn_detail}">{vpn_label} • {vpn_detail}</div>
  </header>

  <section class="grid2">
    <div class="glass">
      <h2>RoxxyHub / Real-Debrid API Key</h2>
      <div class="meta">Endpoint: <code>{rd_url}</code></div>
      <div class="copy-row">
        <input class="ro" id="rdkey" readonly value="{api_key}">
        <button onclick="copyVal('rdkey')">Copy Key</button>
      </div>
    </div>
    <div class="glass">
      <h2>Brootlite / Stremio Addon Manifest</h2>
      <div class="meta">Wraps magnets &amp; cached hashes into instant HTTP Range streams</div>
      <div class="copy-row">
        <input class="ro" id="stremio" readonly value="{stremio_url}">
        <button onclick="copyVal('stremio')">Copy URL</button>
      </div>
    </div>
  </section>

  <section class="glass">
    <h2>Active Sequential Streams &amp; Piece Buffer</h2>
    {streams_html}
  </section>

  <section class="glass">
    <h2>Cached Torrents &amp; SEXFS2 CoW Reflink Promotion</h2>
    <div class="meta">LRU Quota: {used_fmt} / {max_fmt} ({quota_pct}%)</div>
    <div class="quota-track"><div class="quota-fill" style="width:{quota_pct}%"></div></div>
    <table>
      <thead><tr><th>Torrent / Info-Hash</th><th>Size</th><th>Cached</th><th>Policy</th><th>Brootlite Library</th></tr></thead>
      <tbody>{cache_rows}</tbody>
    </table>
  </section>
</div>
<script>
function copyVal(id){{var el=document.getElementById(id);el.select();if(navigator.clipboard)navigator.clipboard.writeText(el.value);}}
function promote(hash,fid){{fetch('/api/promote/'+hash+'/'+fid,{{method:'POST'}}).then(function(){{location.reload();}});}}
</script>
</body>
</html>"#,
        denim = denim_hint.as_str(),
        vpn_class = vpn_class,
        vpn_label = vpn_label,
        vpn_detail = html_escape(&vpn_detail),
        rd_url = html_escape(&rd_url),
        api_key = html_escape(api_key),
        stremio_url = html_escape(&stremio_url),
        streams_html = streams_html,
        used_fmt = fmt_bytes(used_bytes),
        max_fmt = fmt_bytes(max_bytes),
        quota_pct = quota_pct,
        cache_rows = cache_rows,
    );

    HttpResponse::html(200, html)
}

pub fn render_status_json(engine: &DebridEngine) -> HttpResponse {
    let vpn_state = engine.vpn.state.label();
    let json = format!(
        "{{\"version\":\"0.1.0\",\"denim_hint\":\"{}\",\"vpn_strict\":{},\"vpn_state\":\"{}\",\"vpn_blocked_attempts\":{},\"cached_torrents\":{},\"cache_used_bytes\":{},\"cache_max_bytes\":{},\"active_streams\":{},\"torrents\":{},\"downloads\":{},\"promoted_count\":{},\"upstream_addons\":{},\"torznab_indexers\":{}}}",
        engine.denim_power_hint().as_str(),
        engine.vpn.strict,
        json_escape(vpn_state),
        engine.vpn.blocked_attempts,
        engine.cache.len(),
        engine.cache.used_bytes(),
        engine.cache.max_bytes,
        engine.streams.len(),
        engine.torrents.len(),
        engine.downloads.len(),
        engine.promoted.len(),
        engine.upstream_addons.len(),
        engine.torznab_indexers.len(),
    );
    HttpResponse::json(200, json)
}

pub fn render_sources_json(engine: &DebridEngine) -> HttpResponse {
    let mut addons = String::from("[");
    for (i, a) in engine.upstream_addons.iter().enumerate() {
        if i > 0 {
            addons.push(',');
        }
        let _ = write!(
            addons,
            "{{\"name\":\"{}\",\"base_url\":\"{}\"}}",
            json_escape(&a.name),
            json_escape(&a.base_url)
        );
    }
    addons.push(']');

    let mut indexers = String::from("[");
    for (i, idx) in engine.torznab_indexers.iter().enumerate() {
        if i > 0 {
            indexers.push(',');
        }
        let _ = write!(
            indexers,
            "{{\"name\":\"{}\",\"base_url\":\"{}\"}}",
            json_escape(&idx.name),
            json_escape(&idx.base_url)
        );
    }
    indexers.push(']');

    HttpResponse::json(
        200,
        format!(
            "{{\"upstream_addons\":{},\"torznab_indexers\":{}}}",
            addons, indexers
        ),
    )
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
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

fn fmt_bytes(b: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    if b >= GIB {
        format!("{}.{} GiB", b / GIB, ((b % GIB) * 10) / GIB)
    } else if b >= MIB {
        format!("{}.{} MiB", b / MIB, ((b % MIB) * 10) / MIB)
    } else if b >= KIB {
        format!("{} KiB", b / KIB)
    } else {
        format!("{} B", b)
    }
}
