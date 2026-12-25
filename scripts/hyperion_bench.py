#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Hyperion Browser Engine Corpus Benchmark, Regression Gate & SVG Generator.

Compiles and runs a standalone Rust micro-benchmark harness directly against the
repository's live `crates/sex-html` and `crates/sex-shields` crates using
`rustc --edition=2021 -O` inside an ephemeral `/tmp` directory (automatically
cleaned up on exit). Zero third-party Python dependencies (pure stdlib).

Metrics measured on a deterministic ~5,000-node YouTube/X-like corpus:
  - html_parse_us      : Full HTML parse (cards, nav, <style>, ~35% display:none
                         Polymer templates, attributes, HTML entities)
  - css_styles_cold_us : First `sex_html::styles_at` (2,500 rules + 12 adopted sheets)
  - css_styles_warm_us : Repeated `sex_html::styles_at` with reused `Timeline`
  - layout_in_us       : `sex_html::layout::layout_in` at 1280x800 (fixed-width Host)
  - query_selector_us  : 500 mixed #id / .class / tag / descendant `dom.query` calls
  - shields_check_ns   : Per-URL ns for `sex_shields::Engine::check` over 200 URLs
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape

SCHEMA_VERSION = 1
DEFAULT_ITERS = 7
QUICK_ITERS = 3
DEFAULT_MAX_REGRESSION_PCT = 15.0

METRIC_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "html_parse_us",
        "label": "HTML Parse (5k nodes)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "css_styles_cold_us",
        "label": "CSS Styles Cold (2.5k rules + 12 adopted)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "css_styles_warm_us",
        "label": "CSS Styles Warm (reused Timeline)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "layout_in_us",
        "label": "Layout 1280x800 (fixed Host)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "query_selector_us",
        "label": "Query Selector (500 mixed)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "shields_check_ns",
        "label": "Shields Check (ns / URL, 200 URLs)",
        "unit": "ns",
        "direction": "lower_is_better",
    },
)

METRIC_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in METRIC_SPECS)
METRIC_BY_KEY: dict[str, dict[str, str]] = {spec["key"]: spec for spec in METRIC_SPECS}


# Minimal deterministic fallback for `psl` used ONLY when no Cargo registry cache
# containing the real `psl` crate is present on the host.
FALLBACK_PSL_RS = r"""
#![no_std]

const TWO_LABEL_SUFFIXES: &[&str] = &[
    "co.uk", "org.uk", "ac.uk", "gov.uk", "co.jp", "ne.jp", "or.jp",
    "com.au", "net.au", "org.au", "com.br", "com.cn", "co.in", "co.kr",
    "com.mx", "com.tw", "co.nz", "co.za", "com.tr", "com.sg", "com.hk",
];

pub fn suffix_str(name: &str) -> Option<&str> {
    let trimmed = name.trim_end_matches('.');
    if trimmed.is_empty() || !trimmed.contains('.') {
        return None;
    }
    for &suf in TWO_LABEL_SUFFIXES {
        if trimmed == suf {
            return Some(trimmed);
        }
        if trimmed.len() > suf.len()
            && trimmed.ends_with(suf)
            && trimmed.as_bytes()[trimmed.len() - suf.len() - 1] == b'.'
        {
            return Some(&trimmed[trimmed.len() - suf.len()..]);
        }
    }
    let idx = trimmed.rfind('.')?;
    let tld = &trimmed[idx + 1..];
    if tld.is_empty() { None } else { Some(tld) }
}

pub fn domain_str(name: &str) -> Option<&str> {
    let trimmed = name.trim_end_matches('.');
    let suf = suffix_str(trimmed)?;
    if trimmed.len() <= suf.len() + 1 {
        return None;
    }
    let prefix = &trimmed[..trimmed.len() - suf.len() - 1];
    let start = match prefix.rfind('.') {
        Some(i) => i + 1,
        None => 0,
    };
    Some(&trimmed[start..])
}
"""


RUST_HARNESS_RS = r"""
use std::hint::black_box;
use std::time::Instant;

use sex_html::css;
use sex_html::dom::{Dom, Kind};
use sex_html::layout::{layout_in, FontKey, Host};
use sex_html::parse;
use sex_html::style::Display;
use sex_html::{styles_at, Timeline};
use sex_shields::{Engine, Kind as ReqKind, Request};

#[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    #[cfg(target_os = "macos")]
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

fn pin_high_qos() {
    #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
    unsafe {
        // QOS_CLASS_USER_INTERACTIVE (0x21) keeps timing on Performance cores even under load.
        let _ = pthread_set_qos_class_self_np(0x21, 0);
    }
}

fn thread_cpu_ns() -> Option<u64> {
    #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
    const CLK: i32 = 16; // CLOCK_THREAD_CPUTIME_ID
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    const CLK: i32 = 3; // CLOCK_THREAD_CPUTIME_ID
    #[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
    unsafe {
        let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
        if clock_gettime(CLK, &mut ts) == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
            return Some(
                (ts.tv_sec as u64)
                    .saturating_mul(1_000_000_000)
                    .saturating_add(ts.tv_nsec as u64),
            );
        }
    }
    None
}

struct Timer {
    cpu_start: Option<u64>,
    wall_start: Instant,
}

impl Timer {
    fn start() -> Self {
        Self {
            cpu_start: thread_cpu_ns(),
            wall_start: Instant::now(),
        }
    }

    fn elapsed_ns(&self) -> f64 {
        if let (Some(s), Some(e)) = (self.cpu_start, thread_cpu_ns()) {
            if e >= s {
                return (e - s) as f64;
            }
        }
        self.wall_start.elapsed().as_nanos() as f64
    }
}

struct FixedHost;

impl Host for FixedHost {
    fn text_width(&self, text: &str, font: FontKey) -> i32 {
        let adv = ((font.size * 6) / 10).max(4);
        (text.chars().count() as i32).saturating_mul(adv)
    }

    fn metrics(&self, font: FontKey) -> (i32, i32) {
        let asc = (font.size * 4) / 5;
        let desc = (font.size - asc).max(2);
        (asc, desc)
    }

    fn image_size(&self, _src: &str) -> Option<(i32, i32)> {
        Some((320, 180))
    }
}

fn build_inline_css() -> String {
    let mut s = String::with_capacity(24 * 1024);
    s.push_str(
        "html,body{margin:0;padding:0;background:#0f0f0f;color:#f1f1f1;font-size:14px;}\n\
         .yt-template,.polymer-tpl,[hidden]{display:none;}\n\
         #app-shell{display:block;width:1280px;}\n\
         #masthead.yt-masthead{display:flex;height:56px;padding:8px 16px;background:#181818;}\n\
         nav.yt-rail{display:block;width:240px;padding:12px 8px;background:#121212;}\n\
         nav.yt-rail .rail-item>a.nav-link{display:block;padding:6px 12px;color:#e5e5e5;}\n\
         main.yt-grid{display:block;padding:16px;}\n\
         article.yt-card{display:block;margin:8px 0;padding:12px;background:#1f1f1f;border-radius:8px;}\n\
         article.yt-card .yt-meta{display:flex;color:#aaaaaa;font-size:12px;}\n\
         article.x-tweet .tweet-body span.handle{color:#1d9bf0;font-weight:bold;}\n\
         @keyframes yt-pulse{0%{opacity:1}50%{opacity:0.6}100%{opacity:1}}\n",
    );
    // 280 deterministic inline rules + 10 base rules = 290; + 2,210 external = 2,500 rules exact
    for i in 0..280usize {
        if i % 5 == 0 {
            s.push_str(&format!(
                "@media (min-width: 960px){{article.yt-card.card-kind-{} .yt-title a{{color:#ffffff;font-size:15px;}}}}\n",
                i % 12
            ));
        } else {
            s.push_str(&format!(
                "div.yt-slot-{} span.badge-{}[data-rank=\"{}\"]{{padding:2px {}px;color:#cccccc;}}\n",
                i % 48,
                i % 32,
                i % 10,
                (i % 8) + 2
            ));
        }
    }
    s
}

fn build_external_css() -> String {
    let mut s = String::with_capacity(220 * 1024);
    // 2,210 deterministic multi-compound rules (mix of matching and non-matching Polymer/X rules)
    for i in 0..2210usize {
        match i % 10 {
            0 => s.push_str(&format!(
                "#app-shell main.yt-grid article.yt-card.card-kind-{} .yt-title a.title-link{{color:#f8fafc;line-height:20px;}}\n",
                i % 16
            )),
            1 => s.push_str(&format!(
                "nav.yt-rail ul.rail-list>li.rail-item>a.nav-link.rail-{}[data-tab=\"{}\"]{{background:#272727;color:#ffffff;}}\n",
                i % 40,
                i % 40
            )),
            2 => s.push_str(&format!(
                "article.x-tweet[data-state=\"ready\"]:not(.is-muted) .tweet-body>span.handle.h-{}{{color:#38bdf8;font-weight:700;}}\n",
                i % 24
            )),
            3 => s.push_str(&format!(
                ".yt-card .yt-actions button.act-btn.btn-{}:hover{{background:#303030;color:#ffffff;}}\n",
                i % 18
            )),
            4 => s.push_str(&format!(
                "article.yt-card:nth-child({}n+{}) .yt-meta span.views{{color:#94a3b8;margin-right:8px;}}\n",
                (i % 5) + 2,
                (i % 4) + 1
            )),
            5 => s.push_str(&format!(
                "ytd-watch-flexy.mode-{} ytd-rich-item-renderer.slot-{} .yt-core-image{{border-radius:12px;margin:4px;}}\n",
                i % 30,
                i % 60
            )),
            6 => s.push_str(&format!(
                "tp-yt-paper-dialog.dlg-{} .polymer-header>h2.dlg-title+span.sub-{}{{display:flex;padding:6px;}}\n",
                i % 50,
                i % 25
            )),
            7 => s.push_str(&format!(
                "section.x-timeline div[data-testid=\"cell-{}\"]>article.x-card .x-metric{{font-size:13px;color:#cbd5e1;}}\n",
                i % 80
            )),
            8 => s.push_str(&format!(
                "#card-{} .yt-thumb-wrap span.duration{{background:#000000;color:#ffffff;padding:2px 4px;}}\n",
                i % 102
            )),
            _ => s.push_str(&format!(
                "div.yt-template.polymer-tpl[data-tpl=\"{}\"] ul.tpl-menu li.tpl-item a{{color:#9ca3af;}}\n",
                i % 120
            )),
        }
    }
    s
}

fn build_adopted_sheet(idx: usize) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str(&format!(
        ":host,.shadow-card-{}{{display:block;padding:8px;background:#1a1d24;}}\n",
        idx
    ));
    for r in 0..39usize {
        s.push_str(&format!(
            ".shadow-card-{} .sh-row-{} span.sh-pill[data-slot=\"{}\"]{{color:#e2e8f0;padding:2px {}px;}}\n",
            idx,
            r % 12,
            r % 8,
            (r % 6) + 2
        ));
    }
    s
}

fn build_html_corpus(inline_css: &str) -> String {
    let mut h = String::with_capacity(512 * 1024);
    h.push_str("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">");
    h.push_str("<title>Hyperion Watch &amp; Feed &mdash; SexOS Corpus</title><style>");
    h.push_str(inline_css);
    h.push_str("</style></head><body class=\"dark-mode\">");
    h.push_str("<div id=\"app-shell\" class=\"yt-app x-shell\" data-theme=\"dark\">");

    // Masthead (~18 nodes)
    h.push_str("<header id=\"masthead\" class=\"yt-masthead sticky-bar\">");
    h.push_str("<a id=\"brand-logo\" class=\"logo-link\" href=\"https://www.youtube.com/\">Hyperion &amp; X</a>");
    h.push_str("<form id=\"search-form\" class=\"search-box\" action=\"/results\">");
    h.push_str("<input id=\"search-input\" type=\"text\" value=\"Rust &lt;no_std&gt; browser\" aria-label=\"Search\">");
    h.push_str("<button id=\"search-btn\" class=\"act-btn btn-0\" type=\"submit\">Search</button>");
    h.push_str("</form>");
    h.push_str("<div class=\"masthead-actions\">");
    h.push_str("<button class=\"act-btn btn-1\" aria-label=\"Create\">Create &amp; Upload</button>");
    h.push_str("<button class=\"act-btn btn-2\" aria-label=\"Notifications\">Alerts &#x2022; 9</button>");
    h.push_str("</div></header>");

    // Navigation rail (~124 nodes)
    h.push_str("<nav id=\"guide-rail\" class=\"yt-rail\" aria-label=\"Primary\"><ul class=\"rail-list\">");
    for i in 0..40usize {
        h.push_str(&format!(
            "<li class=\"rail-item\"><a id=\"rail-{i}\" class=\"nav-link rail-{i}\" data-tab=\"{i}\" href=\"/feed/{i}\">Channel &amp; Topic #{i}</a></li>"
        ));
    }
    h.push_str("</ul></nav>");

    // Visible main feed: 102 rich cards * ~29 nodes = ~2,958 visible nodes
    h.push_str("<main id=\"primary-feed\" class=\"yt-grid\">");
    for i in 0..102usize {
        let kind = i % 12;
        let state = if i % 7 == 0 { "live" } else { "ready" };
        h.push_str(&format!(
            "<article id=\"card-{i}\" class=\"yt-card x-tweet card-kind-{kind}\" data-video-id=\"vid{i:04}\" data-state=\"{state}\">"
        ));
        h.push_str(&format!(
            "<div class=\"yt-thumb-wrap\"><img class=\"yt-thumb\" src=\"https://i.ytimg.com/vi/vid{i:04}/hqdefault.jpg\" alt=\"Thumb {i}\"><span class=\"duration\">{}:{:02}</span></div>",
            (i % 25) + 1,
            (i * 13) % 60
        ));
        h.push_str(&format!(
            "<h3 class=\"yt-title\"><a class=\"title-link\" href=\"/watch?v=vid{i:04}\">Episode #{i}: &quot;Zero-Alloc Cascade&quot; &amp; Layout &mdash; Part &#39;{}&#39;</a></h3>",
            (i % 5) + 1
        ));
        h.push_str(&format!(
            "<div class=\"yt-meta\"><span class=\"channel\">SexOS&nbsp;Lab&nbsp;{}</span><span class=\"views\">{}K views &#x2022; {}h ago</span></div>",
            i % 19,
            (i * 17) % 950 + 12,
            (i % 23) + 1
        ));
        h.push_str(&format!(
            "<p class=\"tweet-body\"><span class=\"handle h-{}\">@dev_{}</span> Shipping <code>&lt;sex-html&gt;</code> &amp; <code>sex-shields</code> bench #{i} with &gt;2x faster frames.</p>",
            i % 24,
            i % 31
        ));
        h.push_str(&format!(
            "<div class=\"yt-actions\"><button class=\"act-btn btn-{}\">Like {}</button><button class=\"act-btn btn-{}\">Share</button><a class=\"reply-link\" href=\"/post/{i}\">Replies {}</a></div>",
            i % 18,
            (i * 29) % 400 + 3,
            (i + 1) % 18,
            (i * 7) % 90
        ));
        h.push_str("</article>");
    }

    // 11 shadow-root containers (~145 nodes) to pair with Dom::ROOT for 12 adoptedStyleSheets
    for s in 0..11usize {
        h.push_str(&format!(
            "<sx-shadow id=\"shadow-root-{s}\" class=\"yt-shadow-host shadow-card-{s}\">"
        ));
        h.push_str(&format!("<div class=\"sh-row-{}\">", s % 12));
        for p in 0..4usize {
            h.push_str(&format!(
                "<span class=\"sh-pill\" data-slot=\"{p}\">Shadow&nbsp;Slot&nbsp;{s}.{p}</span>"
            ));
        }
        h.push_str("</div></sx-shadow>");
    }
    h.push_str("</main>");

    // ~35% display:none Polymer template subtrees: 100 templates * ~17 nodes = ~1,700 hidden nodes
    h.push_str("<section id=\"polymer-templates\" class=\"yt-templates\">");
    for t in 0..100usize {
        h.push_str(&format!(
            "<div id=\"tpl-{t}\" class=\"yt-template polymer-tpl\" data-tpl=\"{t}\" hidden>"
        ));
        h.push_str(&format!(
            "<div class=\"tpl-hdr\"><span class=\"tpl-title\">Polymer Template #{t} &amp; Slot</span><button class=\"tpl-close\">Close</button></div>"
        ));
        h.push_str("<ul class=\"tpl-menu\">");
        for m in 0..3usize {
            h.push_str(&format!(
                "<li class=\"tpl-item\"><a class=\"tpl-link\" href=\"/tpl/{t}/{m}\">Action {m} &mdash; Item {t}</a></li>"
            ));
        }
        h.push_str("</ul></div>");
    }
    h.push_str("</section></div></body></html>");
    h
}

fn attach_adopted_sheets(dom: &mut Dom) -> usize {
    dom.adopted_styles.insert(Dom::ROOT, build_adopted_sheet(0));
    let mut attached = 1usize;
    for s in 0..11usize {
        let id = format!("shadow-root-{s}");
        if let Some(node) = dom.by_id(Dom::ROOT, &id) {
            dom.adopted_styles.insert(node, build_adopted_sheet(s + 1));
            attached += 1;
        }
    }
    attached
}

fn build_query_suite() -> Vec<(Vec<css::Selector>, bool)> {
    let mut raw: Vec<(String, bool)> = Vec::with_capacity(500);
    // 100 #id queries
    for i in 0..100usize {
        let sel = if i < 75 {
            format!("#card-{}", (i * 2) % 102)
        } else if i < 86 {
            format!("#shadow-root-{}", i - 75)
        } else if i < 95 {
            format!("#rail-{}", (i * 3) % 40)
        } else {
            format!("#missing-node-{i}")
        };
        raw.push((sel, false));
    }
    // 150 .class queries
    let classes = [
        ".yt-card",
        ".x-tweet",
        ".nav-link",
        ".handle",
        ".yt-template",
        ".act-btn",
        ".title-link",
        ".views",
        ".duration",
        ".sh-pill",
        ".card-kind-0",
        ".card-kind-5",
        ".card-kind-11",
        ".tpl-link",
        ".nonexistent-widget",
    ];
    for i in 0..150usize {
        let sel = classes[i % classes.len()].to_string();
        raw.push((sel, i % 2 == 0));
    }
    // 100 tag queries
    let tags = [
        "article", "a", "span", "button", "img", "h3", "li", "nav", "p", "div",
    ];
    for i in 0..100usize {
        raw.push((tags[i % tags.len()].to_string(), i % 3 == 0));
    }
    // 150 descendant / child / compound queries
    let compound = [
        "main.yt-grid article.yt-card .yt-title a.title-link",
        "nav.yt-rail ul.rail-list > li.rail-item > a.nav-link",
        "article.x-tweet .tweet-body span.handle",
        "#app-shell main.yt-grid article.card-kind-3 button.act-btn",
        ".yt-template ul.tpl-menu li.tpl-item a",
        "#masthead form#search-form button#search-btn",
        "article.yt-card .yt-meta span.views",
        "main#primary-feed sx-shadow span.sh-pill",
        "article[data-state=\"live\"] .yt-title a",
        "#polymer-templates .polymer-tpl .tpl-hdr button.tpl-close",
    ];
    for i in 0..150usize {
        raw.push((compound[i % compound.len()].to_string(), i % 2 == 1));
    }
    raw.into_iter()
        .map(|(s, all)| (css::parse_selector_list(&s), all))
        .collect()
}

fn build_shields_engine() -> Engine {
    let mut engine = Engine::new();
    engine.add_list(sex_shields::STARTER_LIST);

    // Deterministic EasyList/EasyPrivacy-like supplemental corpus (~360 rules)
    let mut extra = String::with_capacity(24 * 1024);
    extra.push_str(
        "! Hyperion supplemental realistic EasyList/EasyPrivacy corpus\n\
         ||youtube.com/api/stats/ads^$xhr,ping\n\
         ||youtube.com/pagead/$xhr,script,image\n\
         ||youtube.com/ptracking^$xhr,ping\n\
         ||t.co/i/adsct^$image,third-party\n\
         ||ads-api.twitter.com^\n\
         ||analytics.x.com^\n\
         ||syndication.twitter.com/i/jot^$third-party\n\
         ||static.doubleclick.net^\n\
         ||ad.doubleclick.net^\n\
         ||googleads.g.doubleclick.net^\n\
         ||stats.g.doubleclick.net^\n\
         ||tpc.googlesyndication.com^\n\
         ||s0.2mdn.net^$third-party\n\
         ||pixel.advertising.com^$image,third-party\n\
         ||tr.snapchat.com^$third-party\n\
         ||analytics.tiktok.com^$third-party\n\
         ||px.moatads.com^$third-party\n\
         ||events.redditmedia.com^$third-party\n\
         ||telemetry.dropbox.com^$third-party\n\
         ||collect.tealiumiq.com^$third-party\n\
         /adserver/ad.js$script\n\
         /telemetry/beacon?$ping,xhr\n\
         /tracking/pixel.png$image,third-party\n\
         /v1/ads/impression$xhr,third-party\n\
         @@||www.youtube.com/s/desktop/$script\n\
         @@||abs.twimg.com/responsive-web/$script\n\
         @@||example.org^$document\n",
    );
    for i in 0..320usize {
        match i % 4 {
            0 => extra.push_str(&format!("||tracker-{i:03}.adnet-example.net^$third-party\n")),
            1 => extra.push_str(&format!("||metrics-{i:03}.telemetry-example.io^$xhr,ping\n")),
            2 => extra.push_str(&format!("/ads-bundle-{i:03}/banner.js$script,third-party\n")),
            _ => extra.push_str(&format!("example-{i:03}.com##.promo-slot-{i}\n")),
        }
    }
    engine.add_list(&extra);
    engine
}

struct OwnedReq {
    url: String,
    page: String,
    kind: ReqKind,
}

fn build_shields_requests() -> Vec<OwnedReq> {
    let yt_page = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
    let x_page = "https://x.com/home";
    let wiki_page = "https://en.wikipedia.org/wiki/Rust_(programming_language)";

    let mut reqs = Vec::with_capacity(200);

    // 70 realistic blocked ad/tracker requests across YouTube, X, Wikipedia
    let blocked_templates: &[(&str, &str, ReqKind)] = &[
        ("https://googleads.g.doubleclick.net/pagead/id?c={i}", yt_page, ReqKind::Xhr),
        ("https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?v={i}", yt_page, ReqKind::Script),
        ("https://www.google-analytics.com/g/collect?v=2&tid=G-TEST{i}", yt_page, ReqKind::Ping),
        ("https://www.youtube.com/api/stats/ads?ad_id={i}&el=adunit", yt_page, ReqKind::Xhr),
        ("https://www.youtube.com/pagead/adview?ai=abc{i}", yt_page, ReqKind::Image),
        ("https://www.youtube.com/ptracking?video_id=vid{i}", yt_page, ReqKind::Ping),
        ("https://static.ads-twitter.com/uwt.js?r={i}", x_page, ReqKind::Script),
        ("https://analytics.twitter.com/i/adsct?p_id={i}", x_page, ReqKind::Image),
        ("https://analytics.x.com/1.1/jot/client_event.json?n={i}", x_page, ReqKind::Xhr),
        ("https://t.co/i/adsct?txn_id=tw{i}", x_page, ReqKind::Image),
        ("https://sb.scorecardresearch.com/b?c1=2&c2={i}", yt_page, ReqKind::Image),
        ("https://c.amazon-adsystem.com/aax2/apstag.js?k={i}", x_page, ReqKind::Script),
        ("https://cdn.taboola.com/libtrc/feed-{i}/loader.js", x_page, ReqKind::Script),
        ("https://static.criteo.net/js/ld/publishertag.{i}.js", yt_page, ReqKind::Script),
        ("https://browser.sentry-cdn.com/7.{i}.0/bundle.min.js", x_page, ReqKind::Script),
        ("https://cdn.segment.com/analytics.js/v1/key{i}/analytics.min.js", x_page, ReqKind::Script),
        ("https://static.hotjar.com/c/hotjar-{i}.js", wiki_page, ReqKind::Script),
        ("https://pixel.advertising.com/ups/{i}/sync", x_page, ReqKind::Image),
        ("https://cdn.example-news.com/assets/beacon.js?id={i}", x_page, ReqKind::Script),
        ("https://cdn.example-news.com/img/pixel.gif?uid={i}", yt_page, ReqKind::Image),
    ];
    for i in 0..70usize {
        let (tmpl, page, kind) = blocked_templates[i % blocked_templates.len()];
        reqs.push(OwnedReq {
            url: tmpl.replace("{i}", &i.to_string()),
            page: page.to_string(),
            kind,
        });
    }

    // 130 realistic allowed content/media/API/style/font requests
    let allowed_templates: &[(&str, &str, ReqKind)] = &[
        ("https://i.ytimg.com/vi/vid{i}/hqdefault.jpg", yt_page, ReqKind::Image),
        ("https://rr1---sn-a5mlrn7z.googlevideo.com/videoplayback?itag=248&sq={i}", yt_page, ReqKind::Media),
        ("https://www.youtube.com/s/desktop/2c4a8f10/jsbin/desktop_polymer.vflset/base-{i}.js", yt_page, ReqKind::Script),
        ("https://www.youtube.com/youtubei/v1/next?prettyPrint=false&seq={i}", yt_page, ReqKind::Xhr),
        ("https://yt3.ggpht.com/ytc/avatar_{i}=s68-c-k-c0x00ffffff-no-rj", yt_page, ReqKind::Image),
        ("https://fonts.gstatic.com/s/roboto/v30/KFOmCnqEu92Fr1Mu{i}.woff2", yt_page, ReqKind::Font),
        ("https://abs.twimg.com/responsive-web/client-web/main.{i}.js", x_page, ReqKind::Script),
        ("https://pbs.twimg.com/media/Fx9abc{i}?format=jpg&name=medium", x_page, ReqKind::Image),
        ("https://api.x.com/graphql/HomeTimeline?cursor={i}", x_page, ReqKind::Xhr),
        ("https://video.twimg.com/ext_tw_video/18000{i}/pu/vid/720x1280/clip.mp4", x_page, ReqKind::Media),
        ("https://upload.wikimedia.org/wikipedia/commons/thumb/d/d5/Rust_logo_{i}.svg/240px.png", wiki_page, ReqKind::Image),
        ("https://en.wikipedia.org/w/load.php?lang=en&modules=site.styles&only=styles&v={i}", wiki_page, ReqKind::Stylesheet),
        ("https://en.wikipedia.org/api/rest_v1/page/summary/Module_{i}", wiki_page, ReqKind::Xhr),
    ];
    for i in 0..130usize {
        let (tmpl, page, kind) = allowed_templates[i % allowed_templates.len()];
        reqs.push(OwnedReq {
            url: tmpl.replace("{i}", &i.to_string()),
            page: page.to_string(),
            kind,
        });
    }
    reqs
}

fn summarize(samples: &[f64]) -> (f64, f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let min = sorted[0];
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    let p50 = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5
    };
    let idx99 = (((n as f64) * 0.99).ceil() as usize).saturating_sub(1).min(n - 1);
    let p99 = sorted[idx99];
    (min, mean, p50, p99)
}

fn fmt_samples(samples: &[f64]) -> String {
    let parts: Vec<String> = samples.iter().map(|v| format!("{v:.3}")).collect();
    format!("[{}]", parts.join(","))
}

fn main() {
    pin_high_qos();
    let clock_source = if thread_cpu_ns().is_some() {
        "thread_cputime_ns"
    } else {
        "wall_instant_ns"
    };
    let iters: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(7);

    let inline_css = build_inline_css();
    let external_css = build_external_css();
    let html = build_html_corpus(&inline_css);
    let extra_css_slice = [external_css.as_str()];
    let host = FixedHost;

    // 1. html_parse_us (1 warmup + `iters` measured)
    let mut dom = parse::parse(black_box(&html));
    let mut parse_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let d = parse::parse(black_box(&html));
        let us = t0.elapsed_ns() / 1_000.0;
        black_box(d.nodes.len());
        parse_samples.push(us);
    }

    let adopted_sheets = attach_adopted_sheets(&mut dom);
    let dom_nodes = dom.nodes.len();
    let element_nodes = dom
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, Kind::Element { .. }))
        .count();

    // Count actual CSS rules parsed across inline + external
    let inline_rules = css::parse_sheet(&inline_css, 1280).rules.len();
    let ext_rules = css::parse_sheet(&external_css, 1280).rules.len();
    let css_rules = inline_rules + ext_rules;

    // 2. css_styles_cold_us (1 warmup + `iters` measured with fresh Timeline each iteration)
    {
        let mut tl = Timeline::default();
        let (st, anim) = styles_at(&dom, &extra_css_slice, 1280, 800, 0, &mut tl);
        black_box((st.len(), anim));
    }
    let mut cold_samples = Vec::with_capacity(iters);
    let mut last_styles = Vec::new();
    for _ in 0..iters {
        let mut tl = Timeline::default();
        let t0 = Timer::start();
        let (st, anim) = styles_at(black_box(&dom), black_box(&extra_css_slice), 1280, 800, 0, &mut tl);
        let us = t0.elapsed_ns() / 1_000.0;
        black_box((st.len(), anim));
        last_styles = st;
        cold_samples.push(us);
    }

    let hidden_elements = last_styles
        .iter()
        .filter(|s| s.as_ref().is_some_and(|st| st.display == Display::None))
        .count();
    let display_none_pct = if element_nodes > 0 {
        (hidden_elements as f64) * 100.0 / (element_nodes as f64)
    } else {
        0.0
    };

    // 3. css_styles_warm_us (reused Timeline across frames)
    let mut warm_tl = Timeline::default();
    let _ = black_box(styles_at(&dom, &extra_css_slice, 1280, 800, 0, &mut warm_tl));
    let mut warm_samples = Vec::with_capacity(iters);
    for i in 0..iters {
        let now_ms = ((i + 1) as u64) * 16;
        let t0 = Timer::start();
        let (st, anim) = styles_at(black_box(&dom), black_box(&extra_css_slice), 1280, 800, now_ms, &mut warm_tl);
        let us = t0.elapsed_ns() / 1_000.0;
        black_box((st.len(), anim));
        warm_samples.push(us);
    }

    // 4. layout_in_us (1280x800 with fixed-width Host)
    let warmup_page = layout_in(&dom, &last_styles, 1280, 800, &host);
    black_box(warmup_page.items.len());
    let mut layout_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let page = layout_in(black_box(&dom), black_box(&last_styles), 1280, 800, &host);
        let us = t0.elapsed_ns() / 1_000.0;
        black_box((page.height, page.items.len(), page.links.len()));
        layout_samples.push(us);
    }

    // 5. query_selector_us (500 mixed #id, .class, tag, descendant queries)
    let queries = build_query_suite();
    let mut warm_hits = 0usize;
    for (sels, all) in &queries {
        warm_hits += dom.query(Dom::ROOT, sels, *all).len();
    }
    black_box(warm_hits);
    let mut query_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let mut hits = 0usize;
        for (sels, all) in &queries {
            hits += dom.query(Dom::ROOT, black_box(sels), *all).len();
        }
        let us = t0.elapsed_ns() / 1_000.0;
        black_box(hits);
        query_samples.push(us);
    }

    // 6. shields_check_ns (per-URL ns across 200 realistic URLs, 25 sweeps/iter = 5,000 checks)
    let engine = build_shields_engine();
    let reqs = build_shields_requests();
    let mut blocked_count = 0usize;
    let mut allowed_count = 0usize;
    for r in &reqs {
        let v = engine.check(&Request {
            url: &r.url,
            page: &r.page,
            kind: r.kind,
        });
        if v.blocked() {
            blocked_count += 1;
        } else {
            allowed_count += 1;
        }
    }
    let sweeps: usize = 25;
    let calls_per_iter = reqs.len() * sweeps;
    let mut shields_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let mut blk = 0usize;
        for _ in 0..sweeps {
            for r in &reqs {
                let v = engine.check(black_box(&Request {
                    url: &r.url,
                    page: &r.page,
                    kind: r.kind,
                }));
                if v.blocked() {
                    blk += 1;
                }
            }
        }
        let ns_per_check = t0.elapsed_ns() / (calls_per_iter as f64);
        black_box(blk);
        shields_samples.push(ns_per_check);
    }

    let counts = engine.counts();
    let metrics = [
        ("html_parse_us", "us", &parse_samples),
        ("css_styles_cold_us", "us", &cold_samples),
        ("css_styles_warm_us", "us", &warm_samples),
        ("layout_in_us", "us", &layout_samples),
        ("query_selector_us", "us", &query_samples),
        ("shields_check_ns", "ns", &shields_samples),
    ];

    println!("{{");
    println!("  \"clock_source\": \"{clock_source}\",");
    println!("  \"corpus\": {{");
    println!("    \"dom_nodes\": {dom_nodes},");
    println!("    \"element_nodes\": {element_nodes},");
    println!("    \"display_none_elements\": {hidden_elements},");
    println!("    \"display_none_pct\": {display_none_pct:.2},");
    println!("    \"css_rules\": {css_rules},");
    println!("    \"adopted_sheets\": {adopted_sheets},");
    println!("    \"query_count\": {},", queries.len());
    println!("    \"shields_urls\": {},", reqs.len());
    println!("    \"shields_blocked\": {blocked_count},");
    println!("    \"shields_allowed\": {allowed_count},");
    println!("    \"shields_network_filters\": {},", counts.network);
    println!("    \"shields_cosmetic_filters\": {},", counts.cosmetic);
    println!("    \"viewport\": \"1280x800\"");
    println!("  }},");
    println!("  \"metrics\": {{");
    for (idx, (name, unit, samples)) in metrics.iter().enumerate() {
        let (min, mean, p50, p99) = summarize(samples);
        let comma = if idx + 1 < metrics.len() { "," } else { "" };
        println!(
            "    \"{name}\": {{\"unit\": \"{unit}\", \"iters\": {iters}, \"min\": {min:.3}, \"mean\": {mean:.3}, \"p50\": {p50:.3}, \"p99\": {p99:.3}, \"samples\": {}}}{comma}",
            fmt_samples(samples)
        );
    }
    println!("  }}");
    println!("}}");
}
"""


class BenchError(RuntimeError):
    """Raised on fail-closed validation, compilation, or runtime benchmark errors."""


def normalized_arch() -> str:
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64", "x64"):
        return "x86_64"
    return m or "unknown"


def host_caveat() -> str:
    return f"host-{normalized_arch()}, not bare-metal x17"


def detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise BenchError(f"--repo path does not exist or is not a directory: {p}")
        return p
    # Prefer git toplevel from cwd, falling back to script's parent repo.
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return Path(out).resolve()
    except (OSError, subprocess.CalledProcessError):
        pass
    return Path(__file__).resolve().parents[1]


def git_info(repo: Path) -> dict[str, Any]:
    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    commit = _git("rev-parse", "--short=12", "HEAD") or "unknown"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    dirty = bool(_git("status", "--porcelain"))
    return {
        "path": str(repo),
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def rustc_version() -> str:
    try:
        return subprocess.check_output(
            ["rustc", "--version"],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BenchError(f"rustc is not available on PATH: {exc}") from exc


def _semver_key(name: str, prefix: str) -> tuple[int, ...]:
    rest = name[len(prefix):]
    nums = re.findall(r"\d+", rest)
    return tuple(int(x) for x in nums) if nums else (0,)


def _find_cargo_crate(crate_prefix: str) -> Path | None:
    cargo_home = Path(os.environ.get("CARGO_HOME") or str(Path.home() / ".cargo"))
    reg_src = cargo_home / "registry" / "src"
    if not reg_src.is_dir():
        return None
    matches: list[Path] = []
    for index_dir in reg_src.iterdir():
        if not index_dir.is_dir():
            continue
        for entry in index_dir.iterdir():
            if entry.is_dir() and entry.name.startswith(crate_prefix):
                if (entry / "src" / "lib.rs").is_file():
                    matches.append(entry)
    if not matches:
        return None
    matches.sort(key=lambda p: _semver_key(p.name, crate_prefix), reverse=True)
    return matches[0]


def _run_rustc(cmd: list[str], label: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise BenchError(f"rustc failed building {label}:\n{msg}")


def _compile_sex_html(repo: Path, tmp: Path) -> Path:
    src = repo / "crates" / "sex-html" / "src" / "lib.rs"
    if not src.is_file():
        raise BenchError(f"Missing sex-html crate entry point: {src}")
    out = tmp / "libsex_html.rlib"
    _run_rustc(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-A",
            "warnings",
            "--crate-type=lib",
            "--crate-name=sex_html",
            str(src),
            "-o",
            str(out),
        ],
        "sex_html",
    )
    return out


def _compile_sex_shields(repo: Path, tmp: Path) -> tuple[Path, str]:
    src = repo / "crates" / "sex-shields" / "src" / "lib.rs"
    if not src.is_file():
        raise BenchError(f"Missing sex-shields crate entry point: {src}")

    psl_dir = _find_cargo_crate("psl-2.")
    psl_types_dir = _find_cargo_crate("psl-types-2.")
    psl_rlib = tmp / "libpsl.rlib"

    if psl_dir is not None and psl_types_dir is not None:
        psl_types_rlib = tmp / "libpsl_types.rlib"
        _run_rustc(
            [
                "rustc",
                "--edition=2018",
                "-O",
                "-A",
                "warnings",
                "--crate-type=lib",
                "--crate-name=psl_types",
                str(psl_types_dir / "src" / "lib.rs"),
                "-o",
                str(psl_types_rlib),
            ],
            "psl_types",
        )
        _run_rustc(
            [
                "rustc",
                "--edition=2018",
                "-O",
                "-A",
                "warnings",
                "--crate-type=lib",
                "--crate-name=psl",
                "--cfg",
                'feature="helpers"',
                "--extern",
                f"psl_types={psl_types_rlib}",
                str(psl_dir / "src" / "lib.rs"),
                "-o",
                str(psl_rlib),
            ],
            "psl",
        )
        psl_source = f"cargo-registry:{psl_dir.name}"
    else:
        fallback_src = tmp / "psl_fallback.rs"
        fallback_src.write_text(FALLBACK_PSL_RS, encoding="utf-8")
        _run_rustc(
            [
                "rustc",
                "--edition=2021",
                "-O",
                "-A",
                "warnings",
                "--crate-type=lib",
                "--crate-name=psl",
                str(fallback_src),
                "-o",
                str(psl_rlib),
            ],
            "psl (fallback)",
        )
        psl_source = "embedded-fallback"

    shields_rlib = tmp / "libsex_shields.rlib"
    _run_rustc(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-A",
            "warnings",
            "--crate-type=lib",
            "--crate-name=sex_shields",
            "--extern",
            f"psl={psl_rlib}",
            "-L",
            f"dependency={tmp}",
            str(src),
            "-o",
            str(shields_rlib),
        ],
        "sex_shields",
    )
    return shields_rlib, psl_source


def run_benchmark(repo: Path, iters: int) -> dict[str, Any]:
    if iters < 1:
        raise BenchError(f"--iters must be >= 1, got {iters}")

    rustc_ver = rustc_version()
    caveat = host_caveat()

    with tempfile.TemporaryDirectory(prefix="hyperion-bench-") as tmp_str:
        tmp = Path(tmp_str)
        # Compile sex_html and sex_shields concurrently in the ephemeral /tmp dir.
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_html = pool.submit(_compile_sex_html, repo, tmp)
            f_shields = pool.submit(_compile_sex_shields, repo, tmp)
            html_rlib = f_html.result()
            shields_rlib, psl_source = f_shields.result()

        harness_src = tmp / "hyperion_harness.rs"
        harness_bin = tmp / "hyperion_harness"
        harness_src.write_text(RUST_HARNESS_RS, encoding="utf-8")
        _run_rustc(
            [
                "rustc",
                "--edition=2021",
                "-O",
                "-A",
                "warnings",
                "--extern",
                f"sex_html={html_rlib}",
                "--extern",
                f"sex_shields={shields_rlib}",
                "-L",
                f"dependency={tmp}",
                str(harness_src),
                "-o",
                str(harness_bin),
            ],
            "hyperion_harness",
        )

        proc = subprocess.run(
            [str(harness_bin), str(iters)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise BenchError(
                f"Benchmark harness exited with code {proc.returncode}:\n"
                f"{(proc.stderr or proc.stdout).strip()}"
            )

        try:
            raw = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise BenchError(f"Benchmark harness emitted invalid JSON: {exc}") from exc

    metrics_out: dict[str, Any] = {}
    raw_metrics = raw.get("metrics")
    if not isinstance(raw_metrics, dict):
        raise BenchError("Benchmark harness output missing 'metrics' object")

    for spec in METRIC_SPECS:
        key = spec["key"]
        entry = raw_metrics.get(key)
        if not isinstance(entry, dict):
            raise BenchError(f"Benchmark harness output missing metric '{key}'")
        metrics_out[key] = {
            "unit": spec["unit"],
            "direction": spec["direction"],
            "iters": int(entry["iters"]),
            "min": round(float(entry["min"]), 3),
            "mean": round(float(entry["mean"]), 3),
            "p50": round(float(entry["p50"]), 3),
            "p99": round(float(entry["p99"]), 3),
            "samples": [round(float(x), 3) for x in entry.get("samples", [])],
            "host_caveat": caveat,
        }

    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": "hyperion_bench",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo": git_info(repo),
        "environment": {
            "arch": normalized_arch(),
            "os": platform.system(),
            "host_caveat": caveat,
            "clock_source": raw.get("clock_source", "wall_instant_ns"),
            "rustc_version": rustc_ver,
            "psl_source": psl_source,
        },
        "corpus": raw.get("corpus", {}),
        "metrics": metrics_out,
    }
    validate_report(report)
    return report


def _is_valid_positive_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    f = float(val)
    return math.isfinite(f) and f > 0.0


def validate_report(payload: Any, label: str = "report") -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise BenchError(f"Malformed {label}: top-level JSON value must be an object")
    sv = payload.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        raise BenchError(
            f"Malformed {label}: unsupported or missing schema_version "
            f"(expected {SCHEMA_VERSION}, got {sv!r})"
        )
    for section in ("repo", "environment", "corpus"):
        if section in payload and not isinstance(payload[section], dict):
            raise BenchError(
                f"Malformed {label}: '{section}' must be an object, got {type(payload[section]).__name__}"
            )
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise BenchError(f"Malformed {label}: missing 'metrics' object")

    for key in METRIC_KEYS:
        m = metrics.get(key)
        if not isinstance(m, dict):
            raise BenchError(f"Malformed {label}: missing required metric '{key}'")
        for stat in ("min", "p50", "p99"):
            if not _is_valid_positive_number(m.get(stat)):
                raise BenchError(
                    f"Malformed {label}: metric '{key}.{stat}' must be a finite positive number, "
                    f"got {m.get(stat)!r}"
                )
        v_min, v_p50, v_p99 = float(m["min"]), float(m["p50"]), float(m["p99"])
        if v_min > v_p50 or v_p50 > v_p99:
            raise BenchError(
                f"Malformed {label}: metric '{key}' violates min <= p50 <= p99 "
                f"({v_min} / {v_p50} / {v_p99})"
            )
        iters = m.get("iters")
        if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
            raise BenchError(
                f"Malformed {label}: metric '{key}.iters' must be an int >= 1, got {iters!r}"
            )
        caveat = m.get("host_caveat")
        if not isinstance(caveat, str) or not caveat.strip():
            raise BenchError(f"Malformed {label}: metric '{key}.host_caveat' must be a non-empty string")
    return payload


def load_report(path: Path, label: str = "baseline") -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"Unable to read {label} file '{path}': {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BenchError(f"Invalid JSON in {label} file '{path}': {exc}") from exc
    return validate_report(data, label=label)


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
) -> dict[str, Any]:
    validate_report(baseline, label="baseline")
    validate_report(current, label="current")
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0.0:
        raise BenchError(f"--max-regression-pct must be >= 0, got {max_regression_pct}")

    rows: list[dict[str, Any]] = []
    regressed: list[str] = []
    raw_speedups: list[float] = []

    for spec in METRIC_SPECS:
        key = spec["key"]
        b = baseline["metrics"][key]
        c = current["metrics"][key]
        before_p50 = float(b["p50"])
        after_p50 = float(c["p50"])
        before_min = float(b["min"])
        after_min = float(c["min"])
        before_p99 = float(b["p99"])
        after_p99 = float(c["p99"])

        # All Hyperion metrics are lower_is_better latency values.
        delta_pct = ((after_p50 - before_p50) / before_p50) * 100.0
        speedup = before_p50 / after_p50
        raw_speedups.append(speedup)

        if delta_pct > max_regression_pct:
            status = "REGRESSION"
            regressed.append(key)
        elif delta_pct <= -5.0:
            status = "FASTER"
        else:
            status = "OK"

        rows.append(
            {
                "metric": key,
                "label": spec["label"],
                "unit": spec["unit"],
                "before_p50": round(before_p50, 3),
                "after_p50": round(after_p50, 3),
                "before_min": round(before_min, 3),
                "after_min": round(after_min, 3),
                "before_p99": round(before_p99, 3),
                "after_p99": round(after_p99, 3),
                "delta_pct": round(delta_pct, 2),
                "speedup": round(speedup, 3),
                "status": status,
            }
        )

    geomean_speedup = math.exp(
        sum(math.log(s) for s in raw_speedups) / float(len(raw_speedups))
    )

    return {
        "passed": len(regressed) == 0,
        "max_regression_pct": max_regression_pct,
        "regressed_metrics": regressed,
        "geomean_speedup": round(geomean_speedup, 3),
        "baseline_repo": baseline.get("repo", {}),
        "current_repo": current.get("repo", {}),
        "host_caveat": current.get("environment", {}).get("host_caveat", host_caveat()),
        "rows": rows,
    }


def _fmt_val(val: float, unit: str) -> str:
    if unit == "us" and val >= 1000.0:
        return f"{val:,.1f} us ({val / 1000.0:.2f} ms)"
    if val >= 100.0:
        return f"{val:,.1f} {unit}"
    return f"{val:.2f} {unit}"


def format_single_table(report: dict[str, Any]) -> str:
    repo = report.get("repo", {})
    env = report.get("environment", {})
    corpus = report.get("corpus", {})
    lines = [
        f"Hyperion Browser Engine Benchmark ({env.get('host_caveat', host_caveat())})",
        f"Repo: {repo.get('git_branch', 'unknown')} @ {repo.get('git_commit', 'unknown')} "
        f"| Corpus: {corpus.get('dom_nodes', '?')} nodes ({corpus.get('display_none_pct', '?')}% display:none), "
        f"{corpus.get('css_rules', '?')} CSS rules, {corpus.get('adopted_sheets', '?')} adopted sheets, "
        f"{corpus.get('shields_urls', '?')} Shields URLs",
        "",
        "| Metric | Min | p50 (Median) | p99 | Iters |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for spec in METRIC_SPECS:
        key = spec["key"]
        m = report["metrics"][key]
        u = spec["unit"]
        lines.append(
            f"| `{key}` | {_fmt_val(m['min'], u)} | {_fmt_val(m['p50'], u)} | "
            f"{_fmt_val(m['p99'], u)} | {m['iters']} |"
        )
    return "\n".join(lines)


def format_comparison_table(comp: dict[str, Any]) -> str:
    b_repo = comp.get("baseline_repo", {})
    c_repo = comp.get("current_repo", {})
    lines = [
        f"Hyperion Browser Engine Comparison ({comp['host_caveat']})",
        f"Baseline: {b_repo.get('git_branch', '?')} @ {b_repo.get('git_commit', '?')} "
        f"-> Current: {c_repo.get('git_branch', '?')} @ {c_repo.get('git_commit', '?')} "
        f"| Gate: max regression <= +{comp['max_regression_pct']:.1f}%",
        "",
        "| Metric | Before (p50) | After (p50) | Delta | Speedup | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in comp["rows"]:
        u = r["unit"]
        sign = "+" if r["delta_pct"] > 0 else ""
        lines.append(
            f"| `{r['metric']}` | {_fmt_val(r['before_p50'], u)} | {_fmt_val(r['after_p50'], u)} | "
            f"{sign}{r['delta_pct']:.1f}% | {r['speedup']:.2f}x | {r['status']} |"
        )
    verdict = "PASS" if comp["passed"] else f"FAIL ({', '.join(comp['regressed_metrics'])})"
    lines.append("")
    lines.append(
        f"Summary: geometric mean speedup = {comp['geomean_speedup']:.2f}x | Regression gate: {verdict}"
    )
    return "\n".join(lines)


def _xe(text: Any) -> str:
    """XML-escape text and quotes for safe SVG element & attribute interpolation."""
    return xml_escape(str(text), {'"': "&quot;", "'": "&apos;"})


def render_svg(
    current: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
) -> str:
    """Render a self-contained dark-theme horizontal bar/delta SVG chart."""
    validate_report(current, label="current")
    if baseline is not None and comparison is None:
        comparison = compare_reports(baseline, current)

    width = 960
    header_h = 84
    row_h = 74 if comparison is not None else 58
    footer_h = 46
    height = header_h + row_h * len(METRIC_SPECS) + footer_h

    bar_x = 300
    bar_max_w = 430
    label_x = 24
    right_col_x = bar_x + bar_max_w + 18

    c_repo = current.get("repo", {})
    caveat = current.get("environment", {}).get("host_caveat", host_caveat())
    corpus = current.get("corpus", {})

    if comparison is not None:
        b_repo = comparison.get("baseline_repo", {})
        title = "Hyperion Engine Benchmark: Baseline vs Current"
        subtitle = (
            f"{b_repo.get('git_branch', 'baseline')}@{b_repo.get('git_commit', '?')} -> "
            f"{c_repo.get('git_branch', 'current')}@{c_repo.get('git_commit', '?')} "
            f"| Geomean: {comparison['geomean_speedup']:.2f}x "
            f"| Gate: {'PASS' if comparison['passed'] else 'FAIL'}"
        )
    else:
        title = "Hyperion Engine Benchmark Baseline"
        subtitle = (
            f"{c_repo.get('git_branch', 'repo')} @ {c_repo.get('git_commit', 'unknown')} "
            f"| {corpus.get('dom_nodes', '?')} nodes, {corpus.get('css_rules', '?')} CSS rules, "
            f"{corpus.get('shields_urls', '?')} Shields URLs"
        )

    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{_xe(title)}">'
        ),
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#0d1117"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="url(#bgGrad)" stroke="#30363d" stroke-width="1"/>',
        # Header
        f'  <text x="{label_x}" y="34" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="18" font-weight="700">{_xe(title)}</text>',
        f'  <text x="{label_x}" y="56" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{_xe(subtitle)}</text>',
    ]

    # Legend in header right
    if comparison is not None:
        parts.extend(
            [
                f'  <rect x="{width - 300}" y="22" width="12" height="10" rx="2" fill="#484f58"/>',
                f'  <text x="{width - 282}" y="31" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Baseline p50</text>',
                f'  <rect x="{width - 175}" y="22" width="12" height="10" rx="2" fill="#3fb950"/>',
                f'  <text x="{width - 157}" y="31" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Current (faster/ok)</text>',
            ]
        )
    else:
        parts.extend(
            [
                f'  <rect x="{width - 185}" y="22" width="12" height="10" rx="2" fill="#58a6ff"/>',
                f'  <text x="{width - 167}" y="31" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">p50 Latency (lower=better)</text>',
            ]
        )

    parts.append(
        f'  <line x1="{label_x}" y1="{header_h - 10}" x2="{width - label_x}" y2="{header_h - 10}" stroke="#21262d" stroke-width="1"/>'
    )

    # Rows
    if comparison is not None:
        for idx, row in enumerate(comparison["rows"]):
            y = header_h + idx * row_h
            before = row["before_p50"]
            after = row["after_p50"]
            denom = max(before, after, 1e-9)
            bw = max(4.0, (before / denom) * bar_max_w)
            aw = max(4.0, (after / denom) * bar_max_w)

            if row["status"] == "REGRESSION":
                bar_color = "#f85149"
                badge_bg = "#3d1619"
                badge_fg = "#ff7b72"
            elif row["status"] == "FASTER":
                bar_color = "#3fb950"
                badge_bg = "#122b1d"
                badge_fg = "#56d364"
            else:
                bar_color = "#58a6ff"
                badge_bg = "#13233a"
                badge_fg = "#79c0ff"

            u = row["unit"]
            sign = "+" if row["delta_pct"] > 0 else ""
            delta_txt = f"{row['speedup']:.2f}x ({sign}{row['delta_pct']:.1f}%)"
            before_txt = _fmt_val(before, u)
            after_txt = _fmt_val(after, u)

            # Place bar value labels outside to the right in light ink when the bar
            # is too narrow to hold the text cleanly (e.g. >3x speedup or regression).
            before_needed_w = max(140.0, len(before_txt) * 6.5 + 14.0)
            after_needed_w = max(140.0, len(after_txt) * 6.5 + 14.0)
            before_lbl_x = bar_x + bw + 6.0 if bw < before_needed_w else bar_x + 6.0
            if aw < after_needed_w:
                after_lbl_x = bar_x + aw + 6.0
                after_lbl_fill = "#e6edf3"
            else:
                after_lbl_x = bar_x + 6.0
                after_lbl_fill = "#0d1117"

            parts.extend(
                [
                    f'  <rect x="16" y="{y}" width="{width - 32}" height="{row_h - 8}" rx="8" fill="#161b22" stroke="#21262d" stroke-width="1"/>',
                    f'  <text x="{label_x + 4}" y="{y + 24}" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" font-weight="700">{_xe(row["metric"])}</text>',
                    f'  <text x="{label_x + 4}" y="{y + 44}" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{_xe(row["label"])}</text>',
                    # Baseline bar
                    f'  <rect x="{bar_x}" y="{y + 13}" width="{bw:.1f}" height="15" rx="3" fill="#484f58"/>',
                    f'  <text x="{before_lbl_x:.1f}" y="{y + 24}" fill="#e6edf3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{_xe(before_txt)}</text>',
                    # Current bar
                    f'  <rect x="{bar_x}" y="{y + 34}" width="{aw:.1f}" height="17" rx="3" fill="{bar_color}"/>',
                    f'  <text x="{after_lbl_x:.1f}" y="{y + 46}" fill="{after_lbl_fill}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" font-weight="700">{_xe(after_txt)}</text>',
                    # Delta badge
                    f'  <rect x="{right_col_x}" y="{y + 16}" width="184" height="30" rx="6" fill="{badge_bg}" stroke="{bar_color}" stroke-width="1"/>',
                    f'  <text x="{right_col_x + 92}" y="{y + 35}" text-anchor="middle" fill="{badge_fg}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" font-weight="700">{_xe(delta_txt)}</text>',
                ]
            )
    else:
        for idx, spec in enumerate(METRIC_SPECS):
            key = spec["key"]
            m = current["metrics"][key]
            u = spec["unit"]
            y = header_h + idx * row_h
            # Normalize bar against p99 so min/p50/p99 spread is visible cleanly.
            denom = max(float(m["p99"]), float(m["p50"]), 1e-9)
            p50_w = max(8.0, min(float(bar_max_w), (float(m["p50"]) / denom) * bar_max_w))
            min_x = bar_x + max(2.0, min(float(bar_max_w), (float(m["min"]) / denom) * bar_max_w))

            parts.extend(
                [
                    f'  <rect x="16" y="{y}" width="{width - 32}" height="{row_h - 8}" rx="8" fill="#161b22" stroke="#21262d" stroke-width="1"/>',
                    f'  <text x="{label_x + 4}" y="{y + 21}" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" font-weight="700">{_xe(key)}</text>',
                    f'  <text x="{label_x + 4}" y="{y + 39}" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{_xe(spec["label"])}</text>',
                    f'  <rect x="{bar_x}" y="{y + 15}" width="{bar_max_w}" height="18" rx="4" fill="#21262d"/>',
                    f'  <rect x="{bar_x}" y="{y + 15}" width="{p50_w:.1f}" height="18" rx="4" fill="#58a6ff"/>',
                    f'  <line x1="{min_x:.1f}" y1="{y + 13}" x2="{min_x:.1f}" y2="{y + 35}" stroke="#3fb950" stroke-width="2"/>',
                    f'  <text x="{right_col_x}" y="{y + 22}" fill="#e6edf3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" font-weight="700">p50: {_xe(_fmt_val(m["p50"], u))}</text>',
                    f'  <text x="{right_col_x}" y="{y + 38}" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">min {_xe(_fmt_val(m["min"], u))} | p99 {_xe(_fmt_val(m["p99"], u))}</text>',
                ]
            )

    footer_y = height - 16
    footer_txt = (
        f"Caveat: {caveat} | Generated {current.get('generated_utc', '')} | "
        f"rustc: {current.get('environment', {}).get('rustc_version', '')}"
    )
    parts.append(
        f'  <text x="{label_x}" y="{footer_y}" fill="#6e7681" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{_xe(footer_txt)}</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hyperion_bench.py",
        description="Hyperion browser-engine corpus benchmark, regression gate, and SVG chart generator.",
    )
    p.add_argument(
        "--repo",
        default=None,
        help="Path to SexOS repository or worktree (default: auto-detected git root).",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=None,
        help=f"Measured iterations per metric (default: {DEFAULT_ITERS}; --quick sets {QUICK_ITERS}).",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help=f"Fast smoke mode ({QUICK_ITERS} iterations per metric).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout.",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Write structured JSON report to this path.",
    )
    p.add_argument(
        "--write-baseline",
        default=None,
        help="Write canonical baseline JSON to this path.",
    )
    p.add_argument(
        "--compare",
        default=None,
        help="Compare against baseline JSON; exits non-zero if any metric regresses past --max-regression-pct.",
    )
    p.add_argument(
        "--max-regression-pct",
        type=float,
        default=DEFAULT_MAX_REGRESSION_PCT,
        help=f"Fail-closed regression threshold percentage (default: {DEFAULT_MAX_REGRESSION_PCT}).",
    )
    p.add_argument(
        "--svg",
        default=None,
        help="Render dark-theme horizontal bar/delta SVG chart to this path.",
    )
    p.add_argument(
        "--from-json",
        default=None,
        help="Load an existing benchmark JSON instead of compiling & running the Rust harness.",
    )
    return p


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.iters is not None:
            iters = args.iters
        elif args.quick:
            iters = QUICK_ITERS
        else:
            iters = DEFAULT_ITERS

        if iters < 1:
            raise BenchError(f"--iters must be >= 1, got {iters}")

        baseline: dict[str, Any] | None = None
        if args.compare:
            baseline = load_report(Path(args.compare), label="baseline")

        if args.from_json:
            report = load_report(Path(args.from_json), label="input report")
        else:
            repo = detect_repo_root(args.repo)
            report = run_benchmark(repo=repo, iters=iters)

        comparison: dict[str, Any] | None = None
        if baseline is not None:
            comparison = compare_reports(
                baseline=baseline,
                current=report,
                max_regression_pct=args.max_regression_pct,
            )

        payload_out: dict[str, Any] = dict(report)
        if comparison is not None:
            payload_out["comparison"] = comparison

        if args.write_baseline:
            _write_text(
                Path(args.write_baseline),
                json.dumps(report, indent=2) + "\n",
            )

        if args.out:
            _write_text(
                Path(args.out),
                json.dumps(payload_out, indent=2) + "\n",
            )

        if args.svg:
            svg_xml = render_svg(
                current=report,
                baseline=baseline,
                comparison=comparison,
            )
            _write_text(Path(args.svg), svg_xml)

        if args.json:
            print(json.dumps(payload_out, indent=2))
        elif comparison is not None:
            print(format_comparison_table(comparison))
        else:
            print(format_single_table(report))

        if comparison is not None and not comparison["passed"]:
            return 1
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
