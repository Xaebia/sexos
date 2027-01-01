// SPDX-License-Identifier: GPL-3.0-only
//! Cross-architecture parity, adversarial edge-case, and paired `--release` microbenchmark
//! suite for Wave 10 `sex-web` core + client hints & anti-fingerprinting shields optimizations.

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::{Duration, Instant};

use sex_web::client_hints_shields::{
    AcceptChStore, Allowlist, BrandVersion, ClientHint, FingerprintShield, FramePolicyContext,
    Origin, PermissionsPolicy, PolicyFeature, ShieldLevel, UserAgentHints, AUDIO_LSB_EPSILON,
    STANDARD_SYSTEM_FONTS, STRICT_SYSTEM_FONTS,
};
use sex_web::sex_html::layout::{FontKey, Host, Item, Page};
use sex_web::{
    data_image_bytes, find_marks, measure, repaint_pictures, Fonts, Image, Target,
};

// ===========================================================================
// Verbatim origin/master Baselines for Cross-Arch Parity & Paired Benchmarks
// ===========================================================================

mod baseline {
    use super::*;

    const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

    #[derive(Clone, Copy)]
    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn from_origin(session_seed: u64, domain_tag: &[u8], origin: &str, salt: u64) -> Self {
            let mut h = FNV1A_OFFSET_BASIS;
            for &b in &session_seed.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV1A_PRIME);
            }
            for &b in domain_tag {
                h ^= b as u64;
                h = h.wrapping_mul(FNV1A_PRIME);
            }
            h ^= 0xff;
            h = h.wrapping_mul(FNV1A_PRIME);
            for &b in origin.as_bytes() {
                h ^= b.to_ascii_lowercase() as u64;
                h = h.wrapping_mul(FNV1A_PRIME);
            }
            for &b in &salt.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV1A_PRIME);
            }
            Self { state: h }
        }

        #[inline]
        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    #[inline]
    fn apply_pm1_u8(val: u8, positive: bool) -> u8 {
        if positive {
            if val == 255 { 254 } else { val + 1 }
        } else if val == 0 {
            1
        } else {
            val - 1
        }
    }

    pub fn perturb_canvas_rgba(
        level: ShieldLevel,
        session_seed: u64,
        origin: &str,
        width: u32,
        height: u32,
        rgba: &mut [u8],
    ) -> usize {
        if level == ShieldLevel::Off {
            return 0;
        }
        let dims_salt = ((width as u64) << 32) | (height as u64);
        let mut rng = SplitMix64::from_origin(session_seed, b"canvas-rgba", origin, dims_salt);
        let sample_mask: u64 = match level {
            ShieldLevel::Off => return 0,
            ShieldLevel::Standard => 0x03,
            ShieldLevel::Strict => 0x01,
        };
        let mut modified = 0usize;
        for pixel in rgba.chunks_exact_mut(4) {
            if pixel[3] == 0 {
                continue;
            }
            let r = rng.next_u64();
            if (r & sample_mask) != 0 {
                continue;
            }
            let ch = ((r >> 8) as usize) % 3;
            let sign_pos = ((r >> 16) & 1) == 0;
            pixel[ch] = apply_pm1_u8(pixel[ch], sign_pos);
            modified += 1;
            if level == ShieldLevel::Strict {
                let ch2 = (ch + 1) % 3;
                let sign_pos2 = ((r >> 17) & 1) == 0;
                pixel[ch2] = apply_pm1_u8(pixel[ch2], sign_pos2);
                modified += 1;
            }
        }
        modified
    }

    pub fn perturb_audio_buffer(
        level: ShieldLevel,
        session_seed: u64,
        origin: &str,
        channel: u32,
        samples: &mut [f32],
    ) -> usize {
        if level == ShieldLevel::Off {
            return 0;
        }
        let mut rng =
            SplitMix64::from_origin(session_seed, b"audio-buffer", origin, channel as u64);
        let sample_mask: u64 = match level {
            ShieldLevel::Off => return 0,
            ShieldLevel::Standard => 0x03,
            ShieldLevel::Strict => 0x01,
        };
        let mut modified = 0usize;
        for sample in samples.iter_mut() {
            if !sample.is_finite() {
                continue;
            }
            let r = rng.next_u64();
            if (r & sample_mask) != 0 {
                continue;
            }
            let delta = if ((r >> 8) & 1) == 0 {
                AUDIO_LSB_EPSILON
            } else {
                -AUDIO_LSB_EPSILON
            };
            let next = *sample + delta;
            *sample = if *sample >= -1.0 && *sample <= 1.0 {
                next.clamp(-1.0, 1.0)
            } else {
                next
            };
            modified += 1;
        }
        modified
    }

    pub fn filter_local_fonts<'a>(level: ShieldLevel, installed_fonts: &[&'a str]) -> Vec<&'a str> {
        let allowlist = match level {
            ShieldLevel::Off => return installed_fonts.to_vec(),
            ShieldLevel::Standard => STANDARD_SYSTEM_FONTS,
            ShieldLevel::Strict => STRICT_SYSTEM_FONTS,
        };
        installed_fonts
            .iter()
            .copied()
            .filter(|font| {
                let candidate = font.trim();
                allowlist
                    .iter()
                    .any(|allowed| allowed.eq_ignore_ascii_case(candidate))
            })
            .collect()
    }

    pub fn from_header_name(name: &str) -> Option<ClientHint> {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "sec-ch-ua" => Some(ClientHint::SecChUa),
            "sec-ch-ua-mobile" => Some(ClientHint::SecChUaMobile),
            "sec-ch-ua-platform" => Some(ClientHint::SecChUaPlatform),
            "sec-ch-ua-full-version-list" => Some(ClientHint::SecChUaFullVersionList),
            "sec-ch-ua-arch" => Some(ClientHint::SecChUaArch),
            "sec-ch-ua-bitness" => Some(ClientHint::SecChUaBitness),
            "sec-ch-ua-model" => Some(ClientHint::SecChUaModel),
            "sec-ch-ua-platform-version" => Some(ClientHint::SecChUaPlatformVersion),
            "sec-ch-ua-wow64" => Some(ClientHint::SecChUaWow64),
            "sec-ch-ua-form-factors" => Some(ClientHint::SecChUaFormFactors),
            _ => None,
        }
    }

    pub fn policy_feature_parse(token: &str) -> Option<PolicyFeature> {
        let lower = token.trim().to_ascii_lowercase();
        match lower.as_str() {
            "camera" => Some(PolicyFeature::Camera),
            "microphone" => Some(PolicyFeature::Microphone),
            "geolocation" => Some(PolicyFeature::Geolocation),
            "fullscreen" => Some(PolicyFeature::Fullscreen),
            "payment" => Some(PolicyFeature::Payment),
            "usb" => Some(PolicyFeature::Usb),
            "midi" => Some(PolicyFeature::Midi),
            "xr-spatial-tracking" | "webxr" => Some(PolicyFeature::WebXr),
            "clipboard-write" => Some(PolicyFeature::ClipboardWrite),
            "ch-ua-full-version-list" => Some(PolicyFeature::ChUaFullVersionList),
            "ch-ua-arch" => Some(PolicyFeature::ChUaArch),
            "ch-ua-bitness" => Some(PolicyFeature::ChUaBitness),
            "ch-ua-model" => Some(PolicyFeature::ChUaModel),
            "ch-ua-platform-version" => Some(PolicyFeature::ChUaPlatformVersion),
            "ch-ua-wow64" => Some(PolicyFeature::ChUaWow64),
            "ch-ua-form-factors" => Some(PolicyFeature::ChUaFormFactors),
            _ => None,
        }
    }

    fn sf_quote(value: &str) -> String {
        let mut out = String::with_capacity(value.len() + 2);
        out.push('"');
        for ch in value.chars() {
            if ch == '"' || ch == '\\' {
                out.push('\\');
            }
            out.push(ch);
        }
        out.push('"');
        out
    }

    fn format_brand_sf(b: &BrandVersion) -> String {
        format!("{};v={}", sf_quote(&b.brand), sf_quote(&b.version))
    }

    pub fn format_hint_value(hints: &UserAgentHints, hint: ClientHint) -> String {
        match hint {
            ClientHint::SecChUa => hints
                .brand_list()
                .iter()
                .map(format_brand_sf)
                .collect::<Vec<_>>()
                .join(", "),
            ClientHint::SecChUaMobile => if hints.mobile { "?1" } else { "?0" }.to_string(),
            ClientHint::SecChUaPlatform => sf_quote(&hints.platform),
            ClientHint::SecChUaFullVersionList => hints
                .full_version_brand_list()
                .iter()
                .map(format_brand_sf)
                .collect::<Vec<_>>()
                .join(", "),
            ClientHint::SecChUaArch => sf_quote(&hints.arch),
            ClientHint::SecChUaBitness => sf_quote(&hints.bitness),
            ClientHint::SecChUaModel => sf_quote(&hints.model),
            ClientHint::SecChUaPlatformVersion => sf_quote(&hints.platform_version),
            ClientHint::SecChUaWow64 => if hints.wow64 { "?1" } else { "?0" }.to_string(),
            ClientHint::SecChUaFormFactors => hints
                .form_factors
                .iter()
                .map(|f| sf_quote(f))
                .collect::<Vec<_>>()
                .join(", "),
        }
    }

    #[derive(Clone)]
    pub struct OldAcceptChStore {
        entries: BTreeMap<Origin, BTreeSet<ClientHint>>,
        max_origins: usize,
    }

    impl OldAcceptChStore {
        pub fn new(max_origins: usize) -> Self {
            Self {
                entries: BTreeMap::new(),
                max_origins: max_origins.max(1),
            }
        }

        pub fn record_accept_ch(&mut self, origin: &Origin, header_value: &str) -> bool {
            if !origin.is_https() {
                return false;
            }
            let mut parsed = BTreeSet::new();
            for token in header_value.split(',') {
                let trimmed = token.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Some(hint) = from_header_name(trimmed) {
                    parsed.insert(hint);
                }
            }
            if parsed.is_empty() {
                self.entries.remove(origin);
                return true;
            }
            if !self.entries.contains_key(origin) && self.entries.len() >= self.max_origins {
                if let Some(first_key) = self.entries.keys().next().cloned() {
                    self.entries.remove(&first_key);
                }
            }
            self.entries.insert(origin.clone(), parsed);
            true
        }

        pub fn is_opted_in(&self, origin: &Origin, hint: ClientHint) -> bool {
            if !origin.is_https() {
                return false;
            }
            self.entries
                .get(origin)
                .map(|set| set.contains(&hint))
                .unwrap_or(false)
        }
    }

    pub struct OldPermissionsPolicy {
        directives: BTreeMap<PolicyFeature, Allowlist>,
    }

    fn split_top_level_commas(input: &str) -> Vec<&str> {
        let mut parts = Vec::new();
        let mut start = 0;
        let mut in_quotes = false;
        let mut escaped = false;
        let mut paren_depth: usize = 0;
        for (idx, ch) in input.char_indices() {
            if in_quotes {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_quotes = false;
                }
                continue;
            }
            match ch {
                '"' => in_quotes = true,
                '(' => paren_depth = paren_depth.saturating_add(1),
                ')' => paren_depth = paren_depth.saturating_sub(1),
                ',' if paren_depth == 0 => {
                    parts.push(&input[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
        if start <= input.len() {
            parts.push(&input[start..]);
        }
        parts
    }

    fn strip_sf_parameters(val: &str) -> &str {
        let mut in_quotes = false;
        let mut escaped = false;
        let mut paren_depth: usize = 0;
        for (idx, ch) in val.char_indices() {
            if in_quotes {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_quotes = false;
                }
                continue;
            }
            match ch {
                '"' => in_quotes = true,
                '(' => paren_depth = paren_depth.saturating_add(1),
                ')' => paren_depth = paren_depth.saturating_sub(1),
                ';' if paren_depth == 0 => return val[..idx].trim(),
                _ => {}
            }
        }
        val.trim()
    }

    fn parse_allowlist_value(raw: &str) -> Option<Allowlist> {
        let val = strip_sf_parameters(raw);
        if val.is_empty() {
            return None;
        }
        if val == "*" {
            return Some(Allowlist::All);
        }
        if val == "()" {
            return Some(Allowlist::None);
        }
        if val.starts_with('(') {
            let close = val.rfind(')')?;
            let inner = val[1..close].trim();
            if inner.is_empty() {
                return Some(Allowlist::None);
            }
            return parse_allowlist_items(inner);
        }
        parse_allowlist_items(val)
    }

    fn parse_allowlist_items(inner: &str) -> Option<Allowlist> {
        let mut allow_self = false;
        let mut origins = BTreeSet::new();
        let bytes = inner.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            if bytes[i] == b'"' {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b == b'\\' && i + 1 < bytes.len() {
                        s.push(bytes[i + 1] as char);
                        i += 2;
                    } else if b == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        s.push(b as char);
                        i += 1;
                    }
                }
                if !closed {
                    return None;
                }
                if s == "*" {
                    return Some(Allowlist::All);
                }
                if let Some(origin) = Origin::parse(&s) {
                    origins.insert(origin);
                }
            } else {
                let start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let tok = strip_sf_parameters(&inner[start..i]);
                if tok == "*" {
                    return Some(Allowlist::All);
                } else if tok.eq_ignore_ascii_case("self") {
                    allow_self = true;
                } else if let Some(origin) = Origin::parse(tok) {
                    origins.insert(origin);
                }
            }
        }
        if !allow_self && origins.is_empty() {
            Some(Allowlist::None)
        } else {
            Some(Allowlist::Origins {
                allow_self,
                origins,
            })
        }
    }

    impl OldPermissionsPolicy {
        pub fn parse(header: &str) -> Self {
            let mut directives = BTreeMap::new();
            for member in split_top_level_commas(header) {
                let member = member.trim();
                if member.is_empty() {
                    continue;
                }
                let Some(eq_pos) = member.find('=') else {
                    continue;
                };
                let key = member[..eq_pos].trim();
                let raw_val = member[eq_pos + 1..].trim();
                let Some(feature) = policy_feature_parse(key) else {
                    continue;
                };
                if let Some(allowlist) = parse_allowlist_value(raw_val) {
                    directives.insert(feature, allowlist);
                }
            }
            Self { directives }
        }

        pub fn is_allowed(&self, f: PolicyFeature, doc: &Origin, target: &Origin) -> bool {
            match self.directives.get(&f) {
                Some(a) => a.allows(doc, target),
                None => doc.same_origin(target),
            }
        }

        pub fn is_explicitly_delegated(
            &self,
            f: PolicyFeature,
            doc: &Origin,
            target: &Origin,
        ) -> bool {
            match self.directives.get(&f) {
                Some(a) => a.allows(doc, target),
                None => false,
            }
        }
    }

    pub fn build_request_headers(
        hints: &UserAgentHints,
        doc: &Origin,
        req: &Origin,
        store: &OldAcceptChStore,
        policy: Option<&OldPermissionsPolicy>,
        shield: ShieldLevel,
    ) -> Vec<(String, String)> {
        let mut headers = Vec::with_capacity(10);
        if !req.is_trustworthy() {
            return headers;
        }
        for hint in ClientHint::LOW_ENTROPY {
            headers.push((hint.header_name().to_string(), format_hint_value(hints, hint)));
        }
        if shield == ShieldLevel::Strict || !req.is_https() {
            return headers;
        }
        let same = doc.same_origin(req);
        for hint in ClientHint::HIGH_ENTROPY {
            let allowed = if same {
                store.is_opted_in(req, hint)
            } else {
                let opted = store.is_opted_in(doc, hint) || store.is_opted_in(req, hint);
                let delegated = match (policy, hint.permissions_policy_feature()) {
                    (Some(p), Some(f)) => p.is_explicitly_delegated(f, doc, req),
                    _ => false,
                };
                opted && delegated
            };
            if allowed {
                headers.push((hint.header_name().to_string(), format_hint_value(hints, hint)));
            }
        }
        headers
    }

    // Verbatim origin/master rounded-rect fill with per-pixel corner_cover.
    fn corner_cover_ref(dx: i32, dy: i32, r: i32) -> u32 {
        let mut n = 0;
        let r2 = (r * 8) * (r * 8);
        for sy in 0..4 {
            for sx in 0..4 {
                let fx = (dx - 1) * 8 + sx * 2 + 1;
                let fy = (dy - 1) * 8 + sy * 2 + 1;
                if fx * fx + fy * fy <= r2 {
                    n += 1;
                }
            }
        }
        n
    }

    fn blend_ref(dst: u32, src: u32, alpha: u32) -> u32 {
        if alpha >= 255 {
            return src & 0x00FF_FFFF;
        }
        if alpha == 0 {
            return dst;
        }
        let mix = |s: u32| {
            ((((src >> s) & 0xFF) * alpha + ((dst >> s) & 0xFF) * (255 - alpha) + 127) / 255) << s
        };
        mix(16) | mix(8) | mix(0)
    }

    fn blend_premul_ref(dst: u32, src: u32, alpha: u32) -> u32 {
        if alpha == 0 {
            return dst;
        }
        let src = (src & 0x00FF_FFFF) | 0xFF00_0000;
        let mix = |s: u32| {
            ((((src >> s) & 0xFF) * alpha + ((dst >> s) & 0xFF) * (255 - alpha) + 127) / 255) << s
        };
        mix(24) | mix(16) | mix(8) | mix(0)
    }

    pub fn fill_rounded_ref(
        target: &mut Target<'_>,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        color: u32,
        radius: i32,
    ) {
        let a = color >> 24;
        if a == 0 || w <= 0 || h <= 0 {
            return;
        }
        let y = y - target.scroll + target.top;
        let (mut bx0, mut by0, mut bx1, mut by1) = (0, target.top, target.width, target.height);
        if let Some([cx, cy, cw, ch]) = target.clip {
            let cy = cy - target.scroll + target.top;
            bx0 = bx0.max(cx);
            by0 = by0.max(cy);
            bx1 = bx1.min(cx + cw);
            by1 = by1.min(cy + ch);
        }
        let (x0, y0) = (x.max(bx0), y.max(by0));
        let (x1, y1) = ((x + w).min(bx1), (y + h).min(by1));
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let r = radius.min(w / 2).min(h / 2).max(0);
        let premul = target.premul;
        for py in y0..y1 {
            let row = (py * target.stride) as usize;
            let dy = if py < y + r {
                y + r - py
            } else if py >= y + h - r {
                py - (y + h - r) + 1
            } else {
                0
            };
            for px in x0..x1 {
                let dx = if px < x + r {
                    x + r - px
                } else if px >= x + w - r {
                    px - (x + w - r) + 1
                } else {
                    0
                };
                let cover = if dx > 0 && dy > 0 {
                    corner_cover_ref(dx, dy, r)
                } else {
                    16
                };
                if cover == 0 {
                    continue;
                }
                let ca = (a * cover) >> 4;
                let p = &mut target.pixels[row + px as usize];
                *p = if premul {
                    blend_premul_ref(*p, color, ca)
                } else {
                    blend_ref(*p, color, ca)
                };
            }
        }
    }

    // Verbatim origin/master find_marks (O(N*M) + eager text_width).
    pub fn find_marks_ref(page: &Page, fonts: &mut Fonts, query: &str) -> Vec<[i32; 5]> {
        let mut out = Vec::new();
        let q: Vec<char> = query
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .flat_map(char::to_lowercase)
            .collect();
        if q.is_empty() {
            return out;
        }
        let mut chars: Vec<(char, usize, usize)> = Vec::new();
        let mut last: Option<(i32, i32)> = None;
        for (n, item) in page.items.iter().enumerate() {
            let Item::Text {
                x,
                baseline,
                font,
                text,
                ..
            } = item
            else {
                continue;
            };
            if let Some((b, end)) = last {
                let gap = *baseline != b || *x > end + font.size / 8;
                if gap && chars.last().map_or(false, |c| c.0 != ' ') {
                    chars.push((' ', usize::MAX, 0));
                }
            }
            for (i, c) in text.char_indices() {
                for l in c.to_lowercase() {
                    let l = if l.is_whitespace() { ' ' } else { l };
                    if l == ' ' && chars.last().map_or(true, |c| c.0 == ' ') {
                        continue;
                    }
                    chars.push((l, n, i));
                }
            }
            last = Some((*baseline, x + fonts.text_width(text, *font)));
        }
        let mut found = 0;
        let mut i = 0;
        while i + q.len() <= chars.len() {
            if !chars[i..i + q.len()].iter().map(|c| c.0).eq(q.iter().copied()) {
                i += 1;
                continue;
            }
            let mut k = i;
            while k < i + q.len() {
                let n = chars[k].1;
                if n == usize::MAX {
                    k += 1;
                    continue;
                }
                let mut e = k;
                while e + 1 < i + q.len() && chars[e + 1].1 == n {
                    e += 1;
                }
                let Item::Text {
                    x,
                    baseline,
                    font,
                    text,
                    ..
                } = &page.items[n]
                else {
                    unreachable!()
                };
                let start = chars[k].2;
                let end = chars.get(e + 1).filter(|c| c.1 == n).map_or_else(
                    || {
                        text[chars[e].2..]
                            .chars()
                            .next()
                            .map_or(text.len(), |c| chars[e].2 + c.len_utf8())
                    },
                    |c| c.2,
                );
                let x0 = x + fonts.text_width(&text[..start], *font);
                let w = fonts.text_width(&text[start..end], *font).max(2);
                out.push([
                    x0 - 1,
                    baseline - font.size + font.size / 8,
                    w + 2,
                    font.size * 5 / 4,
                    found,
                ]);
                k = e + 1;
            }
            found += 1;
            if found >= 1000 {
                return out;
            }
            i += q.len();
        }
        out
    }

    // Verbatim origin/master data_image_bytes.
    pub fn data_image_bytes_ref(url: &str) -> Option<Vec<u8>> {
        let url = url.trim();
        if !url.get(..5)?.eq_ignore_ascii_case("data:") {
            return None;
        }
        let data = &url[5..];
        let (header, payload) = data.split_once(',')?;
        let payload = payload.split('#').next()?.as_bytes();
        if header.len() > 256 || payload.len() > 6 << 20 {
            return None;
        }
        let mut params = header.split(';');
        let mime = params.next()?.trim();
        let base64 = params
            .next_back()
            .is_some_and(|s| s.eq_ignore_ascii_case("base64"));
        let mut unescaped = Vec::new();
        let payload = if payload.contains(&b'%') {
            let mut bytes = payload.iter().copied();
            while let Some(b) = bytes.next() {
                unescaped.push(if b == b'%' {
                    let high = (bytes.next()? as char).to_digit(16)?;
                    let low = (bytes.next()? as char).to_digit(16)?;
                    ((high << 4) | low) as u8
                } else {
                    b
                });
            }
            &unescaped
        } else {
            payload
        };
        let bytes = if base64 {
            if payload.len() > (4usize << 20).div_ceil(3) * 4 {
                return None;
            }
            sex_web::sex_js::decode_base64(payload)?
        } else {
            if payload.len() > (4usize << 20) {
                return None;
            }
            payload.to_vec()
        };
        if bytes.len() > (4usize << 20) {
            return None;
        }
        let actual = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            "image/jpeg"
        } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            "image/gif"
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            "image/webp"
        } else if sex_web::is_avif(&bytes) {
            "image/avif"
        } else {
            return None;
        };
        mime.eq_ignore_ascii_case(actual).then_some(bytes)
    }
}

fn median_ns(trials: &mut [Duration]) -> f64 {
    trials.sort();
    let mid = trials.len() / 2;
    if trials.len() % 2 == 1 {
        trials[mid].as_nanos() as f64
    } else {
        (trials[mid - 1].as_nanos() as f64 + trials[mid].as_nanos() as f64) * 0.5
    }
}

// ===========================================================================
// 1. Cross-Architecture Parity Tests (Optimized vs Verbatim Baseline)
// ===========================================================================

#[test]
fn canvas_and_audio_shields_bit_exact_parity_across_levels_and_edges() {
    let origins = [
        "https://alpha.example.com",
        "HTTPS://ALPHA.EXAMPLE.COM",
        "https://sub.beta.example:8443",
        "",
    ];
    let lengths = [0usize, 1, 3, 4, 7, 15, 16, 17, 20, 63, 64, 68, 257 * 4];

    for &level in &[ShieldLevel::Off, ShieldLevel::Standard, ShieldLevel::Strict] {
        for &seed in &[0u64, 1, 0xCAFE_BABE_1234_5678, u64::MAX] {
            let shield = FingerprintShield::new(level, seed);
            for &origin in &origins {
                // Canvas RGBA parity across mixed alpha (0, 1, 128, 255) & edge RGB (0, 1, 254, 255).
                for &len in &lengths {
                    let mut base = Vec::with_capacity(len);
                    for i in 0..len {
                        let px = i / 4;
                        let ch = i % 4;
                        let val = if ch == 3 {
                            match px % 7 {
                                0 | 1 => 0,
                                2 => 1,
                                3 => 128,
                                _ => 255,
                            }
                        } else {
                            match (px + ch) % 6 {
                                0 => 0,
                                1 => 1,
                                2 => 254,
                                3 => 255,
                                _ => ((px * 37 + ch * 73) & 0xFF) as u8,
                            }
                        };
                        base.push(val);
                    }
                    let mut opt = base.clone();
                    let mut ref_buf = base;
                    let n_opt = shield.perturb_canvas_rgba(origin, 17, 19, &mut opt);
                    let n_ref =
                        baseline::perturb_canvas_rgba(level, seed, origin, 17, 19, &mut ref_buf);
                    assert_eq!(n_opt, n_ref, "canvas modified count mismatch len={len}");
                    assert_eq!(opt, ref_buf, "canvas RGBA bytes mismatch len={len}");
                }

                // Audio f32 parity including -0.0, +0.0, ±1.0, out-of-range, subnormals, NaN, ±Inf.
                let mut audio_base: Vec<f32> = vec![
                    -0.0,
                    0.0,
                    1.0,
                    -1.0,
                    1.0 - AUDIO_LSB_EPSILON * 0.5,
                    -1.0 + AUDIO_LSB_EPSILON * 0.5,
                    2.5,
                    -3.25,
                    f32::MIN_POSITIVE,
                    -f32::MIN_POSITIVE,
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ];
                for i in 0..131 {
                    audio_base.push(((i as f32) / 65.0) - 1.0);
                }
                let mut opt = audio_base.clone();
                let mut ref_buf = audio_base;
                let n_opt = shield.perturb_audio_buffer(origin, 2, &mut opt);
                let n_ref = baseline::perturb_audio_buffer(level, seed, origin, 2, &mut ref_buf);
                assert_eq!(n_opt, n_ref, "audio modified count mismatch");
                for (idx, (&a, &b)) in opt.iter().zip(ref_buf.iter()).enumerate() {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "audio bit mismatch at idx={idx}: opt={a:?} ref={b:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn client_hints_accept_ch_permissions_policy_and_fonts_parity() {
    let all_hint_tokens = [
        "Sec-CH-UA",
        "sec-ch-ua-mobile",
        "  SEC-CH-UA-PLATFORM ",
        "Sec-CH-UA-Full-Version-List",
        "sec-ch-ua-arch",
        "SEC-CH-UA-BITNESS",
        "Sec-CH-UA-Model",
        "sec-ch-ua-platform-version",
        "Sec-CH-UA-WoW64",
        "sec-ch-ua-form-factors",
        "",
        "sec-ch-ua-unknown",
        "Sec-CH-UA-Arch-Extra",
    ];
    for tok in all_hint_tokens {
        assert_eq!(
            ClientHint::from_header_name(tok),
            baseline::from_header_name(tok),
            "ClientHint::from_header_name mismatch for {tok:?}"
        );
    }

    let all_features = [
        "camera",
        "MICROPHONE",
        " geolocation ",
        "fullscreen",
        "payment",
        "USB",
        "midi",
        "xr-spatial-tracking",
        "WebXR",
        "clipboard-write",
        "ch-ua-full-version-list",
        "ch-ua-arch",
        "ch-ua-bitness",
        "ch-ua-model",
        "ch-ua-platform-version",
        "ch-ua-wow64",
        "ch-ua-form-factors",
        "unknown-feature",
        "",
    ];
    for tok in all_features {
        assert_eq!(
            PolicyFeature::parse(tok),
            baseline::policy_feature_parse(tok),
            "PolicyFeature::parse mismatch for {tok:?}"
        );
    }

    // Format parity across all 6 GREASE permutations + custom quotes/backslashes.
    for seed in 0..18u32 {
        let mut hints = UserAgentHints::default();
        hints.grease_seed = seed;
        if seed % 3 == 1 {
            hints.brand = "Custom \"Quote\" \\ Brand".to_string();
            hints.form_factors = vec!["Desktop".into(), "XR \"Headset\"".into()];
            hints.mobile = true;
            hints.wow64 = true;
        }
        for hint in ClientHint::LOW_ENTROPY
            .iter()
            .chain(ClientHint::HIGH_ENTROPY.iter())
            .copied()
        {
            assert_eq!(
                hints.format_hint_value(hint),
                baseline::format_hint_value(&hints, hint),
                "format_hint_value mismatch seed={seed} hint={hint:?}"
            );
        }
    }

    // AcceptChStore + PermissionsPolicy + build_request_headers parity including eviction.
    let doc = Origin::parse("https://publisher.example.com").unwrap();
    let cdn = Origin::parse("https://cdn.example.net").unwrap();
    let third = Origin::parse("https://ads.tracker.test").unwrap();
    let http = Origin::parse("http://insecure.example.com").unwrap();
    let loopback = Origin::parse("http://localhost:8080").unwrap();

    let mut opt_store = AcceptChStore::new(3);
    let mut ref_store = baseline::OldAcceptChStore::new(3);
    let recordings = [
        (&http, "Sec-CH-UA-Arch"),
        (&doc, "Sec-CH-UA-Arch, Sec-CH-UA-Bitness, Sec-CH-UA-Model"),
        (&cdn, "Sec-CH-UA-Arch, Sec-CH-UA-Full-Version-List"),
        (&third, "Sec-CH-UA-Arch, Sec-CH-UA-Wow64"),
        (
            &Origin::parse("https://z-evict.example.org").unwrap(),
            "Sec-CH-UA-Form-Factors",
        ),
        (&doc, "Sec-CH-UA-Arch, Sec-CH-UA-Platform-Version"),
    ];
    for &(origin, hdr) in &recordings {
        assert_eq!(
            opt_store.record_accept_ch(origin, hdr),
            ref_store.record_accept_ch(origin, hdr)
        );
    }

    let policy_hdr = "camera=(), microphone=(self), geolocation=(self \"https://cdn.example.net\"), \
        fullscreen=*, payment=(\"https://ads.tracker.test\"), usb=(), \
        ch-ua-arch=(self \"https://cdn.example.net\"), ch-ua-bitness=*, \
        ch-ua-platform-version=(), ch-ua-model=(self), \
        ch-ua-full-version-list=(\"https://cdn.example.net\")";
    let opt_policy = PermissionsPolicy::parse(policy_hdr);
    let ref_policy = baseline::OldPermissionsPolicy::parse(policy_hdr);

    let hints = UserAgentHints::default();
    let origins = [&doc, &cdn, &third, &http, &loopback];
    for &d in &origins {
        for &r in &origins {
            for &level in &[ShieldLevel::Off, ShieldLevel::Standard, ShieldLevel::Strict] {
                let got = hints.build_request_headers_with_shield(
                    d,
                    r,
                    &opt_store,
                    Some(&opt_policy),
                    level,
                );
                let exp = baseline::build_request_headers(
                    &hints,
                    d,
                    r,
                    &ref_store,
                    Some(&ref_policy),
                    level,
                );
                assert_eq!(got, exp, "header mismatch d={d:?} r={r:?} level={level:?}");
            }
        }
    }

    // Policy feature checks across all 16 features & origins.
    let all_feats = [
        PolicyFeature::Camera,
        PolicyFeature::Microphone,
        PolicyFeature::Geolocation,
        PolicyFeature::Fullscreen,
        PolicyFeature::Payment,
        PolicyFeature::Usb,
        PolicyFeature::Midi,
        PolicyFeature::WebXr,
        PolicyFeature::ClipboardWrite,
        PolicyFeature::ChUaFullVersionList,
        PolicyFeature::ChUaArch,
        PolicyFeature::ChUaBitness,
        PolicyFeature::ChUaModel,
        PolicyFeature::ChUaPlatformVersion,
        PolicyFeature::ChUaWow64,
        PolicyFeature::ChUaFormFactors,
    ];
    for f in all_feats {
        for &target in &origins {
            assert_eq!(
                opt_policy.is_allowed(f, &doc, target),
                ref_policy.is_allowed(f, &doc, target)
            );
            assert_eq!(
                opt_policy.is_explicitly_delegated(f, &doc, target),
                ref_policy.is_explicitly_delegated(f, &doc, target)
            );
        }
    }

    // Font filter parity across every system font, mixed case, whitespace, and noise.
    let mut font_candidates: Vec<&str> = Vec::new();
    font_candidates.extend_from_slice(STANDARD_SYSTEM_FONTS);
    font_candidates.extend_from_slice(&[
        "  arial  ",
        "GEIST MONO",
        "liberation sans",
        "LIBERATION MONO",
        "LIBERATION SERIF",
        "times new roman",
        "Courier New",
        "Trebuchet MS",
        "CustomFont",
        "Liberation Sans Narrow",
        "Arial Black",
        "",
        "   ",
        "Geist2",
    ]);
    for &level in &[ShieldLevel::Off, ShieldLevel::Standard, ShieldLevel::Strict] {
        let shield = FingerprintShield::new(level, 42);
        assert_eq!(
            shield.filter_local_fonts(&font_candidates),
            baseline::filter_local_fonts(level, &font_candidates),
            "filter_local_fonts mismatch level={level:?}"
        );
    }
}

#[test]
fn permissions_policy_edge_cases_utf8_and_directive_transitions() {
    // 1. Escaped UTF-8 inside quoted string must not corrupt or panic (latent bug fix).
    let utf8_hdr = "geolocation=(self \"https://valid.example.com\" \"https://\\é\\日本.bad\")";
    let p = PermissionsPolicy::parse(utf8_hdr);
    let doc = Origin::parse("https://self.example.com").unwrap();
    let valid = Origin::parse("https://valid.example.com").unwrap();
    assert!(p.is_allowed(PolicyFeature::Geolocation, &doc, &doc));
    assert!(p.is_allowed(PolicyFeature::Geolocation, &doc, &valid));

    // 2. Unclosed quote / malformed headers must not panic.
    let bad = PermissionsPolicy::parse("camera=(\"https://unclosed, geolocation=(self)");
    assert!(bad.directive(PolicyFeature::Camera).is_none());

    // 3. Directive overwrite transitions: Custom -> All -> None -> SelfOnly -> EmptyOrigins -> Custom.
    let mut a = PermissionsPolicy::new();
    let mut origins = BTreeSet::new();
    origins.insert(valid.clone());
    a.set_directive(
        PolicyFeature::Geolocation,
        Allowlist::Origins {
            allow_self: true,
            origins: origins.clone(),
        },
    );
    assert!(matches!(
        a.directive(PolicyFeature::Geolocation),
        Some(Allowlist::Origins { allow_self: true, .. })
    ));

    a.set_directive(PolicyFeature::Geolocation, Allowlist::All);
    assert_eq!(a.directive(PolicyFeature::Geolocation), Some(&Allowlist::All));

    a.set_directive(PolicyFeature::Geolocation, Allowlist::None);
    assert_eq!(a.directive(PolicyFeature::Geolocation), Some(&Allowlist::None));

    a.set_directive(PolicyFeature::Geolocation, Allowlist::self_only());
    assert_eq!(
        a.directive(PolicyFeature::Geolocation),
        Some(&Allowlist::self_only())
    );

    let empty_origins = Allowlist::Origins {
        allow_self: false,
        origins: BTreeSet::new(),
    };
    a.set_directive(PolicyFeature::Geolocation, empty_origins.clone());
    assert_eq!(a.directive(PolicyFeature::Geolocation), Some(&empty_origins));
    assert!(!a.is_allowed(PolicyFeature::Geolocation, &doc, &doc));
    assert!(!a.is_explicitly_delegated(PolicyFeature::Geolocation, &doc, &doc));

    // Canonical PartialEq regardless of insertion order.
    let mut p1 = PermissionsPolicy::new();
    p1.set_directive(
        PolicyFeature::Payment,
        Allowlist::Origins {
            allow_self: false,
            origins: origins.clone(),
        },
    );
    p1.set_directive(
        PolicyFeature::Camera,
        Allowlist::Origins {
            allow_self: true,
            origins: origins.clone(),
        },
    );
    let mut p2 = PermissionsPolicy::new();
    p2.set_directive(
        PolicyFeature::Camera,
        Allowlist::Origins {
            allow_self: true,
            origins: origins.clone(),
        },
    );
    p2.set_directive(
        PolicyFeature::Payment,
        Allowlist::Origins {
            allow_self: false,
            origins,
        },
    );
    assert_eq!(p1, p2);

    // Ancestor chain edge cases (empty chain, single frame).
    assert!(!PermissionsPolicy::evaluate_ancestor_chain(
        PolicyFeature::Geolocation,
        &[]
    ));
    let single = [FramePolicyContext::new(doc, p)];
    assert!(PermissionsPolicy::evaluate_ancestor_chain(
        PolicyFeature::Geolocation,
        &single
    ));
}

#[test]
fn rounded_rect_fill_is_0_lsb_bit_exact_and_overflow_safe() {
    let (tw, th) = (160i32, 120i32);
    let init: Vec<u32> = (0..(tw * th) as u32)
        .map(|i| ((i.wrapping_mul(19) & 0xFF) << 24) | (i.wrapping_mul(0x0103_0507) & 0x00FF_FFFF))
        .collect();

    let clips = [
        None,
        Some([0, 0, 160, 120]),
        Some([15, 12, 60, 45]),
        Some([10, 10, 12, 90]),  // clips inside left corner
        Some([95, 10, 30, 90]),  // clips inside right corner
        Some([25, 15, 4, 4]),    // tiny interior clip
    ];

    for premul in [false, true] {
        for color in [0xFF1E_66F5u32, 0x80E6_4553, 0x0140_A02B, 0xFEFF_AA00] {
            for radius in [0, 1, 2, 3, 7, 16, 31, 45] {
                for clip in clips {
                    let mut got = init.clone();
                    let mut expected = init.clone();
                    {
                        let mut t = Target {
                            pixels: &mut got,
                            width: tw,
                            height: th,
                            scroll: 0,
                            top: 0,
                            premul,
                            clip,
                            stride: tw,
                        };
                        t.fill(10, 10, 101, 89, color, radius);
                    }
                    {
                        let mut t = Target {
                            pixels: &mut expected,
                            width: tw,
                            height: th,
                            scroll: 0,
                            top: 0,
                            premul,
                            clip,
                            stride: tw,
                        };
                        baseline::fill_rounded_ref(&mut t, 10, 10, 101, 89, color, radius);
                    }
                    assert_eq!(
                        got, expected,
                        "rounded fill mismatch premul={premul} color=0x{color:08x} r={radius} clip={clip:?}"
                    );
                }
            }
        }
    }

    // Large radius (> 5792, where i32 (r*8)^2 used to overflow) positioned so the arc
    // crosses directly through the 64x64 viewport: must not panic and must paint both inside & outside.
    // Corner center is at (x + r, y + r) = (5640, 5640); distance from (0,0) is ~7976 < 8000,
    // distance from (63,63) is ~7887 < 8000 — wait: offset to (-2320, -2320) so center is (5680, 5680):
    // at (0,0) d=8032 > 8000 (outside), at (63,63) d=7943 < 8000 (inside).
    let mut big = vec![0u32; 64 * 64];
    let mut t = Target {
        pixels: &mut big,
        width: 64,
        height: 64,
        scroll: 0,
        top: 0,
        premul: false,
        clip: None,
        stride: 64,
    };
    t.fill(-2320, -2320, 20_000, 20_000, 0xFF11_2233, 8_000);
    let lit = big.iter().filter(|&&p| p != 0).count();
    assert!(lit > 0 && lit < 64 * 64, "r=8000 arc should cross viewport, got lit={lit}");
}

#[test]
fn text_width_find_marks_data_image_and_repaint_parity() {
    let mut fonts = Fonts::new().expect("bundled fonts");

    // 1. Host::text_width exact parity against standalone `measure()` across ASCII, Unicode,
    //    short & >64-byte strings, bold/italic/mono, and invisible chars.
    let samples = [
        "",
        "a",
        "AVATAR Wave Kerning Test 1234567890",
        "This is a long line well over sixty four bytes to test the uncached width_cache bypass path accurately!",
        "Soft\u{AD}hyphen\u{200B}ZWSP\u{200C}ZWNJ\u{200D}ZWJ\u{FE0F}VS16 and UTF-8: café résumé naïve",
        "Code: fn main() { let x = 0xDEAD_BEEF; }",
    ];
    for &mono in &[false, true] {
        for &bold in &[false, true] {
            for &size in &[12, 16, 28, 120] {
                let fk = FontKey {
                    size,
                    bold,
                    italic: false,
                    mono,
                    face: 0,
                };
                for s in samples {
                    let w1 = fonts.text_width(s, fk);
                    let w2 = fonts.text_width(s, fk); // cache hit
                    let w_ref = measure(s, fk);
                    assert_eq!(w1, w_ref, "text_width miss parity failed for {s:?} {fk:?}");
                    assert_eq!(w2, w_ref, "text_width hit parity failed for {s:?} {fk:?}");
                }
            }
        }
    }

    // 2. find_marks parity across multi-line wraps, mixed ASCII/Unicode, vertical tabs,
    //    overlapping patterns ("aba" in "ababa"), and empty/missing queries.
    let html = "<body>\
        <p>Alpha beta gamma ABABA ababa café résumé</p>\
        <p>Line one ends with search</p><p>phrase across wrap and multiple   spaces.</p>\
        <p>Pathological aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab target.</p>\
    </body>";
    let page = sex_web::sex_html::render(html, 260, 400, &fonts);
    for query in [
        "",
        "   ",
        "a",
        "aba",
        "search phrase",
        "CAFÉ RÉSUMÉ",
        "across wrap",
        "aaaaaaaaab",
        "not-present-anywhere",
    ] {
        let got = find_marks(&page, &mut fonts, query);
        let exp = baseline::find_marks_ref(&page, &mut fonts, query);
        assert_eq!(got, exp, "find_marks mismatch for query={query:?}");
    }

    // 3. data_image_bytes parity across valid PNG, percent-encoded PNG, non-raster MIME rejection,
    //    MIME/content mismatch, and malformed percent escapes.
    let png_hdr = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
    let mut pct_url = String::from("data:image/png,");
    for &b in png_hdr {
        pct_url.push_str(&format!("%{:02X}", b));
    }
    let big_non_raster = format!("data:text/plain;base64,{}", "QUFB".repeat(8192));
    let urls = [
        pct_url.as_str(),
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        "data:image/png,%89PNG%0",
        "data:image/png,%ZZ",
        big_non_raster.as_str(),
        "http://not-a-data-url",
        "",
    ];
    for u in urls {
        assert_eq!(
            data_image_bytes(u),
            baseline::data_image_bytes_ref(u),
            "data_image_bytes mismatch for url prefix={:?}",
            &u[..u.len().min(32)]
        );
    }

    // 4. repaint_pictures 8-wide opacity check catches translucent pixel at every lane (0..8) & tail.
    let mut page_img = sex_web::sex_html::render("", 64, 64, &fonts);
    page_img.items.clear();
    page_img.items.push(Item::Image {
        x: 0,
        y: 0,
        w: 11,
        h: 1,
        src: "canvas:0".into(),
        alt: String::new(),
        pixelated: true,
    });
    let mut fb = vec![0u32; 64 * 64];
    for bad_idx in 0..11usize {
        let mut px = vec![0xFF11_2233u32; 11];
        px[bad_idx] = 0xFE11_2233;
        fonts.images.clear();
        fonts.images.push((
            "canvas:0".into(),
            std::rc::Rc::new(Image {
                width: 11,
                height: 1,
                pixels: px,
            }),
        ));
        assert!(
            !repaint_pictures(
                &page_img,
                &mut fonts,
                &mut fb,
                64,
                64,
                0,
                0,
                64,
                &["canvas:0".into()]
            ),
            "repaint_pictures must reject translucent pixel at lane {bad_idx}"
        );
    }
    fonts.images.clear();
    fonts.images.push((
        "canvas:0".into(),
        std::rc::Rc::new(Image {
            width: 11,
            height: 1,
            pixels: vec![0xFF11_2233u32; 11],
        }),
    ));
    assert!(repaint_pictures(
        &page_img,
        &mut fonts,
        &mut fb,
        64,
        64,
        0,
        0,
        64,
        &["canvas:0".into()]
    ));
}

// ===========================================================================
// 2. Paired Microbenchmarks (Fast in Debug, Full Workload in --release)
// ===========================================================================

#[test]
fn paired_web_core_shields_microbenchmarks() {
    let trials = if cfg!(debug_assertions) { 3 } else { 9 };
    let scale = if cfg!(debug_assertions) { 1 } else { 16 };

    struct BenchRow {
        name: &'static str,
        base_ns: f64,
        opt_ns: f64,
    }
    let mut rows = Vec::new();

    // 1. FingerprintShield::perturb_canvas_rgba (Strict, 512x256 in release, 64x32 in debug)
    {
        let (w, h) = if cfg!(debug_assertions) { (64, 32) } else { (512, 256) };
        let seed_buf: Vec<u8> = (0..(w * h * 4) as usize)
            .map(|i| if i % 4 == 3 { 255 } else { (i * 13) as u8 })
            .collect();
        let shield = FingerprintShield::new(ShieldLevel::Strict, 0xCAFE_BABE_1234_5678);
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        let mut b_out = seed_buf.clone();
        let mut o_out = seed_buf.clone();
        for _ in 0..trials {
            b_out.copy_from_slice(&seed_buf);
            let t0 = Instant::now();
            let nb = baseline::perturb_canvas_rgba(
                ShieldLevel::Strict,
                0xCAFE_BABE_1234_5678,
                "https://bench.example.com",
                w,
                h,
                &mut b_out,
            );
            b_times.push(t0.elapsed());
            black_box(nb);

            o_out.copy_from_slice(&seed_buf);
            let t1 = Instant::now();
            let no = shield.perturb_canvas_rgba("https://bench.example.com", w, h, &mut o_out);
            o_times.push(t1.elapsed());
            black_box(no);
            assert_eq!(o_out, b_out);
        }
        rows.push(BenchRow {
            name: "canvas_rgba_strict",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 2. FingerprintShield::perturb_audio_buffer (Strict)
    {
        let n = 4096 * scale;
        let seed_buf: Vec<f32> = (0..n).map(|i| ((i as f32) / n as f32) * 2.0 - 1.0).collect();
        let shield = FingerprintShield::new(ShieldLevel::Strict, 0x1122_3344_5566_7788);
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        let mut b_out = seed_buf.clone();
        let mut o_out = seed_buf.clone();
        for _ in 0..trials {
            b_out.copy_from_slice(&seed_buf);
            let t0 = Instant::now();
            let nb = baseline::perturb_audio_buffer(
                ShieldLevel::Strict,
                0x1122_3344_5566_7788,
                "https://audio.example.com",
                0,
                &mut b_out,
            );
            b_times.push(t0.elapsed());
            black_box(nb);

            o_out.copy_from_slice(&seed_buf);
            let t1 = Instant::now();
            let no = shield.perturb_audio_buffer("https://audio.example.com", 0, &mut o_out);
            o_times.push(t1.elapsed());
            black_box(no);
            assert_eq!(o_out.len(), b_out.len());
            assert_eq!(o_out[0].to_bits(), b_out[0].to_bits());
        }
        rows.push(BenchRow {
            name: "audio_buffer_strict",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 3. PermissionsPolicy::parse + evaluate storm
    {
        let iters = 200 * scale;
        let header = "camera=(), microphone=(self), geolocation=(self \"https://maps.example.com\"), \
            fullscreen=*, payment=(), usb=(), midi=(self), xr-spatial-tracking=(), \
            clipboard-write=(self), ch-ua-arch=(self \"https://cdn.example.com\")";
        let doc = Origin::parse("https://app.example.com").unwrap();
        let maps = Origin::parse("https://maps.example.com").unwrap();
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut acc_b = 0usize;
            for _ in 0..iters {
                let p = baseline::OldPermissionsPolicy::parse(black_box(header));
                acc_b += p.is_allowed(PolicyFeature::Geolocation, &doc, &maps) as usize
                    + p.is_allowed(PolicyFeature::Camera, &doc, &doc) as usize
                    + p.is_allowed(PolicyFeature::Fullscreen, &doc, &maps) as usize;
            }
            b_times.push(t0.elapsed());

            let t1 = Instant::now();
            let mut acc_o = 0usize;
            for _ in 0..iters {
                let p = PermissionsPolicy::parse(black_box(header));
                acc_o += p.is_allowed(PolicyFeature::Geolocation, &doc, &maps) as usize
                    + p.is_allowed(PolicyFeature::Camera, &doc, &doc) as usize
                    + p.is_allowed(PolicyFeature::Fullscreen, &doc, &maps) as usize;
            }
            o_times.push(t1.elapsed());
            assert_eq!(acc_o, acc_b);
        }
        rows.push(BenchRow {
            name: "permissions_policy_parse_eval",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 4. Client Hints build_request_headers (first-party + third-party + AcceptChStore)
    {
        let iters = 300 * scale;
        let hints = UserAgentHints::default();
        let doc = Origin::parse("https://news.example.com").unwrap();
        let cdn = Origin::parse("https://cdn.example.net").unwrap();
        let mut opt_store = AcceptChStore::default();
        let mut ref_store = baseline::OldAcceptChStore::new(512);
        let ch = "Sec-CH-UA-Arch, Sec-CH-UA-Bitness, Sec-CH-UA-Full-Version-List, Sec-CH-UA-Platform-Version";
        opt_store.record_accept_ch(&doc, ch);
        ref_store.record_accept_ch(&doc, ch);
        let pol_str = "ch-ua-arch=(self \"https://cdn.example.net\"), ch-ua-bitness=(self)";
        let opt_pol = PermissionsPolicy::parse(pol_str);
        let ref_pol = baseline::OldPermissionsPolicy::parse(pol_str);
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut acc_b = 0usize;
            for _ in 0..iters {
                let h1 = baseline::build_request_headers(
                    &hints,
                    &doc,
                    &doc,
                    &ref_store,
                    Some(&ref_pol),
                    ShieldLevel::Standard,
                );
                let h2 = baseline::build_request_headers(
                    &hints,
                    &doc,
                    &cdn,
                    &ref_store,
                    Some(&ref_pol),
                    ShieldLevel::Standard,
                );
                acc_b += h1.len() + h2.len();
                black_box((h1, h2));
            }
            b_times.push(t0.elapsed());

            let t1 = Instant::now();
            let mut acc_o = 0usize;
            for _ in 0..iters {
                let h1 = hints.build_request_headers_with_shield(
                    &doc,
                    &doc,
                    &opt_store,
                    Some(&opt_pol),
                    ShieldLevel::Standard,
                );
                let h2 = hints.build_request_headers_with_shield(
                    &doc,
                    &cdn,
                    &opt_store,
                    Some(&opt_pol),
                    ShieldLevel::Standard,
                );
                acc_o += h1.len() + h2.len();
                black_box((h1, h2));
            }
            o_times.push(t1.elapsed());
            assert_eq!(acc_o, acc_b);
        }
        rows.push(BenchRow {
            name: "client_hints_build_headers",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 5. filter_local_fonts (500 installed fonts)
    {
        let iters = 200 * scale;
        let mut installed: Vec<String> = (0..480)
            .map(|i| format!("DesignerCustomFontFamily-{i:04}"))
            .collect();
        for &s in STANDARD_SYSTEM_FONTS {
            installed.push(s.to_string());
        }
        let refs: Vec<&str> = installed.iter().map(String::as_str).collect();
        let shield = FingerprintShield::new(ShieldLevel::Standard, 7);
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut acc_b = 0usize;
            for _ in 0..iters {
                acc_b += baseline::filter_local_fonts(ShieldLevel::Standard, black_box(&refs)).len();
            }
            b_times.push(t0.elapsed());

            let t1 = Instant::now();
            let mut acc_o = 0usize;
            for _ in 0..iters {
                acc_o += shield.filter_local_fonts(black_box(&refs)).len();
            }
            o_times.push(t1.elapsed());
            assert_eq!(acc_o, acc_b);
        }
        rows.push(BenchRow {
            name: "filter_local_fonts_500",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 6. Target::fill rounded rectangles (radius=32, 240x160)
    {
        let iters = 20 * scale;
        let (w, h) = (256i32, 180i32);
        let mut b_px = vec![0x0022_3344u32; (w * h) as usize];
        let mut o_px = b_px.clone();
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut t = Target {
                    pixels: &mut b_px,
                    width: w,
                    height: h,
                    scroll: 0,
                    top: 0,
                    premul: false,
                    clip: None,
                    stride: w,
                };
                baseline::fill_rounded_ref(&mut t, 8, 8, 240, 160, 0xFF1E_66F5, 32);
            }
            b_times.push(t0.elapsed());

            let t1 = Instant::now();
            for _ in 0..iters {
                let mut t = Target {
                    pixels: &mut o_px,
                    width: w,
                    height: h,
                    scroll: 0,
                    top: 0,
                    premul: false,
                    clip: None,
                    stride: w,
                };
                t.fill(8, 8, 240, 160, 0xFF1E_66F5, 32);
            }
            o_times.push(t1.elapsed());
            assert_eq!(o_px, b_px);
        }
        rows.push(BenchRow {
            name: "rounded_rect_fill_r32",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 7. find_marks on large multi-line document + pathological repeating query
    {
        let lines = if cfg!(debug_assertions) { 60 } else { 600 };
        let fk = FontKey {
            size: 16,
            bold: false,
            italic: false,
            mono: false,
            face: 0,
        };
        let mut fonts = Fonts::new().expect("bundled fonts");
        let mut page = sex_web::sex_html::render("", 800, 20_000, &fonts);
        page.items.clear();
        for i in 0..lines {
            let text = if i % 25 == 0 {
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaab match target here".to_string()
            } else {
                format!("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa line {i} quick brown fox")
            };
            page.items.push(Item::Text {
                x: 12,
                baseline: 20 + i as i32 * 20,
                font: fk,
                color: 0xFF11_1111,
                text,
                underline: false,
                strike: false,
            });
        }
        let query = "aaaaaaaaaaaaaaaaaaaaaab";
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let mb = baseline::find_marks_ref(&page, &mut fonts, query);
            b_times.push(t0.elapsed());

            let t1 = Instant::now();
            let mo = find_marks(&page, &mut fonts, query);
            o_times.push(t1.elapsed());
            assert_eq!(mo, mb);
        }
        rows.push(BenchRow {
            name: "find_marks_kmp_lazy_width",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    // 8. Host::text_width (>64B lines & miss-heavy word storm vs uncached `measure`)
    {
        let iters = if cfg!(debug_assertions) { 2 } else { 15 * scale };
        let lines: Vec<String> = (0..40)
            .map(|i| {
                format!(
                    "Line {i:02}: The quick brown fox jumps over the lazy dog while measuring long paragraphs >64 bytes!"
                )
            })
            .collect();
        let fk = FontKey {
            size: 16,
            bold: false,
            italic: false,
            mono: false,
            face: 0,
        };
        let fonts = Fonts::new().expect("bundled fonts");
        let mut b_times = Vec::with_capacity(trials);
        let mut o_times = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut sum_b = 0i64;
            for _ in 0..iters {
                for l in &lines {
                    sum_b += measure(black_box(l), fk) as i64;
                }
            }
            b_times.push(t0.elapsed());

            let t1 = Instant::now();
            let mut sum_o = 0i64;
            for _ in 0..iters {
                for l in &lines {
                    sum_o += fonts.text_width(black_box(l), fk) as i64;
                }
            }
            o_times.push(t1.elapsed());
            assert_eq!(sum_o, sum_b);
        }
        rows.push(BenchRow {
            name: "text_width_long_lines",
            base_ns: median_ns(&mut b_times),
            opt_ns: median_ns(&mut o_times),
        });
    }

    println!("\n=== sex-web Core + Shields Paired Microbenchmarks ===");
    println!(
        "{:<30} {:>12} {:>12} {:>10}",
        "Benchmark", "Baseline", "Optimized", "Speedup"
    );
    for r in &rows {
        let speedup = r.base_ns / r.opt_ns.max(1.0);
        println!(
            "{:<30} {:>10.1}us {:>10.1}us {:>9.2}x",
            r.name,
            r.base_ns / 1_000.0,
            r.opt_ns / 1_000.0,
            speedup
        );
    }
}
