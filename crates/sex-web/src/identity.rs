// SPDX-License-Identifier: GPL-3.0-only
//! Single-source-of-truth browser identity and BSD-style Linux compatibility profiles
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Eliminates HTTP ↔ JS ↔ Client-Hints contradictions by deriving every identity surface
//! (`User-Agent`, `navigator.appVersion`, `navigator.platform`, `navigator.oscpu`,
//! `navigator.vendor`, `navigator.productSub`, `Sec-CH-UA*`, `navigator.userAgentData`,
//! `Accept-Language`, and `Accept`) from a single [`IdentityProfile`].
//!
//! Policy rules (see `docs/moonshots/browser-hyperion/LINUX_COMPAT_IDENTITY_SPEC.md`):
//! - **OS masking only on non-Chromium engines:** [`IdentityProfile::LinuxWebKit`] and
//!   [`IdentityProfile::LinuxFirefox`] emit `X11; Linux x86_64` and **never** emit
//!   `Sec-CH-UA*` headers or `navigator.userAgentData`.
//! - **Coherent reduced Chromium identity:** [`IdentityProfile::LinuxCompat`] emits
//!   reduced `Chrome/<MAJOR>.0.0.0`, `platform = "Linux"`, `arch = "x86"`, `bitness = "64"`,
//!   `platformVersion = ""`, `wow64 = false`, `formFactors = ["Desktop"]`, and deterministic
//!   Chromium GREASE rotation — zero `SexOS`, `Kaleidoscope`, or `arm` leakage.
//! - **Honest capabilities:** [`HONEST_ACCEPT_ENCODING`] advertises only `gzip, deflate`
//!   until Brotli/Zstd decoders exist in `sex-fetch`.
//! - **Explicit opt-out:** [`IdentityProfile::NativeSexos`] and per-origin
//!   [`IdentityOverrides`] let users expose native SexOS identity on any origin
//!   (and default seed keeps `sexos.org` and loopback origins native).
//! - **Real-web-first:** StreamTube stays strictly opt-in; no video site is hijacked.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::client_hints_shields::{
    AcceptChStore, Origin, PermissionsPolicy, ShieldLevel, UserAgentHints,
};

// ===========================================================================
// 1. Single Maintenance Point for Version Constants
// ===========================================================================

/// Target Chromium major version for [`IdentityProfile::LinuxCompat`].
/// Keep synchronized with `sex_fetch::USER_AGENT` (enforced by unit test).
pub const CHROME_MAJOR: u32 = 159;

/// Full Chromium version exposed only in high-entropy `Sec-CH-UA-Full-Version-List`.
pub const CHROME_FULL: &str = "159.0.8154.112";

/// Reduced Chromium-compatible Linux x86_64 `User-Agent`.
pub const CHROME_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36";

/// Matching `navigator.appVersion` for [`IdentityProfile::LinuxCompat`].
pub const CHROME_APP_VERSION: &str =
    "5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36";

/// Target WebKit engine version token for [`IdentityProfile::LinuxWebKit`].
pub const WEBKIT_ENGINE_VER: &str = "605.1.15";

/// Target Safari compatibility version token for [`IdentityProfile::LinuxWebKit`].
pub const SAFARI_COMPAT_VER: &str = "26.0";

/// Engine-honest WebKit/Safari Linux x86_64 `User-Agent`.
pub const WEBKIT_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15";

/// Matching `navigator.appVersion` for [`IdentityProfile::LinuxWebKit`].
pub const WEBKIT_APP_VERSION: &str =
    "5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15";

/// Target Firefox major version for [`IdentityProfile::LinuxFirefox`].
pub const FIREFOX_MAJOR: u32 = 162;

/// Current Firefox ESR major version tracked alongside [`FIREFOX_MAJOR`].
pub const FIREFOX_ESR_MAJOR: u32 = 153;

/// Firefox/Gecko-compatible Linux x86_64 `User-Agent`.
pub const FIREFOX_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0";

/// Matching `navigator.appVersion` for [`IdentityProfile::LinuxFirefox`].
pub const FIREFOX_APP_VERSION: &str = "5.0 (X11)";

/// Native SexOS platform version string.
pub const SEXOS_PLATFORM_VER: &str = "1.0.0";

/// Honest native SexOS `User-Agent` (explicit opt-out / `sexos.org` default).
pub const NATIVE_SEXOS_USER_AGENT: &str = "Mozilla/5.0 (X11; SexOS x86_64) Kaleidoscope/1.0";

/// Matching `navigator.appVersion` for [`IdentityProfile::NativeSexos`].
pub const NATIVE_SEXOS_APP_VERSION: &str = "5.0 (X11; SexOS x86_64)";

/// Honest `Accept-Encoding` header matching decoders implemented in `sex-fetch`.
pub const HONEST_ACCEPT_ENCODING: &str = "gzip, deflate";

// ===========================================================================
// 2. Engine Kind & Fetch Metadata Types
// ===========================================================================

/// Rendering engine backend used to interpret [`IdentityProfile::LinuxCompat`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EngineKind {
    /// SexOS native `sex-html` + `sex-js` engine (`apps/web`, `apps/kaleidoscope`).
    #[default]
    RustHtmlJs,
    /// WebKit port (`ports/webkit`, `apps/prism`), which should default to [`IdentityProfile::LinuxWebKit`].
    WebKitPort,
}

/// Request destination used for `Accept` and `Sec-Fetch-Dest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FetchDest {
    Document,
    Iframe,
    Script,
    Style,
    Image,
    Font,
    Media,
    Empty,
}

impl FetchDest {
    /// W3C Fetch Metadata `Sec-Fetch-Dest` token.
    pub const fn as_header_value(self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Iframe => "iframe",
            Self::Script => "script",
            Self::Style => "style",
            Self::Image => "image",
            Self::Font => "font",
            Self::Media => "video",
            Self::Empty => "empty",
        }
    }
}

/// Request mode used for `Sec-Fetch-Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FetchMode {
    Navigate,
    Cors,
    NoCors,
    SameOrigin,
}

impl FetchMode {
    /// W3C Fetch Metadata `Sec-Fetch-Mode` token.
    pub const fn as_header_value(self) -> &'static str {
        match self {
            Self::Navigate => "navigate",
            Self::Cors => "cors",
            Self::NoCors => "no-cors",
            Self::SameOrigin => "same-origin",
        }
    }
}

/// Compute `Sec-Fetch-Site` from the initiating document origin and target origin.
///
/// Uses `sex_fetch::same_site` (Mozilla PSL) with schemeful same-site semantics.
pub fn sec_fetch_site(doc_origin: Option<&Origin>, req_origin: &Origin) -> &'static str {
    let Some(doc) = doc_origin else {
        return "none";
    };
    if doc.same_origin(req_origin) {
        return "same-origin";
    }
    if doc.scheme == req_origin.scheme && sex_fetch::same_site(&doc.host, &req_origin.host) {
        return "same-site";
    }
    "cross-site"
}

// ===========================================================================
// 3. IdentityProfile (Single Source of Truth)
// ===========================================================================

/// Coherent browser identity profile governing HTTP headers, Client Hints, and DOM `navigator`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IdentityProfile {
    /// Default for `sex-html`/`sex-js`: reduced Linux x86_64 Chromium-compatible identity
    /// with coherent `Sec-CH-UA*` and `navigator.userAgentData`.
    #[default]
    LinuxCompat,
    /// Engine-honest Linux x86_64 WebKit/Safari identity (`Sec-CH-UA*` strictly omitted).
    LinuxWebKit,
    /// Optional Linux x86_64 Firefox/Gecko identity (`Sec-CH-UA*` strictly omitted, sets `oscpu`).
    LinuxFirefox,
    /// Explicit opt-out honest SexOS identity (`Sec-CH-UA*` strictly omitted).
    NativeSexos,
}

impl IdentityProfile {
    /// Canonical persisted config / TSV mode identifier.
    pub const fn mode_key(self) -> &'static str {
        match self {
            Self::LinuxCompat => "linux-compat",
            Self::LinuxWebKit => "linux-webkit",
            Self::LinuxFirefox => "linux-firefox",
            Self::NativeSexos => "native-sexos",
        }
    }

    /// Parse a persisted mode string (case-insensitive, trimmed).
    ///
    /// Accepts canonical hyphenated names (`linux-compat`, `linux-webkit`, `linux-firefox`,
    /// `native-sexos`) and their underscore equivalents.
    pub fn parse_mode(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "linux-compat" | "linux_compat" => Some(Self::LinuxCompat),
            "linux-webkit" | "linux_webkit" => Some(Self::LinuxWebKit),
            "linux-firefox" | "linux_firefox" => Some(Self::LinuxFirefox),
            "native-sexos" | "native_sexos" => Some(Self::NativeSexos),
            _ => None,
        }
    }

    /// Map [`IdentityProfile::LinuxCompat`] to the engine-appropriate profile so the
    /// WebKit port never advertises Chromium tokens or `Sec-CH-UA*`.
    pub const fn resolve_for_engine(self, engine: EngineKind) -> Self {
        match (self, engine) {
            (Self::LinuxCompat, EngineKind::WebKitPort) => Self::LinuxWebKit,
            _ => self,
        }
    }

    /// Resolve the effective profile for `origin` using `overrides`, falling back to `mode`.
    ///
    /// `origin` may be a full URL (`https://DOCS.Example.com:443/path`), an origin
    /// (`https://example.com`), or a bare hostname (`docs.example.com`).
    pub fn for_origin(mode: Self, origin: &str, overrides: &IdentityOverrides) -> Self {
        overrides.lookup(origin).unwrap_or(mode)
    }

    /// Resolve the effective profile for a parsed [`Origin`] and [`EngineKind`].
    pub fn for_parsed_origin(
        mode: Self,
        origin: &Origin,
        overrides: &IdentityOverrides,
        engine: EngineKind,
    ) -> Self {
        overrides
            .lookup_origin(origin)
            .unwrap_or(mode)
            .resolve_for_engine(engine)
    }

    /// HTTP `User-Agent` and `navigator.userAgent` (guaranteed byte-exact match).
    pub const fn user_agent(self) -> &'static str {
        match self {
            Self::LinuxCompat => CHROME_USER_AGENT,
            Self::LinuxWebKit => WEBKIT_USER_AGENT,
            Self::LinuxFirefox => FIREFOX_USER_AGENT,
            Self::NativeSexos => NATIVE_SEXOS_USER_AGENT,
        }
    }

    /// `navigator.appVersion` coherent with [`Self::user_agent`].
    pub const fn app_version(self) -> &'static str {
        match self {
            Self::LinuxCompat => CHROME_APP_VERSION,
            Self::LinuxWebKit => WEBKIT_APP_VERSION,
            Self::LinuxFirefox => FIREFOX_APP_VERSION,
            Self::NativeSexos => NATIVE_SEXOS_APP_VERSION,
        }
    }

    /// `navigator.platform` (`"Linux x86_64"` for all `Linux*` profiles, `"SexOS x86_64"` for native).
    pub const fn navigator_platform(self) -> &'static str {
        match self {
            Self::LinuxCompat | Self::LinuxWebKit | Self::LinuxFirefox => "Linux x86_64",
            Self::NativeSexos => "SexOS x86_64",
        }
    }

    /// `navigator.oscpu` — defined (`Some("Linux x86_64")`) **only** for [`Self::LinuxFirefox`].
    pub const fn navigator_oscpu(self) -> Option<&'static str> {
        match self {
            Self::LinuxFirefox => Some("Linux x86_64"),
            Self::LinuxCompat | Self::LinuxWebKit | Self::NativeSexos => None,
        }
    }

    /// `navigator.vendor` matching the claimed engine family.
    pub const fn navigator_vendor(self) -> &'static str {
        match self {
            Self::LinuxCompat => "Google Inc.",
            Self::LinuxWebKit => "Apple Computer, Inc.",
            Self::LinuxFirefox => "",
            Self::NativeSexos => "SexOS",
        }
    }

    /// `navigator.productSub` matching the claimed engine family.
    pub const fn product_sub(self) -> &'static str {
        match self {
            Self::LinuxFirefox => "20100101",
            Self::LinuxCompat | Self::LinuxWebKit | Self::NativeSexos => "20030107",
        }
    }

    /// Whether this profile implements UA Client Hints (`Sec-CH-UA*` and `navigator.userAgentData`).
    pub const fn supports_client_hints(self) -> bool {
        matches!(self, Self::LinuxCompat)
    }

    /// Construct the coherent [`UserAgentHints`] for this profile.
    ///
    /// Returns `None` for non-Chromium profiles (`LinuxWebKit`, `LinuxFirefox`, `NativeSexos`)
    /// so fake UA-CH headers are never emitted.
    pub fn user_agent_hints(self) -> Option<UserAgentHints> {
        if !self.supports_client_hints() {
            return None;
        }
        Some(UserAgentHints::linux_compat_defaults())
    }

    /// Low-entropy `Sec-CH-UA*` headers for this profile.
    ///
    /// Guaranteed **EMPTY** for [`Self::LinuxWebKit`], [`Self::LinuxFirefox`], and
    /// [`Self::NativeSexos`]. For [`Self::LinuxCompat`], emits the coherent reduced
    /// Linux x86 64-bit low-entropy set (`Sec-CH-UA`, `Sec-CH-UA-Mobile`, `Sec-CH-UA-Platform`).
    pub fn sec_ch_ua_headers(self) -> Vec<(String, String)> {
        let Some(hints) = self.user_agent_hints() else {
            return Vec::new();
        };
        hints.low_entropy_headers()
    }

    /// Full privacy-gated `Sec-CH-UA*` headers for a request from `document_origin` to
    /// `request_origin`, respecting HTTPS-only `Accept-CH`, `Permissions-Policy` delegation,
    /// and [`ShieldLevel`].
    ///
    /// Guaranteed **EMPTY** for non-Chromium profiles.
    pub fn sec_ch_ua_request_headers(
        self,
        document_origin: &Origin,
        request_origin: &Origin,
        accept_ch: &AcceptChStore,
        document_policy: Option<&PermissionsPolicy>,
        shield_level: ShieldLevel,
    ) -> Vec<(String, String)> {
        let Some(hints) = self.user_agent_hints() else {
            return Vec::new();
        };
        hints.build_request_headers_with_shield(
            document_origin,
            request_origin,
            accept_ch,
            document_policy,
            shield_level,
        )
    }

    /// Derive `navigator.languages` from a BCP 47 tag (e.g. `"en-US"` -> `["en-US", "en"]`).
    pub fn navigator_languages(self, bcp47_lang: &str) -> Vec<String> {
        let tag = normalize_bcp47_tag(bcp47_lang);
        let mut langs = vec![tag.clone()];
        if let Some((base, _)) = tag.split_once('-') {
            if !base.is_empty() && !base.eq_ignore_ascii_case(&tag) {
                langs.push(base.to_ascii_lowercase());
            }
        }
        langs
    }

    /// Derive `Accept-Language` synchronized with [`Self::navigator_languages`].
    pub fn accept_language(self, bcp47_lang: &str) -> String {
        let langs = self.navigator_languages(bcp47_lang);
        if langs.len() == 1 {
            return langs[0].clone();
        }
        let q = match self {
            Self::LinuxFirefox => "0.5",
            Self::LinuxCompat | Self::LinuxWebKit | Self::NativeSexos => "0.9",
        };
        format!("{},{};q={}", langs[0], langs[1], q)
    }

    /// `Accept` header value appropriate for `dest`.
    pub const fn accept_for_dest(self, dest: FetchDest) -> &'static str {
        match (self, dest) {
            (Self::LinuxCompat, FetchDest::Document | FetchDest::Iframe) => {
                "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8"
            }
            (Self::LinuxCompat, FetchDest::Image) => {
                "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"
            }
            (Self::LinuxWebKit | Self::LinuxFirefox, FetchDest::Document | FetchDest::Iframe) => {
                "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
            }
            (Self::NativeSexos, FetchDest::Document | FetchDest::Iframe) => {
                "text/html,application/xhtml+xml,text/plain,*/*;q=0.8"
            }
            (_, FetchDest::Style) => "text/css,*/*;q=0.1",
            (_, FetchDest::Image) => "image/webp,image/png,image/*,*/*;q=0.8",
            _ => "*/*",
        }
    }

    /// Build the complete coherent HTTP request header list for a navigation or subresource.
    #[allow(clippy::too_many_arguments)]
    pub fn request_headers(
        self,
        doc_origin: Option<&Origin>,
        req_origin: &Origin,
        dest: FetchDest,
        nav_mode: FetchMode,
        user_activated: bool,
        bcp47_lang: &str,
        send_gpc: bool,
        accept_ch: &AcceptChStore,
        document_policy: Option<&PermissionsPolicy>,
        shield_level: ShieldLevel,
    ) -> Vec<(String, String)> {
        let mut headers = Vec::with_capacity(14);
        headers.push(("User-Agent".to_string(), self.user_agent().to_string()));
        headers.push((
            "Accept".to_string(),
            self.accept_for_dest(dest).to_string(),
        ));
        headers.push((
            "Accept-Language".to_string(),
            self.accept_language(bcp47_lang),
        ));

        let ch_doc = doc_origin.unwrap_or(req_origin);
        headers.extend(self.sec_ch_ua_request_headers(
            ch_doc,
            req_origin,
            accept_ch,
            document_policy,
            shield_level,
        ));

        if req_origin.is_trustworthy() {
            headers.push((
                "Sec-Fetch-Site".to_string(),
                sec_fetch_site(doc_origin, req_origin).to_string(),
            ));
            headers.push((
                "Sec-Fetch-Mode".to_string(),
                nav_mode.as_header_value().to_string(),
            ));
            headers.push((
                "Sec-Fetch-Dest".to_string(),
                dest.as_header_value().to_string(),
            ));
            if user_activated && nav_mode == FetchMode::Navigate {
                headers.push(("Sec-Fetch-User".to_string(), "?1".to_string()));
            }
        }
        if send_gpc {
            headers.push(("Sec-GPC".to_string(), "1".to_string()));
        }
        headers
    }

    /// Serialize a self-contained JS bootstrap snippet injected before any page script runs,
    /// keeping `navigator.*` byte-exact with HTTP headers.
    pub fn navigator_bootstrap_js(self, bcp47_lang: &str, send_gpc: bool) -> String {
        let langs = self.navigator_languages(bcp47_lang);
        let primary_lang = langs.first().map(|s| s.as_str()).unwrap_or("en-US");
        let langs_json = format!(
            "[{}]",
            langs
                .iter()
                .map(|l| js_quote(l))
                .collect::<Vec<_>>()
                .join(",")
        );
        let oscpu_js = match self.navigator_oscpu() {
            Some(v) => format!("def('oscpu',{});", js_quote(v)),
            None => "try{delete n.oscpu;}catch(_){}".to_string(),
        };
        let uad_js = match self.user_agent_hints() {
            Some(hints) => {
                let brands = format_brands_js(&hints.brand_list());
                let full_brands = format_brands_js(&hints.full_version_brand_list());
                let ff_json = format!(
                    "[{}]",
                    hints
                        .form_factors
                        .iter()
                        .map(|f| js_quote(f))
                        .collect::<Vec<_>>()
                        .join(",")
                );
                format!(
                    "var _b={brands},_fb={full_brands},_p={plat},_pv={pv},_ar={ar},_bi={bi},_m={mo},_w={wow},_ff={ff};\
                     var _uad={{brands:_b,mobile:false,platform:_p,\
                     toJSON:function(){{return{{brands:_b,mobile:false,platform:_p}};}},\
                     getHighEntropyValues:function(keys){{var o={{brands:_b,mobile:false,platform:_p}};\
                     if(Array.isArray(keys))for(var i=0;i<keys.length;i++){{var k=keys[i];\
                     if(k==='architecture')o.architecture=_ar;\
                     else if(k==='bitness')o.bitness=_bi;\
                     else if(k==='model')o.model=_m;\
                     else if(k==='platformVersion')o.platformVersion=_pv;\
                     else if(k==='fullVersionList')o.fullVersionList=_fb;\
                     else if(k==='uaFullVersion')o.uaFullVersion={full_ver};\
                     else if(k==='wow64')o.wow64=_w;\
                     else if(k==='formFactors')o.formFactors=_ff.slice();}}\
                     return Promise.resolve(o);}}}};\
                     def('userAgentData',_uad);",
                    brands = brands,
                    full_brands = full_brands,
                    plat = js_quote(&hints.platform),
                    pv = js_quote(&hints.platform_version),
                    ar = js_quote(&hints.arch),
                    bi = js_quote(&hints.bitness),
                    mo = js_quote(&hints.model),
                    wow = if hints.wow64 { "true" } else { "false" },
                    ff = ff_json,
                    full_ver = js_quote(&hints.full_version),
                )
            }
            None => "try{delete n.userAgentData;}catch(_){}".to_string(),
        };

        format!(
            "(function(){{var n=globalThis.navigator;if(!n)return;\
             function def(k,v){{try{{Object.defineProperty(n,k,{{value:v,configurable:true,enumerable:true,writable:false}});}}catch(_){{}}}}\
             def('userAgent',{ua});\
             def('appVersion',{av});\
             def('platform',{plat});\
             def('vendor',{vendor});\
             def('productSub',{psub});\
             def('language',{lang});\
             def('languages',Object.freeze({langs}));\
             def('globalPrivacyControl',{gpc});\
             {oscpu}{uad}\
             }})();",
            ua = js_quote(self.user_agent()),
            av = js_quote(self.app_version()),
            plat = js_quote(self.navigator_platform()),
            vendor = js_quote(self.navigator_vendor()),
            psub = js_quote(self.product_sub()),
            lang = js_quote(primary_lang),
            langs = langs_json,
            gpc = if send_gpc { "true" } else { "false" },
            oscpu = oscpu_js,
            uad = uad_js,
        )
    }
}

fn normalize_bcp47_tag(raw: &str) -> String {
    let trimmed = raw.trim().replace('_', "-");
    if trimmed.is_empty() {
        return "en-US".to_string();
    }
    let mut parts = Vec::new();
    for (i, part) in trimmed.split('-').enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            parts.push(part.to_ascii_lowercase());
        } else if part.len() == 2 && part.bytes().all(|b| b.is_ascii_alphabetic()) {
            parts.push(part.to_ascii_uppercase());
        } else {
            parts.push(part.to_string());
        }
    }
    if parts.is_empty() {
        "en-US".to_string()
    } else {
        parts.join("-")
    }
}

fn js_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_brands_js(brands: &[crate::client_hints_shields::BrandVersion]) -> String {
    let items: Vec<String> = brands
        .iter()
        .map(|b| {
            format!(
                "{{brand:{},version:{}}}",
                js_quote(&b.brand),
                js_quote(&b.version)
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

// ===========================================================================
// 4. Per-Origin Identity Override Table (`Web/identity-overrides.tsv`)
// ===========================================================================

/// Per-origin / per-domain [`IdentityProfile`] override table backed by TSV.
///
/// Format: `<origin-or-host>\t<mode>\n`
/// - Full origin keys (e.g. `https://docs.example.com:8443`) match exact `(scheme, host, port)`.
/// - Bare host keys (e.g. `sexos.org`) match the host and all dot-boundary subdomains.
/// - Wildcard keys (e.g. `*.example.com`) match dot-boundary subdomains only.
/// - Longest/most-specific match wins: exact origin > exact host > parent domain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdentityOverrides {
    /// Canonical origin string (`scheme://host[:port]`) -> profile.
    origins: BTreeMap<String, IdentityProfile>,
    /// Lowercase host (without leading/trailing dot) -> profile (matches host + subdomains).
    hosts: BTreeMap<String, IdentityProfile>,
    /// Lowercase suffix from `*.domain` -> profile (matches strict subdomains only).
    wildcards: BTreeMap<String, IdentityProfile>,
}

/// Maximum total bytes processed by [`IdentityOverrides::parse_tsv`].
pub const MAX_OVERRIDE_TSV_BYTES: usize = 256 * 1024;
/// Maximum byte length allowed for a single line in [`IdentityOverrides::parse_tsv`].
pub const MAX_OVERRIDE_LINE_BYTES: usize = 1024;
/// Maximum number of override rules accepted by [`IdentityOverrides::parse_tsv`].
pub const MAX_OVERRIDE_RULES: usize = 1024;

impl IdentityOverrides {
    /// Create an empty override table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Default seed keeping SexOS-native sites and loopback hosts honest.
    ///
    /// Does **not** add YouTube or any video site — StreamTube remains strictly opt-in.
    pub fn default_seed() -> Self {
        let mut table = Self::new();
        for host in ["sexos.org", "localhost", "127.0.0.1", "[::1]"] {
            let _ = table.set_rule(host, IdentityProfile::NativeSexos);
        }
        table
    }

    /// Parse a `Web/identity-overrides.tsv` file, enforcing byte/line/rule bounds and safely
    /// skipping blanks, comments, and invalid lines.
    pub fn parse_tsv(tsv: &str) -> Self {
        let mut table = Self::new();
        let bounded = if tsv.len() > MAX_OVERRIDE_TSV_BYTES {
            let mut end = MAX_OVERRIDE_TSV_BYTES;
            while end > 0 && !tsv.is_char_boundary(end) {
                end -= 1;
            }
            let slice = &tsv[..end];
            if tsv.as_bytes().get(end) == Some(&b'\n') {
                slice
            } else {
                // Drop truncated final line at the byte cap.
                slice.rfind('\n').map_or("", |i| &slice[..i])
            }
        } else {
            tsv
        };
        for raw_line in bounded.lines() {
            if table.len() >= MAX_OVERRIDE_RULES {
                break;
            }
            if raw_line.len() > MAX_OVERRIDE_LINE_BYTES {
                continue;
            }
            let line = raw_line.trim_end_matches('\r').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((raw_target, raw_mode)) = line.split_once('\t') else {
                continue;
            };
            // Reject extra tab-separated columns so malformed rows fail closed.
            if raw_mode.contains('\t') {
                continue;
            }
            let Some(profile) = IdentityProfile::parse_mode(raw_mode) else {
                continue;
            };
            let _ = table.set_rule(raw_target, profile);
        }
        table
    }

    /// Insert or replace an override rule for an origin, host, or `*.domain` wildcard.
    ///
    /// Returns `false` if `raw_target` is empty or malformed.
    pub fn set_rule(&mut self, raw_target: &str, profile: IdentityProfile) -> bool {
        let target = raw_target.trim();
        if target.is_empty()
            || target
                .bytes()
                .any(|b| b <= b' ' || b == 0x7f || b == b'\\')
        {
            return false;
        }

        if target.contains("://") {
            let Some(origin) = Origin::parse(target) else {
                return false;
            };
            let Some(host) = normalize_host_pattern(&origin.host) else {
                return false;
            };
            if !is_valid_host_key(&host) {
                return false;
            }
            let norm_origin = Origin {
                scheme: origin.scheme,
                host,
                port: origin.port,
            };
            self.origins.insert(norm_origin.serialize(), profile);
            return true;
        }

        if let Some(rest) = target.strip_prefix("*.") {
            let Some(host) = normalize_host_pattern(rest) else {
                return false;
            };
            if !is_valid_host_key(&host) || is_ip_literal(&host) {
                return false;
            }
            self.wildcards.insert(host, profile);
            return true;
        }

        let Some(host) = normalize_host_pattern(target) else {
            return false;
        };
        if !is_valid_host_key(&host) {
            return false;
        }
        self.hosts.insert(host, profile);
        true
    }

    /// Look up the most-specific override matching `raw_origin` (full URL, origin, or bare host).
    pub fn lookup(&self, raw_origin: &str) -> Option<IdentityProfile> {
        let trimmed = raw_origin.trim();
        if trimmed.is_empty()
            || trimmed
                .bytes()
                .any(|b| b <= b' ' || b == 0x7f || b == b'\\')
        {
            return None;
        }
        if trimmed.contains("://") {
            let origin = Origin::parse(trimmed)?;
            return self.lookup_origin(&origin);
        }
        // Only allow clean host[:port] without path/query/fragment.
        if trimmed.contains('/') || trimmed.contains('?') || trimmed.contains('#') {
            return None;
        }
        let host_part = strip_port_if_host(trimmed)?;
        let host = normalize_host_pattern(host_part)?;
        if !is_valid_host_key(&host) {
            return None;
        }
        self.lookup_host(&host)
    }

    /// Look up the most-specific override matching a parsed [`Origin`].
    pub fn lookup_origin(&self, origin: &Origin) -> Option<IdentityProfile> {
        let norm_host = normalize_host_pattern(&origin.host)?;
        let norm_origin = Origin {
            scheme: origin.scheme.to_ascii_lowercase(),
            host: norm_host.clone(),
            port: origin.port,
        };
        if let Some(&profile) = self.origins.get(&norm_origin.serialize()) {
            return Some(profile);
        }
        self.lookup_host(&norm_host)
    }

    fn lookup_host(&self, host: &str) -> Option<IdentityProfile> {
        // Exact host rule beats all parent/wildcard rules.
        if let Some(&profile) = self.hosts.get(host) {
            return Some(profile);
        }
        // Never walk numeric labels of IPv4 / IPv6 literals as DNS parent domains.
        if is_ip_literal(host) {
            return None;
        }
        // Walk dot-boundary parents from most-specific subdomain upward.
        let mut cursor = host;
        while let Some(dot) = cursor.find('.') {
            let parent = &cursor[dot + 1..];
            if parent.is_empty() {
                break;
            }
            if let Some(&profile) = self.wildcards.get(parent) {
                return Some(profile);
            }
            if let Some(&profile) = self.hosts.get(parent) {
                return Some(profile);
            }
            cursor = parent;
        }
        None
    }

    /// Number of rules stored across exact origins, hosts, and wildcards.
    pub fn len(&self) -> usize {
        self.origins.len() + self.hosts.len() + self.wildcards.len()
    }

    /// Returns `true` when no override rules are stored.
    pub fn is_empty(&self) -> bool {
        self.origins.is_empty() && self.hosts.is_empty() && self.wildcards.is_empty()
    }

    /// Serialize rules deterministically back into TSV format.
    pub fn to_tsv(&self) -> String {
        let mut out = String::new();
        for (k, v) in &self.origins {
            out.push_str(k);
            out.push('\t');
            out.push_str(v.mode_key());
            out.push('\n');
        }
        for (k, v) in &self.hosts {
            out.push_str(k);
            out.push('\t');
            out.push_str(v.mode_key());
            out.push('\n');
        }
        for (k, v) in &self.wildcards {
            out.push_str("*.");
            out.push_str(k);
            out.push('\t');
            out.push_str(v.mode_key());
            out.push('\n');
        }
        out
    }
}

fn normalize_host_pattern(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('.') {
        return None;
    }
    // Permit at most one trailing DNS root dot; reject leading dots and `..`.
    let without_root = trimmed.strip_suffix('.').unwrap_or(trimmed);
    if without_root.is_empty() || without_root.ends_with('.') || without_root.contains("..") {
        return None;
    }
    Some(without_root.to_ascii_lowercase())
}

fn strip_port_if_host(raw: &str) -> Option<&str> {
    if raw.starts_with('[') {
        let close = raw.find(']')?;
        let host = &raw[..=close];
        let tail = &raw[close + 1..];
        if tail.is_empty() {
            return Some(host);
        }
        let port_str = tail.strip_prefix(':')?;
        let _ = port_str.parse::<u16>().ok().filter(|&p| p > 0)?;
        return Some(host);
    }
    match raw.rfind(':') {
        Some(idx) => {
            let port_str = &raw[idx + 1..];
            let _ = port_str.parse::<u16>().ok().filter(|&p| p > 0)?;
            Some(&raw[..idx])
        }
        None => Some(raw),
    }
}

fn is_ip_literal(host: &str) -> bool {
    host.starts_with('[')
        || (host.split('.').count() == 4
            && host
                .split('.')
                .all(|oct| !oct.is_empty() && oct.len() <= 3 && oct.parse::<u8>().is_ok()))
        || host.bytes().all(|b| b.is_ascii_digit() || b == b'.')
}

fn is_valid_host_key(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    if host.starts_with('[') {
        return host.len() > 2
            && host.ends_with(']')
            && host[1..host.len() - 1]
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.');
    }
    if host.contains("..") {
        return false;
    }
    host.split('.').all(|label| {
        !label.is_empty()
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    })
}

// ===========================================================================
// 5. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client_hints_shields::ClientHint;

    fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn version_constants_and_sex_fetch_default_stay_synchronized() {
        assert!(CHROME_USER_AGENT.contains(&format!("Chrome/{CHROME_MAJOR}.0.0.0")));
        assert!(CHROME_FULL.starts_with(&format!("{CHROME_MAJOR}.")));
        assert!(FIREFOX_USER_AGENT.contains(&format!("rv:{FIREFOX_MAJOR}.0")));
        assert!(FIREFOX_USER_AGENT.contains(&format!("Firefox/{FIREFOX_MAJOR}.0")));
        assert!(WEBKIT_USER_AGENT.contains(&format!("AppleWebKit/{WEBKIT_ENGINE_VER}")));
        assert!(WEBKIT_USER_AGENT.contains(&format!("Version/{SAFARI_COMPAT_VER}")));
        assert!(WEBKIT_USER_AGENT.contains(&format!("Safari/{WEBKIT_ENGINE_VER}")));
        assert_eq!(CHROME_USER_AGENT, sex_fetch::USER_AGENT);
        assert_eq!(HONEST_ACCEPT_ENCODING, "gzip, deflate");
    }

    #[test]
    fn every_linux_profile_is_internally_coherent_without_sexos_or_arm_leakage() {
        let profiles = [
            IdentityProfile::LinuxCompat,
            IdentityProfile::LinuxWebKit,
            IdentityProfile::LinuxFirefox,
        ];
        for p in profiles {
            let ua = p.user_agent();
            let av = p.app_version();
            let plat = p.navigator_platform();
            let vendor = p.navigator_vendor();
            let ch = p.sec_ch_ua_headers();
            let js = p.navigator_bootstrap_js("en-US", true);

            assert!(ua.contains("X11; Linux x86_64"), "{p:?} ua={ua}");
            assert_eq!(plat, "Linux x86_64", "{p:?}");
            assert!(
                !ua.contains("SexOS")
                    && !ua.contains("Kaleidoscope")
                    && !ua.to_ascii_lowercase().contains("arm"),
                "{p:?} leaked native/arm in UA: {ua}"
            );
            assert!(
                !av.contains("SexOS") && !av.contains("Kaleidoscope"),
                "{p:?} leaked native in appVersion: {av}"
            );
            assert!(!vendor.contains("SexOS"), "{p:?} leaked SexOS in vendor");
            assert!(
                !js.contains("SexOS") && !js.contains("Kaleidoscope"),
                "{p:?} leaked SexOS/Kaleidoscope in JS: {js}"
            );
            assert!(js.contains(&js_quote(ua)), "{p:?} JS UA drift");
            assert!(js.contains(&js_quote(plat)), "{p:?} JS platform drift");

            for (k, v) in &ch {
                let vl = v.to_ascii_lowercase();
                assert!(!vl.contains("sexos"), "{p:?} leaked sexos in {k}: {v}");
                assert!(!vl.contains("kaleidoscope"), "{p:?} leaked brand in {k}: {v}");
                assert!(!vl.contains("\"arm\""), "{p:?} leaked arm in {k}: {v}");
            }
        }
    }

    #[test]
    fn non_chromium_profiles_never_emit_client_hints_or_user_agent_data() {
        let origin = Origin::parse("https://browserleaks.com").unwrap();
        let mut store = AcceptChStore::default();
        assert!(store.record_accept_ch(
            &origin,
            "Sec-CH-UA-Arch, Sec-CH-UA-Bitness, Sec-CH-UA-Full-Version-List, Sec-CH-UA-WoW64, Sec-CH-UA-Form-Factors"
        ));

        for p in [
            IdentityProfile::LinuxWebKit,
            IdentityProfile::LinuxFirefox,
            IdentityProfile::NativeSexos,
        ] {
            assert!(!p.supports_client_hints());
            assert!(p.user_agent_hints().is_none());
            assert!(p.sec_ch_ua_headers().is_empty());
            assert!(p
                .sec_ch_ua_request_headers(&origin, &origin, &store, None, ShieldLevel::Off)
                .is_empty());
            let req_headers = p.request_headers(
                None,
                &origin,
                FetchDest::Document,
                FetchMode::Navigate,
                true,
                "en-US",
                true,
                &store,
                None,
                ShieldLevel::Off,
            );
            assert!(
                !req_headers
                    .iter()
                    .any(|(k, _)| k.to_ascii_lowercase().starts_with("sec-ch-ua")),
                "{p:?} emitted Sec-CH-UA header: {req_headers:?}"
            );
            let js = p.navigator_bootstrap_js("en-US", true);
            assert!(
                !js.contains("def('userAgentData',undefined)")
                    && js.contains("delete n.userAgentData"),
                "{p:?} must delete userAgentData instead of defining undefined: {js}"
            );
            if p != IdentityProfile::LinuxFirefox {
                assert!(
                    !js.contains("def('oscpu',undefined)") && js.contains("delete n.oscpu"),
                    "{p:?} must delete oscpu instead of defining undefined: {js}"
                );
            }
        }
        // LinuxCompat must also delete oscpu rather than defining undefined.
        let compat_js = IdentityProfile::LinuxCompat.navigator_bootstrap_js("en-US", true);
        assert!(
            !compat_js.contains("def('oscpu',undefined)") && compat_js.contains("delete n.oscpu"),
            "LinuxCompat must delete oscpu: {compat_js}"
        );
        // LinuxFirefox must define oscpu.
        let ff_js = IdentityProfile::LinuxFirefox.navigator_bootstrap_js("en-US", true);
        assert!(ff_js.contains("def('oscpu',\"Linux x86_64\")"));
    }

    #[test]
    fn insecure_remote_http_omits_client_hints_and_fetch_metadata_while_trustworthy_emits() {
        let mut store = AcceptChStore::default();
        let remote_http = Origin::parse("http://insecure.example.com").unwrap();
        let remote_https = Origin::parse("https://secure.example.com").unwrap();
        let localhost = Origin::parse("http://localhost:3000").unwrap();
        let loopback4 = Origin::parse("http://127.0.0.1:8080").unwrap();
        let loopback6 = Origin::parse("http://[::1]:8080").unwrap();
        let sub_local = Origin::parse("http://dev.localhost:5173").unwrap();

        assert!(!remote_http.is_trustworthy());
        assert!(remote_https.is_trustworthy());
        assert!(localhost.is_trustworthy());
        assert!(loopback4.is_trustworthy());
        assert!(loopback6.is_trustworthy());
        assert!(sub_local.is_trustworthy());

        assert!(store.record_accept_ch(&remote_https, "Sec-CH-UA-Arch"));

        let plain = IdentityProfile::LinuxCompat.request_headers(
            None,
            &remote_http,
            FetchDest::Document,
            FetchMode::Navigate,
            true,
            "en-US",
            true,
            &store,
            None,
            ShieldLevel::Standard,
        );
        assert!(
            !plain
                .iter()
                .any(|(k, _)| {
                    let kl = k.to_ascii_lowercase();
                    kl.starts_with("sec-ch-ua") || kl.starts_with("sec-fetch-")
                }),
            "plain remote http:// leaked Sec-CH-UA* or Sec-Fetch-*: {plain:?}"
        );
        assert!(find_header(&plain, "User-Agent").is_some());
        assert_eq!(find_header(&plain, "Sec-GPC"), Some("1"));

        for origin in [&localhost, &loopback4, &loopback6, &sub_local] {
            let hdrs = IdentityProfile::LinuxCompat.request_headers(
                None,
                origin,
                FetchDest::Document,
                FetchMode::Navigate,
                true,
                "en-US",
                true,
                &store,
                None,
                ShieldLevel::Standard,
            );
            assert!(find_header(&hdrs, "Sec-CH-UA").is_some(), "{origin:?}");
            assert!(find_header(&hdrs, "Sec-Fetch-Site").is_some(), "{origin:?}");
            assert!(find_header(&hdrs, "Sec-CH-UA-Arch").is_none(), "{origin:?}");
        }

        let sec = IdentityProfile::LinuxCompat.request_headers(
            None,
            &remote_https,
            FetchDest::Document,
            FetchMode::Navigate,
            true,
            "en-US",
            true,
            &store,
            None,
            ShieldLevel::Standard,
        );
        assert!(find_header(&sec, "Sec-CH-UA").is_some());
        assert_eq!(find_header(&sec, "Sec-CH-UA-Arch"), Some("\"x86\""));
        assert_eq!(find_header(&sec, "Sec-Fetch-Site"), Some("none"));
        assert_eq!(find_header(&sec, "Sec-Fetch-User"), Some("?1"));
    }

    #[test]
    fn overrides_reject_backslash_ipv6_garbage_leading_dots_ipv4_parent_walk_and_oversize_tsv() {
        // Backslash authority bypass rejected in Origin::parse and IdentityOverrides.
        assert!(Origin::parse("https://evil.com\\@sexos.org").is_none());
        assert!(Origin::parse("https://sexos.org:0/").is_none());
        assert!(Origin::parse("https://.sexos.org/").is_none());
        assert!(Origin::parse("https://sexos.org../").is_none());
        assert_eq!(
            Origin::parse("https://sexos.org./").unwrap(),
            Origin::parse("https://sexos.org/").unwrap()
        );

        let seed = IdentityOverrides::default_seed();
        assert_eq!(seed.lookup("https://evil.com\\@sexos.org"), None);
        assert_eq!(seed.lookup("[::1]evil.com"), None);
        assert_eq!(seed.lookup("example.com:99999"), None);
        assert_eq!(seed.lookup("example.com:0"), None);
        assert_eq!(seed.lookup(".sexos.org"), None);
        assert_eq!(seed.lookup("...sexos.org..."), None);
        assert_eq!(seed.lookup("[::1]:8080"), Some(IdentityProfile::NativeSexos));

        // Leading dots and wildcards over IPs rejected; IPv4 parent labels never walk.
        let mut t = IdentityOverrides::new();
        assert!(!t.set_rule(".youtube.com", IdentityProfile::NativeSexos));
        assert!(!t.set_rule("...sexos.org...", IdentityProfile::NativeSexos));
        assert!(!t.set_rule("https://evil.com\\@sexos.org", IdentityProfile::NativeSexos));
        assert!(!t.set_rule("*.1", IdentityProfile::NativeSexos));
        assert!(!t.set_rule("*.127.0.0.1", IdentityProfile::NativeSexos));
        assert!(t.set_rule("1", IdentityProfile::NativeSexos));
        assert_eq!(t.lookup("127.0.0.1"), None);
        assert_eq!(t.lookup("192.168.1.1"), None);
        assert_eq!(t.lookup("http://127.0.0.1:8080/"), None);

        // Oversized single line skipped; rule count capped at MAX_OVERRIDE_RULES.
        let long_line = format!("https://a.example/{}\tlinux-webkit\n", "x".repeat(MAX_OVERRIDE_LINE_BYTES + 32));
        let mut many = String::new();
        many.push_str(&long_line);
        for i in 0..(MAX_OVERRIDE_RULES + 50) {
            many.push_str(&format!("h{i}.example\tlinux-webkit\n"));
        }
        let parsed = IdentityOverrides::parse_tsv(&many);
        assert_eq!(parsed.len(), MAX_OVERRIDE_RULES);
        assert_eq!(parsed.lookup("https://a.example/"), None);

        // Byte cap stops scanning past MAX_OVERRIDE_TSV_BYTES.
        let mut huge = String::with_capacity(MAX_OVERRIDE_TSV_BYTES + 2048);
        let pad = "# ".to_string() + &"a".repeat(200) + "\n";
        while huge.len() <= MAX_OVERRIDE_TSV_BYTES {
            huge.push_str(&pad);
        }
        huge.push_str("tail.example\tlinux-firefox\n");
        let capped = IdentityOverrides::parse_tsv(&huge);
        assert_eq!(capped.len(), 0);
    }

    #[test]
    fn oscpu_is_firefox_only_and_linux_compat_has_coherent_x86_64_hints() {
        assert_eq!(
            IdentityProfile::LinuxFirefox.navigator_oscpu(),
            Some("Linux x86_64")
        );
        assert_eq!(IdentityProfile::LinuxCompat.navigator_oscpu(), None);
        assert_eq!(IdentityProfile::LinuxWebKit.navigator_oscpu(), None);
        assert_eq!(IdentityProfile::NativeSexos.navigator_oscpu(), None);

        assert_eq!(IdentityProfile::LinuxCompat.navigator_vendor(), "Google Inc.");
        assert_eq!(
            IdentityProfile::LinuxWebKit.navigator_vendor(),
            "Apple Computer, Inc."
        );
        assert_eq!(IdentityProfile::LinuxFirefox.navigator_vendor(), "");
        assert_eq!(IdentityProfile::NativeSexos.navigator_vendor(), "SexOS");
        assert_eq!(IdentityProfile::NativeSexos.navigator_platform(), "SexOS x86_64");

        assert_eq!(
            IdentityProfile::LinuxCompat.resolve_for_engine(EngineKind::WebKitPort),
            IdentityProfile::LinuxWebKit
        );
        assert_eq!(
            IdentityProfile::LinuxCompat.resolve_for_engine(EngineKind::RustHtmlJs),
            IdentityProfile::LinuxCompat
        );

        let hints = IdentityProfile::LinuxCompat.user_agent_hints().unwrap();
        assert_eq!(hints.platform, "Linux");
        assert_eq!(hints.platform_version, "");
        assert_eq!(hints.arch, "x86");
        assert_eq!(hints.bitness, "64");
        assert!(!hints.wow64);
        assert_eq!(hints.form_factors, vec!["Desktop".to_string()]);
        assert_eq!(hints.major_version, CHROME_MAJOR);
        assert_eq!(hints.full_version, CHROME_FULL);
        assert_eq!(hints.brand, "Google Chrome");
        assert_eq!(hints.engine_brand, "Chromium");

        let low = IdentityProfile::LinuxCompat.sec_ch_ua_headers();
        assert_eq!(low.len(), 3);
        assert_eq!(find_header(&low, "Sec-CH-UA-Mobile"), Some("?0"));
        assert_eq!(find_header(&low, "Sec-CH-UA-Platform"), Some("\"Linux\""));
        assert!(find_header(&low, "Sec-CH-UA")
            .unwrap()
            .contains(&format!("\"Google Chrome\";v=\"{CHROME_MAJOR}\"")));
        assert!(find_header(&low, "Sec-CH-UA")
            .unwrap()
            .contains(&format!("\"Chromium\";v=\"{CHROME_MAJOR}\"")));
        assert_eq!(
            hints.format_hint_value(ClientHint::SecChUaWow64),
            "?0"
        );
        assert_eq!(
            hints.format_hint_value(ClientHint::SecChUaFormFactors),
            "\"Desktop\""
        );
    }

    #[test]
    fn parse_mode_and_origin_overrides_handle_subdomains_case_folding_and_invalid_lines() {
        assert_eq!(
            IdentityProfile::parse_mode("  Linux-WebKit "),
            Some(IdentityProfile::LinuxWebKit)
        );
        assert_eq!(
            IdentityProfile::parse_mode("LINUX_FIREFOX"),
            Some(IdentityProfile::LinuxFirefox)
        );
        assert_eq!(
            IdentityProfile::parse_mode("native-sexos"),
            Some(IdentityProfile::NativeSexos)
        );
        assert_eq!(
            IdentityProfile::parse_mode("linux-compat"),
            Some(IdentityProfile::LinuxCompat)
        );
        assert_eq!(IdentityProfile::parse_mode("invalid-mode"), None);
        assert_eq!(IdentityProfile::parse_mode(""), None);

        let tsv = "\
# comment line\r\n
\n
SexOS.ORG.\tnative-sexos\r\n
DOCS.SexOS.org\tLinux-WebKit\n
https://DOCS.sexos.org:8443\tlinux-firefox\n
*.video.example\tlinux-webkit\n
bad line no tab\n
example.com\tunknown-mode\n
not valid host\tnative-sexos\n
extra.example.com\tlinux-compat\textra-col\n
bad..host.example\tlinux-compat\n
http://\tlinux-compat\n
";
        let overrides = IdentityOverrides::parse_tsv(tsv);
        assert_eq!(overrides.len(), 4);

        let default = IdentityProfile::LinuxCompat;
        // Exact host match (case-insensitive + trailing dot folded).
        assert_eq!(
            IdentityProfile::for_origin(default, "HTTPS://SEXOS.ORG./about", &overrides),
            IdentityProfile::NativeSexos
        );
        // Subdomain inherits parent host rule.
        assert_eq!(
            IdentityProfile::for_origin(default, "https://api.sexos.org/v1", &overrides),
            IdentityProfile::NativeSexos
        );
        // Dot-boundary guard: must NOT match lookalike suffix.
        assert_eq!(
            IdentityProfile::for_origin(default, "https://notsexos.org/", &overrides),
            default
        );
        // More-specific host rule overrides parent rule.
        assert_eq!(
            IdentityProfile::for_origin(default, "https://docs.sexos.org/guide", &overrides),
            IdentityProfile::LinuxWebKit
        );
        // Exact origin (scheme + host + port) overrides host rule.
        assert_eq!(
            IdentityProfile::for_origin(default, "https://docs.sexos.org:8443/x", &overrides),
            IdentityProfile::LinuxFirefox
        );
        assert_eq!(
            IdentityProfile::for_origin(default, "http://docs.sexos.org:8443/x", &overrides),
            IdentityProfile::LinuxWebKit
        );
        // Wildcard matches strict subdomains only, not apex.
        assert_eq!(
            IdentityProfile::for_origin(default, "https://sub.video.example/watch", &overrides),
            IdentityProfile::LinuxWebKit
        );
        assert_eq!(
            IdentityProfile::for_origin(default, "https://video.example/", &overrides),
            default
        );
        // Unlisted / malformed input safely falls back to default.
        assert_eq!(
            IdentityProfile::for_origin(default, "https://example.org/", &overrides),
            default
        );
        assert_eq!(
            IdentityProfile::for_origin(default, "bad host/path", &overrides),
            default
        );

        // Round-trip serialization preserves rules cleanly.
        let roundtrip = IdentityOverrides::parse_tsv(&overrides.to_tsv());
        assert_eq!(overrides, roundtrip);
    }

    #[test]
    fn default_seed_keeps_sexos_native_and_never_hijacks_youtube() {
        let seed = IdentityOverrides::default_seed();
        assert_eq!(
            IdentityProfile::for_origin(IdentityProfile::LinuxCompat, "https://sexos.org", &seed),
            IdentityProfile::NativeSexos
        );
        assert_eq!(
            IdentityProfile::for_origin(IdentityProfile::LinuxCompat, "http://127.0.0.1:8080", &seed),
            IdentityProfile::NativeSexos
        );
        assert_eq!(
            IdentityProfile::for_origin(IdentityProfile::LinuxCompat, "http://localhost:3000", &seed),
            IdentityProfile::NativeSexos
        );
        assert_eq!(
            IdentityProfile::for_origin(
                IdentityProfile::LinuxCompat,
                "https://www.youtube.com/watch?v=abc",
                &seed
            ),
            IdentityProfile::LinuxCompat
        );
    }

    #[test]
    fn sec_fetch_site_and_accept_language_stay_coherent() {
        let a = Origin::parse("https://app.example.co.uk").unwrap();
        let b = Origin::parse("https://cdn.example.co.uk").unwrap();
        let b_http = Origin::parse("http://cdn.example.co.uk").unwrap();
        let c = Origin::parse("https://thirdparty.net").unwrap();

        assert_eq!(sec_fetch_site(None, &a), "none");
        assert_eq!(sec_fetch_site(Some(&a), &a), "same-origin");
        assert_eq!(sec_fetch_site(Some(&a), &b), "same-site");
        assert_eq!(sec_fetch_site(Some(&a), &b_http), "cross-site");
        assert_eq!(sec_fetch_site(Some(&a), &c), "cross-site");

        assert_eq!(
            IdentityProfile::LinuxCompat.accept_language("en_us"),
            "en-US,en;q=0.9"
        );
        assert_eq!(
            IdentityProfile::LinuxFirefox.accept_language("en-US"),
            "en-US,en;q=0.5"
        );
        assert_eq!(
            IdentityProfile::LinuxCompat.navigator_languages("en-US"),
            vec!["en-US".to_string(), "en".to_string()]
        );
    }
}
