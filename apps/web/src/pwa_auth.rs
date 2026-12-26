// SPDX-License-Identifier: GPL-3.0-only
//! Progressive Web Apps (Service Workers + Web App Manifests), WebAuthn Passkeys,
//! Autofill, OAuth 2.0 / PKCE / FedCM, and HTTP 401/407 Credentials Hub.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use serde_json::json;
use sex_fetch::Url;
use sex_js::sw_runtime::{SwCacheEntry, SwResponse, SwWorker};
use sex_web::autofill_passkey::{
    AutofillCandidate, AutofillController, FormFieldDescriptor, FormFieldKind, PasswordCredential,
};
use sex_web::oauth_auth_flow::{
    base64url_encode_no_pad, sha256, CredentialKind, CredentialMediation, CredentialVault,
    FedCmBroker, FedCmRequest, IdentityProviderConfig, OAuthCallback, OAuthFlowManager,
};
use sex_web::pwa_manifest::{
    evaluate_installability_with_registry, InstallabilityReport, WebAppManifest,
};
use sex_web::service_worker::{CachedResponse, FetchStrategy, ServiceWorkerEngine};
use sex_web::sex_html::{self, dom::{Dom, NodeId}};
use sex_web::webauthn::{
    base64url_encode, AuthenticatorSelectionCriteria, CoseAlgorithm, PasskeyVault,
    PublicKeyCredentialCreationOptions, PublicKeyCredentialParameters,
    PublicKeyCredentialRequestOptions, PublicKeyCredentialRpEntity, PublicKeyCredentialUserEntity,
    ResidentKeyRequirement, UserVerificationRequirement,
};

pub struct PwaAuthHub {
    pub sw: ServiceWorkerEngine,
    pub manifests: BTreeMap<String, WebAppManifest>,
    pub autofill: AutofillController,
    pub passkeys: PasskeyVault,
    pub oauth: OAuthFlowManager,
    pub fedcm: FedCmBroker,
    pub creds: CredentialVault,
    /// `(origin_or_host, realm) -> "Basic <b64>"` cached for HTTP 401/407 retries.
    pub http_auth_headers: BTreeMap<(String, String), String>,
    pub active_sw_scripts: BTreeMap<String, String>,
    pub sw_pending_loads: Vec<(String, String)>,
    pub sw_workers: BTreeMap<String, SwWorker>,
    next_id: u64,
}

pub enum SwFetchAction {
    Immediate(SwResponse),
    SubFetch {
        scope: String,
        req_id: u64,
        ask: sex_js::FetchAsk,
    },
    Pass,
}

impl PwaAuthHub {
    pub fn new() -> Self {
        Self {
            sw: ServiceWorkerEngine::new(),
            manifests: BTreeMap::new(),
            autofill: AutofillController::new(),
            passkeys: PasskeyVault::default(),
            oauth: OAuthFlowManager::new(),
            fedcm: FedCmBroker::new(),
            creds: CredentialVault::new(),
            http_auth_headers: BTreeMap::new(),
            active_sw_scripts: BTreeMap::new(),
            sw_pending_loads: Vec::new(),
            sw_workers: BTreeMap::new(),
            next_id: 1,
        }
    }

    pub fn sw_op(&mut self, page_url: &str, args: &[&str]) -> Option<String> {
        let cmd = *args.first()?;
        let scope_raw = *args.get(1).unwrap_or(&"");
        let resolved_scope = sex_html::url::resolve(page_url, scope_raw)
            .unwrap_or_else(|| String::from(page_url));
        match cmd {
            "register" => {
                let script_raw = *args.get(2).unwrap_or(&"");
                let script_url = sex_html::url::resolve(page_url, script_raw)
                    .unwrap_or_else(|| String::from(script_raw));
                let cache_name = format!("sw-cache-{}", Url::parse(page_url).map(|u| u.origin()).unwrap_or_default());
                let res = self.sw.register(
                    &resolved_scope,
                    &script_url,
                    cache_name,
                    FetchStrategy::NetworkFirst,
                );
                if res.is_ok() {
                    self.active_sw_scripts
                        .insert(resolved_scope.clone(), script_url.clone());
                    self.sw_pending_loads.retain(|(s, _)| s != &resolved_scope);
                    self.sw_pending_loads
                        .push((resolved_scope.clone(), script_url.clone()));
                    sex_pdx::serial_record!(
                        "[web.sw.register] scope={} script={}",
                        resolved_scope,
                        script_url
                    );
                    Some(String::from("ok"))
                } else {
                    Some(String::new())
                }
            }
            "unregister" => {
                self.active_sw_scripts.remove(&resolved_scope);
                self.sw_workers.remove(&resolved_scope);
                self.sw_pending_loads.retain(|(s, _)| s != &resolved_scope);
                let _ = self.sw.registry.unregister(&resolved_scope);
                Some(String::from("1"))
            }
            "get" => {
                if let Some(script) = self.active_sw_scripts.get(&resolved_scope) {
                    return Some(script.clone());
                }
                if let Some(reg) = self.sw.registry.match_scope(&resolved_scope) {
                    return Some(reg.script_url.clone());
                }
                Some(String::new())
            }
            "post" => {
                let payload = *args.get(2).unwrap_or(&"");
                sex_pdx::serial_record!(
                    "[web.sw.message] scope={} bytes={}",
                    resolved_scope,
                    payload.len()
                );
                Some(String::from("1"))
            }
            _ => Some(String::new()),
        }
    }

    pub fn sw_take_pending_loads(&mut self) -> Vec<(String, String)> {
        core::mem::take(&mut self.sw_pending_loads)
    }

    /// Instantiates a background [`SwWorker`] realm for `scope`, runs `install` & `activate`,
    /// synchronizes cache entries, and returns any outbound `fetch()` requests queued during lifecycle.
    pub fn sw_install_script(
        &mut self,
        scope: &str,
        script_url: &str,
        source: &str,
    ) -> Vec<sex_js::FetchAsk> {
        let mut worker = match SwWorker::new(scope, script_url, source, sex_pdx::get_ticks) {
            Ok(w) => w,
            Err(why) => {
                sex_pdx::serial_record!("[web.sw.error] scope={} init={:?}", scope, why);
                return Vec::new();
            }
        };
        if let Some(reg) = self.sw.registry.match_scope(scope) {
            let bucket_name = reg.cache_name.clone();
            if let Some(bucket) = self.sw.caches.get(&bucket_name) {
                for key in bucket.keys() {
                    if let Some(entry) = bucket.match_request(key) {
                        worker.seed_cache(
                            &bucket_name,
                            SwCacheEntry {
                                url: entry.url.clone(),
                                status: entry.status,
                                content_type: entry.content_type.clone(),
                                body: entry.body.clone(),
                            },
                        );
                    }
                }
            }
        }
        let installed = worker.dispatch_lifecycle("install").unwrap_or(false);
        let activated = if installed {
            worker.dispatch_lifecycle("activate").unwrap_or(false)
        } else {
            false
        };
        self.sw_sync_dirty_puts(&mut worker);
        let asks = worker.take_fetches();
        sex_pdx::serial_record!(
            "[web.sw.ready] scope={} installed={} activated={} has_fetch={} fetches={}",
            scope,
            installed as u8,
            activated as u8,
            worker.has_fetch_listener() as u8,
            asks.len()
        );
        self.sw_workers.insert(String::from(scope), worker);
        asks
    }

    fn sw_sync_dirty_puts(&mut self, worker: &mut SwWorker) {
        let now = sex_pdx::get_ticks();
        for (bucket, entry) in worker.drain_cache_puts() {
            self.sw.caches.put(
                &bucket,
                &entry.url,
                CachedResponse::new(
                    &entry.url,
                    entry.status,
                    &entry.content_type,
                    entry.body,
                    now,
                ),
            );
        }
    }

    /// Dispatches a `FetchEvent` inside the controlling `sw.js` realm when it registered a
    /// `'fetch'` handler. Returns `Immediate` when `respondWith(...)` finished synchronously,
    /// `SubFetch` when `sw.js` issued an outbound `fetch(...)`, or `Pass` otherwise.
    pub fn sw_dispatch_js_fetch(
        &mut self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
    ) -> SwFetchAction {
        let Some((scope, bucket_name)) = self
            .sw
            .registry
            .match_scope(url)
            .map(|r| (r.scope.clone(), r.cache_name.clone()))
        else {
            return SwFetchAction::Pass;
        };
        let has_listener = self
            .sw_workers
            .get(&scope)
            .is_some_and(SwWorker::has_fetch_listener);
        if !has_listener {
            return SwFetchAction::Pass;
        }
        let cached_snapshot: Vec<SwCacheEntry> = self
            .sw
            .caches
            .get(&bucket_name)
            .map(|b| {
                b.keys()
                    .into_iter()
                    .filter_map(|k| b.match_request(k))
                    .map(|e| SwCacheEntry {
                        url: e.url.clone(),
                        status: e.status,
                        content_type: e.content_type.clone(),
                        body: e.body.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut worker = match self.sw_workers.remove(&scope) {
            Some(w) => w,
            None => return SwFetchAction::Pass,
        };
        for entry in cached_snapshot {
            worker.seed_cache(&bucket_name, entry);
        }
        let hdr_pairs: Vec<(String, String)> = headers
            .iter()
            .map(|(k, v)| (String::from(*k), String::from(*v)))
            .collect();
        let action = match worker.begin_fetch(method, url, &hdr_pairs) {
            Ok(Some(req_id)) => {
                if let Some(Ok(resp)) = worker.take_fetch_reply(req_id) {
                    SwFetchAction::Immediate(resp)
                } else if let Some(ask) = worker.take_fetches().into_iter().next() {
                    SwFetchAction::SubFetch { scope: scope.clone(), req_id, ask }
                } else {
                    SwFetchAction::Pass
                }
            }
            _ => SwFetchAction::Pass,
        };
        self.sw_sync_dirty_puts(&mut worker);
        self.sw_workers.insert(scope, worker);
        action
    }

    /// Feeds the completion/failure of an outbound `fetch()` from `sw.js` back into `SwWorker`
    /// and collects any `FetchEvent.respondWith(...)` outcome for the waiting page request.
    pub fn sw_finish_js_subfetch(
        &mut self,
        scope: &str,
        ask_id: u32,
        req_id: Option<u64>,
        status: u16,
        final_url: &str,
        headers: &str,
        body: Vec<u8>,
    ) -> Option<SwResponse> {
        let mut worker = self.sw_workers.remove(scope)?;
        let _ = worker.supply_fetch(ask_id, status, final_url, headers, body);
        let out = req_id.and_then(|id| match worker.take_fetch_reply(id) {
            Some(Ok(resp)) => Some(resp),
            _ => None,
        });
        self.sw_sync_dirty_puts(&mut worker);
        self.sw_workers.insert(String::from(scope), worker);
        out
    }

    /// Applies the registration's [`FetchStrategy`] BEFORE hitting the network:
    /// - `NetworkFirst`: returns `None` while online so the network ALWAYS runs first!
    /// - `CacheFirst` / `StaleWhileRevalidate`: returns cached hit immediately (and sets
    ///   `needs_revalidate = true` for `StaleWhileRevalidate`).
    pub fn sw_route_cache_hit(&mut self, url: &str) -> Option<(CachedResponse, bool)> {
        let (strategy, bucket) = {
            let reg = self.sw.registry.match_scope(url)?;
            let (s, b) = reg.resolve_route(url);
            (s, String::from(b))
        };
        match strategy {
            FetchStrategy::CacheFirst => {
                let hit = self.sw.caches.match_in(&bucket, url).cloned()?;
                self.sw.stats.cache_hits += 1;
                Some((hit, false))
            }
            FetchStrategy::StaleWhileRevalidate => {
                let hit = self.sw.caches.match_in(&bucket, url).cloned()?;
                self.sw.stats.stale_serves += 1;
                Some((hit, true))
            }
            FetchStrategy::NetworkFirst => {
                if self.sw.offline {
                    let hit = self.sw.caches.match_in(&bucket, url).cloned()?;
                    self.sw.stats.cache_hits += 1;
                    Some((hit, false))
                } else {
                    None
                }
            }
        }
    }

    /// Fallback cache lookup executed ONLY after a `NetworkFirst` network fetch failed.
    pub fn sw_fallback_cached(&mut self, url: &str) -> Option<CachedResponse> {
        let (strategy, bucket) = {
            let reg = self.sw.registry.match_scope(url)?;
            let (s, b) = reg.resolve_route(url);
            (s, String::from(b))
        };
        if strategy != FetchStrategy::NetworkFirst {
            return None;
        }
        let hit = self.sw.caches.match_in(&bucket, url).cloned()?;
        self.sw.stats.cache_hits += 1;
        Some(hit)
    }

    pub fn sw_cache_response(&mut self, url: &str, status: u16, content_type: &str, body: &[u8]) {
        if status != 200 {
            return;
        }
        let Some(bucket) = self
            .sw
            .registry
            .match_scope(url)
            .map(|r| String::from(r.resolve_route(url).1))
        else {
            return;
        };
        let now = sex_pdx::get_ticks();
        self.sw.caches.put(
            &bucket,
            url,
            CachedResponse::new(url, status, content_type, body.to_vec(), now),
        );
        if let Some(worker) = self.sw_workers.values_mut().find(|w| url.starts_with(&w.scope) || self.sw.registry.match_scope(url).is_some_and(|r| r.scope == w.scope)) {
            worker.seed_cache(
                &bucket,
                SwCacheEntry {
                    url: String::from(url),
                    status,
                    content_type: String::from(content_type),
                    body: body.to_vec(),
                },
            );
        }
    }

    pub fn register_manifest(
        &mut self,
        page_url: &str,
        manifest_url: &str,
        json_text: &str,
    ) -> Option<InstallabilityReport> {
        let manifest = WebAppManifest::parse(json_text).ok()?;
        let origin = Url::parse(page_url).map(|u| u.origin()).unwrap_or_default();
        let report = evaluate_installability_with_registry(
            &manifest,
            manifest_url,
            page_url,
            &self.sw.registry,
        );
        sex_pdx::serial_record!(
            "[web.pwa.manifest] origin={} installable={} name={}",
            origin,
            report.installable as u8,
            manifest.short_name.as_deref().or(manifest.name.as_deref()).unwrap_or("")
        );
        self.manifests.insert(origin, manifest);
        Some(report)
    }

    pub fn credentials_op(&mut self, page_url: &str, args: &[&str]) -> Option<String> {
        let cmd = *args.first()?;
        let opts_json = *args.get(1).unwrap_or(&"{}");
        let origin = Url::parse(page_url)
            .map(|u| u.origin())
            .unwrap_or_else(|_| String::from("https://localhost"));
        let now_ms = sex_pdx::get_ticks();
        let parsed: serde_json::Value = serde_json::from_str(opts_json).unwrap_or_default();

        match cmd {
            "create" => {
                if let Some(pk) = parsed.get("publicKey") {
                    let rp_id = pk
                        .get("rp")
                        .and_then(|r| r.get("id"))
                        .and_then(|s| s.as_str())
                        .map(String::from);
                    let rp_name = pk
                        .get("rp")
                        .and_then(|r| r.get("name"))
                        .and_then(|s| s.as_str())
                        .unwrap_or("Kaleidoscope RP")
                        .to_string();
                    let user_name = pk
                        .get("user")
                        .and_then(|u| u.get("name"))
                        .and_then(|s| s.as_str())
                        .unwrap_or("user")
                        .to_string();
                    let user_display = pk
                        .get("user")
                        .and_then(|u| u.get("displayName"))
                        .and_then(|s| s.as_str())
                        .unwrap_or(&user_name)
                        .to_string();
                    let mut challenge = vec![0xA5u8; 32];
                    if let Some(ch_arr) = pk.get("challenge").and_then(|v| v.as_array()) {
                        let bytes: Vec<u8> = ch_arr
                            .iter()
                            .filter_map(|n| n.as_u64().map(|v| v as u8))
                            .collect();
                        if bytes.len() >= 16 {
                            challenge = bytes;
                        }
                    }
                    let id_num = self.next_id;
                    self.next_id += 1;
                    let cred_id = sha256(format!("{origin}:{id_num}:{user_name}").as_bytes()).to_vec();
                    // Minimal valid COSE EC2 P-256 public key map CBOR (map of 5 pairs)
                    let cose_cbor = vec![
                        0xA5, 0x01, 0x02, 0x03, 0x26, 0x20, 0x01, 0x21, 0x41, 0x01, 0x22, 0x41,
                        0x02,
                    ];
                    let opts = PublicKeyCredentialCreationOptions {
                        rp: PublicKeyCredentialRpEntity {
                            id: rp_id,
                            name: rp_name,
                        },
                        user: PublicKeyCredentialUserEntity {
                            id: user_name.as_bytes().to_vec(),
                            name: user_name.clone(),
                            display_name: user_display,
                        },
                        challenge,
                        pub_key_cred_params: alloc::vec![PublicKeyCredentialParameters {
                            alg: CoseAlgorithm::Es256,
                        }],
                        timeout_ms: None,
                        exclude_credentials: Vec::new(),
                        authenticator_selection: AuthenticatorSelectionCriteria {
                            resident_key: ResidentKeyRequirement::Preferred,
                            user_verification: UserVerificationRequirement::Preferred,
                        },
                    };
                    if let Ok((client_data, auth_data)) = self.passkeys.register(
                        &origin,
                        &opts,
                        cred_id.clone(),
                        cose_cbor,
                        [0x53; 16],
                        true,
                        now_ms,
                    ) {
                        let id_b64 = base64url_encode(&cred_id);
                        let raw_client = client_data.to_json();
                        let auth_bytes = auth_data.encode().unwrap_or_default();
                        return Some(
                            json!({
                                "id": id_b64,
                                "type": "public-key",
                                "rawId": id_b64,
                                "response": {
                                    "clientDataJSON": base64url_encode_no_pad(raw_client.as_bytes()),
                                    "attestationObject": base64url_encode_no_pad(&auth_bytes)
                                }
                            })
                            .to_string(),
                        );
                    }
                }
                if let Some(pw) = parsed.get("password") {
                    let id = pw
                        .get("id")
                        .and_then(|s| s.as_str())
                        .unwrap_or("user")
                        .to_string();
                    let secret = pw
                        .get("password")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string();
                    let _ = self.creds.store(
                        &origin,
                        id.clone(),
                        CredentialKind::Password {
                            username: id.clone(),
                            password: secret.clone(),
                        },
                        now_ms,
                    );
                    let _ = self.autofill.add_password(PasswordCredential {
                        id: id.clone(),
                        origin: origin.clone(),
                        username: id.clone(),
                        password: secret,
                        display_name: String::new(),
                        totp_code: None,
                        last_used_ms: now_ms,
                        use_count: 0,
                        pinned: false,
                    });
                    return Some(json!({ "id": id, "type": "password" }).to_string());
                }
                Some(String::new())
            }
            "get" => {
                if let Some(pk) = parsed.get("publicKey") {
                    let rp_id = pk
                        .get("rpId")
                        .and_then(|s| s.as_str())
                        .map(String::from);
                    let opts = PublicKeyCredentialRequestOptions {
                        rp_id,
                        challenge: vec![0x5Au8; 32],
                        timeout_ms: None,
                        allow_credentials: Vec::new(),
                        user_verification: UserVerificationRequirement::Preferred,
                    };
                    if let Ok((cred_id, client_data, auth_data)) =
                        self.passkeys.authenticate(&origin, &opts, None, true, now_ms)
                    {
                        let id_b64 = base64url_encode(&cred_id);
                        let client_json = client_data.to_json();
                        let auth_bytes = auth_data.encode().unwrap_or_default();
                        return Some(
                            json!({
                                "id": id_b64,
                                "type": "public-key",
                                "rawId": id_b64,
                                "response": {
                                    "clientDataJSON": base64url_encode_no_pad(client_json.as_bytes()),
                                    "authenticatorData": base64url_encode_no_pad(&auth_bytes),
                                    "signature": base64url_encode_no_pad(&sha256(&auth_bytes))
                                }
                            })
                            .to_string(),
                        );
                    }
                }
                if let Some(identity) = parsed.get("identity") {
                    if let Some(p) = identity
                        .get("providers")
                        .and_then(|v| v.as_array())
                        .and_then(|a| a.first())
                    {
                        let config_url = p.get("configURL").and_then(|v| v.as_str()).unwrap_or("");
                        let client_id = p.get("clientId").and_then(|v| v.as_str()).unwrap_or("");
                        if let Some(idp_origin) = Url::parse(config_url).ok().map(|u| u.origin()) {
                            let req = FedCmRequest {
                                rp_origin: origin.clone(),
                                provider: IdentityProviderConfig {
                                    idp_origin,
                                    config_url: String::from(config_url),
                                    client_id: String::from(client_id),
                                    nonce: p.get("nonce").and_then(|v| v.as_str()).map(String::from),
                                    login_hint: p.get("loginHint").and_then(|v| v.as_str()).map(String::from),
                                },
                                mediation: CredentialMediation::Optional,
                                auto_reauthn: true,
                            };
                            if let Ok(tok) = self.fedcm.request_token(&req, None) {
                                return Some(
                                    json!({
                                        "id": tok.account_id,
                                        "type": "federated",
                                        "token": tok.id_token()
                                    })
                                    .to_string(),
                                );
                            }
                        }
                    }
                }
                if let Ok(list) = self.creds.get(&origin, CredentialMediation::Optional, true) {
                    if let Some(first) = list.first() {
                        return Some(
                            json!({
                                "id": first.id,
                                "type": match &first.kind {
                                    CredentialKind::Password { .. } => "password",
                                    CredentialKind::Federated { .. } => "federated",
                                    CredentialKind::PublicKeyPasskey { .. } => "public-key",
                                }
                            })
                            .to_string(),
                        );
                    }
                }
                Some(String::new())
            }
            _ => Some(String::new()),
        }
    }

    pub fn autofill_candidates_for_node(
        &mut self,
        origin: &str,
        dom: &Dom,
        node: NodeId,
    ) -> Vec<AutofillCandidate> {
        let ty = dom.attr(node, "type").unwrap_or("text").to_ascii_lowercase();
        let ac = dom.attr(node, "autocomplete").unwrap_or("").to_ascii_lowercase();
        let kind = if ty == "password" || ac.contains("password") {
            FormFieldKind::Password
        } else if ac == "one-time-code" {
            FormFieldKind::OneTimeCode
        } else if ty == "email" || ac.contains("username") || dom.attr(node, "name").is_some_and(|n| n.contains("user")) {
            FormFieldKind::Username
        } else {
            return Vec::new();
        };
        let desc = FormFieldDescriptor::visible(
            alloc::format!("node-{node}"),
            kind,
            origin,
        );
        self.autofill
            .query_candidates(origin, &desc)
            .map(|r| r.candidates)
            .unwrap_or_default()
    }

    pub fn check_oauth_callback(&mut self, url: &str) -> bool {
        let Some((_, query)) = url.split_once('?') else { return false };
        let mut code = None;
        let mut state = None;
        for kv in query.split('&') {
            if let Some((k, v)) = kv.split_once('=') {
                if k == "code" { code = Some(v); }
                else if k == "state" { state = Some(v); }
            }
        }
        let (Some(code), Some(state)) = (code, state) else { return false };
        let cb = OAuthCallback {
            code: Some(String::from(code)),
            state: String::from(state),
            redirect_uri: String::from(url.split('?').next().unwrap_or(url)),
            error: None,
            error_description: None,
            id_token_nonce: None,
        };
        self.oauth.complete_callback(&cb, sex_pdx::get_ticks()).is_ok()
    }

    pub fn cached_auth_header(&self, url: &str, realm: &str, proxy: bool) -> Option<(&'static str, &str)> {
        let u = Url::parse(url).ok()?;
        let val = self.http_auth_headers.get(&(u.host, String::from(realm)))?;
        Some((if proxy { "Proxy-Authorization" } else { "Authorization" }, val.as_str()))
    }

    pub fn store_basic_auth(&mut self, url: &str, realm: &str, user: &str, pass: &str) -> String {
        let raw = format!("{user}:{pass}");
        let encoded = encode_base64_standard(raw.as_bytes());
        let header_val = format!("Basic {encoded}");
        if let Ok(u) = Url::parse(url) {
            self.http_auth_headers
                .insert((u.host, String::from(realm)), header_val.clone());
        }
        header_val
    }
}

pub fn encode_base64_standard(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = *chunk.get(1).unwrap_or(&0) as usize;
        let b2 = *chunk.get(2).unwrap_or(&0) as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((b1 & 0x0F) << 2) | (b2 >> 6)] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[b2 & 0x3F] as char
        } else {
            '='
        });
    }
    out
}

pub fn parse_auth_realm(header_value: &str) -> String {
    for part in header_value.split(',') {
        for kv in part.split(';') {
            let trimmed = kv.trim();
            if let Some(rest) = trimmed
                .strip_prefix("realm=")
                .or_else(|| trimmed.strip_prefix("Basic realm="))
                .or_else(|| trimmed.strip_prefix("Bearer realm="))
            {
                return String::from(rest.trim_matches('"').trim());
            }
        }
    }
    String::from("Protected")
}
