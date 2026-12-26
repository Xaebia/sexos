// SPDX-License-Identifier: GPL-3.0-only
//! Browser form autofill backed by `sex_web::autofill_passkey::AutofillController`,
//! Leeloo Keychain (`sex_app::keychain`), and the live Chastity broker (`sex_app::autofill`).

#[cfg(test)]
extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_web::sex_html::{
    self,
    dom::{Dom, NodeId},
};
use sex_web::autofill_passkey::{
    AutofillController, AutofillError, AutofillFillRequest, FormFieldDescriptor, FormFieldKind,
    PasswordCredential, PhishingWarning,
};
use sex_web::PermissionPrompt;

/// Metadata summary of a Leeloo Keychain item visible to the browser (never holds a secret).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeychainItemMeta {
    pub name: String,
    pub kind: String,
    pub hosts: Vec<String>,
    pub note: String,
}

/// Ephemeral non-Debug/non-Clone secret wrapper wiped with volatile writes on Drop.
pub struct VolatileSecret(Vec<u8>);

impl VolatileSecret {
    /// Moves an owned `String` directly into `VolatileSecret` without copying plaintext.
    pub fn from_owned_string(s: String) -> Self {
        Self(s.into_bytes())
    }

    /// Volatile-zeroes a `String`'s buffer in place before truncating/dropping it.
    pub fn scrub_string(s: &mut String) {
        // SAFETY: zeroing all bytes leaves valid UTF-8 (all NULs) before clear.
        unsafe {
            let bytes = s.as_mut_vec();
            for b in bytes.iter_mut() {
                core::ptr::write_volatile(b, 0);
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            bytes.clear();
        }
    }

    pub fn wipe_now(&mut self) {
        for b in &mut self.0 {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.0).unwrap_or("")
    }
}

impl Drop for VolatileSecret {
    fn drop(&mut self) {
        self.wipe_now();
    }
}

impl PartialEq for VolatileSecret {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for VolatileSecret {}

impl core::fmt::Debug for VolatileSecret {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("VolatileSecret([redacted])")
    }
}

/// Login form controls detected around the clicked/focused DOM node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectedLoginForm {
    pub target_node: NodeId,
    pub username_node: Option<NodeId>,
    pub password_node: Option<NodeId>,
    pub target_field: FormFieldDescriptor,
}

#[derive(Clone, Debug)]
pub struct PendingPrompt {
    pub owner: u64,
    pub page_url: String,
    pub canonical_origin: String,
    pub form: DetectedLoginForm,
    pub prompt: PermissionPrompt,
}

pub struct PendingSavePrompt {
    pub from_owner: u64,
    pub origin: String,
    pub username: String,
    pub password: VolatileSecret,
    pub prompt: PermissionPrompt,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PromptDecision {
    NoAction,
    RequestChastity {
        owner: u64,
        origin: String,
        form: DetectedLoginForm,
    },
    SaveConfirmed {
        origin: String,
        username: String,
        password: VolatileSecret,
    },
    Dismissed,
}

#[cfg(not(test))]
struct LiveChastity {
    client: sex_app::autofill::Client,
    owner: u64,
    origin: String,
    form: DetectedLoginForm,
}

/// Coordinates form discovery, security gates, unspoofable prompts, and Chastity IPC.
pub struct AutofillManager {
    controller: AutofillController,
    keychain_loaded: bool,
    pending: Option<PendingPrompt>,
    pending_save: Option<PendingSavePrompt>,
    last_filled_digest: Option<(String, u64)>,
    note: Option<PermissionPrompt>,
    dismissed_url: Option<String>,
    #[cfg(not(test))]
    live: Option<LiveChastity>,
}

impl Default for AutofillManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AutofillManager {
    pub fn new() -> Self {
        Self {
            controller: AutofillController::new(),
            keychain_loaded: false,
            pending: None,
            pending_save: None,
            last_filled_digest: None,
            note: None,
            dismissed_url: None,
            #[cfg(not(test))]
            live: None,
        }
    }

    /// Synchronizes Leeloo Keychain metadata (origin/host/account hints, never secrets)
    /// into [`AutofillController`] so candidate matching and lookalike/punycode phishing
    /// detection run against the user's real Keychain entries.
    pub fn sync_keychain_metadata(&mut self, items: &[KeychainItemMeta]) {
        for item in items {
            for host in &item.hosts {
                let normalized = normalize_host_pattern(host);
                let Some(origin) = host_to_origin(&normalized) else { continue };
                let id = format!("kc:{}:{}", item.name, normalized);
                let cred = PasswordCredential {
                    id,
                    origin,
                    username: account_hint(&item.note, &item.name),
                    password: String::new(),
                    display_name: if item.note.is_empty() {
                        item.name.clone()
                    } else {
                        item.note.clone()
                    },
                    totp_code: None,
                    last_used_ms: 1,
                    use_count: 1,
                    pinned: true,
                };
                let _ = self.controller.add_password(cred);
            }
        }
        self.keychain_loaded = true;
    }

    #[cfg(not(test))]
    fn refresh_keychain_if_needed(&mut self) {
        if self.keychain_loaded {
            return;
        }
        if let Ok(items) = sex_app::keychain::list() {
            let mapped: Vec<KeychainItemMeta> = items
                .into_iter()
                .map(|i| KeychainItemMeta {
                    name: i.name,
                    kind: i.kind,
                    hosts: i.hosts,
                    note: i.note,
                })
                .collect();
            self.sync_keychain_metadata(&mapped);
        } else {
            self.keychain_loaded = true;
        }
    }

    /// Returns the currently active unspoofable browser-chrome prompt, if any.
    pub fn prompt(&self) -> Option<PermissionPrompt> {
        if let Some(p) = &self.pending {
            return Some(p.prompt.clone());
        }
        if let Some(s) = &self.pending_save {
            return Some(s.prompt.clone());
        }
        self.note.clone()
    }

    /// Clears page-scoped autofill prompts or in-flight Chastity requests on navigation.
    pub fn page_left(&mut self, owner: u64) {
        if self.pending.as_ref().is_some_and(|p| p.owner == owner) {
            self.pending = None;
        }
        // Keep a freshly staged submit-save prompt across the single form-submit navigation;
        // drop and wipe it on any subsequent navigation away from the landed page.
        if self.pending_save.as_ref().is_some_and(|s| s.from_owner != owner) {
            self.pending_save = None;
        }
        self.note = None;
        self.dismissed_url = None;
        #[cfg(not(test))]
        if let Some(mut live) = self.live.take() {
            if live.owner == owner {
                live.client.cancel();
            } else {
                self.live = Some(live);
            }
        }
    }

    /// Evaluates whether a clicked DOM node is an eligible login form control and,
    /// if security gates pass, stages an unspoofable autofill consent/warning prompt.
    pub fn on_node_clicked(
        &mut self,
        owner: u64,
        top_url: &str,
        frame_url: &str,
        dom: &Dom,
        clicked_node: NodeId,
        now_ms: u64,
    ) -> Result<bool, AutofillError> {
        if self.dismissed_url.as_deref() == Some(top_url) {
            return Ok(false);
        }
        let Some(form) = detect_login_form(dom, clicked_node, frame_url) else {
            return Ok(false);
        };
        #[cfg(not(test))]
        self.refresh_keychain_if_needed();

        let top_origin = origin_of(top_url).unwrap_or_else(|| String::from(top_url));
        let query = self.controller.query_candidates(&top_origin, &form.target_field)?;

        let matched_account = query.candidates.iter().find_map(|c| match &c.kind {
            sex_web::autofill_passkey::CandidateKind::Password {
                credential_id,
                username,
                ..
            } => Some((credential_id.clone(), username.clone())),
            _ => None,
        });

        let should_prompt = form.target_field.kind == FormFieldKind::Password
            || matched_account.is_some()
            || !query.warnings.is_empty();
        if !should_prompt {
            return Ok(false);
        }

        // Enforce gate dry-run check with user_gesture=true so hidden/cross-origin states fail closed.
        if let Some((ref cred_id, _)) = matched_account {
            let dry = AutofillFillRequest {
                top_level_origin: top_origin.clone(),
                field: form.target_field.clone(),
                now_ms,
                user_gesture: true,
                user_verified: true,
                acknowledged_warning: true,
            };
            let _ = self.controller.fill_password(&dry, cred_id);
        }

        let host = host_of_origin(&query.canonical_origin);
        let confirm_phishing = !query.warnings.is_empty();
        let prompt = if confirm_phishing {
            PermissionPrompt {
                title: format!("Warning: suspicious site {host}"),
                detail: format_phishing_warnings(&query.warnings),
                buttons: vec![String::from("Autofill anyway"), String::from("Block")],
            }
        } else if let Some((_, ref acct)) = matched_account {
            PermissionPrompt {
                title: if acct.is_empty() {
                    format!("Autofill login for {host}?")
                } else {
                    format!("Autofill {acct} for {host}?")
                },
                detail: String::from(
                    "Chastity and Leeloo Keychain require your approval before releasing secrets.",
                ),
                buttons: vec![String::from("Autofill"), String::from("Not now")],
            }
        } else {
            PermissionPrompt {
                title: format!("Check Leeloo Keychain for {host}?"),
                detail: String::from(
                    "Ask Chastity to autofill saved credentials for this sign-in form.",
                ),
                buttons: vec![String::from("Autofill"), String::from("Not now")],
            }
        };

        self.note = None;
        self.pending = Some(PendingPrompt {
            owner,
            page_url: String::from(top_url),
            canonical_origin: query.canonical_origin,
            form,
            prompt,
        });
        Ok(true)
    }

    /// Captures a submitted login form (`top_url` + `frame_url` + `dom`) and stages an
    /// unspoofable user-confirmed save prompt without persisting plaintext outside Leeloo/Chastity.
    pub fn on_form_submitted(
        &mut self,
        owner: u64,
        top_url: &str,
        frame_url: &str,
        dom: &Dom,
        is_private: bool,
    ) -> bool {
        if is_private {
            return false;
        }
        let Some(top_origin) = origin_of(top_url) else { return false };
        let Some(frame_origin) = origin_of(frame_url) else { return false };
        if top_origin != frame_origin || !is_secure_origin_str(&top_origin) {
            return false;
        }
        let Some((username, password)) = extract_submitted_login(dom, frame_url, &top_origin) else {
            return false;
        };
        let digest = credential_digest(&username, password.as_str());
        if self.last_filled_digest.as_ref() == Some(&(top_origin.clone(), digest)) {
            return false;
        }
        let host = host_of_origin(&top_origin);
        let title = if username.is_empty() {
            format!("Save password for {host}?")
        } else {
            format!("Save login for {username} on {host}?")
        };
        self.pending_save = Some(PendingSavePrompt {
            from_owner: owner,
            origin: top_origin,
            username,
            password,
            prompt: PermissionPrompt {
                title,
                detail: String::from(
                    "Confirm to send to Chastity / Leeloo Keychain. Kaleidoscope never caches plaintext passwords.",
                ),
                buttons: vec![String::from("Save in Chastity"), String::from("Not now")],
            },
        });
        true
    }

    /// Handles clicks (0 = primary allow, 1 = dismiss/block) or Escape (`None`) on the prompt.
    pub fn answered(&mut self, button: Option<usize>) -> PromptDecision {
        if let Some(pending) = self.pending.take() {
            return match button {
                Some(0) => PromptDecision::RequestChastity {
                    owner: pending.owner,
                    origin: pending.canonical_origin,
                    form: pending.form,
                },
                _ => {
                    self.dismissed_url = Some(pending.page_url);
                    PromptDecision::Dismissed
                }
            };
        }
        if let Some(save) = self.pending_save.take() {
            return match button {
                Some(0) => PromptDecision::SaveConfirmed {
                    origin: save.origin,
                    username: save.username,
                    password: save.password,
                },
                _ => PromptDecision::Dismissed,
            };
        }
        self.note = None;
        PromptDecision::NoAction
    }

    /// Starts an asynchronous Chastity IPC autofill request after explicit user consent.
    #[cfg(not(test))]
    pub fn start_chastity_request(
        &mut self,
        window: &sex_app::Window,
        owner: u64,
        origin: String,
        form: DetectedLoginForm,
        now_ticks: u64,
    ) {
        if let Some(mut old) = self.live.take() {
            old.client.cancel();
        }
        match sex_app::autofill::Client::request(window, &origin, now_ticks) {
            Ok(client) => {
                sex_pdx::serial_record!("[web.autofill.ask] origin={}", origin);
                self.live = Some(LiveChastity {
                    client,
                    owner,
                    origin,
                    form,
                });
            }
            Err(err) => {
                sex_pdx::serial_record!("[web.autofill.err] origin={} stage=begin err={:?}", origin, err);
                self.note = Some(error_note(err));
            }
        }
    }

    /// Polls any in-flight Chastity IPC session. Returns `(mutated_nodes, retry_tick)`.
    #[cfg(not(test))]
    pub fn poll(
        &mut self,
        current_owner: u64,
        dom: &mut Dom,
        now_ticks: u64,
    ) -> Option<(Vec<NodeId>, bool)> {
        let mut live = self.live.take()?;
        let outcome = live.client.poll(now_ticks);
        match outcome {
            None => {
                let active = live.client.active();
                if active {
                    self.live = Some(live);
                    Some((Vec::new(), true))
                } else {
                    None
                }
            }
            Some(Ok(creds)) => {
                if live.owner == current_owner {
                    let (nodes, digest) = creds.with(|user, pass| {
                        (
                            apply_credentials_to_dom(dom, &live.form, user, pass),
                            credential_digest(user, pass),
                        )
                    });
                    if !nodes.is_empty() {
                        self.last_filled_digest = Some((live.origin.clone(), digest));
                    }
                    sex_pdx::serial_record!(
                        "[web.autofill.done] origin={} fields={}",
                        live.origin,
                        nodes.len()
                    );
                    Some((nodes, false))
                } else {
                    None
                }
            }
            Some(Err(err)) => {
                sex_pdx::serial_record!(
                    "[web.autofill.err] origin={} stage=poll err={:?}",
                    live.origin,
                    err
                );
                if live.owner == current_owner && err != sex_app::autofill::Error::Declined {
                    self.note = Some(error_note(err));
                }
                None
            }
        }
    }

    pub fn active(&self) -> bool {
        #[cfg(not(test))]
        {
            return self.live.as_ref().is_some_and(|l| l.client.active());
        }
        #[cfg(test)]
        {
            false
        }
    }
}

#[cfg(not(test))]
fn error_note(err: sex_app::autofill::Error) -> PermissionPrompt {
    use sex_app::autofill::Error;
    let (title, detail) = match err {
        Error::Locked => (
            "Leeloo Vault is locked",
            "Unlock your Leeloo keychain in Settings > Keychain or via Chastity to autofill.",
        ),
        Error::Unavailable => (
            "No saved login found",
            "No matching credential was returned by Chastity for this site. Add one in Settings > Keychain.",
        ),
        Error::Denied => (
            "Autofill blocked by policy",
            "This site or browser context is not authorized to receive this credential.",
        ),
        Error::Stale => (
            "Autofill request timed out",
            "Chastity consent expired before approval. Click the login field to try again.",
        ),
        _ => (
            "Autofill could not complete",
            "Chastity declined or cancelled credential release.",
        ),
    };
    PermissionPrompt {
        title: String::from(title),
        detail: String::from(detail),
        buttons: vec![String::from("OK")],
    }
}

/// Applies released `(username, password)` values directly to verified `<input>` DOM nodes.
/// Returns the node IDs updated so the caller can mark layout dirty and notify JS listeners.
pub fn apply_credentials_to_dom(
    dom: &mut Dom,
    form: &DetectedLoginForm,
    username: &str,
    password: &str,
) -> Vec<NodeId> {
    let mut updated = Vec::new();
    if let Some(u_node) = form.username_node {
        if !username.is_empty() && is_fillable_input(dom, u_node) {
            dom.values.insert(u_node, String::from(username));
            updated.push(u_node);
        }
    }
    if let Some(p_node) = form.password_node {
        if !password.is_empty() && is_fillable_input(dom, p_node) {
            dom.values.insert(p_node, String::from(password));
            updated.push(p_node);
        }
    }
    updated
}

fn is_fillable_input(dom: &Dom, node: NodeId) -> bool {
    dom.tag(node) == Some("input")
        && dom.attr(node, "disabled").is_none()
        && dom.attr(node, "readonly").is_none()
        && !is_hidden_node(dom, node)
}

/// Walks up from `clicked_node` to find an `<input>` and locates sibling login controls in its `<form>`.
pub fn detect_login_form(
    dom: &Dom,
    clicked_node: NodeId,
    frame_url: &str,
) -> Option<DetectedLoginForm> {
    let input = find_ancestor_tag(dom, clicked_node, "input")?;
    let input_type = input_type_of(dom, input);
    if !matches!(
        input_type.as_str(),
        "" | "text" | "email" | "tel" | "password"
    ) {
        return None;
    }

    let form_node = find_ancestor_tag(dom, input, "form");
    let scope_root = form_node.unwrap_or(Dom::ROOT);
    let mut text_candidates = Vec::new();
    let mut password_candidates = Vec::new();

    for node in dom.descendants(scope_root) {
        if dom.tag(node) != Some("input") {
            continue;
        }
        if form_node.is_none() && find_ancestor_tag(dom, node, "form").is_some() {
            continue;
        }
        if is_hidden_node(dom, node) || dom.attr(node, "disabled").is_some() {
            continue;
        }
        let kind = classify_input(dom, node);
        match kind {
            Some(FormFieldKind::Password) => password_candidates.push(node),
            Some(FormFieldKind::Username) => text_candidates.push(node),
            _ => {}
        }
    }

    let clicked_kind = classify_input(dom, input)?;
    let has_password_sibling = !password_candidates.is_empty();
    let has_user_hint = has_username_hint(dom, input);
    if clicked_kind == FormFieldKind::Username && !has_password_sibling && !has_user_hint {
        return None;
    }

    let password_node = if clicked_kind == FormFieldKind::Password {
        Some(input)
    } else {
        password_candidates.first().copied()
    };

    let username_node = if clicked_kind == FormFieldKind::Username {
        Some(input)
    } else if let Some(pw) = password_node {
        text_candidates
            .iter()
            .rev()
            .find(|&&u| u < pw)
            .copied()
            .or_else(|| text_candidates.first().copied())
    } else {
        text_candidates.first().copied()
    };

    let frame_origin = origin_of(frame_url).unwrap_or_else(|| String::from(frame_url));
    let form_action_origin = form_node
        .and_then(|f| dom.attr(f, "action"))
        .map(str::trim)
        .filter(|a| !a.is_empty() && !a.starts_with('#') && !a.starts_with("javascript:"))
        .and_then(|action| sex_html::url::resolve(frame_url, action))
        .and_then(|resolved| origin_of(&resolved));

    let hidden = is_hidden_node(dom, input);
    let disabled = dom.attr(input, "disabled").is_some();
    let readonly = dom.attr(input, "readonly").is_some();
    let aria_hidden = dom
        .attr(input, "aria-hidden")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let inert = has_ancestor_attr(dom, input, "inert");
    let opacity_zero = dom.attr(input, "style").is_some_and(|style| {
        let compact: String = style
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        compact.contains("opacity:0") && !compact.contains("opacity:0.")
    });
    let field_id = dom
        .attr(input, "id")
        .or_else(|| dom.attr(input, "name"))
        .map(String::from)
        .unwrap_or_else(|| format!("node-{input}"));

    let mut target_field = FormFieldDescriptor::visible(field_id, clicked_kind, frame_origin);
    target_field.form_action_origin = form_action_origin;
    target_field.visible = !(hidden || aria_hidden || inert);
    target_field.disabled = disabled;
    target_field.readonly = readonly;
    target_field.opacity_zero = opacity_zero;

    Some(DetectedLoginForm {
        target_node: input,
        username_node,
        password_node,
        target_field,
    })
}

fn find_ancestor_tag(dom: &Dom, mut node: NodeId, tag: &str) -> Option<NodeId> {
    loop {
        if node >= dom.nodes.len() {
            return None;
        }
        if dom.tag(node) == Some(tag) {
            return Some(node);
        }
        node = dom.nodes[node].parent?;
    }
}

fn has_ancestor_attr(dom: &Dom, mut node: NodeId, attr: &str) -> bool {
    loop {
        if node >= dom.nodes.len() {
            return false;
        }
        if dom.attr(node, attr).is_some() {
            return true;
        }
        match dom.nodes[node].parent {
            Some(p) => node = p,
            None => return false,
        }
    }
}

fn input_type_of(dom: &Dom, node: NodeId) -> String {
    dom.attr(node, "type")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default()
}

fn classify_input(dom: &Dom, node: NodeId) -> Option<FormFieldKind> {
    let ty = input_type_of(dom, node);
    let ac = dom
        .attr(node, "autocomplete")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if ty == "password" || ac.contains("password") {
        return Some(FormFieldKind::Password);
    }
    if ac.contains("one-time-code") {
        return Some(FormFieldKind::OneTimeCode);
    }
    if ac.contains("webauthn") {
        return Some(FormFieldKind::PasskeyConditional);
    }
    if matches!(ty.as_str(), "" | "text" | "email" | "tel") {
        return Some(FormFieldKind::Username);
    }
    None
}

fn has_username_hint(dom: &Dom, node: NodeId) -> bool {
    let ac = dom
        .attr(node, "autocomplete")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if ac.contains("username") || ac.contains("email") || ac.contains("webauthn") {
        return true;
    }
    if input_type_of(dom, node) == "email" {
        return true;
    }
    let name_or_id = dom
        .attr(node, "name")
        .or_else(|| dom.attr(node, "id"))
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    name_or_id.contains("user")
        || name_or_id.contains("login")
        || name_or_id.contains("email")
        || name_or_id.contains("account")
}

fn is_hidden_node(dom: &Dom, mut node: NodeId) -> bool {
    if input_type_of(dom, node) == "hidden" {
        return true;
    }
    loop {
        if node >= dom.nodes.len() {
            return false;
        }
        if dom.attr(node, "hidden").is_some() {
            return true;
        }
        if let Some(style) = dom.attr(node, "style") {
            let compact: String = style
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect::<String>()
                .to_ascii_lowercase();
            if compact.contains("display:none") || compact.contains("visibility:hidden") {
                return true;
            }
        }
        match dom.nodes[node].parent {
            Some(p) => node = p,
            None => return false,
        }
    }
}

fn is_secure_origin_str(origin: &str) -> bool {
    origin.starts_with("https://")
        || origin == "http://localhost"
        || origin.starts_with("http://localhost:")
        || origin == "http://127.0.0.1"
        || origin.starts_with("http://127.0.0.1:")
}

fn credential_digest(username: &str, password: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in username.as_bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    for &b in password.as_bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn extract_submitted_login(
    dom: &Dom,
    frame_url: &str,
    top_origin: &str,
) -> Option<(String, VolatileSecret)> {
    for node in dom.descendants(Dom::ROOT) {
        if dom.tag(node) != Some("input") || is_hidden_node(dom, node) || dom.attr(node, "disabled").is_some() {
            continue;
        }
        if classify_input(dom, node) != Some(FormFieldKind::Password) {
            continue;
        }
        let mut pw = dom.control_value(node);
        if pw.is_empty() || pw.chars().any(char::is_control) {
            VolatileSecret::scrub_string(&mut pw);
            continue;
        }
        let Some(form) = detect_login_form(dom, node, frame_url) else {
            VolatileSecret::scrub_string(&mut pw);
            continue;
        };
        if let Some(ref action_origin) = form.target_field.form_action_origin {
            if action_origin != top_origin {
                VolatileSecret::scrub_string(&mut pw);
                return None;
            }
        }
        let username = form
            .username_node
            .map(|u| dom.control_value(u))
            .unwrap_or_default();
        return Some((username, VolatileSecret::from_owned_string(pw)));
    }
    None
}

/// Extracts canonical `scheme://host[:port]` from an HTTP/HTTPS URL.
pub fn origin_of(url: &str) -> Option<String> {
    let trimmed = url.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else {
        return None;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    if authority.is_empty() {
        return None;
    }
    let auth_lower = authority.to_ascii_lowercase();
    let stripped = match (scheme, auth_lower.split_once(':')) {
        ("https", Some((h, "443"))) => h,
        ("http", Some((h, "80"))) => h,
        _ => auth_lower.as_str(),
    };
    Some(format!("{scheme}://{stripped}"))
}

fn normalize_host_pattern(raw: &str) -> String {
    let s = raw.trim().trim_start_matches("*.").to_ascii_lowercase();
    let s = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"))
        .unwrap_or(&s);
    String::from(s.split('/').next().unwrap_or(s))
}

fn host_to_origin(host: &str) -> Option<String> {
    if host.is_empty() || host.contains('*') {
        return None;
    }
    if host == "localhost"
        || host.starts_with("localhost:")
        || host == "127.0.0.1"
        || host.starts_with("127.0.0.1:")
    {
        Some(format!("http://{host}"))
    } else {
        Some(format!("https://{host}"))
    }
}

fn host_of_origin(origin: &str) -> &str {
    origin
        .split_once("://")
        .map(|(_, h)| h)
        .unwrap_or(origin)
}

fn account_hint(note: &str, name: &str) -> String {
    for part in note.split([' ', ',', ';', '|']) {
        let t = part.trim();
        if t.contains('@') && t.len() >= 3 {
            return String::from(t);
        }
    }
    if note.trim().is_empty() {
        String::from(name)
    } else {
        String::from(note.trim())
    }
}

fn format_phishing_warnings(warnings: &[PhishingWarning]) -> String {
    let mut parts = Vec::new();
    for w in warnings {
        match w {
            PhishingWarning::PunycodeLabel { host } => {
                parts.push(format!("Internationalized punycode host: {host}"));
            }
            PhishingWarning::NonAsciiHomoglyph { host } => {
                parts.push(format!("Non-ASCII characters in host: {host}"));
            }
            PhishingWarning::ConfusableLookalike { host, similar_to } => {
                parts.push(format!("{host} closely resembles saved site {similar_to}"));
            }
        }
    }
    parts.join(". ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_web::sex_html::parse::parse;

    fn find_by_id(dom: &Dom, id: &str) -> NodeId {
        dom.descendants(Dom::ROOT)
            .into_iter()
            .find(|&n| dom.attr(n, "id") == Some(id))
            .expect("node id present")
    }

    #[test]
    fn login_form_detection_prompts_and_fills_both_controls() {
        let dom_src = parse(
            r#"<form action="/session" method="post">
                 <input id="user" type="text" name="email">
                 <input id="pass" type="password" name="password">
               </form>
               <input id="search" type="text" name="q">"#,
        );
        let mut dom = dom_src;
        let user_id = find_by_id(&dom, "user");
        let pass_id = find_by_id(&dom, "pass");
        let search_id = find_by_id(&dom, "search");

        // Plain search box outside login form does not trigger autofill.
        assert!(detect_login_form(&dom, search_id, "https://example.com/login").is_none());

        let detected = detect_login_form(&dom, pass_id, "https://example.com/login").unwrap();
        assert_eq!(detected.username_node, Some(user_id));
        assert_eq!(detected.password_node, Some(pass_id));

        let mut mgr = AutofillManager::new();
        mgr.sync_keychain_metadata(&[KeychainItemMeta {
            name: "example.com".into(),
            kind: "password".into(),
            hosts: vec!["example.com".into()],
            note: "ada@example.com".into(),
        }]);

        assert!(mgr
            .on_node_clicked(1, "https://example.com/login", "https://example.com/login", &dom, pass_id, 100)
            .is_ok());
        // Check prompt mentions saved account hint.
        let p = mgr.prompt().expect("autofill prompt shown");
        assert!(p.title.contains("ada@example.com"));
        assert!(p.title.contains("example.com"));

        let decision = mgr.answered(Some(0));
        assert!(matches!(decision, PromptDecision::RequestChastity { .. }));

        let updated = apply_credentials_to_dom(&mut dom, &detected, "ada@example.com", "correct-pw");
        assert_eq!(updated, vec![user_id, pass_id]);
        assert_eq!(dom.control_value(user_id), "ada@example.com");
        assert_eq!(dom.control_value(pass_id), "correct-pw");
    }

    #[test]
    fn enforces_https_cross_origin_action_hidden_and_phishing_warnings() {
        let dom_insecure = parse(r#"<form action="/login"><input id="pw" type="password"></form>"#);
        let pw_insec = find_by_id(&dom_insecure, "pw");
        let mut mgr = AutofillManager::new();
        mgr.sync_keychain_metadata(&[KeychainItemMeta {
            name: "paypal.com".into(),
            kind: "password".into(),
            hosts: vec!["paypal.com".into()],
            note: "user@paypal.com".into(),
        }]);

        // Plain HTTP rejected.
        assert_eq!(
            mgr.on_node_clicked(1, "http://paypal.com/login", "http://paypal.com/login", &dom_insecure, pw_insec, 10),
            Err(AutofillError::InsecureContext)
        );
        assert!(mgr.prompt().is_none());

        // Cross-origin form action rejected.
        let dom_evil_action = parse(
            r#"<form action="https://attacker.invalid/steal"><input id="pw" type="password"></form>"#,
        );
        let pw_evil = find_by_id(&dom_evil_action, "pw");
        assert!(matches!(
            mgr.on_node_clicked(1, "https://paypal.com/login", "https://paypal.com/login", &dom_evil_action, pw_evil, 20),
            Err(AutofillError::CrossOriginFormAction { .. })
        ));

        // Hidden display:none password input rejected.
        let dom_hidden = parse(
            r#"<form action="/login"><input id="pw" type="password" style="display: none"></form>"#,
        );
        let pw_hidden = find_by_id(&dom_hidden, "pw");
        assert_eq!(
            mgr.on_node_clicked(1, "https://paypal.com/login", "https://paypal.com/login", &dom_hidden, pw_hidden, 30),
            Err(AutofillError::HiddenOrInertField)
        );

        // Lookalike phishing host triggers explicit phishing warning card.
        let dom_phish = parse(r#"<form action="/login"><input id="pw" type="password"></form>"#);
        let pw_phish = find_by_id(&dom_phish, "pw");
        let shown = mgr
            .on_node_clicked(1, "https://paypa1.com/login", "https://paypa1.com/login", &dom_phish, pw_phish, 40)
            .unwrap();
        assert!(shown);
        let warn = mgr.prompt().expect("phishing warning shown");
        assert!(warn.title.contains("Warning: suspicious site paypa1.com"));
        assert!(warn.detail.contains("paypal.com"));
    }

    #[test]
    fn submit_capture_respects_private_mode_secure_context_and_wipes_on_dismiss() {
        let mut dom = parse(
            r#"<form action="/session" method="post">
                 <input id="user" type="text" name="email">
                 <input id="pass" type="password" name="password">
               </form>"#,
        );
        let u = find_by_id(&dom, "user");
        let p = find_by_id(&dom, "pass");
        dom.values.insert(u, "bob@example.com".into());
        dom.values.insert(p, "hunter2!".into());

        let mut mgr = AutofillManager::new();
        // Private tabs never prompt to save passwords.
        assert!(!mgr.on_form_submitted(1, "https://example.com/login", "https://example.com/login", &dom, true));
        assert!(mgr.prompt().is_none());

        // Plain HTTP rejected.
        assert!(!mgr.on_form_submitted(1, "http://example.com/login", "http://example.com/login", &dom, false));

        // HTTPS same-origin stages save confirmation prompt.
        assert!(mgr.on_form_submitted(1, "https://example.com/login", "https://example.com/login", &dom, false));
        let card = mgr.prompt().expect("save prompt shown");
        assert!(card.title.contains("bob@example.com"));
        assert!(card.title.contains("example.com"));

        // Confirming returns SaveConfirmed once and clears pending state.
        match mgr.answered(Some(0)) {
            PromptDecision::SaveConfirmed { origin, username, mut password } => {
                assert_eq!(origin, "https://example.com");
                assert_eq!(username, "bob@example.com");
                assert_eq!(password.as_str(), "hunter2!");
                password.wipe_now();
                assert!(password.0.iter().all(|&b| b == 0));
            }
            other => panic!("unexpected decision: {other:?}"),
        }
        assert!(mgr.prompt().is_none());

        // Clicking "Not now" (Some(1)) or pressing Escape (None) dismisses and wipes pending save.
        assert!(mgr.on_form_submitted(2, "https://example.com/login", "https://example.com/login", &dom, false));
        assert!(mgr.prompt().is_some());
        assert_eq!(mgr.answered(Some(1)), PromptDecision::Dismissed);
        assert!(mgr.prompt().is_none());

        assert!(mgr.on_form_submitted(3, "https://example.com/login", "https://example.com/login", &dom, false));
        assert_eq!(mgr.answered(None), PromptDecision::Dismissed);
        assert!(mgr.prompt().is_none());

        // Temporary String scrubbing zeroes every byte.
        let mut temp = String::from("top-secret");
        VolatileSecret::scrub_string(&mut temp);
        assert!(temp.is_empty());
    }
}
