// SPDX-License-Identifier: GPL-3.0-only
//! Seerr-compatible Unified Media Request Portal & Multipass Role Quotas.
//!
//! Supports Movies, TV Seasons, Music Albums, and Books with Multipass user
//! identity, role-based auto-approve policies, rolling 7-day weekly quotas,
//! lifecycle tracking (`Pending` -> `Approved` -> `Searching` -> `Downloading` -> `Available`),
//! and webhook / Server-Sent Events (SSE) completion notifications.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_torrent::rpc::Json;
use sex_torrent::Millis;

use crate::arr::RequestStatus;
use crate::release_parser::MediaKind;

/// Duration of one rolling quota window (7 days in milliseconds).
pub const WEEKLY_QUOTA_WINDOW_MS: u64 = 7 * 24 * 60 * 60 * 1_000;

/// Multipass identity role governing auto-approval and weekly request quotas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MultipassRole {
    Guest,
    Member,
    PowerUser,
    Moderator,
    Admin,
}

impl MultipassRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            MultipassRole::Guest => "guest",
            MultipassRole::Member => "member",
            MultipassRole::PowerUser => "power_user",
            MultipassRole::Moderator => "moderator",
            MultipassRole::Admin => "admin",
        }
    }

    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "admin" | "owner" | "root" => MultipassRole::Admin,
            "moderator" | "mod" => MultipassRole::Moderator,
            "power_user" | "poweruser" | "vip" => MultipassRole::PowerUser,
            "member" | "user" | "family" => MultipassRole::Member,
            _ => MultipassRole::Guest,
        }
    }
}

/// Authenticated Multipass user identity attached to media requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultipassUser {
    pub user_id: String,
    pub username: String,
    pub display_name: String,
    pub role: MultipassRole,
}

impl MultipassUser {
    pub fn new(user_id: &str, username: &str, display_name: &str, role: MultipassRole) -> Self {
        Self {
            user_id: String::from(user_id),
            username: String::from(username),
            display_name: String::from(display_name),
            role,
        }
    }
}

/// Media type requested through the Seerr portal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestMediaType {
    Movie,
    TvSeason { seasons: Vec<u32> },
    MusicAlbum,
    Book,
}

impl RequestMediaType {
    pub const fn category_str(&self) -> &'static str {
        match self {
            RequestMediaType::Movie => "movie",
            RequestMediaType::TvSeason { .. } => "tv",
            RequestMediaType::MusicAlbum => "music",
            RequestMediaType::Book => "book",
        }
    }

    pub const fn to_media_kind(&self) -> MediaKind {
        match self {
            RequestMediaType::Movie => MediaKind::Movie,
            RequestMediaType::TvSeason { .. } => MediaKind::Tv,
            RequestMediaType::MusicAlbum => MediaKind::Music,
            RequestMediaType::Book => MediaKind::Unknown,
        }
    }

    /// Number of quota units consumed by this request (each TV season counts as 1).
    pub fn quota_units(&self) -> u32 {
        match self {
            RequestMediaType::TvSeason { seasons } => (seasons.len() as u32).max(1),
            _ => 1,
        }
    }
}

/// Per-role auto-approval and weekly quota policy (`None` = unlimited).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleQuotaPolicy {
    pub role: MultipassRole,
    pub auto_approve_movies: bool,
    pub auto_approve_tv: bool,
    pub auto_approve_music: bool,
    pub auto_approve_books: bool,
    pub can_request_4k: bool,
    pub can_manage_requests: bool,
    pub weekly_movie_limit: Option<u32>,
    pub weekly_tv_season_limit: Option<u32>,
    pub weekly_music_limit: Option<u32>,
    pub weekly_book_limit: Option<u32>,
}

impl RoleQuotaPolicy {
    pub fn for_role(role: MultipassRole) -> Self {
        match role {
            MultipassRole::Admin => Self {
                role,
                auto_approve_movies: true,
                auto_approve_tv: true,
                auto_approve_music: true,
                auto_approve_books: true,
                can_request_4k: true,
                can_manage_requests: true,
                weekly_movie_limit: None,
                weekly_tv_season_limit: None,
                weekly_music_limit: None,
                weekly_book_limit: None,
            },
            MultipassRole::Moderator => Self {
                role,
                auto_approve_movies: true,
                auto_approve_tv: true,
                auto_approve_music: true,
                auto_approve_books: true,
                can_request_4k: true,
                can_manage_requests: true,
                weekly_movie_limit: Some(25),
                weekly_tv_season_limit: Some(15),
                weekly_music_limit: Some(30),
                weekly_book_limit: Some(30),
            },
            MultipassRole::PowerUser => Self {
                role,
                auto_approve_movies: true,
                auto_approve_tv: true,
                auto_approve_music: true,
                auto_approve_books: true,
                can_request_4k: true,
                can_manage_requests: false,
                weekly_movie_limit: Some(10),
                weekly_tv_season_limit: Some(5),
                weekly_music_limit: Some(15),
                weekly_book_limit: Some(15),
            },
            MultipassRole::Member => Self {
                role,
                auto_approve_movies: false,
                auto_approve_tv: false,
                auto_approve_music: true,
                auto_approve_books: true,
                can_request_4k: false,
                can_manage_requests: false,
                weekly_movie_limit: Some(5),
                weekly_tv_season_limit: Some(2),
                weekly_music_limit: Some(5),
                weekly_book_limit: Some(5),
            },
            MultipassRole::Guest => Self {
                role,
                auto_approve_movies: false,
                auto_approve_tv: false,
                auto_approve_music: false,
                auto_approve_books: false,
                can_request_4k: false,
                can_manage_requests: false,
                weekly_movie_limit: Some(1),
                weekly_tv_season_limit: Some(1),
                weekly_music_limit: Some(1),
                weekly_book_limit: Some(1),
            },
        }
    }

    pub fn should_auto_approve(&self, media: &RequestMediaType) -> bool {
        match media {
            RequestMediaType::Movie => self.auto_approve_movies,
            RequestMediaType::TvSeason { .. } => self.auto_approve_tv,
            RequestMediaType::MusicAlbum => self.auto_approve_music,
            RequestMediaType::Book => self.auto_approve_books,
        }
    }

    pub fn weekly_limit_for(&self, media: &RequestMediaType) -> Option<u32> {
        match media {
            RequestMediaType::Movie => self.weekly_movie_limit,
            RequestMediaType::TvSeason { .. } => self.weekly_tv_season_limit,
            RequestMediaType::MusicAlbum => self.weekly_music_limit,
            RequestMediaType::Book => self.weekly_book_limit,
        }
    }
}

/// Snapshot of a user's current rolling 7-day quota usage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuotaUsage {
    pub user_id: String,
    pub role: MultipassRole,
    pub movies_used: u32,
    pub movies_limit: Option<u32>,
    pub tv_seasons_used: u32,
    pub tv_seasons_limit: Option<u32>,
    pub music_used: u32,
    pub music_limit: Option<u32>,
    pub books_used: u32,
    pub books_limit: Option<u32>,
}

impl QuotaUsage {
    pub fn to_json(&self) -> Json {
        Json::obj([
            ("user_id", Json::from(self.user_id.as_str())),
            ("role", Json::from(self.role.as_str())),
            ("movies_used", Json::from(self.movies_used as u64)),
            (
                "movies_limit",
                self.movies_limit
                    .map(|v| Json::from(v as u64))
                    .unwrap_or(Json::Null),
            ),
            ("tv_seasons_used", Json::from(self.tv_seasons_used as u64)),
            (
                "tv_seasons_limit",
                self.tv_seasons_limit
                    .map(|v| Json::from(v as u64))
                    .unwrap_or(Json::Null),
            ),
            ("music_used", Json::from(self.music_used as u64)),
            (
                "music_limit",
                self.music_limit
                    .map(|v| Json::from(v as u64))
                    .unwrap_or(Json::Null),
            ),
            ("books_used", Json::from(self.books_used as u64)),
            (
                "books_limit",
                self.books_limit
                    .map(|v| Json::from(v as u64))
                    .unwrap_or(Json::Null),
            ),
        ])
    }
}

/// Errors returned when submitting or managing a portal request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestPortalError {
    UnknownUser,
    WeeklyQuotaExceeded {
        category: &'static str,
        used: u32,
        limit: u32,
        requested: u32,
    },
    Uhd4kNotPermitted,
    InsufficientRole,
    RequestNotFound,
    InvalidStatusTransition {
        from: RequestStatus,
        to: RequestStatus,
    },
}

/// A media request tracked by [`RequestPortal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortalRequest {
    pub id: u64,
    pub requester_id: String,
    pub requester_name: String,
    pub requester_role: MultipassRole,
    pub media: RequestMediaType,
    pub title: String,
    pub year: Option<u16>,
    /// External catalog ID (TMDB / TVDB / MusicBrainz / OpenLibrary).
    pub external_id: Option<String>,
    pub quality_profile: String,
    pub is_4k: bool,
    pub status: RequestStatus,
    pub auto_approved: bool,
    pub approved_by: Option<String>,
    pub denial_reason: Option<String>,
    pub library_item_id: Option<u64>,
    pub created_at_ms: Millis,
    pub updated_at_ms: Millis,
}

impl PortalRequest {
    pub fn status_str(&self) -> &'static str {
        status_as_str(self.status)
    }

    pub fn to_json(&self) -> Json {
        let seasons_json = match &self.media {
            RequestMediaType::TvSeason { seasons } => {
                Json::Arr(seasons.iter().map(|s| Json::from(*s as u64)).collect())
            }
            _ => Json::Arr(Vec::new()),
        };
        Json::obj([
            ("id", Json::from(self.id)),
            ("requester_id", Json::from(self.requester_id.as_str())),
            ("requester_name", Json::from(self.requester_name.as_str())),
            ("requester_role", Json::from(self.requester_role.as_str())),
            ("media_type", Json::from(self.media.category_str())),
            ("seasons", seasons_json),
            ("title", Json::from(self.title.as_str())),
            (
                "year",
                self.year
                    .map(|y| Json::from(y as u64))
                    .unwrap_or(Json::Null),
            ),
            (
                "external_id",
                self.external_id
                    .as_deref()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            ),
            ("quality_profile", Json::from(self.quality_profile.as_str())),
            ("is_4k", Json::from(self.is_4k)),
            ("status", Json::from(self.status_str())),
            ("auto_approved", Json::from(self.auto_approved)),
            (
                "approved_by",
                self.approved_by
                    .as_deref()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            ),
            (
                "denial_reason",
                self.denial_reason
                    .as_deref()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            ),
            ("created_at_ms", Json::from(self.created_at_ms)),
            ("updated_at_ms", Json::from(self.updated_at_ms)),
        ])
    }
}

pub const fn status_as_str(status: RequestStatus) -> &'static str {
    match status {
        RequestStatus::Pending => "pending",
        RequestStatus::Approved => "approved",
        RequestStatus::Searching => "searching",
        RequestStatus::Downloading => "downloading",
        RequestStatus::Available => "available",
        RequestStatus::Denied => "denied",
    }
}

/// Notification event kind emitted on request lifecycle transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestEventKind {
    Submitted,
    AutoApproved,
    Approved,
    Denied,
    Searching,
    Downloading,
    Available,
}

impl RequestEventKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            RequestEventKind::Submitted => "request.submitted",
            RequestEventKind::AutoApproved => "request.auto_approved",
            RequestEventKind::Approved => "request.approved",
            RequestEventKind::Denied => "request.denied",
            RequestEventKind::Searching => "request.searching",
            RequestEventKind::Downloading => "request.downloading",
            RequestEventKind::Available => "request.available",
        }
    }
}

/// Webhook target registered to receive request lifecycle callbacks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebhookTarget {
    pub name: String,
    pub url: String,
    pub enabled: bool,
    /// When `true`, only deliver `Available` and `Denied` terminal notifications.
    pub terminal_only: bool,
}

/// Outbound webhook / SSE notification emitted by [`RequestPortal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestNotification {
    pub event_id: u64,
    pub request_id: u64,
    pub kind: RequestEventKind,
    pub requester_name: String,
    pub media_type: &'static str,
    pub title: String,
    pub status: RequestStatus,
    pub timestamp_ms: Millis,
}

impl RequestNotification {
    /// Encodes this notification as a JSON webhook payload.
    pub fn webhook_payload_json(&self) -> String {
        Json::obj([
            ("event_id", Json::from(self.event_id)),
            ("event", Json::from(self.kind.as_str())),
            ("request_id", Json::from(self.request_id)),
            ("requester", Json::from(self.requester_name.as_str())),
            ("media_type", Json::from(self.media_type)),
            ("title", Json::from(self.title.as_str())),
            ("status", Json::from(status_as_str(self.status))),
            ("timestamp_ms", Json::from(self.timestamp_ms)),
        ])
        .encode()
    }

    /// Formats this notification as a Server-Sent Events (`text/event-stream`) frame.
    pub fn sse_frame(&self) -> String {
        format!(
            "id: {}\nevent: {}\ndata: {}\n\n",
            self.event_id,
            self.kind.as_str(),
            self.webhook_payload_json()
        )
    }
}

/// Parameters for submitting a new request into [`RequestPortal`].
#[derive(Clone, Debug)]
pub struct SubmitRequestParams {
    pub user_id: String,
    pub media: RequestMediaType,
    pub title: String,
    pub year: Option<u16>,
    pub external_id: Option<String>,
    pub quality_profile: String,
    pub is_4k: bool,
}

/// Unified Seerr request portal with Multipass role policies, weekly quotas, and SSE/webhook notifications.
#[derive(Clone, Debug)]
pub struct RequestPortal {
    users: BTreeMap<String, MultipassUser>,
    policies: BTreeMap<MultipassRole, RoleQuotaPolicy>,
    requests: Vec<PortalRequest>,
    webhooks: Vec<WebhookTarget>,
    notifications: Vec<RequestNotification>,
    next_request_id: u64,
    next_event_id: u64,
}

impl Default for RequestPortal {
    fn default() -> Self {
        Self::new()
    }
}

impl RequestPortal {
    pub fn new() -> Self {
        let mut policies = BTreeMap::new();
        for role in [
            MultipassRole::Guest,
            MultipassRole::Member,
            MultipassRole::PowerUser,
            MultipassRole::Moderator,
            MultipassRole::Admin,
        ] {
            policies.insert(role, RoleQuotaPolicy::for_role(role));
        }
        Self {
            users: BTreeMap::new(),
            policies,
            requests: Vec::new(),
            webhooks: Vec::new(),
            notifications: Vec::new(),
            next_request_id: 1,
            next_event_id: 1,
        }
    }

    pub fn register_user(&mut self, user: MultipassUser) {
        self.users.insert(user.user_id.clone(), user);
    }

    pub fn set_policy(&mut self, policy: RoleQuotaPolicy) {
        self.policies.insert(policy.role, policy);
    }

    pub fn policy_for(&self, role: MultipassRole) -> RoleQuotaPolicy {
        self.policies
            .get(&role)
            .cloned()
            .unwrap_or_else(|| RoleQuotaPolicy::for_role(role))
    }

    pub fn add_webhook(&mut self, target: WebhookTarget) {
        self.webhooks.push(target);
    }

    pub fn webhooks(&self) -> &[WebhookTarget] {
        &self.webhooks
    }

    pub fn users(&self) -> impl Iterator<Item = &MultipassUser> {
        self.users.values()
    }

    pub fn requests(&self) -> &[PortalRequest] {
        &self.requests
    }

    pub fn get_request(&self, id: u64) -> Option<&PortalRequest> {
        self.requests.iter().find(|r| r.id == id)
    }

    /// Returns all pending webhook/SSE notifications without draining them.
    pub fn notifications(&self) -> &[RequestNotification] {
        &self.notifications
    }

    /// Drains queued webhook/SSE notifications for delivery.
    pub fn drain_notifications(&mut self) -> Vec<RequestNotification> {
        core::mem::take(&mut self.notifications)
    }

    /// Computes a user's rolling 7-day quota usage across Movies, TV Seasons, Music, and Books.
    pub fn quota_usage(&self, user_id: &str, now: Millis) -> Option<QuotaUsage> {
        let user = self.users.get(user_id)?;
        let policy = self.policy_for(user.role);
        let cutoff = now.saturating_sub(WEEKLY_QUOTA_WINDOW_MS);

        let mut movies_used = 0u32;
        let mut tv_seasons_used = 0u32;
        let mut music_used = 0u32;
        let mut books_used = 0u32;

        for req in &self.requests {
            if req.requester_id != user_id
                || req.created_at_ms < cutoff
                || req.status == RequestStatus::Denied
            {
                continue;
            }
            let units = req.media.quota_units();
            match req.media {
                RequestMediaType::Movie => movies_used = movies_used.saturating_add(units),
                RequestMediaType::TvSeason { .. } => {
                    tv_seasons_used = tv_seasons_used.saturating_add(units)
                }
                RequestMediaType::MusicAlbum => music_used = music_used.saturating_add(units),
                RequestMediaType::Book => books_used = books_used.saturating_add(units),
            }
        }

        Some(QuotaUsage {
            user_id: user.user_id.clone(),
            role: user.role,
            movies_used,
            movies_limit: policy.weekly_movie_limit,
            tv_seasons_used,
            tv_seasons_limit: policy.weekly_tv_season_limit,
            music_used,
            music_limit: policy.weekly_music_limit,
            books_used,
            books_limit: policy.weekly_book_limit,
        })
    }

    fn emit_event(&mut self, req: &PortalRequest, kind: RequestEventKind, now: Millis) {
        let event_id = self.next_event_id;
        self.next_event_id += 1;
        self.notifications.push(RequestNotification {
            event_id,
            request_id: req.id,
            kind,
            requester_name: req.requester_name.clone(),
            media_type: req.media.category_str(),
            title: req.title.clone(),
            status: req.status,
            timestamp_ms: now,
        });
    }

    /// Submits a new media request, enforcing Multipass role permissions, 4K gate,
    /// weekly quota limits, and automatic approval policy.
    pub fn submit(
        &mut self,
        params: SubmitRequestParams,
        now: Millis,
    ) -> Result<PortalRequest, RequestPortalError> {
        let user = self
            .users
            .get(&params.user_id)
            .cloned()
            .ok_or(RequestPortalError::UnknownUser)?;
        let policy = self.policy_for(user.role);

        if params.is_4k && !policy.can_request_4k {
            return Err(RequestPortalError::Uhd4kNotPermitted);
        }

        if let Some(limit) = policy.weekly_limit_for(&params.media) {
            let usage = self
                .quota_usage(&user.user_id, now)
                .ok_or(RequestPortalError::UnknownUser)?;
            let used = match params.media {
                RequestMediaType::Movie => usage.movies_used,
                RequestMediaType::TvSeason { .. } => usage.tv_seasons_used,
                RequestMediaType::MusicAlbum => usage.music_used,
                RequestMediaType::Book => usage.books_used,
            };
            let requested = params.media.quota_units();
            if used.saturating_add(requested) > limit {
                return Err(RequestPortalError::WeeklyQuotaExceeded {
                    category: params.media.category_str(),
                    used,
                    limit,
                    requested,
                });
            }
        }

        let auto_approved = policy.should_auto_approve(&params.media);
        let status = if auto_approved {
            RequestStatus::Approved
        } else {
            RequestStatus::Pending
        };

        let id = self.next_request_id;
        self.next_request_id += 1;

        let req = PortalRequest {
            id,
            requester_id: user.user_id,
            requester_name: user.username,
            requester_role: user.role,
            media: params.media,
            title: params.title,
            year: params.year,
            external_id: params.external_id,
            quality_profile: params.quality_profile,
            is_4k: params.is_4k,
            status,
            auto_approved,
            approved_by: if auto_approved {
                Some(String::from("auto-policy"))
            } else {
                None
            },
            denial_reason: None,
            library_item_id: None,
            created_at_ms: now,
            updated_at_ms: now,
        };

        self.requests.push(req.clone());
        let event_kind = if auto_approved {
            RequestEventKind::AutoApproved
        } else {
            RequestEventKind::Submitted
        };
        self.emit_event(&req, event_kind, now);
        Ok(req)
    }

    /// Manually approves a pending request (requires a user with `can_manage_requests`).
    pub fn approve(
        &mut self,
        request_id: u64,
        approver_id: &str,
        library_item_id: Option<u64>,
        now: Millis,
    ) -> Result<&PortalRequest, RequestPortalError> {
        let approver = self
            .users
            .get(approver_id)
            .cloned()
            .ok_or(RequestPortalError::UnknownUser)?;
        if !self.policy_for(approver.role).can_manage_requests {
            return Err(RequestPortalError::InsufficientRole);
        }
        let idx = self
            .requests
            .iter()
            .position(|r| r.id == request_id)
            .ok_or(RequestPortalError::RequestNotFound)?;
        let current = self.requests[idx].status;
        if current != RequestStatus::Pending {
            return Err(RequestPortalError::InvalidStatusTransition {
                from: current,
                to: RequestStatus::Approved,
            });
        }
        self.requests[idx].status = RequestStatus::Approved;
        self.requests[idx].approved_by = Some(approver.username);
        self.requests[idx].library_item_id = library_item_id;
        self.requests[idx].updated_at_ms = now;
        let snapshot = self.requests[idx].clone();
        self.emit_event(&snapshot, RequestEventKind::Approved, now);
        Ok(&self.requests[idx])
    }

    /// Denies a pending request (does not consume weekly quota once denied).
    pub fn deny(
        &mut self,
        request_id: u64,
        moderator_id: &str,
        reason: &str,
        now: Millis,
    ) -> Result<&PortalRequest, RequestPortalError> {
        let mod_user = self
            .users
            .get(moderator_id)
            .cloned()
            .ok_or(RequestPortalError::UnknownUser)?;
        if !self.policy_for(mod_user.role).can_manage_requests {
            return Err(RequestPortalError::InsufficientRole);
        }
        let idx = self
            .requests
            .iter()
            .position(|r| r.id == request_id)
            .ok_or(RequestPortalError::RequestNotFound)?;
        let current = self.requests[idx].status;
        if current != RequestStatus::Pending && current != RequestStatus::Approved {
            return Err(RequestPortalError::InvalidStatusTransition {
                from: current,
                to: RequestStatus::Denied,
            });
        }
        self.requests[idx].status = RequestStatus::Denied;
        self.requests[idx].denial_reason = Some(String::from(reason));
        self.requests[idx].updated_at_ms = now;
        let snapshot = self.requests[idx].clone();
        self.emit_event(&snapshot, RequestEventKind::Denied, now);
        Ok(&self.requests[idx])
    }

    /// Advances a request through `Approved` -> `Searching` -> `Downloading` -> `Available`.
    pub fn advance_status(
        &mut self,
        request_id: u64,
        next: RequestStatus,
        now: Millis,
    ) -> Result<&PortalRequest, RequestPortalError> {
        let idx = self
            .requests
            .iter()
            .position(|r| r.id == request_id)
            .ok_or(RequestPortalError::RequestNotFound)?;
        let current = self.requests[idx].status;
        let valid = matches!(
            (current, next),
            (RequestStatus::Approved, RequestStatus::Searching)
                | (RequestStatus::Approved, RequestStatus::Downloading)
                | (RequestStatus::Searching, RequestStatus::Downloading)
                | (RequestStatus::Downloading, RequestStatus::Available)
                | (RequestStatus::Searching, RequestStatus::Available)
        );
        if !valid {
            return Err(RequestPortalError::InvalidStatusTransition {
                from: current,
                to: next,
            });
        }
        self.requests[idx].status = next;
        self.requests[idx].updated_at_ms = now;
        let event_kind = match next {
            RequestStatus::Searching => RequestEventKind::Searching,
            RequestStatus::Downloading => RequestEventKind::Downloading,
            RequestStatus::Available => RequestEventKind::Available,
            _ => RequestEventKind::Approved,
        };
        let snapshot = self.requests[idx].clone();
        self.emit_event(&snapshot, event_kind, now);
        Ok(&self.requests[idx])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn multipass_role_auto_approve_weekly_quotas_and_sse_lifecycle() {
        let mut portal = RequestPortal::new();
        portal.register_user(MultipassUser::new(
            "mp-admin",
            "admin",
            "Admin",
            MultipassRole::Admin,
        ));
        portal.register_user(MultipassUser::new(
            "mp-alice",
            "alice",
            "Alice",
            MultipassRole::Member,
        ));
        portal.register_user(MultipassUser::new(
            "mp-bob",
            "bob",
            "Bob",
            MultipassRole::PowerUser,
        ));

        // Member cannot request 4K.
        let err_4k = portal.submit(
            SubmitRequestParams {
                user_id: String::from("mp-alice"),
                media: RequestMediaType::Movie,
                title: String::from("Interstellar"),
                year: Some(2014),
                external_id: Some(String::from("tmdb:157336")),
                quality_profile: String::from("UHD-2160p-DV"),
                is_4k: true,
            },
            1_000,
        );
        assert_eq!(err_4k, Err(RequestPortalError::Uhd4kNotPermitted));

        // Member TV season request starts Pending (not auto-approved) and consumes 2 TV season units.
        let tv_req = portal
            .submit(
                SubmitRequestParams {
                    user_id: String::from("mp-alice"),
                    media: RequestMediaType::TvSeason {
                        seasons: vec![1, 2],
                    },
                    title: String::from("Severance"),
                    year: Some(2022),
                    external_id: Some(String::from("tvdb:371980")),
                    quality_profile: String::from("HD-1080p"),
                    is_4k: false,
                },
                2_000,
            )
            .unwrap();
        assert_eq!(tv_req.status, RequestStatus::Pending);
        assert!(!tv_req.auto_approved);

        // Member weekly TV season limit is 2 -> 3rd season request fails within 7 days.
        let over_quota = portal.submit(
            SubmitRequestParams {
                user_id: String::from("mp-alice"),
                media: RequestMediaType::TvSeason { seasons: vec![1] },
                title: String::from("Silo"),
                year: Some(2023),
                external_id: None,
                quality_profile: String::from("HD-1080p"),
                is_4k: false,
            },
            3_000,
        );
        assert_eq!(
            over_quota,
            Err(RequestPortalError::WeeklyQuotaExceeded {
                category: "tv",
                used: 2,
                limit: 2,
                requested: 1,
            })
        );

        // PowerUser book + movie requests are auto-approved.
        let book_req = portal
            .submit(
                SubmitRequestParams {
                    user_id: String::from("mp-bob"),
                    media: RequestMediaType::Book,
                    title: String::from("The Three-Body Problem"),
                    year: Some(2008),
                    external_id: Some(String::from("isbn:9780765377067")),
                    quality_profile: String::from("EPUB"),
                    is_4k: false,
                },
                4_000,
            )
            .unwrap();
        assert_eq!(book_req.status, RequestStatus::Approved);
        assert!(book_req.auto_approved);

        // Non-moderator cannot approve Alice's request; Admin can.
        assert_eq!(
            portal.approve(tv_req.id, "mp-bob", Some(10), 5_000),
            Err(RequestPortalError::InsufficientRole)
        );
        portal
            .approve(tv_req.id, "mp-admin", Some(10), 5_000)
            .unwrap();

        // Advance Approved -> Searching -> Downloading -> Available.
        portal
            .advance_status(tv_req.id, RequestStatus::Searching, 6_000)
            .unwrap();
        portal
            .advance_status(tv_req.id, RequestStatus::Downloading, 7_000)
            .unwrap();
        portal
            .advance_status(tv_req.id, RequestStatus::Available, 8_000)
            .unwrap();

        let events = portal.drain_notifications();
        assert_eq!(events.len(), 6);
        let avail = events.last().unwrap();
        assert_eq!(avail.kind, RequestEventKind::Available);
        let sse = avail.sse_frame();
        assert!(sse.contains("event: request.available"));
        assert!(sse.contains("\"title\":\"Severance\""));

        // After 7 days, Alice's rolling TV quota resets.
        let after_week = 2_000 + WEEKLY_QUOTA_WINDOW_MS + 1;
        let usage = portal.quota_usage("mp-alice", after_week).unwrap();
        assert_eq!(usage.tv_seasons_used, 0);
    }
}
