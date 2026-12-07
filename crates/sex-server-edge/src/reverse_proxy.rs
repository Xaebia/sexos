// SPDX-License-Identifier: GPL-3.0-only
//! L7 reverse proxy router with host + longest-prefix path matching,
//! round-robin healthy-backend failover, and integer token-bucket rate limiting.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Default maximum number of per-client rate-limit buckets retained in memory.
pub const DEFAULT_MAX_TRACKED_CLIENTS: usize = 4096;

/// Health state of an upstream backend server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendHealth {
    /// Backend is healthy and eligible to receive traffic.
    Healthy,
    /// Backend failed health checks and must be skipped.
    Unhealthy,
    /// Circuit breaker is open until `retry_after_unix` (inclusive).
    CircuitOpen { retry_after_unix: u64 },
}

impl BackendHealth {
    /// Returns `true` if the backend can accept traffic at `now_unix`.
    #[must_use]
    pub const fn is_selectable(self, now_unix: u64) -> bool {
        match self {
            Self::Healthy => true,
            Self::Unhealthy => false,
            Self::CircuitOpen { retry_after_unix } => now_unix >= retry_after_unix,
        }
    }
}

/// A single upstream backend instance inside an [`UpstreamPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Backend {
    pub id: String,
    pub address: String,
    pub health: BackendHealth,
}

impl Backend {
    /// Creates a new healthy backend.
    #[must_use]
    pub fn new(id: &str, address: &str) -> Self {
        Self {
            id: id.to_string(),
            address: address.to_string(),
            health: BackendHealth::Healthy,
        }
    }
}

/// Named upstream backend pool using round-robin selection over healthy backends.
#[derive(Clone, Debug)]
pub struct UpstreamPool {
    pub name: String,
    backends: Vec<Backend>,
    next_index: usize,
}

impl UpstreamPool {
    /// Creates an empty upstream pool.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            backends: Vec::new(),
            next_index: 0,
        }
    }

    /// Appends a healthy backend to the pool.
    pub fn add_backend(&mut self, id: &str, address: &str) -> &mut Self {
        self.backends.push(Backend::new(id, address));
        self
    }

    /// Returns a slice of all backends in the pool.
    #[must_use]
    pub fn backends(&self) -> &[Backend] {
        &self.backends
    }

    /// Updates the health state of a backend by `backend_id`.
    pub fn set_health(&mut self, backend_id: &str, health: BackendHealth) -> bool {
        for backend in &mut self.backends {
            if backend.id == backend_id {
                backend.health = health;
                return true;
            }
        }
        false
    }

    /// Selects the next healthy backend in round-robin order, skipping
    /// `Unhealthy` and active `CircuitOpen` backends.
    pub fn select_next_healthy(&mut self, now_unix: u64) -> Option<&Backend> {
        let len = self.backends.len();
        if len == 0 {
            return None;
        }
        let start = self.next_index % len;
        for offset in 0..len {
            let idx = (start + offset) % len;
            if self.backends[idx].health.is_selectable(now_unix) {
                self.next_index = (idx + 1) % len;
                return Some(&self.backends[idx]);
            }
        }
        None
    }
}

/// L7 routing rule mapping `(host, path_prefix)` to an upstream pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteRule {
    /// Lowercased host name (without port), or `"*"` for wildcard fallback.
    pub host: String,
    /// Normalized path prefix (e.g. `"/api"` or `"/"`).
    pub path_prefix: String,
    /// Target upstream pool name.
    pub pool_name: String,
}

/// Integer token-bucket rate-limit parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateLimitConfig {
    /// Maximum burst tokens stored in a client's bucket.
    pub capacity: u64,
    /// Integer tokens replenished per second.
    pub refill_per_sec: u64,
}

/// Outcome of a per-client rate-limit check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateLimitDecision {
    /// Request permitted, with `remaining` tokens left in the bucket.
    Allow { remaining: u64 },
    /// Request rejected with HTTP 429 Too Many Requests.
    RateLimited429 { retry_after_secs: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TokenBucket {
    tokens: u64,
    last_refill_unix: u64,
}

impl TokenBucket {
    fn new(config: RateLimitConfig, now_unix: u64) -> Self {
        Self {
            tokens: config.capacity,
            last_refill_unix: now_unix,
        }
    }

    fn try_consume(&mut self, config: RateLimitConfig, now_unix: u64, cost: u64) -> RateLimitDecision {
        if now_unix > self.last_refill_unix {
            let elapsed = now_unix.saturating_sub(self.last_refill_unix);
            let added = elapsed.saturating_mul(config.refill_per_sec);
            self.tokens = self.tokens.saturating_add(added).min(config.capacity);
            self.last_refill_unix = now_unix;
        }

        if self.tokens >= cost {
            self.tokens -= cost;
            RateLimitDecision::Allow {
                remaining: self.tokens,
            }
        } else {
            let deficit = cost.saturating_sub(self.tokens);
            let retry_after_secs = if config.refill_per_sec == 0 {
                u64::MAX
            } else {
                // Ceiling integer division: (deficit + refill_per_sec - 1) / refill_per_sec
                deficit
                    .saturating_add(config.refill_per_sec - 1)
                    / config.refill_per_sec
            };
            RateLimitDecision::RateLimited429 { retry_after_secs }
        }
    }
}

/// Successful L7 routing decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteDecision {
    pub pool_name: String,
    pub backend_id: String,
    pub backend_address: String,
    pub matched_prefix: String,
    pub remaining_tokens: Option<u64>,
}

/// Error returned when a request cannot be routed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteError {
    /// Client exceeded its token-bucket budget (HTTP 429).
    RateLimited429 { retry_after_secs: u64 },
    /// No configured host/path rule matched the request.
    NoMatchingRoute,
    /// Matched rule points to an unregistered pool name.
    PoolNotFound,
    /// All backends in the matched pool are unhealthy or circuit-open.
    NoHealthyBackend,
}

/// L7 reverse proxy router with host + longest-prefix matching, round-robin
/// healthy backend selection, and bounded per-client token-bucket rate limiting.
#[derive(Clone, Debug)]
pub struct ReverseProxyRouter {
    pools: BTreeMap<String, UpstreamPool>,
    routes: Vec<RouteRule>,
    rate_limit: Option<RateLimitConfig>,
    buckets: BTreeMap<String, TokenBucket>,
    max_tracked_clients: usize,
}

impl Default for ReverseProxyRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl ReverseProxyRouter {
    /// Creates a router with no rate limit enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pools: BTreeMap::new(),
            routes: Vec::new(),
            rate_limit: None,
            buckets: BTreeMap::new(),
            max_tracked_clients: DEFAULT_MAX_TRACKED_CLIENTS,
        }
    }

    /// Creates a router with per-client integer token-bucket rate limiting.
    #[must_use]
    pub fn with_rate_limit(config: RateLimitConfig, max_tracked_clients: usize) -> Self {
        Self {
            pools: BTreeMap::new(),
            routes: Vec::new(),
            rate_limit: Some(config),
            buckets: BTreeMap::new(),
            max_tracked_clients: max_tracked_clients.max(1),
        }
    }

    /// Updates or disables the per-client rate limiter.
    pub fn set_rate_limit(&mut self, config: Option<RateLimitConfig>) {
        self.rate_limit = config;
        self.buckets.clear();
    }

    /// Registers or replaces an upstream pool.
    pub fn register_pool(&mut self, pool: UpstreamPool) {
        self.pools.insert(pool.name.clone(), pool);
    }

    /// Adds a routing rule for `host` and `path_prefix` (supporting trailing `/*`).
    pub fn add_route(&mut self, host: &str, path_prefix: &str, pool_name: &str) {
        let norm_host = normalize_host(host);
        let norm_prefix = normalize_prefix(path_prefix);
        self.routes.push(RouteRule {
            host: norm_host,
            path_prefix: norm_prefix,
            pool_name: pool_name.to_string(),
        });
    }

    /// Updates the health status of a backend in a named pool.
    pub fn set_backend_health(
        &mut self,
        pool_name: &str,
        backend_id: &str,
        health: BackendHealth,
    ) -> bool {
        if let Some(pool) = self.pools.get_mut(pool_name) {
            pool.set_health(backend_id, health)
        } else {
            false
        }
    }

    /// Evaluates the per-client token-bucket rate limiter for `client_key`.
    pub fn check_rate_limit(&mut self, client_key: &str, now_unix: u64) -> RateLimitDecision {
        let Some(config) = self.rate_limit else {
            return RateLimitDecision::Allow {
                remaining: u64::MAX,
            };
        };

        if !self.buckets.contains_key(client_key) {
            if self.buckets.len() >= self.max_tracked_clients {
                self.evict_oldest_client();
            }
            self.buckets
                .insert(client_key.to_string(), TokenBucket::new(config, now_unix));
        }

        let bucket = self
            .buckets
            .get_mut(client_key)
            .expect("bucket inserted above");
        bucket.try_consume(config, now_unix, 1)
    }

    /// Routes an incoming L7 request, enforcing rate limiting, host + longest-prefix
    /// matching, and round-robin healthy backend selection.
    pub fn route_request(
        &mut self,
        client_key: &str,
        host: &str,
        path: &str,
        now_unix: u64,
    ) -> Result<RouteDecision, RouteError> {
        let remaining_tokens = if self.rate_limit.is_some() {
            match self.check_rate_limit(client_key, now_unix) {
                RateLimitDecision::Allow { remaining } => Some(remaining),
                RateLimitDecision::RateLimited429 { retry_after_secs } => {
                    return Err(RouteError::RateLimited429 { retry_after_secs });
                }
            }
        } else {
            None
        };

        let norm_host = normalize_host(host);
        let clean_path = strip_query_and_fragment(path);

        let mut best_exact: Option<&RouteRule> = None;
        let mut best_wildcard: Option<&RouteRule> = None;

        for rule in &self.routes {
            if !path_matches_prefix(clean_path, &rule.path_prefix) {
                continue;
            }
            if rule.host == norm_host {
                if best_exact
                    .map(|cur| rule.path_prefix.len() > cur.path_prefix.len())
                    .unwrap_or(true)
                {
                    best_exact = Some(rule);
                }
            } else if rule.host == "*"
                && best_wildcard
                    .map(|cur| rule.path_prefix.len() > cur.path_prefix.len())
                    .unwrap_or(true)
            {
                best_wildcard = Some(rule);
            }
        }

        let matched = best_exact.or(best_wildcard).ok_or(RouteError::NoMatchingRoute)?;
        let pool_name = matched.pool_name.clone();
        let matched_prefix = matched.path_prefix.clone();

        let pool = self
            .pools
            .get_mut(&pool_name)
            .ok_or(RouteError::PoolNotFound)?;
        let backend = pool
            .select_next_healthy(now_unix)
            .ok_or(RouteError::NoHealthyBackend)?;

        Ok(RouteDecision {
            pool_name,
            backend_id: backend.id.clone(),
            backend_address: backend.address.clone(),
            matched_prefix,
            remaining_tokens,
        })
    }

    fn evict_oldest_client(&mut self) {
        let oldest_key = self
            .buckets
            .iter()
            .min_by_key(|(_, b)| b.last_refill_unix)
            .map(|(k, _)| k.clone());
        if let Some(key) = oldest_key {
            self.buckets.remove(&key);
        }
    }
}

fn normalize_host(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "*" {
        return "*".to_string();
    }
    let without_port = match trimmed.rsplit_once(':') {
        Some((h, port)) if !h.contains(']') && !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => trimmed,
    };
    without_port
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

fn normalize_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    let without_glob = trimmed.strip_suffix('*').unwrap_or(trimmed);
    let mut s = if without_glob.starts_with('/') {
        without_glob.to_string()
    } else {
        let mut prefixed = String::with_capacity(without_glob.len() + 1);
        prefixed.push('/');
        prefixed.push_str(without_glob);
        prefixed
    };
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    s
}

fn strip_query_and_fragment(path: &str) -> &str {
    let end = path
        .find(|c| c == '?' || c == '#')
        .unwrap_or(path.len());
    &path[..end]
}

fn path_matches_prefix(path: &str, prefix: &str) -> bool {
    if !path.starts_with('/') {
        return false;
    }
    if prefix == "/" {
        return true;
    }
    if !path.starts_with(prefix) {
        return false;
    }
    let rest = &path[prefix.len()..];
    rest.is_empty() || rest.starts_with('/')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_demo_router() -> ReverseProxyRouter {
        let mut router = ReverseProxyRouter::new();

        let mut web = UpstreamPool::new("web_pool");
        web.add_backend("web-1", "10.0.1.1:8080");
        router.register_pool(web);

        let mut api = UpstreamPool::new("api_pool");
        api.add_backend("api-1", "10.0.2.1:8080")
            .add_backend("api-2", "10.0.2.2:8080")
            .add_backend("api-3", "10.0.2.3:8080");
        router.register_pool(api);

        let mut admin = UpstreamPool::new("admin_pool");
        admin.add_backend("admin-1", "10.0.3.1:9000");
        router.register_pool(admin);

        router.add_route("example.com", "/", "web_pool");
        router.add_route("example.com", "/api/*", "api_pool");
        router.add_route("example.com", "/api/admin/*", "admin_pool");
        router
    }

    #[test]
    fn longest_prefix_routing_and_segment_boundaries() {
        let mut router = build_demo_router();

        // Deepest prefix wins: /api/admin/* beats /api/* and /
        let d1 = router
            .route_request("c1", "EXAMPLE.COM:443", "/api/admin/users?page=1", 100)
            .unwrap();
        assert_eq!(d1.pool_name, "admin_pool");
        assert_eq!(d1.matched_prefix, "/api/admin");

        // /api/v1 matches /api/*
        let d2 = router
            .route_request("c1", "example.com", "/api/v1/items", 100)
            .unwrap();
        assert_eq!(d2.pool_name, "api_pool");
        assert_eq!(d2.matched_prefix, "/api");

        // Segment boundary: /apiv2 must NOT match /api/*, falls back to /
        let d3 = router
            .route_request("c1", "example.com", "/apiv2/status", 100)
            .unwrap();
        assert_eq!(d3.pool_name, "web_pool");
        assert_eq!(d3.matched_prefix, "/");
    }

    #[test]
    fn exact_host_beats_wildcard_host() {
        let mut router = build_demo_router();
        let mut fallback = UpstreamPool::new("fallback_pool");
        fallback.add_backend("fb-1", "10.0.9.1:8080");
        router.register_pool(fallback);
        router.add_route("*", "/api/admin/*", "fallback_pool");

        let exact = router
            .route_request("c1", "example.com", "/api/admin/panel", 100)
            .unwrap();
        assert_eq!(exact.pool_name, "admin_pool");

        let other = router
            .route_request("c1", "other.org", "/api/admin/panel", 100)
            .unwrap();
        assert_eq!(other.pool_name, "fallback_pool");
    }

    #[test]
    fn round_robin_distribution_across_healthy_backends() {
        let mut router = build_demo_router();

        let b1 = router.route_request("c1", "example.com", "/api/a", 100).unwrap();
        let b2 = router.route_request("c1", "example.com", "/api/b", 100).unwrap();
        let b3 = router.route_request("c1", "example.com", "/api/c", 100).unwrap();
        let b4 = router.route_request("c1", "example.com", "/api/d", 100).unwrap();

        assert_eq!(b1.backend_id, "api-1");
        assert_eq!(b2.backend_id, "api-2");
        assert_eq!(b3.backend_id, "api-3");
        assert_eq!(b4.backend_id, "api-1");
    }

    #[test]
    fn unhealthy_and_circuit_open_backend_failover_and_recovery() {
        let mut router = build_demo_router();

        assert!(router.set_backend_health("api_pool", "api-1", BackendHealth::Unhealthy));
        assert!(router.set_backend_health(
            "api_pool",
            "api-2",
            BackendHealth::CircuitOpen {
                retry_after_unix: 200,
            }
        ));

        // At t=150, only api-3 is selectable
        for _ in 0..3 {
            let d = router.route_request("c1", "example.com", "/api/ping", 150).unwrap();
            assert_eq!(d.backend_id, "api-3");
        }

        // At t=200, api-2 circuit retry window opens and joins rotation with api-3
        let d1 = router.route_request("c1", "example.com", "/api/ping", 200).unwrap();
        let d2 = router.route_request("c1", "example.com", "/api/ping", 200).unwrap();
        assert_eq!(d1.backend_id, "api-2");
        assert_eq!(d2.backend_id, "api-3");
    }

    #[test]
    fn all_backends_down_returns_no_healthy_backend() {
        let mut router = build_demo_router();
        router.set_backend_health("web_pool", "web-1", BackendHealth::Unhealthy);

        let err = router
            .route_request("c1", "example.com", "/index.html", 100)
            .unwrap_err();
        assert_eq!(err, RouteError::NoHealthyBackend);
    }

    #[test]
    fn token_bucket_rate_limit_429_and_integer_refill() {
        let mut router = ReverseProxyRouter::with_rate_limit(
            RateLimitConfig {
                capacity: 3,
                refill_per_sec: 1,
            },
            16,
        );
        let mut pool = UpstreamPool::new("p");
        pool.add_backend("b1", "10.0.0.1:80");
        router.register_pool(pool);
        router.add_route("app.local", "/", "p");

        // Burst of 3 succeeds at t=1000
        assert_eq!(
            router.route_request("198.51.100.1", "app.local", "/", 1000).unwrap().remaining_tokens,
            Some(2)
        );
        assert_eq!(
            router.route_request("198.51.100.1", "app.local", "/", 1000).unwrap().remaining_tokens,
            Some(1)
        );
        assert_eq!(
            router.route_request("198.51.100.1", "app.local", "/", 1000).unwrap().remaining_tokens,
            Some(0)
        );

        // 4th request at same timestamp is rejected with 429
        assert_eq!(
            router.route_request("198.51.100.1", "app.local", "/", 1000),
            Err(RouteError::RateLimited429 { retry_after_secs: 1 })
        );

        // Independent client is unaffected
        assert!(router.route_request("198.51.100.2", "app.local", "/", 1000).is_ok());

        // After 2 seconds, 2 tokens refilled; consuming 1 leaves 1
        assert_eq!(
            router.route_request("198.51.100.1", "app.local", "/", 1002).unwrap().remaining_tokens,
            Some(1)
        );
    }

    #[test]
    fn unknown_host_returns_no_matching_route() {
        let mut router = build_demo_router();
        let err = router
            .route_request("c1", "unknown.example", "/api/v1", 100)
            .unwrap_err();
        assert_eq!(err, RouteError::NoMatchingRoute);
    }
}
