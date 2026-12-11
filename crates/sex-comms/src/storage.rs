// SPDX-License-Identifier: GPL-3.0-only
//! Storage abstraction for `sex-comms`.
//!
//! Defines the [`CommsStorage`] trait, an in-memory reference implementation
//! ([`MemoryCommsStorage`]) for tests and ephemeral nodes, and persistence hooks
//! ([`PersistenceBackend`] / [`SexStoreHook`]) for `SEXFS2` and `sexstore`.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

mod tuple_map {
    use super::*;

    pub fn serialize<S, V>(
        map: &BTreeMap<(String, String), V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        V: Serialize,
    {
        let entries: Vec<(&(String, String), &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D, V>(
        deserializer: D,
    ) -> Result<BTreeMap<(String, String), V>, D::Error>
    where
        D: Deserializer<'de>,
        V: Deserialize<'de>,
    {
        let entries: Vec<((String, String), V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Errors returned by storage backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    NotFound(String),
    AlreadyExists(String),
    Serialization(String),
    Io(String),
}

impl core::fmt::Display for StorageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            StorageError::NotFound(m) => write!(f, "not found: {m}"),
            StorageError::AlreadyExists(m) => write!(f, "already exists: {m}"),
            StorageError::Serialization(m) => write!(f, "serialization error: {m}"),
            StorageError::Io(m) => write!(f, "io error: {m}"),
        }
    }
}

/// Persisted Matrix user account record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserRecord {
    pub user_id: String,
    pub localpart: String,
    pub display_name: Option<String>,
    pub avatar_url: Option<String>,
    /// Optional Multipass handle bound to this Matrix account (e.g., `alice.sexos.local`).
    pub multipass_handle: Option<String>,
    /// Salted password hash for password auth (optional when Multipass SSO-only).
    pub password_hash: Option<String>,
    pub created_at_ms: u64,
    pub devices: BTreeMap<String, DeviceRecord>,
}

/// A registered user device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceRecord {
    pub device_id: String,
    pub display_name: Option<String>,
    pub created_at_ms: u64,
    pub last_seen_ms: u64,
    /// Access token bound to this device (also mirrored into Shibari in RAM).
    pub access_token: String,
}

/// Matrix PDU / timeline & state event stored in a room DAG.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MatrixEvent {
    pub event_id: String,
    pub room_id: String,
    pub sender: String,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_key: Option<String>,
    pub content: Value,
    pub origin_server_ts: u64,
    pub depth: u64,
    pub prev_events: Vec<String>,
    pub auth_events: Vec<String>,
    /// Global monotonic stream position for incremental `/sync`.
    pub stream_pos: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unsigned: Option<Value>,
}

/// Membership state for a user inside a room.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Membership {
    Invite,
    Join,
    Leave,
    Ban,
}

impl Membership {
    pub fn as_str(self) -> &'static str {
        match self {
            Membership::Invite => "invite",
            Membership::Join => "join",
            Membership::Leave => "leave",
            Membership::Ban => "ban",
        }
    }
}

/// Read receipt stored for a room.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadReceipt {
    pub user_id: String,
    pub event_id: String,
    pub receipt_type: String,
    pub ts_ms: u64,
}

/// Push notification registration (`/_matrix/client/v3/pushers/set`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PusherRecord {
    pub user_id: String,
    pub pushkey: String,
    pub kind: String,
    pub app_id: String,
    pub app_display_name: String,
    pub device_display_name: String,
    pub lang: String,
    pub data: Value,
}

/// Persisted Matrix room with its state DAG and timeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoomRecord {
    pub room_id: String,
    pub creator: String,
    pub room_version: String,
    pub name: Option<String>,
    pub topic: Option<String>,
    pub canonical_alias: Option<String>,
    pub is_encrypted: bool,
    pub is_public: bool,
    pub created_at_ms: u64,
    /// Current state map keyed by `(event_type, state_key)` -> `event_id`.
    #[serde(with = "tuple_map")]
    pub current_state: BTreeMap<(String, String), String>,
    /// Ordered timeline events (includes state events and message events).
    pub timeline: Vec<MatrixEvent>,
    /// Current membership per user_id.
    pub members: BTreeMap<String, Membership>,
    /// Deduplication map for `(sender, txn_id)` -> `event_id`.
    #[serde(with = "tuple_map")]
    pub txn_dedup: BTreeMap<(String, String), String>,
    /// Active read receipts keyed by `user_id`.
    pub receipts: BTreeMap<String, ReadReceipt>,
}

/// E2EE device identity keys (Olm/Megolm Curve25519 + Ed25519).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceKeysRecord {
    pub user_id: String,
    pub device_id: String,
    pub algorithms: Vec<String>,
    pub keys: BTreeMap<String, String>,
    pub signatures: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsigned: Option<Value>,
}

/// E2EE key bundle per `(user_id, device_id)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct DeviceKeyBundle {
    pub device_keys: Option<DeviceKeysRecord>,
    /// `algorithm:key_id` -> key JSON value (signed_curve25519 or curve25519).
    pub one_time_keys: BTreeMap<String, Value>,
    /// Fallback keys when one-time keys are exhausted.
    pub fallback_keys: BTreeMap<String, Value>,
}

/// Outbound federation PDU queued for a remote homeserver.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FederationOutboxItem {
    pub destination: String,
    pub txn_id: String,
    pub event: MatrixEvent,
    pub queued_at_ms: u64,
}

/// Full serializable snapshot for `SEXFS2` / `sexstore` / disk persistence.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CommsSnapshot {
    pub schema_version: u32,
    pub stream_counter: u64,
    pub users: BTreeMap<String, UserRecord>,
    pub token_index: BTreeMap<String, (String, String)>,
    pub rooms: BTreeMap<String, RoomRecord>,
    pub room_aliases: BTreeMap<String, String>,
    #[serde(with = "tuple_map")]
    pub e2ee_keys: BTreeMap<(String, String), DeviceKeyBundle>,
    #[serde(with = "tuple_map")]
    pub pushers: BTreeMap<(String, String), PusherRecord>,
    pub federation_outbox: Vec<FederationOutboxItem>,
    pub federation_seen_txns: Vec<String>,
}

/// Persistence hook trait for `SEXFS2`, `sexstore`, or host filesystem storage.
pub trait PersistenceBackend {
    fn save_snapshot(&self, snapshot_bytes: &[u8]) -> Result<(), StorageError>;
    fn load_snapshot(&self) -> Result<Option<Vec<u8>>, StorageError>;
}

/// Descriptor for SexOS native `SEXFS2` / `sexstore` persistence endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SexStoreHook {
    /// `sexstore` key prefix (e.g., `"sex-comms/v1/snapshot.json"`).
    pub sexstore_key: String,
    /// `SEXFS2` mount path (e.g., `"/var/lib/sex-comms/state.json"`).
    pub sexfs2_path: String,
}

impl Default for SexStoreHook {
    fn default() -> Self {
        Self {
            sexstore_key: "sex-comms/v1/snapshot.json".to_string(),
            sexfs2_path: "/var/lib/sex-comms/state.json".to_string(),
        }
    }
}

/// Core storage trait implemented by in-memory and persistent backends.
pub trait CommsStorage {
    fn next_stream_pos(&mut self) -> u64;
    fn current_stream_pos(&self) -> u64;

    // Users & tokens
    fn put_user(&mut self, user: UserRecord) -> Result<(), StorageError>;
    fn get_user(&self, user_id: &str) -> Option<&UserRecord>;
    fn get_user_mut(&mut self, user_id: &str) -> Option<&mut UserRecord>;
    fn index_token(&mut self, token: String, user_id: String, device_id: String);
    fn resolve_token(&self, token: &str) -> Option<(&str, &str)>;
    fn remove_token(&mut self, token: &str);

    // Rooms
    fn put_room(&mut self, room: RoomRecord) -> Result<(), StorageError>;
    fn get_room(&self, room_id: &str) -> Option<&RoomRecord>;
    fn get_room_mut(&mut self, room_id: &str) -> Option<&mut RoomRecord>;
    fn list_rooms(&self) -> Vec<&RoomRecord>;
    fn set_room_alias(&mut self, alias: String, room_id: String);
    fn resolve_room_alias(&self, alias: &str) -> Option<&str>;

    // E2EE keys
    fn get_key_bundle_mut(&mut self, user_id: &str, device_id: &str) -> &mut DeviceKeyBundle;
    fn get_key_bundle(&self, user_id: &str, device_id: &str) -> Option<&DeviceKeyBundle>;
    fn list_user_key_bundles(&self, user_id: &str) -> Vec<(&str, &DeviceKeyBundle)>;

    // Pushers
    fn set_pusher(&mut self, pusher: PusherRecord);
    fn remove_pusher(&mut self, user_id: &str, pushkey: &str);
    fn list_pushers(&self, user_id: &str) -> Vec<&PusherRecord>;

    // Federation
    fn push_federation_outbox(&mut self, item: FederationOutboxItem);
    fn federation_outbox(&self) -> &[FederationOutboxItem];
    fn mark_federation_txn_seen(&mut self, txn_id: String) -> bool;

    // Snapshot export / import
    fn export_snapshot(&self) -> CommsSnapshot;
    fn import_snapshot(&mut self, snapshot: CommsSnapshot) -> Result<(), StorageError>;

    /// Serialize current state to JSON bytes for persistence hooks.
    fn export_snapshot_bytes(&self) -> Result<Vec<u8>, StorageError> {
        let snap = self.export_snapshot();
        serde_json::to_vec(&snap).map_err(|e| StorageError::Serialization(e.to_string()))
    }

    /// Restore state from JSON bytes produced by [`Self::export_snapshot_bytes`].
    fn import_snapshot_bytes(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        let snap: CommsSnapshot =
            serde_json::from_slice(bytes).map_err(|e| StorageError::Serialization(e.to_string()))?;
        self.import_snapshot(snap)
    }
}

/// In-memory reference implementation of [`CommsStorage`].
#[derive(Debug, Clone, Default)]
pub struct MemoryCommsStorage {
    stream_counter: u64,
    users: BTreeMap<String, UserRecord>,
    token_index: BTreeMap<String, (String, String)>,
    rooms: BTreeMap<String, RoomRecord>,
    room_aliases: BTreeMap<String, String>,
    e2ee_keys: BTreeMap<(String, String), DeviceKeyBundle>,
    pushers: BTreeMap<(String, String), PusherRecord>,
    federation_outbox: Vec<FederationOutboxItem>,
    federation_seen_txns: Vec<String>,
}

impl MemoryCommsStorage {
    pub fn new() -> Self {
        Self::default()
    }
}

impl CommsStorage for MemoryCommsStorage {
    fn next_stream_pos(&mut self) -> u64 {
        self.stream_counter = self.stream_counter.saturating_add(1);
        self.stream_counter
    }

    fn current_stream_pos(&self) -> u64 {
        self.stream_counter
    }

    fn put_user(&mut self, user: UserRecord) -> Result<(), StorageError> {
        self.users.insert(user.user_id.clone(), user);
        Ok(())
    }

    fn get_user(&self, user_id: &str) -> Option<&UserRecord> {
        self.users.get(user_id)
    }

    fn get_user_mut(&mut self, user_id: &str) -> Option<&mut UserRecord> {
        self.users.get_mut(user_id)
    }

    fn index_token(&mut self, token: String, user_id: String, device_id: String) {
        self.token_index.insert(token, (user_id, device_id));
    }

    fn resolve_token(&self, token: &str) -> Option<(&str, &str)> {
        self.token_index
            .get(token)
            .map(|(u, d)| (u.as_str(), d.as_str()))
    }

    fn remove_token(&mut self, token: &str) {
        self.token_index.remove(token);
    }

    fn put_room(&mut self, room: RoomRecord) -> Result<(), StorageError> {
        self.rooms.insert(room.room_id.clone(), room);
        Ok(())
    }

    fn get_room(&self, room_id: &str) -> Option<&RoomRecord> {
        self.rooms.get(room_id)
    }

    fn get_room_mut(&mut self, room_id: &str) -> Option<&mut RoomRecord> {
        self.rooms.get_mut(room_id)
    }

    fn list_rooms(&self) -> Vec<&RoomRecord> {
        self.rooms.values().collect()
    }

    fn set_room_alias(&mut self, alias: String, room_id: String) {
        self.room_aliases.insert(alias, room_id);
    }

    fn resolve_room_alias(&self, alias: &str) -> Option<&str> {
        self.room_aliases.get(alias).map(|s| s.as_str())
    }

    fn get_key_bundle_mut(&mut self, user_id: &str, device_id: &str) -> &mut DeviceKeyBundle {
        self.e2ee_keys
            .entry((user_id.to_string(), device_id.to_string()))
            .or_default()
    }

    fn get_key_bundle(&self, user_id: &str, device_id: &str) -> Option<&DeviceKeyBundle> {
        self.e2ee_keys
            .get(&(user_id.to_string(), device_id.to_string()))
    }

    fn list_user_key_bundles(&self, user_id: &str) -> Vec<(&str, &DeviceKeyBundle)> {
        self.e2ee_keys
            .iter()
            .filter(|((u, _), _)| u == user_id)
            .map(|((_, d), b)| (d.as_str(), b))
            .collect()
    }

    fn set_pusher(&mut self, pusher: PusherRecord) {
        self.pushers
            .insert((pusher.user_id.clone(), pusher.pushkey.clone()), pusher);
    }

    fn remove_pusher(&mut self, user_id: &str, pushkey: &str) {
        self.pushers
            .remove(&(user_id.to_string(), pushkey.to_string()));
    }

    fn list_pushers(&self, user_id: &str) -> Vec<&PusherRecord> {
        self.pushers
            .iter()
            .filter(|((u, _), _)| u == user_id)
            .map(|(_, p)| p)
            .collect()
    }

    fn push_federation_outbox(&mut self, item: FederationOutboxItem) {
        self.federation_outbox.push(item);
    }

    fn federation_outbox(&self) -> &[FederationOutboxItem] {
        &self.federation_outbox
    }

    fn mark_federation_txn_seen(&mut self, txn_id: String) -> bool {
        if self.federation_seen_txns.iter().any(|t| t == &txn_id) {
            return false;
        }
        self.federation_seen_txns.push(txn_id);
        true
    }

    fn export_snapshot(&self) -> CommsSnapshot {
        CommsSnapshot {
            schema_version: 1,
            stream_counter: self.stream_counter,
            users: self.users.clone(),
            token_index: self.token_index.clone(),
            rooms: self.rooms.clone(),
            room_aliases: self.room_aliases.clone(),
            e2ee_keys: self.e2ee_keys.clone(),
            pushers: self.pushers.clone(),
            federation_outbox: self.federation_outbox.clone(),
            federation_seen_txns: self.federation_seen_txns.clone(),
        }
    }

    fn import_snapshot(&mut self, snapshot: CommsSnapshot) -> Result<(), StorageError> {
        self.stream_counter = snapshot.stream_counter;
        self.users = snapshot.users;
        self.token_index = snapshot.token_index;
        self.rooms = snapshot.rooms;
        self.room_aliases = snapshot.room_aliases;
        self.e2ee_keys = snapshot.e2ee_keys;
        self.pushers = snapshot.pushers;
        self.federation_outbox = snapshot.federation_outbox;
        self.federation_seen_txns = snapshot.federation_seen_txns;
        Ok(())
    }
}
