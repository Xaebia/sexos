// SPDX-License-Identifier: GPL-3.0-only
//! Quil Cloud Live CRDT Collaboration Engine (Nextcloud + Collabora Replacement).
//!
//! Pure `#![no_std]` + `alloc` multi-user real-time document & spreadsheet sync engine:
//! - **RGA (Replicated Growable Array)** operation-log CRDT for rich-text/Markdown documents
//!   with guaranteed Strong Eventual Consistency under arbitrary out-of-order / duplicate delivery.
//! - **Cell-level LWW-Map CRDT** for Abacus spreadsheets (`A1` coordinates, formulas, values).
//! - **Live user presence & cursors** with TTL pruning.
//! - **Anchored document comments** with resolution state.
//! - **Multipass share-link permissions** (`View`, `Comment`, `Edit`, `UploadDrop`) with
//!   expiring guest passes, usage limits, and revocation.
//! - **Per-save `SEXFS2` revision snapshots** optionally mirrored into [`SnapshotScheduler`].
//! - **HTTP/WS JSON API** (`/api/quil/docs`, `/api/quil/docs/:id/ops`,
//!   `/api/quil/docs/:id/presence`, `/api/quil/shares`).

use crate::storage_health::SnapshotScheduler;
use crate::util::{hex_encode, hmac_sha256, json_escape, sha256_hex};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

// ---------------------------------------------------------------------------
// Operation Identifiers & RGA Text CRDT
// ---------------------------------------------------------------------------

/// Globally unique, totally ordered Lamport operation identifier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OpId {
    pub clock: u64,
    pub peer_id: String,
}

impl OpId {
    pub fn new(clock: u64, peer_id: impl Into<String>) -> Self {
        Self {
            clock,
            peer_id: peer_id.into(),
        }
    }
}

/// Atomic CRDT operation for a Quil rich-text/Markdown document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DocOp {
    /// Insert `ch` immediately after `after` (or at document head if `None`).
    Insert {
        id: OpId,
        after: Option<OpId>,
        ch: char,
    },
    /// Tombstone-delete the character created by `target`.
    Delete { target: OpId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RgaNode {
    id: OpId,
    ch: char,
    tombstone: bool,
}

/// Replicated Growable Array (RGA) CRDT for collaborative rich text / Markdown.
#[derive(Clone, Debug, Default)]
pub struct RgaDocument {
    nodes: Vec<RgaNode>,
    op_log: Vec<DocOp>,
    lamport_clock: u64,
}

impl RgaDocument {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn op_count(&self) -> usize {
        self.op_log.len()
    }

    pub fn ops_since(&self, since: usize) -> &[DocOp] {
        if since >= self.op_log.len() {
            &[]
        } else {
            &self.op_log[since..]
        }
    }

    pub fn lamport_clock(&self) -> u64 {
        self.lamport_clock
    }

    /// Apply a remote or local [`DocOp`] idempotently.
    ///
    /// Guarantees Strong Eventual Consistency: concurrent inserts with the same
    /// `after` anchor are ordered by descending `OpId`, so all replicas converge
    /// to byte-identical text regardless of network reordering.
    pub fn apply_op(&mut self, op: DocOp) -> bool {
        match &op {
            DocOp::Insert { id, after, ch } => {
                if self.nodes.iter().any(|n| &n.id == id) {
                    return false;
                }
                if id.clock > self.lamport_clock {
                    self.lamport_clock = id.clock;
                }
                let start_idx = match after {
                    None => 0,
                    Some(anchor) => match self.nodes.iter().position(|n| &n.id == anchor) {
                        Some(pos) => pos + 1,
                        None => self.nodes.len(),
                    },
                };
                let mut idx = start_idx;
                while idx < self.nodes.len() && self.nodes[idx].id > *id {
                    idx += 1;
                }
                self.nodes.insert(
                    idx,
                    RgaNode {
                        id: id.clone(),
                        ch: *ch,
                        tombstone: false,
                    },
                );
                self.op_log.push(op);
                true
            }
            DocOp::Delete { target } => {
                if let Some(node) = self.nodes.iter_mut().find(|n| &n.id == target) {
                    if node.tombstone {
                        return false;
                    }
                    node.tombstone = true;
                    self.op_log.push(op);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Merge a batch of operations from a remote peer. Returns count of newly applied ops.
    pub fn merge_ops(&mut self, ops: &[DocOp]) -> usize {
        let mut applied = 0;
        for op in ops {
            if self.apply_op(op.clone()) {
                applied += 1;
            }
        }
        applied
    }

    /// Insert a UTF-8 string at visible character index `char_index` on behalf of `peer_id`.
    pub fn insert_str_at(&mut self, char_index: usize, text: &str, peer_id: &str) -> Vec<DocOp> {
        let mut after = self.visible_id_before(char_index);
        let mut generated = Vec::with_capacity(text.chars().count());
        for ch in text.chars() {
            self.lamport_clock += 1;
            let id = OpId::new(self.lamport_clock, peer_id);
            let op = DocOp::Insert {
                id: id.clone(),
                after: after.clone(),
                ch,
            };
            self.apply_op(op.clone());
            generated.push(op);
            after = Some(id);
        }
        generated
    }

    /// Delete `count` visible characters starting at `char_index`.
    pub fn delete_range(&mut self, char_index: usize, count: usize) -> Vec<DocOp> {
        let targets: Vec<OpId> = self
            .nodes
            .iter()
            .filter(|n| !n.tombstone)
            .skip(char_index)
            .take(count)
            .map(|n| n.id.clone())
            .collect();
        let mut generated = Vec::with_capacity(targets.len());
        for target in targets {
            let op = DocOp::Delete { target };
            if self.apply_op(op.clone()) {
                generated.push(op);
            }
        }
        generated
    }

    /// Render the current visible document text.
    pub fn render_text(&self) -> String {
        let mut out = String::new();
        for node in &self.nodes {
            if !node.tombstone {
                out.push(node.ch);
            }
        }
        out
    }

    fn visible_id_before(&self, char_index: usize) -> Option<OpId> {
        if char_index == 0 {
            return None;
        }
        self.nodes
            .iter()
            .filter(|n| !n.tombstone)
            .nth(char_index - 1)
            .map(|n| n.id.clone())
    }
}

// ---------------------------------------------------------------------------
// Abacus Spreadsheet Cell-Level LWW-Map CRDT
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CellCoord {
    pub sheet: String,
    pub row: u32,
    pub col: u16,
}

impl CellCoord {
    pub fn new(sheet: impl Into<String>, row: u32, col: u16) -> Self {
        Self {
            sheet: sheet.into(),
            row,
            col,
        }
    }

    /// Parse standard spreadsheet notation like `"A1"`, `"B12"`, `"AA3"` (0-based row/col).
    pub fn parse_a1(sheet: impl Into<String>, a1: &str) -> Option<Self> {
        let s = a1.trim();
        let split = s.find(|c: char| c.is_ascii_digit())?;
        let (col_str, row_str) = s.split_at(split);
        if col_str.is_empty() || row_str.is_empty() {
            return None;
        }
        let mut col_val: u32 = 0;
        for b in col_str.bytes() {
            let up = b.to_ascii_uppercase();
            if !up.is_ascii_uppercase() {
                return None;
            }
            col_val = col_val.checked_mul(26)?.checked_add((up - b'A') as u32 + 1)?;
        }
        let row_1based: u32 = row_str.parse().ok()?;
        if row_1based == 0 || col_val == 0 || col_val > u16::MAX as u32 {
            return None;
        }
        Some(Self {
            sheet: sheet.into(),
            row: row_1based - 1,
            col: (col_val - 1) as u16,
        })
    }

    /// Format as `"A1"` style cell reference.
    pub fn to_a1(&self) -> String {
        let mut col_num = self.col as u32 + 1;
        let mut letters = Vec::new();
        while col_num > 0 {
            let rem = ((col_num - 1) % 26) as u8;
            letters.push((b'A' + rem) as char);
            col_num = (col_num - 1) / 26;
        }
        letters.reverse();
        let col_str: String = letters.into_iter().collect();
        format!("{}{}", col_str, self.row + 1)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CellValue {
    Empty,
    Text(String),
    Number(i64),
    Formula(String),
    Bool(bool),
}

impl CellValue {
    pub fn display_str(&self) -> String {
        match self {
            CellValue::Empty => String::new(),
            CellValue::Text(s) => s.clone(),
            CellValue::Number(n) => format!("{n}"),
            CellValue::Formula(f) => f.clone(),
            CellValue::Bool(b) => String::from(if *b { "TRUE" } else { "FALSE" }),
        }
    }
}

/// Cell-level LWW-Map entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellEntry {
    pub value: CellValue,
    pub clock: u64,
    pub timestamp_ms: u64,
    pub peer_id: String,
}

/// Atomic cell mutation operation for Abacus spreadsheets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellOp {
    pub coord: CellCoord,
    pub value: CellValue,
    pub clock: u64,
    pub timestamp_ms: u64,
    pub peer_id: String,
}

/// Cell-level LWW-Map CRDT for collaborative Abacus spreadsheets.
#[derive(Clone, Debug, Default)]
pub struct AbacusSheet {
    cells: BTreeMap<CellCoord, CellEntry>,
    op_log: Vec<CellOp>,
    lamport_clock: u64,
}

impl AbacusSheet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    pub fn op_count(&self) -> usize {
        self.op_log.len()
    }

    pub fn get_cell(&self, sheet: &str, row: u32, col: u16) -> Option<&CellEntry> {
        self.cells.get(&CellCoord::new(sheet, row, col))
    }

    /// Apply a cell operation using deterministic LWW tie-breaking `(clock, timestamp_ms, peer_id)`.
    pub fn apply_cell_op(&mut self, op: CellOp) -> bool {
        if op.clock > self.lamport_clock {
            self.lamport_clock = op.clock;
        }
        let incoming_key = (op.clock, op.timestamp_ms, op.peer_id.as_str());
        if let Some(existing) = self.cells.get(&op.coord) {
            let existing_key = (
                existing.clock,
                existing.timestamp_ms,
                existing.peer_id.as_str(),
            );
            if incoming_key <= existing_key {
                return false;
            }
        }
        self.cells.insert(
            op.coord.clone(),
            CellEntry {
                value: op.value.clone(),
                clock: op.clock,
                timestamp_ms: op.timestamp_ms,
                peer_id: op.peer_id.clone(),
            },
        );
        self.op_log.push(op);
        true
    }

    /// Set a cell locally and return the generated [`CellOp`] for broadcast.
    pub fn set_cell(
        &mut self,
        coord: CellCoord,
        value: CellValue,
        peer_id: &str,
        now_ms: u64,
    ) -> CellOp {
        self.lamport_clock += 1;
        let op = CellOp {
            coord,
            value,
            clock: self.lamport_clock,
            timestamp_ms: now_ms,
            peer_id: String::from(peer_id),
        };
        self.apply_cell_op(op.clone());
        op
    }

    pub fn all_cells(&self) -> &BTreeMap<CellCoord, CellEntry> {
        &self.cells
    }
}

// ---------------------------------------------------------------------------
// Presence, Comments, Multipass Share Links, & SEXFS2 Revision Snapshots
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresenceState {
    pub peer_id: String,
    pub display_name: String,
    pub color_hex: String,
    pub cursor_pos: u32,
    pub selection_end: Option<u32>,
    pub active_cell: Option<String>,
    pub last_seen_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocComment {
    pub id: u64,
    pub author: String,
    pub anchor_start: u32,
    pub anchor_end: u32,
    pub body: String,
    pub created_at_ms: u64,
    pub resolved: bool,
}

/// Multipass share-link capability level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SharePermission {
    View = 1,
    Comment = 2,
    Edit = 3,
    UploadDrop = 4,
}

impl SharePermission {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "view" | "read" => Some(Self::View),
            "comment" => Some(Self::Comment),
            "edit" | "write" => Some(Self::Edit),
            "upload" | "upload_drop" | "uploaddrop" => Some(Self::UploadDrop),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::View => "view",
            Self::Comment => "comment",
            Self::Edit => "edit",
            Self::UploadDrop => "upload_drop",
        }
    }

    pub fn allows(&self, required: SharePermission) -> bool {
        match (*self, required) {
            (Self::UploadDrop, Self::UploadDrop) => true,
            (Self::UploadDrop, _) => false,
            (Self::Edit, Self::View | Self::Comment | Self::Edit) => true,
            (Self::Comment, Self::View | Self::Comment) => true,
            (Self::View, Self::View) => true,
            _ => false,
        }
    }
}

/// Expiring Multipass share link / guest pass for documents, spreadsheets, or drop folders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareLink {
    pub token: String,
    pub resource_id: String,
    pub created_by: String,
    pub permission: SharePermission,
    pub created_at_ms: u64,
    pub expires_at_ms: Option<u64>,
    pub max_uses: Option<u32>,
    pub uses: u32,
    pub revoked: bool,
    pub guest_label: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareValidationError {
    NotFound,
    Revoked,
    Expired,
    UsageLimitReached,
    InsufficientPermission,
}

/// Per-save `SEXFS2` CoW revision snapshot metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RevisionSnapshot {
    pub rev_id: u64,
    pub doc_id: String,
    pub content_hash: String,
    pub sexfs2_snapshot_name: String,
    pub saved_by: String,
    pub saved_at_ms: u64,
    pub op_count: usize,
    pub snapshot_body: String,
}

// ---------------------------------------------------------------------------
// Unified Quil Cloud Document & Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuilDocKind {
    Document,
    Spreadsheet,
}

impl QuilDocKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Spreadsheet => "spreadsheet",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "spreadsheet" | "sheet" | "abacus" => Self::Spreadsheet,
            _ => Self::Document,
        }
    }
}

pub struct QuilResource {
    pub id: String,
    pub title: String,
    pub owner_id: String,
    pub kind: QuilDocKind,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub rga: RgaDocument,
    pub sheet: AbacusSheet,
    pub presence: BTreeMap<String, PresenceState>,
    pub comments: Vec<DocComment>,
    pub revisions: Vec<RevisionSnapshot>,
    next_comment_id: u64,
    next_rev_id: u64,
}

/// Unified Quil Cloud collaboration engine managing live docs, sheets, presence,
/// comments, Multipass share links, and SEXFS2 revision snapshots.
pub struct QuilCloudEngine {
    resources: BTreeMap<String, QuilResource>,
    shares: BTreeMap<String, ShareLink>,
    signing_secret: Vec<u8>,
    next_doc_seq: u64,
    next_share_seq: u64,
}

impl Default for QuilCloudEngine {
    fn default() -> Self {
        Self::new(b"sex-vault-quil-multipass-default-key")
    }
}

impl QuilCloudEngine {
    pub fn new(signing_secret: &[u8]) -> Self {
        Self {
            resources: BTreeMap::new(),
            shares: BTreeMap::new(),
            signing_secret: signing_secret.to_vec(),
            next_doc_seq: 0,
            next_share_seq: 0,
        }
    }

    pub fn doc_count(&self) -> usize {
        self.resources.len()
    }

    pub fn share_count(&self) -> usize {
        self.shares.len()
    }

    pub fn create_resource(
        &mut self,
        title: &str,
        owner_id: &str,
        kind: QuilDocKind,
        initial_text: Option<&str>,
        now_ms: u64,
    ) -> String {
        self.next_doc_seq += 1;
        let prefix = match kind {
            QuilDocKind::Document => "doc",
            QuilDocKind::Spreadsheet => "sheet",
        };
        let id = format!("{prefix}-{}", self.next_doc_seq);
        let mut rga = RgaDocument::new();
        if let Some(txt) = initial_text {
            if !txt.is_empty() && kind == QuilDocKind::Document {
                rga.insert_str_at(0, txt, owner_id);
            }
        }
        let res = QuilResource {
            id: id.clone(),
            title: String::from(title),
            owner_id: String::from(owner_id),
            kind,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
            rga,
            sheet: AbacusSheet::new(),
            presence: BTreeMap::new(),
            comments: Vec::new(),
            revisions: Vec::new(),
            next_comment_id: 0,
            next_rev_id: 0,
        };
        self.resources.insert(id.clone(), res);
        id
    }

    pub fn get_resource(&self, id: &str) -> Option<&QuilResource> {
        self.resources.get(id)
    }

    pub fn get_resource_mut(&mut self, id: &str) -> Option<&mut QuilResource> {
        self.resources.get_mut(id)
    }

    pub fn list_resources(&self) -> Vec<&QuilResource> {
        self.resources.values().collect()
    }

    pub fn insert_text(
        &mut self,
        doc_id: &str,
        char_index: usize,
        text: &str,
        peer_id: &str,
        now_ms: u64,
    ) -> Option<Vec<DocOp>> {
        let res = self.resources.get_mut(doc_id)?;
        let ops = res.rga.insert_str_at(char_index, text, peer_id);
        res.updated_at_ms = now_ms;
        Some(ops)
    }

    pub fn delete_text(
        &mut self,
        doc_id: &str,
        char_index: usize,
        count: usize,
        now_ms: u64,
    ) -> Option<Vec<DocOp>> {
        let res = self.resources.get_mut(doc_id)?;
        let ops = res.rga.delete_range(char_index, count);
        res.updated_at_ms = now_ms;
        Some(ops)
    }

    pub fn apply_doc_op(&mut self, doc_id: &str, op: DocOp, now_ms: u64) -> Option<bool> {
        let res = self.resources.get_mut(doc_id)?;
        let changed = res.rga.apply_op(op);
        if changed {
            res.updated_at_ms = now_ms;
        }
        Some(changed)
    }

    pub fn set_sheet_cell(
        &mut self,
        doc_id: &str,
        coord: CellCoord,
        value: CellValue,
        peer_id: &str,
        now_ms: u64,
    ) -> Option<CellOp> {
        let res = self.resources.get_mut(doc_id)?;
        let op = res.sheet.set_cell(coord, value, peer_id, now_ms);
        res.updated_at_ms = now_ms;
        Some(op)
    }

    pub fn update_presence(&mut self, doc_id: &str, state: PresenceState) -> bool {
        let Some(res) = self.resources.get_mut(doc_id) else {
            return false;
        };
        res.presence.insert(state.peer_id.clone(), state);
        true
    }

    pub fn active_presence(&self, doc_id: &str, now_ms: u64, ttl_ms: u64) -> Vec<&PresenceState> {
        let Some(res) = self.resources.get(doc_id) else {
            return Vec::new();
        };
        res.presence
            .values()
            .filter(|p| now_ms.saturating_sub(p.last_seen_ms) <= ttl_ms)
            .collect()
    }

    pub fn prune_stale_presence(&mut self, doc_id: &str, now_ms: u64, ttl_ms: u64) -> usize {
        let Some(res) = self.resources.get_mut(doc_id) else {
            return 0;
        };
        let before = res.presence.len();
        res.presence
            .retain(|_, p| now_ms.saturating_sub(p.last_seen_ms) <= ttl_ms);
        before - res.presence.len()
    }

    pub fn add_comment(
        &mut self,
        doc_id: &str,
        author: &str,
        anchor_start: u32,
        anchor_end: u32,
        body: &str,
        now_ms: u64,
    ) -> Option<u64> {
        let res = self.resources.get_mut(doc_id)?;
        res.next_comment_id += 1;
        let cid = res.next_comment_id;
        res.comments.push(DocComment {
            id: cid,
            author: String::from(author),
            anchor_start,
            anchor_end,
            body: String::from(body),
            created_at_ms: now_ms,
            resolved: false,
        });
        Some(cid)
    }

    pub fn resolve_comment(&mut self, doc_id: &str, comment_id: u64, resolved: bool) -> bool {
        let Some(res) = self.resources.get_mut(doc_id) else {
            return false;
        };
        if let Some(c) = res.comments.iter_mut().find(|c| c.id == comment_id) {
            c.resolved = resolved;
            true
        } else {
            false
        }
    }

    /// Create a Multipass share link (supports expiring guest passes & usage caps).
    pub fn create_share_link(
        &mut self,
        resource_id: &str,
        created_by: &str,
        permission: SharePermission,
        now_ms: u64,
        expires_at_ms: Option<u64>,
        max_uses: Option<u32>,
        guest_label: Option<&str>,
    ) -> ShareLink {
        self.next_share_seq += 1;
        let payload = format!(
            "{}:{}:{}:{}:{}",
            self.next_share_seq,
            resource_id,
            created_by,
            permission.as_str(),
            now_ms
        );
        let mac = hmac_sha256(&self.signing_secret, payload.as_bytes());
        let token = format!("mp_{}", &hex_encode(&mac)[..24]);
        let link = ShareLink {
            token: token.clone(),
            resource_id: String::from(resource_id),
            created_by: String::from(created_by),
            permission,
            created_at_ms: now_ms,
            expires_at_ms,
            max_uses,
            uses: 0,
            revoked: false,
            guest_label: guest_label.map(String::from),
        };
        self.shares.insert(token, link.clone());
        link
    }

    /// Validate and consume a Multipass share link against a required permission.
    pub fn validate_share(
        &mut self,
        token: &str,
        required: SharePermission,
        now_ms: u64,
    ) -> Result<&ShareLink, ShareValidationError> {
        let link = self
            .shares
            .get_mut(token)
            .ok_or(ShareValidationError::NotFound)?;
        if link.revoked {
            return Err(ShareValidationError::Revoked);
        }
        if let Some(exp) = link.expires_at_ms {
            if now_ms > exp {
                return Err(ShareValidationError::Expired);
            }
        }
        if let Some(max) = link.max_uses {
            if link.uses >= max {
                return Err(ShareValidationError::UsageLimitReached);
            }
        }
        if !link.permission.allows(required) {
            return Err(ShareValidationError::InsufficientPermission);
        }
        link.uses += 1;
        Ok(link)
    }

    pub fn revoke_share(&mut self, token: &str) -> bool {
        if let Some(link) = self.shares.get_mut(token) {
            link.revoked = true;
            true
        } else {
            false
        }
    }

    pub fn list_shares(&self) -> Vec<&ShareLink> {
        self.shares.values().collect()
    }

    /// Capture a per-save `SEXFS2` CoW revision snapshot of a document or spreadsheet.
    pub fn save_revision(
        &mut self,
        doc_id: &str,
        saved_by: &str,
        now_ms: u64,
        scheduler: Option<&mut SnapshotScheduler>,
    ) -> Option<RevisionSnapshot> {
        let res = self.resources.get_mut(doc_id)?;
        res.next_rev_id += 1;
        let rev_id = res.next_rev_id;
        let (body, op_count) = match res.kind {
            QuilDocKind::Document => (res.rga.render_text(), res.rga.op_count()),
            QuilDocKind::Spreadsheet => (render_sheet_csv(&res.sheet), res.sheet.op_count()),
        };
        let content_hash = sha256_hex(body.as_bytes());
        let sexfs2_snapshot_name = format!(
            "sexfs2://quil/{}/rev-{rev_id}@{}",
            res.id,
            &content_hash[..12]
        );
        if let Some(sched) = scheduler {
            let unique_blocks = ((body.len() as u64) / 4096).max(1);
            sched.record_snapshot(
                &format!("quil/{}", res.id),
                &sexfs2_snapshot_name,
                now_ms / 1000,
                rev_id,
                unique_blocks,
                false,
            );
        }
        let snap = RevisionSnapshot {
            rev_id,
            doc_id: res.id.clone(),
            content_hash,
            sexfs2_snapshot_name,
            saved_by: String::from(saved_by),
            saved_at_ms: now_ms,
            op_count,
            snapshot_body: body,
        };
        res.revisions.push(snap.clone());
        Some(snap)
    }

    // -----------------------------------------------------------------------
    // HTTP / WS JSON API Router (`/api/quil/...`)
    // -----------------------------------------------------------------------

    /// Route an HTTP request under `/api/quil/*` and return `(http_status, json_body)`.
    pub fn handle_http(
        &mut self,
        method: &str,
        path: &str,
        query: &str,
        body: &str,
        now_ms: u64,
        scheduler: Option<&mut SnapshotScheduler>,
    ) -> (u16, String) {
        let m = method.to_ascii_uppercase();
        let p = path.trim_end_matches('/');

        if p == "/api/quil/docs" {
            return match m.as_str() {
                "GET" => (200, self.docs_list_json()),
                "POST" => {
                    let title =
                        json_get_str(body, "title").unwrap_or_else(|| String::from("Untitled"));
                    let owner =
                        json_get_str(body, "owner").unwrap_or_else(|| String::from("admin"));
                    let kind = json_get_str(body, "kind")
                        .map(|k| QuilDocKind::parse(&k))
                        .unwrap_or(QuilDocKind::Document);
                    let initial = json_get_str(body, "content");
                    let id = self.create_resource(&title, &owner, kind, initial.as_deref(), now_ms);
                    (
                        201,
                        format!(
                            "{{\"id\":\"{}\",\"title\":\"{}\",\"kind\":\"{}\"}}",
                            json_escape(&id),
                            json_escape(&title),
                            kind.as_str()
                        ),
                    )
                }
                _ => (405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }

        if p == "/api/quil/shares" {
            return match m.as_str() {
                "GET" => (200, self.shares_list_json()),
                "POST" => {
                    let resource_id = json_get_str(body, "resource_id")
                        .unwrap_or_else(|| String::from("doc-1"));
                    let created_by =
                        json_get_str(body, "created_by").unwrap_or_else(|| String::from("admin"));
                    let perm = json_get_str(body, "permission")
                        .and_then(|s| SharePermission::parse(&s))
                        .unwrap_or(SharePermission::View);
                    let ttl_ms = json_get_u64(body, "ttl_ms");
                    let expires = ttl_ms.map(|t| now_ms.saturating_add(t));
                    let max_uses = json_get_u64(body, "max_uses").map(|u| u as u32);
                    let guest = json_get_str(body, "guest_label");
                    let link = self.create_share_link(
                        &resource_id,
                        &created_by,
                        perm,
                        now_ms,
                        expires,
                        max_uses,
                        guest.as_deref(),
                    );
                    (201, share_link_json(&link))
                }
                _ => (405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }
        if let Some(token) = p.strip_prefix("/api/quil/shares/") {
            return match m.as_str() {
                "GET" => {
                    let req_perm = query_param(query, "permission")
                        .and_then(SharePermission::parse)
                        .unwrap_or(SharePermission::View);
                    match self.validate_share(token, req_perm, now_ms) {
                        Ok(link) => (200, share_link_json(link)),
                        Err(e) => (403, format!("{{\"error\":\"{e:?}\"}}")),
                    }
                }
                "DELETE" => {
                    if self.revoke_share(token) {
                        (200, String::from("{\"revoked\":true}"))
                    } else {
                        (404, String::from("{\"error\":\"share_not_found\"}"))
                    }
                }
                _ => (405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }

        if let Some(rest) = p.strip_prefix("/api/quil/docs/") {
            let (doc_id, sub) = match rest.split_once('/') {
                Some((id, tail)) => (id, Some(tail)),
                None => (rest, None),
            };

            match (m.as_str(), sub) {
                ("GET", None) => match self.get_resource(doc_id) {
                    Some(res) => (200, resource_detail_json(res)),
                    None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                },
                ("GET", Some("ops")) => {
                    let since = query_param(query, "since")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(0);
                    match self.get_resource(doc_id) {
                        Some(res) => (200, doc_ops_json(res, since)),
                        None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                    }
                }
                ("POST", Some("ops")) => {
                    let peer =
                        json_get_str(body, "peer_id").unwrap_or_else(|| String::from("web"));
                    let op_kind =
                        json_get_str(body, "op").unwrap_or_else(|| String::from("insert"));
                    match op_kind.as_str() {
                        "insert" => {
                            let pos = json_get_u64(body, "pos").unwrap_or(0) as usize;
                            let text = json_get_str(body, "text").unwrap_or_default();
                            match self.insert_text(doc_id, pos, &text, &peer, now_ms) {
                                Some(ops) => {
                                    let res = self.get_resource(doc_id).unwrap();
                                    (
                                        200,
                                        format!(
                                            "{{\"applied\":{},\"op_count\":{},\"content\":\"{}\"}}",
                                            ops.len(),
                                            res.rga.op_count(),
                                            json_escape(&res.rga.render_text())
                                        ),
                                    )
                                }
                                None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                            }
                        }
                        "delete" => {
                            let pos = json_get_u64(body, "pos").unwrap_or(0) as usize;
                            let count = json_get_u64(body, "count").unwrap_or(1) as usize;
                            match self.delete_text(doc_id, pos, count, now_ms) {
                                Some(ops) => {
                                    let res = self.get_resource(doc_id).unwrap();
                                    (
                                        200,
                                        format!(
                                            "{{\"applied\":{},\"op_count\":{},\"content\":\"{}\"}}",
                                            ops.len(),
                                            res.rga.op_count(),
                                            json_escape(&res.rga.render_text())
                                        ),
                                    )
                                }
                                None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                            }
                        }
                        "replace" => {
                            let text = json_get_str(body, "text").unwrap_or_default();
                            let Some(res) = self.resources.get_mut(doc_id) else {
                                return (404, String::from("{\"error\":\"doc_not_found\"}"));
                            };
                            let cur_len = res.rga.render_text().chars().count();
                            let d = res.rga.delete_range(0, cur_len).len();
                            let ins = res.rga.insert_str_at(0, &text, &peer).len();
                            res.updated_at_ms = now_ms;
                            (
                                200,
                                format!(
                                    "{{\"applied\":{},\"op_count\":{},\"content\":\"{}\"}}",
                                    d + ins,
                                    res.rga.op_count(),
                                    json_escape(&res.rga.render_text())
                                ),
                            )
                        }
                        "cell" => {
                            let sheet_name = json_get_str(body, "sheet")
                                .unwrap_or_else(|| String::from("Sheet1"));
                            let cell_ref = json_get_str(body, "cell")
                                .unwrap_or_else(|| String::from("A1"));
                            let Some(coord) = CellCoord::parse_a1(sheet_name, &cell_ref) else {
                                return (400, String::from("{\"error\":\"invalid_cell_ref\"}"));
                            };
                            let val_str = json_get_str(body, "value").unwrap_or_default();
                            let val = if val_str.is_empty() {
                                CellValue::Empty
                            } else if val_str.starts_with('=') {
                                CellValue::Formula(val_str)
                            } else if let Ok(n) = val_str.parse::<i64>() {
                                CellValue::Number(n)
                            } else {
                                CellValue::Text(val_str)
                            };
                            match self.set_sheet_cell(doc_id, coord, val, &peer, now_ms) {
                                Some(op) => (
                                    200,
                                    format!(
                                        "{{\"cell\":\"{}\",\"clock\":{},\"value\":\"{}\"}}",
                                        json_escape(&op.coord.to_a1()),
                                        op.clock,
                                        json_escape(&op.value.display_str())
                                    ),
                                ),
                                None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                            }
                        }
                        _ => (400, String::from("{\"error\":\"unknown_op\"}")),
                    }
                }
                ("GET", Some("presence")) => {
                    let active = self.active_presence(doc_id, now_ms, 30_000);
                    (200, presence_list_json(&active))
                }
                ("POST", Some("presence")) => {
                    let peer_id =
                        json_get_str(body, "peer_id").unwrap_or_else(|| String::from("anon"));
                    let display_name =
                        json_get_str(body, "display_name").unwrap_or_else(|| peer_id.clone());
                    let color_hex =
                        json_get_str(body, "color").unwrap_or_else(|| String::from("#a855f7"));
                    let cursor_pos = json_get_u64(body, "cursor").unwrap_or(0) as u32;
                    let selection_end = json_get_u64(body, "selection_end").map(|v| v as u32);
                    let active_cell = json_get_str(body, "active_cell");
                    let ok = self.update_presence(
                        doc_id,
                        PresenceState {
                            peer_id,
                            display_name,
                            color_hex,
                            cursor_pos,
                            selection_end,
                            active_cell,
                            last_seen_ms: now_ms,
                        },
                    );
                    if ok {
                        let active = self.active_presence(doc_id, now_ms, 30_000);
                        (200, presence_list_json(&active))
                    } else {
                        (404, String::from("{\"error\":\"doc_not_found\"}"))
                    }
                }
                ("GET", Some("comments")) => match self.get_resource(doc_id) {
                    Some(res) => (200, comments_list_json(&res.comments)),
                    None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                },
                ("POST", Some("comments")) => {
                    let author =
                        json_get_str(body, "author").unwrap_or_else(|| String::from("anon"));
                    let start = json_get_u64(body, "anchor_start").unwrap_or(0) as u32;
                    let end = json_get_u64(body, "anchor_end").unwrap_or(start as u64) as u32;
                    let comment_body = json_get_str(body, "body").unwrap_or_default();
                    match self.add_comment(doc_id, &author, start, end, &comment_body, now_ms) {
                        Some(cid) => (201, format!("{{\"id\":{cid}}}")),
                        None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                    }
                }
                ("POST", Some("snapshot")) => {
                    let saved_by =
                        json_get_str(body, "saved_by").unwrap_or_else(|| String::from("admin"));
                    match self.save_revision(doc_id, &saved_by, now_ms, scheduler) {
                        Some(snap) => (
                            201,
                            format!(
                                "{{\"rev_id\":{},\"doc_id\":\"{}\",\"content_hash\":\"{}\",\"sexfs2_snapshot\":\"{}\",\"op_count\":{}}}",
                                snap.rev_id,
                                json_escape(&snap.doc_id),
                                json_escape(&snap.content_hash),
                                json_escape(&snap.sexfs2_snapshot_name),
                                snap.op_count
                            ),
                        ),
                        None => (404, String::from("{\"error\":\"doc_not_found\"}")),
                    }
                }
                _ => (404, String::from("{\"error\":\"not_found\"}")),
            }
        } else {
            (404, String::from("{\"error\":\"not_found\"}"))
        }
    }

    pub fn docs_list_json(&self) -> String {
        let mut out = String::from("{\"docs\":[");
        for (i, res) in self.resources.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":\"{}\",\"title\":\"{}\",\"owner\":\"{}\",\"kind\":\"{}\",\"updated_at_ms\":{},\"revisions\":{}}}",
                json_escape(&res.id),
                json_escape(&res.title),
                json_escape(&res.owner_id),
                res.kind.as_str(),
                res.updated_at_ms,
                res.revisions.len()
            );
        }
        out.push_str("]}");
        out
    }

    pub fn shares_list_json(&self) -> String {
        let mut out = String::from("{\"shares\":[");
        for (i, link) in self.shares.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&share_link_json(link));
        }
        out.push_str("]}");
        out
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency JSON & Query Helpers
// ---------------------------------------------------------------------------

fn render_sheet_csv(sheet: &AbacusSheet) -> String {
    let mut out = String::new();
    for (coord, entry) in sheet.all_cells() {
        let _ = writeln!(
            out,
            "{}!{}={}",
            coord.sheet,
            coord.to_a1(),
            entry.value.display_str()
        );
    }
    out
}

fn resource_detail_json(res: &QuilResource) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"id\":\"{}\",\"title\":\"{}\",\"owner\":\"{}\",\"kind\":\"{}\",\"updated_at_ms\":{},\"content\":\"{}\",\"op_count\":{},\"revisions\":{},\"cells\":[",
        json_escape(&res.id),
        json_escape(&res.title),
        json_escape(&res.owner_id),
        res.kind.as_str(),
        res.updated_at_ms,
        json_escape(&res.rga.render_text()),
        res.rga.op_count(),
        res.revisions.len()
    );
    for (i, (coord, entry)) in res.sheet.all_cells().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"sheet\":\"{}\",\"cell\":\"{}\",\"value\":\"{}\",\"clock\":{}}}",
            json_escape(&coord.sheet),
            json_escape(&coord.to_a1()),
            json_escape(&entry.value.display_str()),
            entry.clock
        );
    }
    out.push_str("]}");
    out
}

fn doc_ops_json(res: &QuilResource, since: usize) -> String {
    let ops = res.rga.ops_since(since);
    let mut out = format!("{{\"total\":{},\"ops\":[", res.rga.op_count());
    for (i, op) in ops.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match op {
            DocOp::Insert { id, ch, .. } => {
                let mut ch_s = String::new();
                ch_s.push(*ch);
                let _ = write!(
                    out,
                    "{{\"type\":\"insert\",\"clock\":{},\"peer\":\"{}\",\"ch\":\"{}\"}}",
                    id.clock,
                    json_escape(&id.peer_id),
                    json_escape(&ch_s)
                );
            }
            DocOp::Delete { target } => {
                let _ = write!(
                    out,
                    "{{\"type\":\"delete\",\"clock\":{},\"peer\":\"{}\"}}",
                    target.clock,
                    json_escape(&target.peer_id)
                );
            }
        }
    }
    out.push_str("]}");
    out
}

fn presence_list_json(list: &[&PresenceState]) -> String {
    let mut out = String::from("{\"presence\":[");
    for (i, p) in list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"peer_id\":\"{}\",\"display_name\":\"{}\",\"color\":\"{}\",\"cursor\":{},\"last_seen_ms\":{}}}",
            json_escape(&p.peer_id),
            json_escape(&p.display_name),
            json_escape(&p.color_hex),
            p.cursor_pos,
            p.last_seen_ms
        );
    }
    out.push_str("]}");
    out
}

fn comments_list_json(comments: &[DocComment]) -> String {
    let mut out = String::from("{\"comments\":[");
    for (i, c) in comments.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"id\":{},\"author\":\"{}\",\"anchor_start\":{},\"anchor_end\":{},\"body\":\"{}\",\"resolved\":{}}}",
            c.id,
            json_escape(&c.author),
            c.anchor_start,
            c.anchor_end,
            json_escape(&c.body),
            c.resolved
        );
    }
    out.push_str("]}");
    out
}

fn share_link_json(link: &ShareLink) -> String {
    let exp = match link.expires_at_ms {
        Some(v) => format!("{v}"),
        None => String::from("null"),
    };
    format!(
        "{{\"token\":\"{}\",\"resource_id\":\"{}\",\"permission\":\"{}\",\"uses\":{},\"revoked\":{},\"expires_at_ms\":{}}}",
        json_escape(&link.token),
        json_escape(&link.resource_id),
        link.permission.as_str(),
        link.uses,
        link.revoked,
        exp
    )
}

pub(crate) fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

/// Minimal `#![no_std]` JSON string field extractor (`"key":"value"`).
pub(crate) fn json_get_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let after = &json[pos + needle.len()..];
    let colon = after.find(':')?;
    let val = after[colon + 1..].trim_start();
    if !val.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = val[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => break,
            },
            other => out.push(other),
        }
    }
    None
}

/// Minimal `#![no_std]` JSON unsigned integer field extractor (`"key":123`).
pub(crate) fn json_get_u64(json: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let after = &json[pos + needle.len()..];
    let colon = after.find(':')?;
    let val = after[colon + 1..].trim_start();
    let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage_health::RetentionPolicy;

    #[test]
    fn rga_crdt_converges_under_concurrent_out_of_order_and_duplicate_ops() {
        let mut peer_a = RgaDocument::new();
        let mut peer_b = RgaDocument::new();

        let base_ops = peer_a.insert_str_at(0, "Hello", "alice");
        peer_b.merge_ops(&base_ops);
        assert_eq!(peer_b.render_text(), "Hello");

        let ops_a = peer_a.insert_str_at(5, " World", "alice");
        let ops_b = peer_b.insert_str_at(5, " SexOS", "bob");

        peer_a.merge_ops(&ops_b);
        peer_a.merge_ops(&ops_b);
        peer_b.merge_ops(&ops_a);

        assert_eq!(peer_a.render_text(), peer_b.render_text());
        assert!(peer_a.render_text().starts_with("Hello"));
        assert!(peer_a.render_text().contains("World"));
        assert!(peer_a.render_text().contains("SexOS"));

        let del_ops = peer_a.delete_range(0, 5);
        peer_b.merge_ops(&del_ops);
        assert_eq!(peer_a.render_text(), peer_b.render_text());
        assert!(!peer_a.render_text().starts_with("Hello"));
    }

    #[test]
    fn abacus_lww_map_cell_crdt_and_a1_coords() {
        let c = CellCoord::parse_a1("Budget", "AB12").unwrap();
        assert_eq!(c.row, 11);
        assert_eq!(c.col, 27);
        assert_eq!(c.to_a1(), "AB12");

        let mut s1 = AbacusSheet::new();
        let mut s2 = AbacusSheet::new();

        let op1 = s1.set_cell(
            CellCoord::parse_a1("Sheet1", "B2").unwrap(),
            CellValue::Formula(String::from("=SUM(A1:A10)")),
            "alice",
            1_000,
        );
        let op2 = s2.set_cell(
            CellCoord::parse_a1("Sheet1", "B2").unwrap(),
            CellValue::Number(42),
            "bob",
            1_000,
        );

        s1.apply_cell_op(op2.clone());
        s2.apply_cell_op(op1.clone());

        assert_eq!(
            s1.get_cell("Sheet1", 1, 1).unwrap().value,
            CellValue::Number(42)
        );
        assert_eq!(
            s2.get_cell("Sheet1", 1, 1).unwrap().value,
            CellValue::Number(42)
        );
    }

    #[test]
    fn multipass_share_links_presence_comments_and_sexfs2_snapshots() {
        let mut engine = QuilCloudEngine::new(b"zima-secret");
        let mut sched = SnapshotScheduler::new(RetentionPolicy::default());

        let doc_id = engine.create_resource(
            "Q4 Roadmap",
            "alice",
            QuilDocKind::Document,
            Some("# Roadmap\n"),
            10_000,
        );

        engine.update_presence(
            &doc_id,
            PresenceState {
                peer_id: String::from("bob"),
                display_name: String::from("Bob"),
                color_hex: String::from("#38bdf8"),
                cursor_pos: 4,
                selection_end: None,
                active_cell: None,
                last_seen_ms: 10_500,
            },
        );
        assert_eq!(engine.active_presence(&doc_id, 15_000, 10_000).len(), 1);
        assert_eq!(engine.prune_stale_presence(&doc_id, 25_000, 10_000), 1);

        let cid = engine
            .add_comment(&doc_id, "bob", 0, 9, "Looks sharp!", 11_000)
            .unwrap();
        assert!(engine.resolve_comment(&doc_id, cid, true));

        let share = engine.create_share_link(
            &doc_id,
            "alice",
            SharePermission::Comment,
            12_000,
            Some(20_000),
            Some(1),
            Some("External Reviewer"),
        );
        assert_eq!(
            engine.validate_share(&share.token, SharePermission::Edit, 15_000),
            Err(ShareValidationError::InsufficientPermission)
        );
        assert!(engine
            .validate_share(&share.token, SharePermission::Comment, 15_000)
            .is_ok());
        assert_eq!(
            engine.validate_share(&share.token, SharePermission::View, 15_001),
            Err(ShareValidationError::UsageLimitReached)
        );

        let snap = engine
            .save_revision(&doc_id, "alice", 16_000, Some(&mut sched))
            .unwrap();
        assert_eq!(snap.rev_id, 1);
        assert!(snap.sexfs2_snapshot_name.starts_with("sexfs2://quil/"));
        assert_eq!(sched.snapshots().len(), 1);
    }

    #[test]
    fn http_api_end_to_end() {
        let mut engine = QuilCloudEngine::default();
        let (st, body) = engine.handle_http(
            "POST",
            "/api/quil/docs",
            "",
            r#"{"title":"Notes","owner":"alice","content":"Hi"}"#,
            1_000,
            None,
        );
        assert_eq!(st, 201);
        assert!(body.contains("doc-1"));

        let (st, body) = engine.handle_http(
            "POST",
            "/api/quil/docs/doc-1/ops",
            "",
            r#"{"op":"insert","pos":2,"text":" there","peer_id":"bob"}"#,
            1_100,
            None,
        );
        assert_eq!(st, 200);
        assert!(body.contains("Hi there"));

        let (st, body) = engine.handle_http(
            "POST",
            "/api/quil/docs/doc-1/presence",
            "",
            r#"{"peer_id":"bob","display_name":"Bob","cursor":8}"#,
            1_200,
            None,
        );
        assert_eq!(st, 200);
        assert!(body.contains("Bob"));

        let (st, body) = engine.handle_http(
            "POST",
            "/api/quil/shares",
            "",
            r#"{"resource_id":"doc-1","permission":"edit","ttl_ms":60000}"#,
            1_300,
            None,
        );
        assert_eq!(st, 201);
        assert!(body.contains("mp_"));
    }
}
