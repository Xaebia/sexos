// SPDX-License-Identifier: Apache-2.0
//! Frozen `soma-contract` v0.1 data structures, strict schema validators,
//! canonical content hashing, Ed25519 signing/verification, craft verification,
//! and receipt gate evaluation.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::blake3::{self, parse_blake3, DIGEST_LEN};
use crate::ed25519;
use crate::error::SomaError;
use crate::jcs::{self, JsonObject, JsonValue};
use crate::toml;

/// Frozen contract version spoken by this engine.
pub const CONTRACT_VERSION: &str = "0.1";

pub const SCHEMA_MANIFEST: &str = "soma.manifest/0.1";
pub const SCHEMA_EPOCH: &str = "soma.epoch/0.1";
pub const SCHEMA_CRAFT: &str = "soma.craft/0.1";
pub const SCHEMA_EVAL_REPORT: &str = "soma.eval_report/0.1";
pub const SCHEMA_RECEIPT: &str = "soma.receipt/0.1";

/// Unsafe executable or pickle-capable file extensions forbidden in `.craft` bundles (Rule 2).
pub const UNSAFE_CRAFT_SUFFIXES: &[&str] = &[
    ".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".py", ".pyc", ".so", ".dylib", ".sh",
    ".joblib", ".dll", ".exe",
];

/// Supported document kinds in `soma-contract` v0.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentKind {
    Manifest,
    Epoch,
    Craft,
    EvalReport,
    Receipt,
}

impl DocumentKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manifest => "manifest",
            Self::Epoch => "epoch",
            Self::Craft => "craft",
            Self::EvalReport => "eval_report",
            Self::Receipt => "receipt",
        }
    }

    pub fn schema_id(self) -> &'static str {
        match self {
            Self::Manifest => SCHEMA_MANIFEST,
            Self::Epoch => SCHEMA_EPOCH,
            Self::Craft => SCHEMA_CRAFT,
            Self::EvalReport => SCHEMA_EVAL_REPORT,
            Self::Receipt => SCHEMA_RECEIPT,
        }
    }
}

/// Optional Ed25519 signature block present on any contract document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignatureBlock {
    pub alg: String,
    pub public_key: String,
    pub value: String,
}

/// Base model reference (`[spine]` in epoch, `[base]` in craft/receipt).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseModelRef {
    pub model_id: String,
    pub hash: String,
    pub quantization: Option<String>,
    pub revision: Option<String>,
}

/// Mount policy for crafts and handbooks in an epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MountPolicy {
    Always,
    OnDemand,
}

/// Craft or handbook reference in `epochs/epoch_NNNN.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochModuleRef {
    pub name: String,
    pub version: String,
    pub hash: String,
    pub path: Option<String>,
    pub mount: Option<MountPolicy>,
}

/// Optional world-model reference inside an epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldModelRef {
    pub name: String,
    pub hash: String,
}

/// Attestation trust tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AttestationLevel {
    SelfClaim,
    Hub,
    ThirdParty,
}

impl AttestationLevel {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "self" => Some(Self::SelfClaim),
            "hub" => Some(Self::Hub),
            "third_party" => Some(Self::ThirdParty),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SelfClaim => "self",
            Self::Hub => "hub",
            Self::ThirdParty => "third_party",
        }
    }
}

/// Receipt reference embedded in `soma.epoch/0.1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochReceiptRef {
    pub hash: String,
    pub path: Option<String>,
    pub suite: Option<String>,
    pub level: Option<AttestationLevel>,
}

/// `manifest.toml` (`soma.manifest/0.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ManifestDoc {
    pub schema: String,
    pub bundle: String,
    pub active_epoch: u64,
    pub active_epoch_hash: String,
    pub previous_epoch: Option<u64>,
    pub updated_at: String,
    pub signature: Option<SignatureBlock>,
    pub ext: Option<JsonObject>,
}

/// `epochs/epoch_NNNN.toml` (`soma.epoch/0.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct EpochDoc {
    pub schema: String,
    pub epoch: u64,
    pub parent: Option<u64>,
    pub parent_hash: Option<String>,
    pub created_at: String,
    pub reason: Option<String>,
    pub spine: BaseModelRef,
    pub world_model: Option<WorldModelRef>,
    pub crafts: Vec<EpochModuleRef>,
    pub handbooks: Vec<EpochModuleRef>,
    pub receipts: Vec<EpochReceiptRef>,
    pub scores: BTreeMap<String, f64>,
    pub signature: Option<SignatureBlock>,
    pub ext: Option<JsonObject>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CraftKind {
    Lora,
    EgmSolver,
    SsmMemory,
    Other,
}

impl CraftKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "lora" => Some(Self::Lora),
            "egm_solver" => Some(Self::EgmSolver),
            "ssm_memory" => Some(Self::SsmMemory),
            "other" => Some(Self::Other),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::EgmSolver => "egm_solver",
            Self::SsmMemory => "ssm_memory",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterFormat {
    MlxLora,
    PeftLora,
}

impl AdapterFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "mlx-lora" => Some(Self::MlxLora),
            "peft-lora" => Some(Self::PeftLora),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MlxLora => "mlx-lora",
            Self::PeftLora => "peft-lora",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CraftAdapter {
    pub format: AdapterFormat,
    pub rank: u64,
    pub alpha: f64,
    pub target_modules: Vec<String>,
    pub layers: Option<String>,
    pub fused: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftRuntime {
    pub id: String,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CraftFileRole {
    Weights,
    RouterTrigger,
    Config,
    Doc,
    Other,
}

impl CraftFileRole {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "weights" => Some(Self::Weights),
            "router_trigger" => Some(Self::RouterTrigger),
            "config" => Some(Self::Config),
            "doc" => Some(Self::Doc),
            "other" => Some(Self::Other),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftFileEntry {
    pub path: String,
    pub size: u64,
    pub hash: String,
    pub role: Option<CraftFileRole>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftRouter {
    pub domains: Vec<String>,
    pub keywords: Vec<String>,
    pub trigger_vec: Option<String>,
    pub embedding_model: Option<String>,
    pub exclusive_group: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftParentRef {
    pub name: String,
    pub version: String,
    pub hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftProvenance {
    pub author: Option<String>,
    pub parents: Vec<CraftParentRef>,
    pub method: Option<String>,
    pub recipe_hash: Option<String>,
    pub data: Option<String>,
    pub data_hash: Option<String>,
    pub tool: Option<String>,
}

/// `<name>.craft/craft.toml` (`soma.craft/0.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct CraftDoc {
    pub schema: String,
    pub name: String,
    pub version: String,
    pub kind: CraftKind,
    pub description: Option<String>,
    pub license: String,
    pub created_at: Option<String>,
    pub base: BaseModelRef,
    pub adapter: Option<CraftAdapter>,
    pub runtime: Option<CraftRuntime>,
    pub files: Vec<CraftFileEntry>,
    pub router: Option<CraftRouter>,
    pub provenance: Option<CraftProvenance>,
    pub signature: Option<SignatureBlock>,
    pub ext: Option<JsonObject>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuiteVisibility {
    Public,
    Hidden,
}

impl SuiteVisibility {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "public" => Some(Self::Public),
            "hidden" => Some(Self::Hidden),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteInfo {
    pub id: String,
    pub version: String,
    pub hash: String,
    pub visibility: SuiteVisibility,
    pub tasks: Option<u64>,
    pub rotation: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    pub temperature: Option<f64>,
    pub seed: Option<i64>,
    pub max_tokens: Option<i64>,
    pub samples: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalTarget {
    pub model: String,
    pub base_hash: Option<String>,
    pub crafts: Vec<String>,
    pub sampling: Option<SamplingConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxInfo {
    pub kind: String,
    pub network: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalEnvironment {
    pub runner: String,
    pub prompt_format: Option<String>,
    pub os: Option<String>,
    pub arch: Option<String>,
    pub hardware: Option<String>,
    pub tools: BTreeMap<String, String>,
    pub sandbox: SandboxInfo,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalTaskOutcome {
    pub id: String,
    pub score: f64,
    pub hash: Option<String>,
    pub kind: Option<String>,
    pub failure: Option<String>,
    pub duration_s: Option<f64>,
}

/// Eval report (`soma.eval_report/0.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReportDoc {
    pub schema: String,
    pub suite: SuiteInfo,
    pub target: EvalTarget,
    pub environment: EvalEnvironment,
    pub metrics: BTreeMap<String, f64>,
    pub tasks: Option<Vec<EvalTaskOutcome>>,
    pub started_at: String,
    pub finished_at: String,
    pub signature: Option<SignatureBlock>,
    pub ext: Option<JsonObject>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectKind {
    Craft,
    Epoch,
    Base,
}

impl SubjectKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "craft" => Some(Self::Craft),
            "epoch" => Some(Self::Epoch),
            "base" => Some(Self::Base),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptSubject {
    pub kind: SubjectKind,
    pub name: String,
    pub version: Option<String>,
    pub hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptAttestation {
    pub level: AttestationLevel,
    pub verifier_id: String,
    pub sandbox: Option<SandboxInfo>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReceiptResults {
    pub primary_metric: String,
    pub baseline: BTreeMap<String, f64>,
    pub candidate: BTreeMap<String, f64>,
    pub baseline_report: Option<String>,
    pub candidate_report: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GatePolicy {
    pub min_delta: f64,
    pub max_regression: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReceiptGate {
    pub passed: bool,
    pub policy: GatePolicy,
    pub reasons: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReproduceInfo {
    pub command: Option<String>,
    pub eval_repo: Option<String>,
    pub eval_commit: Option<String>,
}

/// Receipt (`soma.receipt/0.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReceiptDoc {
    pub schema: String,
    pub subject: ReceiptSubject,
    pub base: BaseModelRef,
    pub suite: SuiteInfo,
    pub attestation: ReceiptAttestation,
    pub results: ReceiptResults,
    pub gate: ReceiptGate,
    pub reproduce: Option<ReproduceInfo>,
    pub issued_at: String,
    pub signature: Option<SignatureBlock>,
    pub ext: Option<JsonObject>,
}

/// Any validated `soma-contract` v0.1 document.
#[derive(Debug, Clone, PartialEq)]
pub enum SomaDocument {
    Manifest(ManifestDoc),
    Epoch(EpochDoc),
    Craft(CraftDoc),
    EvalReport(EvalReportDoc),
    Receipt(ReceiptDoc),
}

// ------------------------------------------------------------------ Hashing & Signing

/// Returns the document kind from a `JsonValue` object, strictly rejecting unknown kinds
/// and unsupported contract versions.
pub fn kind_of(doc: &JsonValue) -> Result<DocumentKind, SomaError> {
    let obj = doc
        .as_object()
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from("document must be an object")))?;
    let schema = obj
        .get("schema")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from("missing schema string")))?;
    let rest = schema
        .strip_prefix("soma.")
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from(schema)))?;
    let (kind_str, ver) = rest
        .split_once('/')
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from(schema)))?;
    let kind = match kind_str {
        "manifest" => DocumentKind::Manifest,
        "epoch" => DocumentKind::Epoch,
        "craft" => DocumentKind::Craft,
        "eval_report" => DocumentKind::EvalReport,
        "receipt" => DocumentKind::Receipt,
        _ => return Err(SomaError::UnknownDocumentKind(String::from(kind_str))),
    };
    if ver != CONTRACT_VERSION {
        return Err(SomaError::UnsupportedSchemaVersion {
            expected: CONTRACT_VERSION,
            found: String::from(ver),
        });
    }
    Ok(kind)
}

/// Computes the raw 32-byte BLAKE3-256 content digest of a contract document
/// (dropping top-level `signature`, canonicalizing via RFC 8785, hashing UTF-8 bytes).
pub fn content_digest_raw(doc: &JsonValue) -> Result<[u8; DIGEST_LEN], SomaError> {
    let obj = doc
        .as_object()
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from("document must be an object")))?;
    let mut stripped = JsonObject::new();
    for (k, v) in obj {
        if k != "signature" {
            stripped.insert(k.clone(), v.clone());
        }
    }
    let canon = jcs::canonical_json(&JsonValue::Object(stripped))?;
    Ok(blake3::hash_raw(&canon))
}

/// Computes `"blake3:<64-hex>"` content hash of a contract document.
pub fn content_hash(doc: &JsonValue) -> Result<String, SomaError> {
    Ok(blake3::format_blake3(&content_digest_raw(doc)?))
}

/// Signs a contract document value with a 32-byte Ed25519 private seed, returning
/// a new `JsonValue` with the `[signature]` table populated.
pub fn sign_document_value(doc: &JsonValue, private_seed: &[u8; 32]) -> Result<JsonValue, SomaError> {
    let kind = kind_of(doc)?;
    let obj = doc
        .as_object()
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from("document must be an object")))?;
    let digest = content_digest_raw(doc)?;
    let preimage = ed25519::build_signing_preimage(kind.schema_id(), &digest);
    let pk = ed25519::public_key_from_seed(private_seed);
    let sig = ed25519::sign(private_seed, &preimage);

    let mut sig_obj = JsonObject::new();
    sig_obj.insert(String::from("alg"), JsonValue::String(String::from("ed25519")));
    sig_obj.insert(
        String::from("public_key"),
        JsonValue::String(ed25519::format_public_key(&pk)),
    );
    sig_obj.insert(
        String::from("value"),
        JsonValue::String(ed25519::format_signature_hex(&sig)),
    );

    let mut out = JsonObject::new();
    for (k, v) in obj {
        if k != "signature" {
            out.insert(k.clone(), v.clone());
        }
    }
    out.insert(String::from("signature"), JsonValue::Object(sig_obj));
    Ok(JsonValue::Object(out))
}

/// Verifies a document's Ed25519 signature against `trusted_keys` (if `Some`),
/// returning the signer's `"ed25519:<hex>"` public key string.
pub fn verify_document_signature(
    doc: &JsonValue,
    trusted_keys: Option<&[&str]>,
) -> Result<String, SomaError> {
    let kind = kind_of(doc)?;
    let obj = doc
        .as_object()
        .ok_or_else(|| SomaError::SignatureError(String::from("document must be an object")))?;
    let sig_val = obj
        .get("signature")
        .ok_or_else(|| SomaError::SignatureError(String::from("document is not signed")))?;
    let sig_block = parse_signature_block("signature", sig_val)?;

    if let Some(trusted) = trusted_keys {
        if !trusted.iter().any(|&k| k == sig_block.public_key) {
            return Err(SomaError::SignatureError(format!(
                "signer {} is not trusted",
                sig_block.public_key
            )));
        }
    }

    let pk = ed25519::parse_public_key(&sig_block.public_key)?;
    let sig = ed25519::parse_signature_hex(&sig_block.value)?;
    let digest = content_digest_raw(doc)?;
    let preimage = ed25519::build_signing_preimage(kind.schema_id(), &digest);
    ed25519::verify(&pk, &preimage, &sig)?;
    Ok(sig_block.public_key)
}

// ------------------------------------------------------------------ Document Parsing & Validation

/// Parses and validates a JSON contract document.
pub fn parse_and_validate_json(
    input: &str,
    expected_kind: Option<DocumentKind>,
) -> Result<(SomaDocument, JsonValue), SomaError> {
    let val = jcs::parse_json(input)?;
    let doc = validate_value(&val, expected_kind)?;
    Ok((doc, val))
}

/// Parses and validates a TOML contract document.
pub fn parse_and_validate_toml(
    input: &str,
    expected_kind: Option<DocumentKind>,
) -> Result<(SomaDocument, JsonValue), SomaError> {
    let val = toml::parse_toml(input)?;
    let doc = validate_value(&val, expected_kind)?;
    Ok((doc, val))
}

/// Validates a [`JsonValue`] against frozen `soma-contract` v0.1 schemas.
pub fn validate_value(
    doc: &JsonValue,
    expected_kind: Option<DocumentKind>,
) -> Result<SomaDocument, SomaError> {
    let actual = kind_of(doc)?;
    if let Some(exp) = expected_kind {
        if exp != actual {
            return Err(SomaError::UnexpectedDocumentKind {
                expected: exp.as_str(),
                found: String::from(actual.as_str()),
            });
        }
    }
    let obj = doc
        .as_object()
        .ok_or_else(|| SomaError::MalformedSchemaField(String::from("document must be an object")))?;

    match actual {
        DocumentKind::Manifest => Ok(SomaDocument::Manifest(validate_manifest(obj)?)),
        DocumentKind::Epoch => Ok(SomaDocument::Epoch(validate_epoch(obj)?)),
        DocumentKind::Craft => Ok(SomaDocument::Craft(validate_craft(obj)?)),
        DocumentKind::EvalReport => Ok(SomaDocument::EvalReport(validate_eval_report(obj)?)),
        DocumentKind::Receipt => Ok(SomaDocument::Receipt(validate_receipt(obj)?)),
    }
}

// ------------------------------------------------------------------ Individual Schema Validators

fn validate_manifest(obj: &JsonObject) -> Result<ManifestDoc, SomaError> {
    reject_unknown_keys(
        "<root>",
        obj,
        &[
            "schema",
            "bundle",
            "active_epoch",
            "active_epoch_hash",
            "previous_epoch",
            "updated_at",
            "signature",
            "ext",
        ],
    )?;

    let schema = req_str(obj, "<root>", "schema")?;
    let bundle = req_slug(obj, "<root>", "bundle")?;
    let active_epoch = req_u64(obj, "<root>", "active_epoch")?;
    let active_epoch_hash = req_blake3(obj, "<root>", "active_epoch_hash")?;
    let previous_epoch = opt_u64(obj, "<root>", "previous_epoch")?;
    let updated_at = req_rfc3339(obj, "<root>", "updated_at")?;
    let signature = opt_signature(obj)?;
    let ext = opt_ext(obj)?;

    Ok(ManifestDoc {
        schema,
        bundle,
        active_epoch,
        active_epoch_hash,
        previous_epoch,
        updated_at,
        signature,
        ext,
    })
}

fn validate_epoch(obj: &JsonObject) -> Result<EpochDoc, SomaError> {
    reject_unknown_keys(
        "<root>",
        obj,
        &[
            "schema",
            "epoch",
            "parent",
            "parent_hash",
            "created_at",
            "reason",
            "spine",
            "world_model",
            "crafts",
            "handbooks",
            "receipts",
            "scores",
            "signature",
            "ext",
        ],
    )?;

    let schema = req_str(obj, "<root>", "schema")?;
    let epoch = req_u64(obj, "<root>", "epoch")?;
    let parent = opt_u64(obj, "<root>", "parent")?;
    let parent_hash = opt_blake3(obj, "<root>", "parent_hash")?;
    if parent.is_some() && parent_hash.is_none() {
        return Err(SomaError::MissingRequiredField {
            path: String::from("<root>"),
            field: "parent_hash",
        });
    }
    let created_at = req_rfc3339(obj, "<root>", "created_at")?;
    let reason = opt_str(obj, "<root>", "reason")?;
    let spine = parse_base_ref("spine", req_obj(obj, "<root>", "spine")?)?;
    let world_model = match obj.get("world_model") {
        None => None,
        Some(v) => Some(parse_world_model("world_model", as_obj("world_model", v)?)?),
    };
    let crafts = opt_epoch_modules(obj, "crafts")?;
    let handbooks = opt_epoch_modules(obj, "handbooks")?;
    let receipts = opt_epoch_receipts(obj)?;
    let scores = opt_number_map(obj, "<root>", "scores")?;
    let signature = opt_signature(obj)?;
    let ext = opt_ext(obj)?;

    Ok(EpochDoc {
        schema,
        epoch,
        parent,
        parent_hash,
        created_at,
        reason,
        spine,
        world_model,
        crafts,
        handbooks,
        receipts,
        scores,
        signature,
        ext,
    })
}

fn validate_craft(obj: &JsonObject) -> Result<CraftDoc, SomaError> {
    reject_unknown_keys(
        "<root>",
        obj,
        &[
            "schema",
            "name",
            "version",
            "kind",
            "description",
            "license",
            "created_at",
            "base",
            "adapter",
            "runtime",
            "files",
            "router",
            "provenance",
            "signature",
            "ext",
        ],
    )?;

    let schema = req_str(obj, "<root>", "schema")?;
    let name = req_slug(obj, "<root>", "name")?;
    let version = req_semver(obj, "<root>", "version")?;
    let kind_str = req_str(obj, "<root>", "kind")?;
    let kind = CraftKind::parse(&kind_str).ok_or_else(|| SomaError::InvalidField {
        path: String::from("kind"),
        detail: format!("invalid craft kind '{kind_str}'"),
    })?;
    let description = opt_str(obj, "<root>", "description")?;
    let license = req_str(obj, "<root>", "license")?;
    let created_at = opt_rfc3339(obj, "<root>", "created_at")?;
    let base = parse_base_ref("base", req_obj(obj, "<root>", "base")?)?;

    let adapter = match obj.get("adapter") {
        None => None,
        Some(v) => Some(parse_craft_adapter("adapter", as_obj("adapter", v)?)?),
    };
    let runtime = match obj.get("runtime") {
        None => None,
        Some(v) => Some(parse_craft_runtime("runtime", as_obj("runtime", v)?)?),
    };

    if kind == CraftKind::Lora && adapter.is_none() {
        return Err(SomaError::MissingRequiredField {
            path: String::from("<root>"),
            field: "adapter",
        });
    }
    if kind != CraftKind::Lora && runtime.is_none() {
        return Err(SomaError::MissingRequiredField {
            path: String::from("<root>"),
            field: "runtime",
        });
    }

    let files_arr = req_arr(obj, "<root>", "files")?;
    if files_arr.is_empty() {
        return Err(SomaError::InvalidField {
            path: String::from("files"),
            detail: String::from("files array must contain at least 1 entry"),
        });
    }
    let mut files = Vec::with_capacity(files_arr.len());
    for (idx, item) in files_arr.iter().enumerate() {
        let p = format!("files[{idx}]");
        files.push(parse_craft_file(&p, as_obj(&p, item)?)?);
    }

    let router = match obj.get("router") {
        None => None,
        Some(v) => Some(parse_craft_router("router", as_obj("router", v)?)?),
    };
    let provenance = match obj.get("provenance") {
        None => None,
        Some(v) => Some(parse_craft_provenance("provenance", as_obj("provenance", v)?)?),
    };
    let signature = opt_signature(obj)?;
    let ext = opt_ext(obj)?;

    Ok(CraftDoc {
        schema,
        name,
        version,
        kind,
        description,
        license,
        created_at,
        base,
        adapter,
        runtime,
        files,
        router,
        provenance,
        signature,
        ext,
    })
}

fn validate_eval_report(obj: &JsonObject) -> Result<EvalReportDoc, SomaError> {
    reject_unknown_keys(
        "<root>",
        obj,
        &[
            "schema",
            "suite",
            "target",
            "environment",
            "metrics",
            "tasks",
            "started_at",
            "finished_at",
            "signature",
            "ext",
        ],
    )?;

    let schema = req_str(obj, "<root>", "schema")?;
    let suite = parse_suite_info("suite", req_obj(obj, "<root>", "suite")?)?;
    let target = parse_eval_target("target", req_obj(obj, "<root>", "target")?)?;
    let environment = parse_eval_env("environment", req_obj(obj, "<root>", "environment")?)?;
    let metrics = req_number_map(obj, "<root>", "metrics")?;
    let tasks = match obj.get("tasks") {
        None => None,
        Some(v) => {
            let arr = as_arr("tasks", v)?;
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let p = format!("tasks[{idx}]");
                out.push(parse_eval_task(&p, as_obj(&p, item)?)?);
            }
            Some(out)
        }
    };
    let started_at = req_rfc3339(obj, "<root>", "started_at")?;
    let finished_at = req_rfc3339(obj, "<root>", "finished_at")?;
    let signature = opt_signature(obj)?;
    let ext = opt_ext(obj)?;

    Ok(EvalReportDoc {
        schema,
        suite,
        target,
        environment,
        metrics,
        tasks,
        started_at,
        finished_at,
        signature,
        ext,
    })
}

fn validate_receipt(obj: &JsonObject) -> Result<ReceiptDoc, SomaError> {
    reject_unknown_keys(
        "<root>",
        obj,
        &[
            "schema",
            "subject",
            "base",
            "suite",
            "attestation",
            "results",
            "gate",
            "reproduce",
            "issued_at",
            "signature",
            "ext",
        ],
    )?;

    let schema = req_str(obj, "<root>", "schema")?;
    let subject = parse_receipt_subject("subject", req_obj(obj, "<root>", "subject")?)?;
    let base = parse_base_ref("base", req_obj(obj, "<root>", "base")?)?;
    let suite = parse_suite_info("suite", req_obj(obj, "<root>", "suite")?)?;
    let attestation = parse_receipt_attestation("attestation", req_obj(obj, "<root>", "attestation")?)?;
    let results = parse_receipt_results("results", req_obj(obj, "<root>", "results")?)?;
    let gate = parse_receipt_gate("gate", req_obj(obj, "<root>", "gate")?)?;
    let reproduce = match obj.get("reproduce") {
        None => None,
        Some(v) => Some(parse_reproduce("reproduce", as_obj("reproduce", v)?)?),
    };
    let issued_at = req_rfc3339(obj, "<root>", "issued_at")?;
    let signature = opt_signature(obj)?;
    let ext = opt_ext(obj)?;

    Ok(ReceiptDoc {
        schema,
        subject,
        base,
        suite,
        attestation,
        results,
        gate,
        reproduce,
        issued_at,
        signature,
        ext,
    })
}

// ------------------------------------------------------------------ Craft Verification & Gate

/// Verifies a craft manifest's invariants (Rule 1 base pinning, Rule 2 data-only extensions,
/// Rule 3 exact file list & hashes against provided `(path, bytes)` payload slices, and optional signature).
pub fn verify_craft_bundle(
    craft_value: &JsonValue,
    payload_files: &[(&str, &[u8])],
    expect_craft_hash: Option<&str>,
    expect_base_hash: Option<&str>,
    trusted_keys: Option<&[&str]>,
) -> Result<CraftDoc, SomaError> {
    let craft = match validate_value(craft_value, Some(DocumentKind::Craft))? {
        SomaDocument::Craft(c) => c,
        _ => unreachable!(),
    };
    let actual_hash = content_hash(craft_value)?;
    if let Some(exp) = expect_craft_hash {
        if actual_hash != exp {
            return Err(SomaError::CraftVerificationFailed(format!(
                "craft hash {actual_hash} != expected {exp}"
            )));
        }
    }
    if let Some(base_exp) = expect_base_hash {
        if craft.base.hash != base_exp {
            return Err(SomaError::MountRejected(format!(
                "craft {} built for base {}, expected {}",
                craft.name, craft.base.hash, base_exp
            )));
        }
    }

    let mut declared: BTreeMap<&str, &CraftFileEntry> = BTreeMap::new();
    for f in &craft.files {
        if declared.insert(f.path.as_str(), f).is_some() {
            return Err(SomaError::DuplicateFilePath(f.path.clone()));
        }
        if has_unsafe_suffix(&f.path) {
            return Err(SomaError::UnsafeCraftFormat(f.path.clone()));
        }
    }

    let mut actual: BTreeMap<&str, &[u8]> = BTreeMap::new();
    for &(path, bytes) in payload_files {
        if has_unsafe_suffix(path) {
            return Err(SomaError::UnsafeCraftFormat(String::from(path)));
        }
        if actual.insert(path, bytes).is_some() {
            return Err(SomaError::DuplicateFilePath(String::from(path)));
        }
    }

    for (&path, entry) in &declared {
        let Some(&bytes) = actual.get(path) else {
            return Err(SomaError::CraftVerificationFailed(format!(
                "missing declared craft file: {path}"
            )));
        };
        if bytes.len() as u64 != entry.size {
            return Err(SomaError::CraftVerificationFailed(format!(
                "size mismatch for {path}: expected {}, got {}",
                entry.size,
                bytes.len()
            )));
        }
        let digest = blake3::hash_bytes(bytes);
        if digest != entry.hash {
            return Err(SomaError::CraftVerificationFailed(format!(
                "hash mismatch for {path}: expected {}, got {digest}",
                entry.hash
            )));
        }
    }

    for &path in actual.keys() {
        if !declared.contains_key(path) {
            return Err(SomaError::CraftVerificationFailed(format!(
                "undeclared file in craft payload: {path}"
            )));
        }
    }

    if craft.signature.is_some() || trusted_keys.is_some() {
        verify_document_signature(craft_value, trusted_keys)?;
    }

    Ok(craft)
}

/// Checks whether a path ends with any forbidden executable or pickle-capable suffix.
pub fn has_unsafe_suffix(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    UNSAFE_CRAFT_SUFFIXES.iter().any(|suf| lower.ends_with(suf))
}

/// Evaluates the frozen `soma-contract` v0.1 gate rule:
/// - `candidate[primary] - baseline[primary] >= min_delta`
/// - no other baseline metric drops by more than `max_regression` (missing = fail).
pub fn evaluate_gate(
    baseline: &BTreeMap<String, f64>,
    candidate: &BTreeMap<String, f64>,
    primary_metric: &str,
    min_delta: f64,
    max_regression: f64,
) -> (bool, Vec<String>) {
    let mut reasons = Vec::new();
    let (Some(&b_prim), Some(&c_prim)) = (baseline.get(primary_metric), candidate.get(primary_metric))
    else {
        reasons.push(format!(
            "primary metric '{primary_metric}' missing from results"
        ));
        return (false, reasons);
    };

    let eps = 1e-12_f64;
    let delta = c_prim - b_prim;
    if delta + eps < min_delta {
        reasons.push(format!(
            "{primary_metric}: gained {delta:+.4}, needs {min_delta:+.4}"
        ));
    }

    for (metric, &b_val) in baseline {
        if metric == primary_metric {
            continue;
        }
        match candidate.get(metric) {
            None => reasons.push(format!("{metric}: missing from candidate")),
            Some(&c_val) => {
                let drop = b_val - c_val;
                if drop > max_regression + eps {
                    reasons.push(format!(
                        "{metric}: dropped {drop:.4}, limit {max_regression:.4}"
                    ));
                }
            }
        }
    }

    (reasons.is_empty(), reasons)
}

/// Verifies a `soma.receipt/0.1` against an expected `subject_hash` and `base_hash`,
/// asserting schema validity, subject/base hash equality, gate self-consistency, and `gate.passed == true`.
pub fn verify_receipt_for_promotion(
    receipt_value: &JsonValue,
    subject_hash: &str,
    base_hash: &str,
    min_level: AttestationLevel,
    trusted_keys: Option<&[&str]>,
) -> Result<ReceiptDoc, SomaError> {
    let receipt = match validate_value(receipt_value, Some(DocumentKind::Receipt))? {
        SomaDocument::Receipt(r) => r,
        _ => unreachable!(),
    };
    if receipt.subject.hash != subject_hash {
        return Err(SomaError::ReceiptGateError(format!(
            "receipt is for subject {}, expected {subject_hash}",
            receipt.subject.hash
        )));
    }
    if receipt.base.hash != base_hash {
        return Err(SomaError::ReceiptGateError(format!(
            "receipt measured on base {}, expected {base_hash}",
            receipt.base.hash
        )));
    }
    if receipt.attestation.level < min_level {
        return Err(SomaError::ReceiptGateError(format!(
            "receipt attestation level '{}' below required '{}'",
            receipt.attestation.level.as_str(),
            min_level.as_str()
        )));
    }

    let (ok, reasons) = evaluate_gate(
        &receipt.results.baseline,
        &receipt.results.candidate,
        &receipt.results.primary_metric,
        receipt.gate.policy.min_delta,
        receipt.gate.policy.max_regression,
    );
    if receipt.gate.passed != ok {
        return Err(SomaError::ReceiptGateError(String::from(
            "receipt gate.passed contradicts its own metrics/policy",
        )));
    }
    if !receipt.gate.passed {
        return Err(SomaError::ReceiptGateError(format!(
            "receipt gate did not pass: {}",
            reasons.join("; ")
        )));
    }

    if receipt.signature.is_some() || trusted_keys.is_some() {
        verify_document_signature(receipt_value, trusted_keys)?;
    }

    Ok(receipt)
}

// ------------------------------------------------------------------ Field & Pattern Helpers

fn reject_unknown_keys(path: &str, obj: &JsonObject, allowed: &[&str]) -> Result<(), SomaError> {
    for key in obj.keys() {
        if !allowed.iter().any(|&a| a == key) {
            return Err(SomaError::UnknownKey {
                path: String::from(path),
                key: key.clone(),
            });
        }
    }
    Ok(())
}

fn as_obj<'a>(path: &str, v: &'a JsonValue) -> Result<&'a JsonObject, SomaError> {
    v.as_object().ok_or_else(|| SomaError::InvalidField {
        path: String::from(path),
        detail: String::from("expected object"),
    })
}

fn as_arr<'a>(path: &str, v: &'a JsonValue) -> Result<&'a [JsonValue], SomaError> {
    v.as_array().ok_or_else(|| SomaError::InvalidField {
        path: String::from(path),
        detail: String::from("expected array"),
    })
}

fn req_obj<'a>(obj: &'a JsonObject, path: &str, field: &'static str) -> Result<&'a JsonObject, SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    as_obj(&join_path(path, field), v)
}

fn req_arr<'a>(obj: &'a JsonObject, path: &str, field: &'static str) -> Result<&'a [JsonValue], SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    as_arr(&join_path(path, field), v)
}

fn req_str(obj: &JsonObject, path: &str, field: &'static str) -> Result<String, SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    v.as_str()
        .map(String::from)
        .ok_or_else(|| SomaError::InvalidField {
            path: join_path(path, field),
            detail: String::from("expected string"),
        })
}

fn opt_str(obj: &JsonObject, path: &str, field: &'static str) -> Result<Option<String>, SomaError> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(String::from(s)))
            .ok_or_else(|| SomaError::InvalidField {
                path: join_path(path, field),
                detail: String::from("expected string"),
            }),
    }
}

fn req_u64(obj: &JsonObject, path: &str, field: &'static str) -> Result<u64, SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    let i = v.as_i64().ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, field),
        detail: String::from("expected integer"),
    })?;
    if i < 0 {
        return Err(SomaError::InvalidField {
            path: join_path(path, field),
            detail: String::from("expected integer >= 0"),
        });
    }
    Ok(i as u64)
}

fn opt_u64(obj: &JsonObject, path: &str, field: &'static str) -> Result<Option<u64>, SomaError> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => {
            let i = v.as_i64().ok_or_else(|| SomaError::InvalidField {
                path: join_path(path, field),
                detail: String::from("expected integer"),
            })?;
            if i < 0 {
                return Err(SomaError::InvalidField {
                    path: join_path(path, field),
                    detail: String::from("expected integer >= 0"),
                });
            }
            Ok(Some(i as u64))
        }
    }
}

fn req_f64(obj: &JsonObject, path: &str, field: &'static str) -> Result<f64, SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    let f = v.as_f64().ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, field),
        detail: String::from("expected number"),
    })?;
    if !f.is_finite() {
        return Err(SomaError::NonFiniteFloat);
    }
    Ok(f)
}

fn opt_f64(obj: &JsonObject, path: &str, field: &'static str) -> Result<Option<f64>, SomaError> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => {
            let f = v.as_f64().ok_or_else(|| SomaError::InvalidField {
                path: join_path(path, field),
                detail: String::from("expected number"),
            })?;
            if !f.is_finite() {
                return Err(SomaError::NonFiniteFloat);
            }
            Ok(Some(f))
        }
    }
}

fn req_bool(obj: &JsonObject, path: &str, field: &'static str) -> Result<bool, SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    v.as_bool().ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, field),
        detail: String::from("expected boolean"),
    })
}

fn req_blake3(obj: &JsonObject, path: &str, field: &'static str) -> Result<String, SomaError> {
    let s = req_str(obj, path, field)?;
    parse_blake3(&s)?;
    Ok(s)
}

fn opt_blake3(obj: &JsonObject, path: &str, field: &'static str) -> Result<Option<String>, SomaError> {
    match opt_str(obj, path, field)? {
        None => Ok(None),
        Some(s) => {
            parse_blake3(&s)?;
            Ok(Some(s))
        }
    }
}

fn req_slug(obj: &JsonObject, path: &str, field: &'static str) -> Result<String, SomaError> {
    let s = req_str(obj, path, field)?;
    if !is_valid_slug(&s) {
        return Err(SomaError::InvalidField {
            path: join_path(path, field),
            detail: format!("invalid slug '{s}' (must match ^[a-z0-9][a-z0-9._-]{{0,63}}$)"),
        });
    }
    Ok(s)
}

fn req_semver(obj: &JsonObject, path: &str, field: &'static str) -> Result<String, SomaError> {
    let s = req_str(obj, path, field)?;
    if !is_valid_semver(&s) {
        return Err(SomaError::InvalidField {
            path: join_path(path, field),
            detail: format!("invalid semver '{s}'"),
        });
    }
    Ok(s)
}

fn req_rfc3339(obj: &JsonObject, path: &str, field: &'static str) -> Result<String, SomaError> {
    let s = req_str(obj, path, field)?;
    if !is_valid_rfc3339(&s) {
        return Err(SomaError::InvalidField {
            path: join_path(path, field),
            detail: format!("invalid RFC 3339 date-time string '{s}'"),
        });
    }
    Ok(s)
}

fn opt_rfc3339(obj: &JsonObject, path: &str, field: &'static str) -> Result<Option<String>, SomaError> {
    match opt_str(obj, path, field)? {
        None => Ok(None),
        Some(s) => {
            if !is_valid_rfc3339(&s) {
                return Err(SomaError::InvalidField {
                    path: join_path(path, field),
                    detail: format!("invalid RFC 3339 date-time string '{s}'"),
                });
            }
            Ok(Some(s))
        }
    }
}

fn opt_signature(obj: &JsonObject) -> Result<Option<SignatureBlock>, SomaError> {
    match obj.get("signature") {
        None => Ok(None),
        Some(v) => Ok(Some(parse_signature_block("signature", v)?)),
    }
}

fn opt_ext(obj: &JsonObject) -> Result<Option<JsonObject>, SomaError> {
    match obj.get("ext") {
        None => Ok(None),
        Some(v) => Ok(Some(as_obj("ext", v)?.clone())),
    }
}

fn opt_number_map(
    obj: &JsonObject,
    path: &str,
    field: &'static str,
) -> Result<BTreeMap<String, f64>, SomaError> {
    match obj.get(field) {
        None => Ok(BTreeMap::new()),
        Some(v) => parse_number_map(&join_path(path, field), v),
    }
}

fn req_number_map(
    obj: &JsonObject,
    path: &str,
    field: &'static str,
) -> Result<BTreeMap<String, f64>, SomaError> {
    let v = obj.get(field).ok_or_else(|| SomaError::MissingRequiredField {
        path: String::from(path),
        field,
    })?;
    parse_number_map(&join_path(path, field), v)
}

fn parse_number_map(path: &str, v: &JsonValue) -> Result<BTreeMap<String, f64>, SomaError> {
    let map = as_obj(path, v)?;
    let mut out = BTreeMap::new();
    for (k, val) in map {
        let f = val.as_f64().ok_or_else(|| SomaError::InvalidField {
            path: join_path(path, k),
            detail: String::from("expected finite number"),
        })?;
        if !f.is_finite() {
            return Err(SomaError::NonFiniteFloat);
        }
        out.insert(k.clone(), f);
    }
    Ok(out)
}

fn parse_str_array(path: &str, v: &JsonValue) -> Result<Vec<String>, SomaError> {
    let arr = as_arr(path, v)?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item.as_str().ok_or_else(|| SomaError::InvalidField {
            path: format!("{path}[{idx}]"),
            detail: String::from("expected string"),
        })?;
        out.push(String::from(s));
    }
    Ok(out)
}

fn parse_signature_block(path: &str, v: &JsonValue) -> Result<SignatureBlock, SomaError> {
    let obj = as_obj(path, v)?;
    reject_unknown_keys(path, obj, &["alg", "public_key", "value"])?;
    let alg = req_str(obj, path, "alg")?;
    if alg != "ed25519" {
        return Err(SomaError::InvalidField {
            path: join_path(path, "alg"),
            detail: format!("unsupported signature alg '{alg}', expected 'ed25519'"),
        });
    }
    let public_key = req_str(obj, path, "public_key")?;
    ed25519::parse_public_key(&public_key)?;
    let value = req_str(obj, path, "value")?;
    ed25519::parse_signature_hex(&value)?;
    Ok(SignatureBlock {
        alg,
        public_key,
        value,
    })
}

fn parse_base_ref(path: &str, obj: &JsonObject) -> Result<BaseModelRef, SomaError> {
    reject_unknown_keys(path, obj, &["model_id", "hash", "quantization", "revision"])?;
    Ok(BaseModelRef {
        model_id: req_str(obj, path, "model_id")?,
        hash: req_blake3(obj, path, "hash")?,
        quantization: opt_str(obj, path, "quantization")?,
        revision: opt_str(obj, path, "revision")?,
    })
}

fn parse_world_model(path: &str, obj: &JsonObject) -> Result<WorldModelRef, SomaError> {
    reject_unknown_keys(path, obj, &["name", "hash"])?;
    Ok(WorldModelRef {
        name: req_slug(obj, path, "name")?,
        hash: req_blake3(obj, path, "hash")?,
    })
}

fn opt_epoch_modules(obj: &JsonObject, field: &'static str) -> Result<Vec<EpochModuleRef>, SomaError> {
    let Some(v) = obj.get(field) else {
        return Ok(Vec::new());
    };
    let arr = as_arr(field, v)?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let p = format!("{field}[{idx}]");
        let m = as_obj(&p, item)?;
        reject_unknown_keys(&p, m, &["name", "version", "hash", "path", "mount"])?;
        let mount = match opt_str(m, &p, "mount")? {
            None => None,
            Some(ref s) if s == "always" => Some(MountPolicy::Always),
            Some(ref s) if s == "on_demand" => Some(MountPolicy::OnDemand),
            Some(other) => {
                return Err(SomaError::InvalidField {
                    path: join_path(&p, "mount"),
                    detail: format!("invalid mount policy '{other}'"),
                })
            }
        };
        out.push(EpochModuleRef {
            name: req_slug(m, &p, "name")?,
            version: req_semver(m, &p, "version")?,
            hash: req_blake3(m, &p, "hash")?,
            path: opt_str(m, &p, "path")?,
            mount,
        });
    }
    Ok(out)
}

fn opt_epoch_receipts(obj: &JsonObject) -> Result<Vec<EpochReceiptRef>, SomaError> {
    let Some(v) = obj.get("receipts") else {
        return Ok(Vec::new());
    };
    let arr = as_arr("receipts", v)?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let p = format!("receipts[{idx}]");
        let r = as_obj(&p, item)?;
        reject_unknown_keys(&p, r, &["hash", "path", "suite", "level"])?;
        let level = match opt_str(r, &p, "level")? {
            None => None,
            Some(s) => Some(AttestationLevel::parse(&s).ok_or_else(|| SomaError::InvalidField {
                path: join_path(&p, "level"),
                detail: format!("invalid attestation level '{s}'"),
            })?),
        };
        out.push(EpochReceiptRef {
            hash: req_blake3(r, &p, "hash")?,
            path: opt_str(r, &p, "path")?,
            suite: opt_str(r, &p, "suite")?,
            level,
        });
    }
    Ok(out)
}

fn parse_craft_adapter(path: &str, obj: &JsonObject) -> Result<CraftAdapter, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &["format", "rank", "alpha", "target_modules", "layers", "fused"],
    )?;
    let fmt_str = req_str(obj, path, "format")?;
    let format = AdapterFormat::parse(&fmt_str).ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, "format"),
        detail: format!("invalid adapter format '{fmt_str}'"),
    })?;
    let rank = req_u64(obj, path, "rank")?;
    if rank < 1 {
        return Err(SomaError::InvalidField {
            path: join_path(path, "rank"),
            detail: String::from("adapter rank must be >= 1"),
        });
    }
    let alpha = req_f64(obj, path, "alpha")?;
    let target_modules = parse_str_array(
        &join_path(path, "target_modules"),
        obj.get("target_modules").ok_or_else(|| SomaError::MissingRequiredField {
            path: String::from(path),
            field: "target_modules",
        })?,
    )?;
    if target_modules.is_empty() {
        return Err(SomaError::InvalidField {
            path: join_path(path, "target_modules"),
            detail: String::from("target_modules must be non-empty"),
        });
    }
    let layers = opt_str(obj, path, "layers")?;
    let fused = match obj.get("fused") {
        None => None,
        Some(v) => {
            let b = v.as_bool().ok_or_else(|| SomaError::InvalidField {
                path: join_path(path, "fused"),
                detail: String::from("expected boolean false"),
            })?;
            if b {
                return Err(SomaError::InvalidField {
                    path: join_path(path, "fused"),
                    detail: String::from("crafts must be unfused deltas (fused = false)"),
                });
            }
            Some(false)
        }
    };
    Ok(CraftAdapter {
        format,
        rank,
        alpha,
        target_modules,
        layers,
        fused,
    })
}

fn parse_craft_runtime(path: &str, obj: &JsonObject) -> Result<CraftRuntime, SomaError> {
    reject_unknown_keys(path, obj, &["id", "version"])?;
    Ok(CraftRuntime {
        id: req_str(obj, path, "id")?,
        version: req_str(obj, path, "version")?,
    })
}

fn parse_craft_file(path: &str, obj: &JsonObject) -> Result<CraftFileEntry, SomaError> {
    reject_unknown_keys(path, obj, &["path", "size", "hash", "role"])?;
    let file_path = req_str(obj, path, "path")?;
    if !is_valid_craft_rel_path(&file_path) {
        return Err(SomaError::InvalidField {
            path: join_path(path, "path"),
            detail: format!("invalid craft relative file path '{file_path}'"),
        });
    }
    let size = req_u64(obj, path, "size")?;
    let hash = req_blake3(obj, path, "hash")?;
    let role = match opt_str(obj, path, "role")? {
        None => None,
        Some(s) => Some(CraftFileRole::parse(&s).ok_or_else(|| SomaError::InvalidField {
            path: join_path(path, "role"),
            detail: format!("invalid craft file role '{s}'"),
        })?),
    };
    Ok(CraftFileEntry {
        path: file_path,
        size,
        hash,
        role,
    })
}

fn parse_craft_router(path: &str, obj: &JsonObject) -> Result<CraftRouter, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &[
            "domains",
            "keywords",
            "trigger_vec",
            "embedding_model",
            "exclusive_group",
        ],
    )?;
    let domains = match obj.get("domains") {
        None => Vec::new(),
        Some(v) => parse_str_array(&join_path(path, "domains"), v)?,
    };
    let keywords = match obj.get("keywords") {
        None => Vec::new(),
        Some(v) => parse_str_array(&join_path(path, "keywords"), v)?,
    };
    Ok(CraftRouter {
        domains,
        keywords,
        trigger_vec: opt_str(obj, path, "trigger_vec")?,
        embedding_model: opt_str(obj, path, "embedding_model")?,
        exclusive_group: opt_str(obj, path, "exclusive_group")?,
    })
}

fn parse_craft_provenance(path: &str, obj: &JsonObject) -> Result<CraftProvenance, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &[
            "author",
            "parents",
            "method",
            "recipe_hash",
            "data",
            "data_hash",
            "tool",
        ],
    )?;
    let parents = match obj.get("parents") {
        None => Vec::new(),
        Some(v) => {
            let arr = as_arr(&join_path(path, "parents"), v)?;
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let pp = format!("{path}.parents[{idx}]");
                let po = as_obj(&pp, item)?;
                reject_unknown_keys(&pp, po, &["name", "version", "hash"])?;
                out.push(CraftParentRef {
                    name: req_slug(po, &pp, "name")?,
                    version: req_semver(po, &pp, "version")?,
                    hash: req_blake3(po, &pp, "hash")?,
                });
            }
            out
        }
    };
    Ok(CraftProvenance {
        author: opt_str(obj, path, "author")?,
        parents,
        method: opt_str(obj, path, "method")?,
        recipe_hash: opt_blake3(obj, path, "recipe_hash")?,
        data: opt_str(obj, path, "data")?,
        data_hash: opt_blake3(obj, path, "data_hash")?,
        tool: opt_str(obj, path, "tool")?,
    })
}

fn parse_suite_info(path: &str, obj: &JsonObject) -> Result<SuiteInfo, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &["id", "version", "hash", "visibility", "tasks", "rotation"],
    )?;
    let vis_str = req_str(obj, path, "visibility")?;
    let visibility = SuiteVisibility::parse(&vis_str).ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, "visibility"),
        detail: format!("invalid visibility '{vis_str}'"),
    })?;
    Ok(SuiteInfo {
        id: req_str(obj, path, "id")?,
        version: req_str(obj, path, "version")?,
        hash: req_blake3(obj, path, "hash")?,
        visibility,
        tasks: opt_u64(obj, path, "tasks")?,
        rotation: opt_str(obj, path, "rotation")?,
    })
}

fn parse_eval_target(path: &str, obj: &JsonObject) -> Result<EvalTarget, SomaError> {
    reject_unknown_keys(path, obj, &["model", "base_hash", "crafts", "sampling"])?;
    let crafts = match obj.get("crafts") {
        None => Vec::new(),
        Some(v) => {
            let arr = as_arr(&join_path(path, "crafts"), v)?;
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let s = item.as_str().ok_or_else(|| SomaError::InvalidField {
                    path: format!("{path}.crafts[{idx}]"),
                    detail: String::from("expected blake3 hash string"),
                })?;
                parse_blake3(s)?;
                out.push(String::from(s));
            }
            out
        }
    };
    let sampling = match obj.get("sampling") {
        None => None,
        Some(v) => {
            let sp = join_path(path, "sampling");
            let so = as_obj(&sp, v)?;
            reject_unknown_keys(&sp, so, &["temperature", "seed", "max_tokens", "samples"])?;
            let samples = opt_u64(so, &sp, "samples")?;
            if matches!(samples, Some(0)) {
                return Err(SomaError::InvalidField {
                    path: join_path(&sp, "samples"),
                    detail: String::from("samples must be >= 1"),
                });
            }
            let seed = match so.get("seed") {
                None => None,
                Some(sv) => Some(sv.as_i64().ok_or_else(|| SomaError::InvalidField {
                    path: join_path(&sp, "seed"),
                    detail: String::from("expected integer"),
                })?),
            };
            let max_tokens = match so.get("max_tokens") {
                None => None,
                Some(mv) => Some(mv.as_i64().ok_or_else(|| SomaError::InvalidField {
                    path: join_path(&sp, "max_tokens"),
                    detail: String::from("expected integer"),
                })?),
            };
            Some(SamplingConfig {
                temperature: opt_f64(so, &sp, "temperature")?,
                seed,
                max_tokens,
                samples,
            })
        }
    };
    Ok(EvalTarget {
        model: req_str(obj, path, "model")?,
        base_hash: opt_blake3(obj, path, "base_hash")?,
        crafts,
        sampling,
    })
}

fn parse_sandbox(path: &str, obj: &JsonObject) -> Result<SandboxInfo, SomaError> {
    reject_unknown_keys(path, obj, &["kind", "network"])?;
    Ok(SandboxInfo {
        kind: req_str(obj, path, "kind")?,
        network: req_bool(obj, path, "network")?,
    })
}

fn parse_eval_env(path: &str, obj: &JsonObject) -> Result<EvalEnvironment, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &[
            "runner",
            "prompt_format",
            "os",
            "arch",
            "hardware",
            "tools",
            "sandbox",
        ],
    )?;
    let tools = match obj.get("tools") {
        None => BTreeMap::new(),
        Some(v) => {
            let tp = join_path(path, "tools");
            let tm = as_obj(&tp, v)?;
            let mut out = BTreeMap::new();
            for (k, tv) in tm {
                let s = tv.as_str().ok_or_else(|| SomaError::InvalidField {
                    path: join_path(&tp, k),
                    detail: String::from("expected string tool version"),
                })?;
                out.insert(k.clone(), String::from(s));
            }
            out
        }
    };
    let sandbox = parse_sandbox(&join_path(path, "sandbox"), req_obj(obj, path, "sandbox")?)?;
    Ok(EvalEnvironment {
        runner: req_str(obj, path, "runner")?,
        prompt_format: opt_str(obj, path, "prompt_format")?,
        os: opt_str(obj, path, "os")?,
        arch: opt_str(obj, path, "arch")?,
        hardware: opt_str(obj, path, "hardware")?,
        tools,
        sandbox,
    })
}

fn parse_eval_task(path: &str, obj: &JsonObject) -> Result<EvalTaskOutcome, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &["id", "score", "hash", "kind", "failure", "duration_s"],
    )?;
    let score = req_f64(obj, path, "score")?;
    if !(0.0..=1.0).contains(&score) {
        return Err(SomaError::InvalidField {
            path: join_path(path, "score"),
            detail: String::from("score must be in [0, 1]"),
        });
    }
    let failure = match obj.get("failure") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(
            v.as_str()
                .map(String::from)
                .ok_or_else(|| SomaError::InvalidField {
                    path: join_path(path, "failure"),
                    detail: String::from("expected string or null"),
                })?,
        ),
    };
    let duration_s = opt_f64(obj, path, "duration_s")?;
    if let Some(d) = duration_s {
        if d < 0.0 {
            return Err(SomaError::InvalidField {
                path: join_path(path, "duration_s"),
                detail: String::from("duration_s must be >= 0"),
            });
        }
    }
    Ok(EvalTaskOutcome {
        id: req_str(obj, path, "id")?,
        score,
        hash: opt_blake3(obj, path, "hash")?,
        kind: opt_str(obj, path, "kind")?,
        failure,
        duration_s,
    })
}

fn parse_receipt_subject(path: &str, obj: &JsonObject) -> Result<ReceiptSubject, SomaError> {
    reject_unknown_keys(path, obj, &["kind", "name", "version", "hash"])?;
    let kind_str = req_str(obj, path, "kind")?;
    let kind = SubjectKind::parse(&kind_str).ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, "kind"),
        detail: format!("invalid subject kind '{kind_str}'"),
    })?;
    Ok(ReceiptSubject {
        kind,
        name: req_str(obj, path, "name")?,
        version: opt_str(obj, path, "version")?,
        hash: req_blake3(obj, path, "hash")?,
    })
}

fn parse_receipt_attestation(path: &str, obj: &JsonObject) -> Result<ReceiptAttestation, SomaError> {
    reject_unknown_keys(path, obj, &["level", "verifier_id", "sandbox"])?;
    let level_str = req_str(obj, path, "level")?;
    let level = AttestationLevel::parse(&level_str).ok_or_else(|| SomaError::InvalidField {
        path: join_path(path, "level"),
        detail: format!("invalid attestation level '{level_str}'"),
    })?;
    let sandbox = match obj.get("sandbox") {
        None => None,
        Some(v) => Some(parse_sandbox(&join_path(path, "sandbox"), as_obj(&join_path(path, "sandbox"), v)?)?),
    };
    Ok(ReceiptAttestation {
        level,
        verifier_id: req_str(obj, path, "verifier_id")?,
        sandbox,
    })
}

fn parse_receipt_results(path: &str, obj: &JsonObject) -> Result<ReceiptResults, SomaError> {
    reject_unknown_keys(
        path,
        obj,
        &[
            "primary_metric",
            "baseline",
            "candidate",
            "baseline_report",
            "candidate_report",
        ],
    )?;
    Ok(ReceiptResults {
        primary_metric: req_str(obj, path, "primary_metric")?,
        baseline: req_number_map(obj, path, "baseline")?,
        candidate: req_number_map(obj, path, "candidate")?,
        baseline_report: opt_blake3(obj, path, "baseline_report")?,
        candidate_report: opt_blake3(obj, path, "candidate_report")?,
    })
}

fn parse_receipt_gate(path: &str, obj: &JsonObject) -> Result<ReceiptGate, SomaError> {
    reject_unknown_keys(path, obj, &["passed", "policy", "reasons"])?;
    let passed = req_bool(obj, path, "passed")?;
    let pol_path = join_path(path, "policy");
    let pol_obj = req_obj(obj, path, "policy")?;
    reject_unknown_keys(&pol_path, pol_obj, &["min_delta", "max_regression"])?;
    let min_delta = req_f64(pol_obj, &pol_path, "min_delta")?;
    let max_regression = req_f64(pol_obj, &pol_path, "max_regression")?;
    if max_regression < 0.0 {
        return Err(SomaError::InvalidField {
            path: join_path(&pol_path, "max_regression"),
            detail: String::from("max_regression must be >= 0"),
        });
    }
    let reasons = match obj.get("reasons") {
        None => None,
        Some(v) => Some(parse_str_array(&join_path(path, "reasons"), v)?),
    };
    Ok(ReceiptGate {
        passed,
        policy: GatePolicy {
            min_delta,
            max_regression,
        },
        reasons,
    })
}

fn parse_reproduce(path: &str, obj: &JsonObject) -> Result<ReproduceInfo, SomaError> {
    reject_unknown_keys(path, obj, &["command", "eval_repo", "eval_commit"])?;
    Ok(ReproduceInfo {
        command: opt_str(obj, path, "command")?,
        eval_repo: opt_str(obj, path, "eval_repo")?,
        eval_commit: opt_str(obj, path, "eval_commit")?,
    })
}

fn join_path(prefix: &str, field: &str) -> String {
    if prefix == "<root>" {
        String::from(field)
    } else {
        format!("{prefix}.{field}")
    }
}

/// Validates `^[a-z0-9][a-z0-9._-]{0,63}$`.
pub fn is_valid_slug(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 64 {
        return false;
    }
    if !(b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) {
        return false;
    }
    b[1..]
        .iter()
        .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'-'))
}

/// Validates `^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$`.
pub fn is_valid_semver(s: &str) -> bool {
    let (core, pre) = match s.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (s, None),
    };
    let mut parts = core.split('.');
    let (Some(maj), Some(min), Some(pat), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    if [maj, min, pat]
        .iter()
        .any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    if let Some(p) = pre {
        if p.is_empty()
            || !p
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
        {
            return false;
        }
    }
    true
}

/// Validates `^(?!/)(?!.*\.\.)[A-Za-z0-9._/-]+$`.
pub fn is_valid_craft_rel_path(s: &str) -> bool {
    if s.is_empty() || s.starts_with('/') || s.contains("..") {
        return false;
    }
    s.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'-'))
}

/// Validates RFC 3339 date-time string (`YYYY-MM-DDTHH:MM:SS(.frac)?(Z|[+-]HH:MM)`).
pub fn is_valid_rfc3339(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20 {
        return false;
    }
    if !b[0..4].iter().all(u8::is_ascii_digit)
        || b[4] != b'-'
        || !b[5..7].iter().all(u8::is_ascii_digit)
        || b[7] != b'-'
        || !b[8..10].iter().all(u8::is_ascii_digit)
        || !matches!(b[10], b'T' | b't')
        || !b[11..13].iter().all(u8::is_ascii_digit)
        || b[13] != b':'
        || !b[14..16].iter().all(u8::is_ascii_digit)
        || b[16] != b':'
        || !b[17..19].iter().all(u8::is_ascii_digit)
    {
        return false;
    }
    let month: u8 = s[5..7].parse().unwrap_or(0);
    let day: u8 = s[8..10].parse().unwrap_or(0);
    let hour: u8 = s[11..13].parse().unwrap_or(99);
    let min: u8 = s[14..16].parse().unwrap_or(99);
    let sec: u8 = s[17..19].parse().unwrap_or(99);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60
    {
        return false;
    }

    let mut idx = 19;
    if idx < b.len() && b[idx] == b'.' {
        idx += 1;
        let frac_start = idx;
        while idx < b.len() && b[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == frac_start {
            return false;
        }
    }
    if idx >= b.len() {
        return false;
    }
    if (b[idx] == b'Z' || b[idx] == b'z') && idx + 1 == b.len() {
        return true;
    }
    if matches!(b[idx], b'+' | b'-') && idx + 6 == b.len() && b[idx + 3] == b':' {
        let th: u8 = s[idx + 1..idx + 3].parse().unwrap_or(99);
        let tm: u8 = s[idx + 4..idx + 6].parse().unwrap_or(99);
        return b[idx + 1..idx + 3].iter().all(u8::is_ascii_digit)
            && b[idx + 4..idx + 6].iter().all(u8::is_ascii_digit)
            && th <= 23
            && tm <= 59;
    }
    false
}

/// Checks whether a set of crafts has conflicting `exclusive_group` assignments.
pub fn check_exclusive_groups<'a>(crafts: impl IntoIterator<Item = &'a CraftDoc>) -> Result<(), SomaError> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for c in crafts {
        if let Some(ref router) = c.router {
            if let Some(ref grp) = router.exclusive_group {
                if !seen.insert(grp.as_str()) {
                    return Err(SomaError::MountRejected(format!(
                        "exclusive_group '{grp}' conflict while mounting craft '{}'",
                        c.name
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Serializes a `ManifestDoc` back to a [`JsonValue`] object (useful after atomic epoch flip).
pub fn manifest_to_json_value(m: &ManifestDoc) -> JsonValue {
    let mut obj = JsonObject::new();
    obj.insert(String::from("schema"), JsonValue::String(m.schema.clone()));
    obj.insert(String::from("bundle"), JsonValue::String(m.bundle.clone()));
    obj.insert(
        String::from("active_epoch"),
        JsonValue::Integer(m.active_epoch as i64),
    );
    obj.insert(
        String::from("active_epoch_hash"),
        JsonValue::String(m.active_epoch_hash.clone()),
    );
    if let Some(prev) = m.previous_epoch {
        obj.insert(String::from("previous_epoch"), JsonValue::Integer(prev as i64));
    }
    obj.insert(
        String::from("updated_at"),
        JsonValue::String(m.updated_at.clone()),
    );
    if let Some(ref ext) = m.ext {
        obj.insert(String::from("ext"), JsonValue::Object(ext.clone()));
    }
    if let Some(ref sig) = m.signature {
        let mut s = JsonObject::new();
        s.insert(String::from("alg"), JsonValue::String(sig.alg.clone()));
        s.insert(
            String::from("public_key"),
            JsonValue::String(sig.public_key.clone()),
        );
        s.insert(String::from("value"), JsonValue::String(sig.value.clone()));
        obj.insert(String::from("signature"), JsonValue::Object(s));
    }
    JsonValue::Object(obj)
}

/// Serializes an `EpochDoc` back to a [`JsonValue`] object for canonical hashing / signing.
pub fn epoch_to_json_value(e: &EpochDoc) -> JsonValue {
    let mut obj = JsonObject::new();
    obj.insert(String::from("schema"), JsonValue::String(e.schema.clone()));
    obj.insert(String::from("epoch"), JsonValue::Integer(e.epoch as i64));
    if let Some(p) = e.parent {
        obj.insert(String::from("parent"), JsonValue::Integer(p as i64));
    }
    if let Some(ref ph) = e.parent_hash {
        obj.insert(String::from("parent_hash"), JsonValue::String(ph.clone()));
    }
    obj.insert(
        String::from("created_at"),
        JsonValue::String(e.created_at.clone()),
    );
    if let Some(ref reason) = e.reason {
        obj.insert(String::from("reason"), JsonValue::String(reason.clone()));
    }
    obj.insert(String::from("spine"), base_ref_to_json(&e.spine));
    if let Some(ref wm) = e.world_model {
        let mut w = JsonObject::new();
        w.insert(String::from("name"), JsonValue::String(wm.name.clone()));
        w.insert(String::from("hash"), JsonValue::String(wm.hash.clone()));
        obj.insert(String::from("world_model"), JsonValue::Object(w));
    }
    if !e.crafts.is_empty() {
        obj.insert(
            String::from("crafts"),
            JsonValue::Array(e.crafts.iter().map(epoch_module_to_json).collect()),
        );
    }
    if !e.handbooks.is_empty() {
        obj.insert(
            String::from("handbooks"),
            JsonValue::Array(e.handbooks.iter().map(epoch_module_to_json).collect()),
        );
    }
    if !e.receipts.is_empty() {
        obj.insert(
            String::from("receipts"),
            JsonValue::Array(e.receipts.iter().map(epoch_receipt_to_json).collect()),
        );
    }
    if !e.scores.is_empty() {
        let mut sc = JsonObject::new();
        for (k, &v) in &e.scores {
            sc.insert(k.clone(), JsonValue::Float(v));
        }
        obj.insert(String::from("scores"), JsonValue::Object(sc));
    }
    if let Some(ref ext) = e.ext {
        obj.insert(String::from("ext"), JsonValue::Object(ext.clone()));
    }
    if let Some(ref sig) = e.signature {
        let mut s = JsonObject::new();
        s.insert(String::from("alg"), JsonValue::String(sig.alg.clone()));
        s.insert(
            String::from("public_key"),
            JsonValue::String(sig.public_key.clone()),
        );
        s.insert(String::from("value"), JsonValue::String(sig.value.clone()));
        obj.insert(String::from("signature"), JsonValue::Object(s));
    }
    JsonValue::Object(obj)
}

fn base_ref_to_json(b: &BaseModelRef) -> JsonValue {
    let mut o = JsonObject::new();
    o.insert(String::from("model_id"), JsonValue::String(b.model_id.clone()));
    o.insert(String::from("hash"), JsonValue::String(b.hash.clone()));
    if let Some(ref q) = b.quantization {
        o.insert(String::from("quantization"), JsonValue::String(q.clone()));
    }
    if let Some(ref r) = b.revision {
        o.insert(String::from("revision"), JsonValue::String(r.clone()));
    }
    JsonValue::Object(o)
}

fn epoch_module_to_json(m: &EpochModuleRef) -> JsonValue {
    let mut o = JsonObject::new();
    o.insert(String::from("name"), JsonValue::String(m.name.clone()));
    o.insert(String::from("version"), JsonValue::String(m.version.clone()));
    o.insert(String::from("hash"), JsonValue::String(m.hash.clone()));
    if let Some(ref p) = m.path {
        o.insert(String::from("path"), JsonValue::String(p.clone()));
    }
    if let Some(mount) = m.mount {
        let ms = match mount {
            MountPolicy::Always => "always",
            MountPolicy::OnDemand => "on_demand",
        };
        o.insert(String::from("mount"), JsonValue::String(String::from(ms)));
    }
    JsonValue::Object(o)
}

fn epoch_receipt_to_json(r: &EpochReceiptRef) -> JsonValue {
    let mut o = JsonObject::new();
    o.insert(String::from("hash"), JsonValue::String(r.hash.clone()));
    if let Some(ref p) = r.path {
        o.insert(String::from("path"), JsonValue::String(p.clone()));
    }
    if let Some(ref s) = r.suite {
        o.insert(String::from("suite"), JsonValue::String(s.clone()));
    }
    if let Some(l) = r.level {
        o.insert(String::from("level"), JsonValue::String(String::from(l.as_str())));
    }
    JsonValue::Object(o)
}

/// Converts a `ManifestDoc` into a TOML string (`manifest.toml`).
pub fn manifest_to_toml(m: &ManifestDoc) -> String {
    let mut out = String::new();
    out.push_str(&format!("schema = \"{}\"\n", m.schema));
    out.push_str(&format!("bundle = \"{}\"\n", m.bundle));
    out.push_str(&format!("active_epoch = {}\n", m.active_epoch));
    out.push_str(&format!("active_epoch_hash = \"{}\"\n", m.active_epoch_hash));
    if let Some(prev) = m.previous_epoch {
        out.push_str(&format!("previous_epoch = {prev}\n"));
    }
    out.push_str(&format!("updated_at = \"{}\"\n", m.updated_at));
    out
}

/// Unused helper guard for callers inspecting total craft size.
pub fn total_craft_payload_bytes(craft: &CraftDoc) -> u64 {
    craft.files.iter().map(|f| f.size).sum()
}
