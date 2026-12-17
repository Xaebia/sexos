# At-rest CNSA 2.0 hardening in `sex-crypt` (v2 header) and `leeloo-keychain` (v2 sealing) (Wave B3)

- **`crates/sex-crypt`:** Added `VERSION_V2 = 2` (`header_v2`, `header_v2_into`, `rewrap_v2`) using a 48-byte `SHA-384` key check at bytes `128..176` while keeping `cost()` and `unlock()` 100% backward-compatible with v1 (`VERSION = 1`) headers.
- **`crates/leeloo-keychain`:** Added CNSA 2.0 v2 key derivation and streaming file sealing (`program_key_v2` via `HKDF-SHA384`, `key_id_v2` via `SHA-384`, `SEAL_MAGIC_V2 = b"LKSEAL02"`, `SealerV2` / `OpenerV2` using `AES-256-GCM` with per-file `HKDF-SHA384` derived keys and full-header AAD) while preserving full backward compatibility with v1 (`LKSEAL01`).
- Reuses exact locked versions of `aes-gcm` (`0.10.3`) and `hkdf` (`0.12.4`) already in `Cargo.lock`.
