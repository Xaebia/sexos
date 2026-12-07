# SexOS v1.0 Frozen ABI & PDX Capability-Negotiation Policy

## Purpose

Before SexOS 1.0 ships the Graft Store and Harness Driver SDK, third-party applications, drivers, and system services depend on binary compatibility across the kernel syscall boundary and the `sex-pdx` IPC contract. Silently renumbering or removing a syscall, changing a `sex-pdx` opcode, or altering the field layout of a `#[repr(C)]` wire struct would break installed binaries.

This document defines the **SexOS v1.0 Frozen ABI Policy** enforced by `scripts/check_abi_freeze.py` against the checked-in baseline `docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json`.

---

## Frozen Surfaces (v1.0)

1. **Kernel Syscall Table (`kernel/src/syscalls/mod.rs`)**
   - Every syscall number dispatched in `pub fn dispatch` (including reserved tombstones such as `30`, `31`, `40`, `50`, `51` that return a stable denial sentinel) is frozen at its assigned number and semantic handler.
2. **`sex-pdx` Public Opcodes (`crates/sex-pdx/src/lib.rs`)**
   - Every public `pub const OP_*: u64` opcode constant is frozen at its numeric value.
3. **`sex-pdx` Wire Struct Layouts (`crates/sex-pdx/src/*.rs`)**
   - Every public `#[repr(C)]` (including `#[repr(C, align(...))]`) struct is frozen by its canonical structural signature hash (`repr` attribute + ordered `(field_name, field_type)` list).

---

## Additive-Only Evolution Rules

| Change Type | Syscalls | `sex-pdx` Opcodes | `#[repr(C)]` Structs | Policy |
|---|---|---|---|---|
| Add new unused number / opcode / struct | Allowed | Allowed | Allowed | **PASS** (reported as additive; record via `--update`) |
| Renumber or reassign existing entry | **Forbidden** | **Forbidden** | N/A | **FAIL** (ABI breakage) |
| Remove existing frozen entry | **Forbidden** | **Forbidden** | **Forbidden** | **FAIL** (ABI breakage) |
| Duplicate number / opcode value | **Forbidden** | **Forbidden** | N/A | **FAIL** (ABI breakage) |
| Reorder, rename, add, remove, or retype field | N/A | N/A | **Forbidden** | **FAIL** (layout hash mismatch) |

### Deprecating a Frozen Syscall or Opcode

Never delete or reuse a frozen syscall number or `sex-pdx` opcode in v1.x. To retire behavior, keep the dispatch arm in place returning a deterministic error sentinel (`u64::MAX` or `sex_pdx::ERR_CAP_INVALID`) so existing callers fail safely rather than hitting an unrelated handler.

### Evolving `#[repr(C)]` Structures

Never modify an existing frozen `#[repr(C)]` struct in place. Introduce a new versioned struct (e.g., `FooV2`) paired with a new opcode or capability-negotiated version tag.

---

## PDX Capability-Negotiation Contract

Third-party Graft Store apps and Harness drivers negotiate newer v1.x capabilities without breaking older kernels or services:

1. **Explicit Capability Probing**: Callers query service/protocol version opcodes (e.g., `OP_SILKBAR_GET_ABI`) or probe additive syscalls/opcodes and handle `u64::MAX` / `ERR_CAP_INVALID` gracefully as "feature unavailable on this kernel/service".
2. **No Implicit Fallback Reassignment**: An unknown or ungranted capability slot or opcode MUST return a deterministic error (`ERR_CAP_INVALID` or `u64::MAX`) without side effects.
3. **Orthogonal Authority**: Capability slot possession remains the sole runtime authority (`sex-pdx`); ABI version negotiation never mints or widens capabilities.

---

## CI Guard & Workflow

Run the guard locally or in CI:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/check_abi_freeze.py
```

- **Exit `0`**: Live sources match the frozen v1.0 baseline, or contain strictly additive additions.
- **Exit `1`**: Breaking ABI change detected (renumbering, removal, duplicate, or `#[repr(C)]` layout drift).
- **Exit `2`**: Missing/corrupt snapshot or unreadable source file.

After landing an intentional additive-only change (new syscall, new `OP_*` constant, or new `#[repr(C)]` struct), record it in the baseline snapshot:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/check_abi_freeze.py --update
```

`--update` refuses to overwrite the snapshot if any breaking change is present. Use `--strict` in release-freeze CI gates to require that additive changes are also recorded in `docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json`.
