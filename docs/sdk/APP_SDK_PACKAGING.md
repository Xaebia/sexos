# Third-Party App SDK & Signed Catalogue Packaging (`sexpkg` / `sexshop`)

This guide walks an outside developer through building, signing, publishing,
grafting, upgrading, rolling back, and pruning a third-party SexOS application
outside the main repository tree.

## 1. Scaffold an out-of-tree app

Use `tools/sexpkg` (or copy [`sdk/app-template/`](../../sdk/app-template/)):

```sh
cargo run --manifest-path tools/sexpkg/Cargo.toml -- \
  scaffold /tmp/widget-app widget --version 1.0 --grant network \
  --summary "My third-party widget"
```

This creates:

- `manifest.txt` — signed metadata (`name`, `version`, `program`, `summary`, `license`, `grant=network|microphone`)
- `widget.store` — store page metadata (`category`, `description`, `icon`, optional `depends=a,b`)
- `icons/widget.png` — deterministic PNG icon included in the package and catalogue
- `data/README.txt` — files under `data/` install into `/data/<program>/` (user-saved files are never overwritten or deleted)
- `Cargo.toml` & `src/main.rs` — standalone crate outside the SexOS workspace

For a native SexOS GUI app using Weft widgets, start from [`sdk/leather/hello/`](../../sdk/leather/hello/)
and follow [LEATHER_WEFT_TUTORIAL.md](LEATHER_WEFT_TUTORIAL.md). For a hardware driver
service built on Harness, see [DRIVER_SDK.md](DRIVER_SDK.md) and
[`crates/harness-template/sexpkg.manifest`](../../crates/harness-template/sexpkg.manifest).

## 2. Build the binary

- **SexOS guest binary (Weft / `no_std`)**:
  ```sh
  RUSTFLAGS='-C relocation-model=pic -C link-arg=-pie' cargo build --release \
    -Z build-std=core,compiler_builtins,alloc \
    -Z build-std-features=compiler-builtins-mem \
    --target x86_64-sex-app.json --manifest-path /tmp/widget-app/Cargo.toml
  ```
- **Host integration binary (for `sexpkg` local proofs)**:
  ```sh
  rustc /tmp/widget-app/src/main.rs -O -o /tmp/widget-bin
  ```

## 3. Generate a signing key & pack `.sexpkg`

Create a 64-hex secret seed (keep offline; never commit secrets!) or use `test`
for local testing only:

```sh
# Print public half (what users pass to `pkg trust` / `sexpkg trust-add`)
cargo run --manifest-path tools/sexpkg/Cargo.toml -- public /path/to/publisher.key

# Pack and sign .sexpkg (includes manifest, bin/PROGRAM, data/*, and icon)
cargo run --manifest-path tools/sexpkg/Cargo.toml -- \
  pack-dir /path/to/publisher.key /tmp/widget-app /tmp/repo/widget-1.0.sexpkg \
  --bin /tmp/widget-bin

# Verify package structure and Ed25519 signature
cargo run --manifest-path tools/sexpkg/Cargo.toml -- \
  verify <64-hex-pubkey> /tmp/repo/widget-1.0.sexpkg
```

## 4. Publish a signed third-party catalogue

Copy icons and `.store` sidecars into `/tmp/repo/` and generate the canonical
signed catalogue (`catalogue.txt` + `catalogue.sig`, with monotonic `epoch`,
SHA-256, and `hash://blake3:<hex>` CAS URIs):

```sh
cargo run --manifest-path tools/sexpkg/Cargo.toml -- \
  catalogue /path/to/publisher.key /tmp/repo friends 1

cargo run --manifest-path tools/sexpkg/Cargo.toml -- \
  catalogue-verify <64-hex-pubkey> /tmp/repo --repo friends --min-epoch 1
```

For legacy Patchwork (`sexos-store.txt` / `sexos-store.sig`), run
`sexpkg index KEY DIR`.

### Post-quantum hybrid catalogue signatures (`Ed25519 + ML-DSA-87`)

`crates/sex-pkg` supports optional dual-mandatory FIPS 204 hybrid catalogue
signatures under `--features pq` (enabled in `servers/sexshop`), tagged
`HYBRID1:<hex>` in `catalogue.sig`. When `TrustPolicy::require_pq` is set,
classical-only `ED25519:` signatures are rejected as
`CatalogueError::SignatureDowngrade`.

## 5. Graft, inspect, upgrade, rollback, and prune

```sh
# Trust the publisher key in a store directory
sexpkg trust-add /tmp/store <64-hex-pubkey>

# Verify catalogue + SHA-256 + BLAKE3 CAS + Ed25519 signature, then graft atomically
sexpkg graft /tmp/store /tmp/repo widget

# Inspect recorded execution metadata and CAS usage (blobs, bytes, orphan_bytes)
sexpkg status /tmp/store widget

# Upgrade v1 -> v2 (publish epoch 2 first)
sexpkg graft /tmp/store /tmp/repo-v2 widget

# Roll back v2 -> v1 (swaps atomically using BLAKE3-verified CAS blobs)
sexpkg rollback /tmp/store widget

# Prune cleanly: removes bin, package-owned data, registry & prev snapshot, and
# garbage-collects all unreferenced CAS blobs without touching sibling apps or user files
sexpkg prune /tmp/store widget

# Recover any interrupted WAL transactions or sweep stray CAS blobs
sexpkg recover /tmp/store
sexpkg gc /tmp/store
```

## Security invariants

1. **Verify before extract:** Catalogue signature, monotonic epoch floor,
   package byte size, SHA-256, BLAKE3 CAS URI, Ed25519 signature, trust root,
   and embedded manifest equality are all verified before any byte is written to
   the store.
2. **Atomic WAL rollback:** Failed writes during `install`, `upgrade`,
   `rollback`, or `prune` restore backed-up files from CAS, remove partial
   writes, delete the active WAL, and GC unreferenced blobs.
3. **No ambient grants:** A `.sexpkg` manifest only *requests* grants
   (`network`, `microphone`). Patchwork displays the Collar permission preview
   before grafting, and `servers/sexfiles` / `servers/sexshop` enforce caller
   privilege tiers (`0x31C..=0x31E`).
4. **Reserved programs protected:** Third-party packages can never overwrite
   `tatami`, `settings`, `tether`, `spindle`, `sexshop`, or `wink`.
5. **Repo ownership enforced:** An installed package remembers its originating
   repository; another repository cannot replace it.
