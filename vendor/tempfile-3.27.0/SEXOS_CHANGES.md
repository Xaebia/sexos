# SexOS changes to tempfile 3.27.0

- `src/file/imp/hermit.rs` (new) and `src/file/imp/mod.rs`: on std's Hermit target
  (SexOS's `x86_64-sex-std.json`) temporary files use plain `std::fs` (create_new, rename)
  instead of `other.rs`, which refused every call ("operation not supported on this
  platform"). gitoxide writes received packs and loose objects through tempfile, so
  `git clone` failed with "Failed to consume the pack sent by the remote" without it.
