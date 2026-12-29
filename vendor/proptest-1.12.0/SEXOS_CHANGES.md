# proptest 1.12.0: builds for SexOS programs

Source: the official crates.io `proptest` 1.12.0 archive. Archive SHA-256:
`b8530004ccb15eae51c7e40009fbe317f341f804db54dc033eec1c50be28cfa0`.
Licence unchanged (MIT OR Apache-2.0).

One change, in `src/arbitrary/_std/env.rs`: on `target_os = "hermit"` (SexOS programs) the
invalid-UTF-8 `OsString` strategy imports `std::os::hermit::ffi::OsStringExt` instead of the
Unix one (same byte-vector `OsString`). Used by apps/rays-house-gates (fp-engine's Rays House
gates run their proptest invariants on the x17).
