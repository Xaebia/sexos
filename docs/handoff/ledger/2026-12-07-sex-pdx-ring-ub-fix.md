# Fix AtomicRing aliasing UB and dequeue_ptr race in sex-pdx (2026-12-07)

Lean SexOS PR #0 (safety fix surfaced during the `origin/master` `71f20a827` consolidation audit).

- Wrapped `Slot::item` in `UnsafeCell<MaybeUninit<T>>` with explicit `unsafe impl<T: Send, const N: usize> Send/Sync` bounds and `// SAFETY:` proofs, eliminating the aliasing UB caused by casting `&self` to `*mut T` in `AtomicRing::push_back`.
- Removed the unsound `dequeue_ptr` method (which released `slot.sequence` before returning `*const T`, allowing producers to overwrite the slot while in use) and the unused no-op `push_reply` stub.
- Added non-blocking `try_push_back(&self, item: T) -> Result<(), T>` (returning `Err(item)` immediately when full) with `push_back` delegating to it, `N > 0` guards, wrapping sequence arithmetic, and `Drop` draining for non-`Copy` items.
- Added host unit tests (`fifo_order_full_and_wraparound`, `drop_drains_remaining_elements`) and verified `cargo check -p sex-pdx --target x86_64-sex.json` compiles cleanly.
- `rustfmt` code lines (comments and tests excluded): `crates/sex-pdx/src/ring.rs` 112 → 106 (-6 lines).
