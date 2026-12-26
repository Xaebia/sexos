# Zebra: the drive writes the weights into the RTX's memory (2026-12-23)

- `zebra run` and `serve` on the RTX no longer read the big matrices into the program. The
  model file is opened with holes where they lie (`Blob::open_sparse` in the Zebra repository,
  address space from `program_memory::reserve`), and `zebra-satin` brings them in with
  `sex-elope`: the drive fills two pinned 16 MiB slots in turn and the RTX copies them to video
  memory and checks sexfs's checksums there. Neighbouring matrices load as one part of the file.
- The first slot becomes the staging area after the load. Norms and other small tensors still
  go through it.
- If anything on that way fails, `[zebra.gpu] drive off why=` says so, the matrices are read
  into memory and go up as before. The same happens for `--cpu`, embeddings and a session that
  leaves the GPU: `Model::present` reads them when the CPU first needs them.
- `[zebra.gpu] drive spans= mib= ms= pieces= gpu_checked_mib= again=` reports the load.
- Tests: `crates/zebra-satin/tests/sim_model.rs` runs a tiny model whose matrices are zeroes in
  memory and come only from a made-up drive, with the CPU's logits as the reference, and one
  whose drive stops answering after three reads.
- Not covered: mixture-of-experts models load the old way, and a model file that is not on
  sexfs is untested.

x17 v640: the first build crashed at the first `std::thread::spawn`, before the drive or the RTX
was used. `sex-elope` took `sex-app` with its default features, which switched on the SDK's own
heap beside sex-std's. Both claimed the run's window from its start, so std's `Thread` record
landed on the main task's thread-local block. `sex-elope` now takes `sex-app` without its heap, and
sex-std refuses to compile where both are on. Repeated and checked in QEMU with four cores on the
v640 image: `zebra run` with two threads crashed before and finishes twice now.
