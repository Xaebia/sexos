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
