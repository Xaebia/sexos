# Direct reads of fragmented files: one batch with a run list

x17 v357 (folder handles + direct reads on): a 1.9 GB model loaded in 8.3 s, slower
than the 5.0 s of held 4 MiB reads. The model file lies in pieces about 0.5 MiB long,
and Files sent one `BLOCK_READ_DEVICE` per piece, so SexDrive drained its queue between
pieces (batches of ~8 commands, ~1 MiB).

Now Files writes the pieces of a 32 MiB direct read as (device byte offset, bytes)
pairs at the start of the block buffer and sends one `BLOCK_READ_DEVICE_RUNS` (10,
`sex_pdx::fs`): arg0 = runs, arg1 = bytes, arg2 = lent device address. SexDrive checks
every run (LBA-aligned, non-empty, sum = bytes, at most `DEVICE_RUNS_MAX`) and reads
them as one `nvme_batch_runs`, 32 commands in flight across runs, no command crossing a
run (`ioq::Cursor`). A SexDrive without the op answers BAD_CMD and Files goes back to
one call per run. `[files.direct]` adds `runs=` (pieces seen) and `listed=` (reads sent
as one list).

ABI: new block op 10 and constants in `sex_pdx::fs` (pins re-made).
