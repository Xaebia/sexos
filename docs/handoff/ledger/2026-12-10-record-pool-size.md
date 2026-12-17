# 2026-12-10: program record pool follows the machine's memory

- Before: BOOT set aside 1 GiB for program records as soon as 1.5 GiB was free, so a
  2 GiB machine (the Lite edition's target) reached the desktop with about 549 MiB
  free (`[boot.records] capacity=4096 pool_bytes=1073741824`, editions thread).
- Now: `sex_program_rules::record_pool::sizing`. The first 1 GiB of free memory is left
  alone and the pool is the largest power-of-two size up to half of the rest, between
  64 MiB and 1 GiB. A 2 GiB machine gives 256 MiB (2,048 records) and keeps about
  768 MiB more for the desktop; 4 GiB and larger (the x17) give 1 GiB and 4,096
  records as before; below 768 MiB free the token pool (16 records, 4 MiB) is unchanged.
- The rule is pure code with a host test (`scripts/record_pool_host_gate.sh`, in CI's
  host job). Kernel tree 28,718 to 28,695 lines.
- Behaviour change to name: machines with 1.5 to 3 GiB free at BOOT hold fewer
  background records at once (512 to 2,048, was 2,048 to 4,096).
