# Bobbin: orders that save registers, only where a shader needs them (12-24)

- From PR 1763: a register- and condition-aware schedule (`sched::order_pressured`), one owner for the register count with Ampere's two spare registers (`sched::reg_count`), and smaller tensor tiles (`imma_tile` 48 to 24 or 32 registers).
- x17 v640, PR 1763 as it was (it always took the fewest registers): 53 of 53 pass, but Zebra 2% slower (27.2 to 26.5 tok/s) and the ray picture 3% slower (3.92 to 4.03 ms). Shorter register files do not pay for worse latency once half an SM's warps are resident.
- So the latency orders still choose first. The new ones are tried only when that choice spills, parks conditions in registers or keeps under 24 warps, and are kept only for less spilling, 25% more warps or 5% fewer instructions.
- Result: Zebra's shaders are byte for byte as before. `math` 176 to 48 registers, `texture_shapes` 136 to 48, `matrices` 96 to 64, `vector_index` 24 to 16 with 18% fewer instructions.
- x17 (v640) of this version: 53 of 53, ray picture back at 3.92 ms, no faults.
