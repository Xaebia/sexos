# Files from the SSD into video memory (2026-12-23)

Goal: a file reaches the RTX's memory without the CPU copying or reading its bytes, and
later one pointer that both the CPU and the GPU can use.

## What the time goes to today

Zebra's 922 MiB model takes 34 s to load on the x17 (log of 2026-12-22, 16:17):

| Part | Time | Why |
|---|---|---|
| Clearing 1820 MiB of video memory | about 26 s | the GPU service writes zeros by CPU through a 1 MiB window, about 70 MiB/s |
| CPU copy, GPU copy, one after another | about 7 s | 922 MiB, word by word into 16 MiB of staging |
| Reading the file | 1.0 s | of it 0.11 s is the CPU working out checksums |

The clear is the GPU service's to fix (PR 1703). The rest is what this design removes.

During a file read the drive itself is busy about 64% of the time. The rest is Files
looking up blocks, lending the memory to the drive and taking it back, in turn.

## The machine

- RTX 3070 at 01:00.0 behind root port 00:01.0. Drive (Micron 2300) at 02:00.0 behind
  00:01.1, PCIe 3 x4. Both ports belong to the CPU; one VT-d unit translates both.
- BAR1 is at 0x60_0000_0000 and BAR3 at 0x62_0000_0000, so BAR1 is probably 8 GiB, all of
  the video memory. That is inferred from the gap; the GPU service will log the real size.
- Whether the CPU passes a write from one root port to the other is not promised. Linux
  allows it only on listed host bridges (`pci_p2pdma_whitelist`, drivers/pci/p2pdma.c),
  and no Tiger Lake bridge is on that list. Only a test can tell.

## Route A: pinned memory (built, `crates/sex-elope`)

    drive --DMA--> pinned slot --GPU copy--> video memory --GPU checksum--> verdict

1. The program's slot is lent twice: to the GPU for the program's life, to the drive for
   one direct read. Each device has its own IOMMU domain. No kernel or service change.
2. Files answers with the blocks' checksums (`files::direct::read_raw`), and nobody
   checks them on the CPU.
3. The GPU copies the slot (`haul.comp`), then computes each block's checksum from video
   memory (`seal.comp`) and writes one verdict per block. That covers the drive, both PCIe
   links and the copy, which a CPU check before the copy does not.
4. While the GPU does that, the next read runs into the next slot.

A block that fails is read again raw, then through Files' own checked path. If that fails
too, the load names the block. The CPU handles 8 bytes of checksum and 4 of verdict for
every 4096 bytes of file.

### On the x17 (v621, 2026-12-23, 512 MiB of a 929 MiB file, all ways correct)

| Way | Time | Of it reading | Waiting for the GPU |
|---|---|---|---|
| today: heap, CPU checksums, CPU copy, GPU copy | 702 and 807 ms | 605 and 712 ms | 51 to 55 ms |
| 2 slots of 32 MiB | 413 ms | 408 ms | 4 ms |
| 3 slots of 32 MiB | 414 ms | 410 ms | 3 ms |
| 1 slot of 32 MiB | 467 ms | 407 ms | 58 ms |
| 2 slots of 16 MiB | 431 ms | 428 ms | 2 ms |
| 3 slots of 8 MiB | 470 ms | 466 ms | 2 ms |

Lending a slot to the drive and the GPU at once works, and a flipped bit was found and
read again. Copy and check cost about 4 ms, so a load is now as slow as its reads: 1240
MiB/s, and over the whole run the drive itself was 87% of a read. The next gain is in how we drive the disk
(ideas 6 and 7), not in the GPU or in route B.

## Route B: straight into video memory (agreed, not built)

    drive --DMA--> BAR1 --> video memory --GPU checksum--> verdict

- GPU service: `VRAM_WINDOW {epoch, object}` maps a video memory object into BAR1 and
  replies with the offset; `VRAM_WINDOW_CLOSE` undoes it, and is refused while the drive
  may still write there. It also closes when the program ends or its lane faults.
- Kernel: syscall 90 lets the holder of the GPU's lease offer a part of BAR1 to a program,
  as one more kind in the existing offer table, so `OP_LEND_CLIENT` accepts it as the
  target of that program's direct read. Taking it back flushes the drive's IOTLB first.
- Files and the drive need nothing new, except that a failed direct read must not stop
  the drive's queue. That part is done here.
- The checksum in video memory is what makes this safe to use: a PCIe write that gets
  lost on the way is not reported to the drive, which then says the read went well.

Go: one block written into a BAR1 page by the drive arrives, on a throwaway image, before
any kernel line is added. No go: it doesn't arrive, or it is slower than route A.
What it can win here is limited: the drive's PCIe 3 x4 link carries about 3.5 GB/s and
memory far more, so route B saves memory traffic and a hop, not much time.

## Ideas, each with a cheap probe

| # | Idea | Probe | Go if |
|---|---|---|---|
| 1 | The GPU checks the file, not the CPU | `elopetest`, way=seal | a flipped bit is always found (built) |
| 2 | Read the next piece while the GPU takes this one | way=elope, 1 against 2 slots | 2 slots beat 1 (built) |
| 3 | Video memory cleared before it is asked for | `clear=before` in the log | the 26 s are gone (PR 1703) |
| 4 | Files keeps the loan of a slot between reads | time in `lend` and `back` of `[files.direct]` | saves over 5% of a load |
| 5 | Files looks up the next blocks while the drive reads | `map` of `[files.direct]` | drive busy over 90% of the time |
| 6 | 2 MiB IOMMU pages for slots | same read into a fresh and a kept loan | fresh gets the kept one's speed (1.6 against 2.3 GB/s today, cause not proven) |
| 7 | Commands of 512 KiB to 2 MiB (the drive takes 2 MiB, we send 128 KiB) | `sweep nvme FILE` with a larger run | over 10% faster |
| 8 | Drive writes into BAR1 (route B) | one block, throwaway image | it arrives |
| 9 | GPU unpacks compressed files, so the drive moves less | a GDeflate-like block format in a shader, on the simulator | unpacks faster than the drive reads |
| 10 | Shaders ask for file pieces themselves, as pages they touch | a request ring in pinned memory, the CPU only forwards | a 64 KiB request under 200 us |
| 11 | GPU writes the drive's commands and rings its doorbell | a queue pair of its own, a namespace range fixed by the kernel | only after 8 and 10; needs a filter so a shader can't name other blocks |
| 12 | One pointer for CPU and GPU: BAR1 mapped into the program at the address the GPU uses | after per-program queues | both read what the other wrote, with no copy |
| 13 | Load only what is used: map a model, fetch layers when first touched | 10, with Zebra's layer order | first token before the whole file is in |

Order: 1 to 3 (1 and 2 proven), then 6 and 7, then 4 and 5 (all four help every big read,
not only the GPU's), then 8, then 12. 11 is the furthest out.
