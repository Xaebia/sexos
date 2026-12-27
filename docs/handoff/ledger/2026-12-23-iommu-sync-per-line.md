# IOMMU tables: one cache flush per line, not per entry

- Why: on the x17 the IOMMU does not snoop CPU caches (`coherent=0`), and every 8-byte page-table entry was followed by its own `clflush` and `mfence`. Lending memory to the drive and taking it back was about 12% of a direct file read (`[files.direct]`, lend and back against drive).
- What: `Frames::write` only stores. The new `Frames::sync(table, first, last)` makes a range visible to the page walker: each 64-byte line once, then one fence. `Table::map_pages`, `unmap` (now a range) and `redirect` call it once per table they changed, before they return, so `lend`, `lend_client`, `end_loan`, `end_client` and boot setup cannot forget it. Every IOTLB flush still comes after.
- Ended runs: `end_client` now puts the spare page straight over the old entry. Before, each page was unmapped for a moment, and a device writing there in that moment faulted.
- Also fixed: a new table's zeroes were never flushed on a unit that does not snoop, so its walker could read what the memory held before.
- `map_pages` checks the whole range before its first write, so a refused mapping writes nothing and needs no IOTLB flush. Before, it was mapped in part and taken back.
- Tests: `table_changes_reach_the_walker_once_per_line` keeps the walker's view apart from the CPU's, and checks that every write reaches it, no line is flushed twice, and a refused map writes nothing.
- No ABI change.
- Measured on the x17 (v637): 8192 entries cost 3.38 to 3.66M cycles with a flush and fence per entry, and 0.20 to 0.29M flushed once per table. Lend and back fell from about 12% to about 2% of a direct read.
- Ended runs, on the x17 (v638): four programs that ended 3 to 10 ms into a 32 MiB direct read gave no IOMMU fault. None reached `redirect`: Files returns the loan before it acknowledges the exit, and `end_client` runs after that. It stays for a lender that does not get that far; host tests cover it.
