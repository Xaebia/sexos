# Documents: a 20-file round trip, and PowerPoint saves that keep the deck (megawave 6 P10, slice 1)

New host tool `tools/docroundtrip` opens 20 real Office files (Apache POI test data,
Apache-2.0, fetched by `scripts/docroundtrip.sh` from a pinned commit and checked by
SHA-256; list in `tools/docroundtrip/corpus.txt`) with the engines the apps use
(WordCraft for Assuit, GridCraft for Spreadeagle, burlesque-core for Burlesque), saves
them, and compares facts read straight from the XML before and after: paragraph text,
formatting spans, styles, lists, tables, pictures, page setup, headers and footers;
cell values, formulas, number formats, widths, merges, conditional formats, tables,
charts; slide text, shape positions, pictures, tables, notes. Report in report.md/json.
CI runs it in the office host step (fails under 50% per file or 99% overall).

First run: Word and Excel kept everything that matters; PowerPoint kept 35%. Fixed in
burlesque-core (`pptx.rs`):
- Slide order read `id` instead of `r:id`, and every relationship with "slide" in its
  target counted as a slide (masters and layouts became extra slides).
- Placeholders without their own position now take it from the layout, then the
  master (they all landed at 0,0).
- Positions and sizes saved with 9525 EMU per deck pixel whatever the slide size (4:3
  decks came back 1.5x too big); now the import's exact inverse, and the original slide
  size is kept (`Deck::slide_emu`).
- Font sizes: points to pixels by the real slide height (was 720 pt), saved back the same.
- Saved files had no slide master, layout or notes master (PowerPoint refuses those),
  no pictures, no paragraph alignment, and notes without a body placeholder.
- Shapes styled by the theme (`p:style` fillRef/lnRef) and connectors were dropped.

After: 20 of 20 files, 100.0% of facts kept; the one loss left is a chart
(Burlesque has no chart element yet). `burlesque --pptx-selftest` round-trips every
element kind on the machine and logs `[burlesque.pptx.selftest] ok=1 ...`.
