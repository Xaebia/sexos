# Burlesque charts (megawave 6 P10, slice 2)

- New `burlesque_core::chart`: `ChartElement` (`SlideElement::Chart`) with bar, column,
  line, area, pie, doughnut and scatter; clustered, stacked and 100% stacked.
- PowerPoint: charts are read from `ppt/charts/chartN.xml` (cached series names,
  categories, values, colours, title, legend). The file's own chart part and embedded
  workbook are kept and written back unchanged while the numbers are unchanged; an edited
  chart is written fresh with literal caches (no workbook).
- Drawn on slides (canvas) and in PDF export through one `ChartPainter`; saved in the
  copy-on-write journal (element tag 5); listed in the agent JSON; review warns on a
  chart with no numbers.
- `tools/docroundtrip` now compares chart content (plot kind, series names, categories,
  every value), not only that a chart exists. All 20 files keep 100%; the CI floor per
  file goes from 50% to 95%.
- `burlesque --pptx-selftest` adds a column chart and logs `charts=1` at the end.
