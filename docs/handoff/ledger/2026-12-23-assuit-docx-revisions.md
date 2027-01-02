# Assuit harder DOCX files: tracked changes and comments (megawave 6 P10, slice 4)

- `tools/docroundtrip/src/fingerprint.rs` now reads OOXML tracked changes (`revisions`:
  `w:trackRevisions`, `w:ins`, `w:del`, `w:delText`, non-`HYPERLINK` `w:delInstrText`,
  `w:moveTo`, `w:moveFrom`, paragraph-mark `w:ins`/`w:del`, `w:rPrChange`/`rPrChange-mark`,
  `w:pPrChange`, `w:tblPrChange`, `w:trPrChange`, `w:tcPrChange`, `w:sectPrChange`) and
  comments (`comments`: `word/comments.xml` author/date/initials/text, `[Content_Types].xml`
  and `word/_rels/document.xml.rels` package wiring, `w:commentRangeStart`,
  `w:commentRangeEnd`, `w:commentReference`, and `word/commentsExtended.xml` resolved and
  reply counts). `HYPERLINK` field codes normalize to real `<w:hyperlink>` elements in
  WordCraft and are verified under `links`.
- `tools/docroundtrip/corpus.txt` adds 7 real Apache POI test `.docx` files at the pinned
  commit (`e34e5aa20f91862c692afa6f5da86c5f1f32083f`, SHA-256 checked):
  `bug56075-changeTracking_off.docx`, `bug56075-changeTracking_on.docx`, `comment.docx`,
  `delins.docx`, `documentProtection_comments_no_password.docx`,
  `documentProtection_trackedChanges_no_password.docx`, and `testComment.docx`.
  All 54 corpus files (27 Office, 27 PDF) keep 100.0% of their facts (`comments` 8/8,
  `revisions` 53/53).
- `apps/assuit/src/docx_revisions.rs`: bounded ZIP/XML DoS and DTD/billion-laughs guards
  (`MAX_DOCX_ENTRIES`, `MAX_PART_BYTES`, `MAX_TOTAL_BYTES`, `MAX_XML_NODES`,
  `allow_dtd: false`, rejecting `<!DOCTYPE`/`<!ENTITY`), comment text validation and XML 1.0
  escaping, independent OOXML package auditor (`audit_docx_package`), and
  `run_docx_revisions_selftest()` exercising nested `w:ins`/`w:del`, `w:rPrChange`,
  `w:pPrChange`, multi-author comments spanning paragraphs, XML special characters,
  add/edit/delete comments, accept-all, reject-all, and DoS guards.
- `apps/assuit/src/book.rs`: validates unencrypted `.docx` packages before opening
  (`open`/`open_bytes`) and exposes real WordCraft `review.*` helpers (Track Changes,
  accept/reject change and all, step next/prev change, add/edit/delete comments, summaries),
  wired into Assuit's new **Review** menu (`chrome.rs`, `dialogs.rs`, `ui.rs`).
- `apps/assuit/src/main.rs`: adds `assuit --docx-revisions-selftest` (no window), logging
  `[assuit.docx.revisions.selftest] ok=1 ...` via `sex_std::record` for the x17 check
  (`scripts/x17/checks/pr-1732.toml`).
- Known upstream nuance: WordCraft canonicalizes a run carrying both `ins` and `del`
  (nested `w:ins` inside `w:del`) as `w:ins > w:del > w:r > w:delText` rather than
  preserving `w:del > w:ins`; the text and revision metadata remain present and are not
  dropped. Full `x86_64-sex-std.json` linking of `assuit` requires the SexOS sysroot / musl
  headers for `ring v0.17.14` (CI / Linux).
