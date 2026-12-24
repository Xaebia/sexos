# Vellum PDF forms and signing round trip (megawave 6 P10, slice 3)

- `tools/docroundtrip` now takes PDF forms too: every field is filled (text, comb, checkbox,
  radio, combo, list), saved as an incremental update, then signed (an empty signature
  field, or one it adds) with the P-256 test key. lopdf and hayro read the result back:
  pages, fields, values, appearances, renders, original bytes kept, the signature covering
  the whole file and verifying, and no pixel changed outside the filled widgets.
- Corpus: 20 real forms from pdf.js, pdf-lib and pypdf test files, pinned in
  `tools/docroundtrip/corpus.txt` by commit and SHA-256 (`owner/repo@commit:path name`
  rows). All 40 documents (20 Office, 20 PDF) keep 100% of their facts; 995 fields.
- vellum-edit: `EditRights` (Free, FillAndSign, Locked). Forms "enabled for Adobe Reader"
  (/Perms /UR, /UR3) were refused; `drop_usage_rights()` now removes those rights (any
  change breaks them anyway), and certified forms (DocMDP) may be filled and signed when
  their level allows (P=2, P=3 also annotations). Other signed forms stay locked.
- vellum-edit: a number read from a file keeps every digit when its object is rewritten
  (page boxes were rounded to 4 decimals before).
- Vellum app: Ctrl+E on a Reader-extended form removes the usage rights and fills;
  certified forms that allow filling open too. `vellum --forms-selftest` is the x17 check
  (`scripts/x17/checks/`).
- vellum-edit: encrypted PDFs (standard security handler, revisions 2-6: RC4 40-128,
  AES-128, AES-256) open when the user password is empty, or the owner password is
  (print/copy-protected files). Strings and streams decrypt as objects load; objects an
  edit writes are encrypted with the same key (deterministic AES IVs); a signature's
  /Contents is never encrypted. Files that need a password are still refused. Seven
  encrypted files joined the corpus (47 in all, every one at 100%).
- Not yet: opening with a typed password, XFA-only forms.
