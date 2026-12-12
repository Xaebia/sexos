# IMAP responses are bounded (sex-mail)

From Codex's #820 sex-mail work. Master's Valentine (#1155) already covers its drafts, inbox, local folders and keychain sign-in, so only the safety bound was taken.

- `imap::Client` refuses one response over 2 MiB of text or 64 MiB with literals. The check runs before a literal is read, so a server announcing `{huge}` cannot make Valentine allocate it.
- One command keeps at most 128 MiB of untagged responses.
- Test: `crates/sex-mail/tests/imap_bounds.rs`.
