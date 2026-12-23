# 2026-12-23: fetch follows GitHub release downloads again

**Problem.** `fetch` of a GitHub release file answered "fetch: address too long". GitHub
redirects to a signed storage address of about 900 bytes, and the request buffer held
900 bytes with the headers.

**Change.** `apps/spindle/src/fetch_command.rs`: the request buffer holds 2400 bytes, the
redirect and resume lines 2048 each.

**Check.** On the x17: `fetch https://github.com/diasurgical/devilutionx-assets/releases/download/v4/spawn.mpq FILE`
saves 25448219 bytes.
