# Second lookup of the same name failed (EAI_NONAME)

- Found on x17 v475 (Rust CLI tools thread): getaddrinfo("github.com") worked once,
  the next lookup in the same program failed with no sexnet log line.
- Cause: sexnet answers a name in its DNS cache at once (OK + addresses) and keeps
  no question open. sex_app::net::direct::resolve_step (sex-std's path) ignored
  that answer, then asked "next answer?" (value 0), which sexnet answers NO_NAME
  when no question is open. Window::resolve had the same shape (masked by the
  per-program `remembered` cache).
- Fix: both read the addresses from an immediate OK reply. No ABI change.
