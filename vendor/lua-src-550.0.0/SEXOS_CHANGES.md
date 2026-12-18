# lua-src 550.0.0 for SexOS

- `src/lib.rs`: a target containing `sex-std` (x86_64-sex-std.json) builds Lua in its plain
  ISO C configuration (no LUA_USE_POSIX/LINUX), as apps/lua does; the C compiler is the
  cc crate's `CC_x86_64_sex_std` (sdk/cc, .cargo/config.toml).
- Only `lua-5.5.0` is kept (yazi uses Lua 5.5); the 5.1-5.4 sources are dropped. Asking
  for another version fails to find its sources.
