# WRPKRU ELF64 binary safety scanner CI gate

- Added `scripts/check_wrpkru_safety.py` and its host unit suite `scripts/tests/test_wrpkru_safety.py` (automatically discovered by CI's `Host proof regressions` step).
- Wired `python3 scripts/check_wrpkru_safety.py --allowlist sexos-kernel -q iso_root` into `.github/workflows/ci.yml` (`image` job) immediately after the single-entrypoint image build so no Ring-3 ELF64 binary can ship a `WRPKRU` (`0F 01 EF`) opcode in an executable (`PF_X`) segment.
