# v1.0 syscall and sex-pdx ABI freeze CI guard

- Added `scripts/check_abi_freeze.py`, baseline snapshot `docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json`, policy `docs/ABI_V1_FREEZE_POLICY.md`, and unit suite `scripts/tests/test_abi_freeze.py`.
- Wired `python3 scripts/check_abi_freeze.py` into `.github/workflows/ci.yml` (`host` job) so breaking changes to frozen syscall numbers or `sex-pdx` wire signatures fail CI automatically while additive changes remain permitted.
