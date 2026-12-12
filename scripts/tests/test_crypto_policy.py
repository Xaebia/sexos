#!/usr/bin/env python3
"""Host CI policy guard verifying SexOS's hybrid CNSA 2.0 crypto invariants."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
HYBRID_RS = ROOT / "crates" / "sex-crypt" / "src" / "hybrid.rs"


class CryptoPolicyTest(unittest.TestCase):
    def test_sex_crypt_hybrid_enforces_dual_mandatory_cnsa2(self):
        src = HYBRID_RS.read_text(encoding="utf-8")
        for required in [
            "HybridSigEd25519MlDsa87",
            "HybridKemX25519MlKem1024",
            "HybridRootEd25519SlhDsaShake256f",
            "MlDsa87",
            "MlKem1024",
            "Shake256f",
            "Sha384",
            "blake3::hash",
            "ZeroizeOnDrop",
            "[REDACTED]",
            "was_contributory",
        ]:
            self.assertIn(required, src, f"missing required hybrid CNSA 2.0 symbol: {required}")

    def test_sex_ssh_prefers_mlkem1024_hybrid_kex(self):
        lib_src = (ROOT / "crates" / "sex-ssh" / "src" / "lib.rs").read_text(encoding="utf-8")
        srv_src = (ROOT / "crates" / "sex-ssh" / "src" / "server.rs").read_text(encoding="utf-8")
        self.assertIn("hybrid::MLKEM1024_NISTP384, hybrid::MLKEM1024, hybrid::MLKEM", lib_src)
        self.assertIn("hybrid::MLKEM1024_NISTP384, hybrid::MLKEM1024, hybrid::MLKEM", srv_src)


if __name__ == "__main__":
    unittest.main()
