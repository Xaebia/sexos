import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("tsc_trap_report", ROOT / "scripts" / "tsc_trap_report.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TscTrapReportTests(unittest.TestCase):
    def good_lines(self):
        out = [f"[recorder.tsd] enabled=1 oracle_base={m.BASE_DEFAULT:#x}"]
        h = m.FNV_INIT
        for i in range(4):
            v = m.BASE_DEFAULT + i
            op = "rdtscp" if i == 2 else "rdtsc"
            out.append(f"[recorder.tsc] ordinal={i} instruction={op} value={v:#x} rip=0x402000 journal_next={i+1}")
            aux = " aux=0x00000000" if i == 2 else ""
            out.append(f"[timeprobe] call={i} op={op} value={v:#018x}{aux}")
            h = m.fnv_u64(h, v)
        out.append("[timeprobe] direct_entropy ok=1 value=0x1 trapped=0 (UNCOVERED)")
        out.append(f"[timeprobe] digest={h:#018x}")
        out.append("[timeprobe] complete")
        return out, h

    def test_good_log_passes(self):
        lines, _ = self.good_lines()
        ok, detail = m.model(lines)
        self.assertTrue(ok, detail)

    def test_tampered_value_fails(self):
        lines, _ = self.good_lines()
        lines = [x.replace("0x5345585400001000", "0x5345585400009999", 1) for x in lines]
        ok, detail = m.model(lines)
        self.assertFalse(ok)

    def test_tampered_digest_fails(self):
        lines, _ = self.good_lines()
        for i in reversed(range(len(lines))):
            if " digest=" in lines[i]:
                lines[i] = "[timeprobe] digest=0x0000000000000001"; break
        ok, detail = m.model(lines)
        self.assertFalse(ok)

    def test_missing_aux_zero_fails(self):
        lines, _ = self.good_lines()
        lines = [x.replace(" aux=0x00000000", " aux=0x12345678") for x in lines]
        ok, detail = m.model(lines)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
