#!/usr/bin/env python3
"""Falsifiable checks of the host model: differential oracle + 3 wrong fusions."""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import history_fusion_model as m  # noqa: E402


class TestWireCodec(unittest.TestCase):
    def test_python_port_matches_the_real_rust_codec(self):
        if not shutil.which("rustc"):
            self.skipTest("no rustc on PATH")
        r = subprocess.run([sys.executable, str(HERE / "crosscheck_wire.py")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_blob_is_the_recorded_size_and_shape(self):
        blob = m.make_history_blob()
        self.assertEqual(len(blob), 3085)
        self.assertEqual(m.validate(blob, m.OWNER), 22)
        self.assertEqual(blob[:4], b"SHI1")
        self.assertEqual(int.from_bytes(blob[4:8], "little"), 12)

    def test_any_byte_flip_is_rejected(self):
        blob = bytearray(m.make_history_blob())
        for i in (0, 10, 20, 100, 3084):
            b = bytearray(blob)
            b[i] ^= 1
            with self.assertRaises(ValueError):
                m.validate(bytes(b), m.OWNER)
        with self.assertRaises(ValueError):
            m.validate(bytes(blob), 11)  # wrong owner

    def test_wire_roundtrips(self):
        r = m.Request(7, m.READ, m.io_word(1, 4, 2), 0)
        q = m.Request.decode(r.header(), r.a, r.b)
        self.assertEqual(q, r)
        self.assertIsNone(m.Request.decode(0, 0, 0))
        self.assertEqual(m.split_io(m.io_word(9, 12, 4)), (9, 12, 4))
        self.assertEqual(m.decode_reply(m.reply(7, (True, 5)), 7), (True, 5))
        self.assertEqual(m.decode_reply(m.reply(7, (False, m.CORRUPT)), 7), (False, m.CORRUPT))
        self.assertIsNone(m.decode_reply(m.reply(8, (True, 5)), 7))


class TestDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = m.load_once(lambda s: m.BoundaryTransport(s))
        cls.f = m.load_once(lambda s: m.FusedTransport(s, m.RouteWitness(True)))

    def test_boundary_oracle_does_775_round_trips(self):
        self.assertEqual(self.b["transport"].calls, 775)
        self.assertEqual(self.b["client"].entries, 22)
        self.assertIsNone(self.b["client"].error)
        self.assertEqual([t[0] for t in self.b["client"].transcript], list(range(1, 776)))

    def test_prediction_matches_the_model(self):
        self.assertEqual(m.predicted_load_calls(3085)["total"], 775)
        kinds = [t[1] for t in self.b["client"].transcript]
        self.assertEqual(kinds.count(m.OPEN_LOAD), 1)
        self.assertEqual(kinds.count(m.STAT), 1)
        self.assertEqual(kinds.count(m.READ), 772)
        self.assertEqual(kinds.count(m.CLOSE), 1)

    def test_fused_transcript_is_identical(self):
        self.assertEqual(self.b["client"].transcript, self.f["client"].transcript)
        self.assertEqual(self.f["client"].entries, 22)
        self.assertEqual(self.f["transport"].calls, 775)
        self.assertEqual(self.f["client"].buf, self.b["client"].buf)
        # Both are 'direct' calls in the model; only the fused transport may
        # claim zero kernel entries.
        self.assertEqual(self.f["transport"].kernel_entries, 0)

    def test_unfused_still_works(self):
        again = m.load_once(lambda s: m.BoundaryTransport(s))
        self.assertEqual(again["client"].transcript, self.b["client"].transcript)


class TestFalsifiers(unittest.TestCase):
    def test_naive_fusion_of_a_revoked_route_is_caught(self):
        # boundary: a missing route refuses before the handler
        with self.assertRaises(m.IpcError):
            m.BoundaryTransport(m.Server(m.make_history_blob()), route_present=False).send(
                m.Request(1, m.OPEN_LOAD, 0, 0))
        # a fused stub with an invalid witness rejects too
        with self.assertRaises(m.IpcError):
            m.FusedTransport(m.Server(m.make_history_blob()), m.RouteWitness(False)).send(
                m.Request(1, m.OPEN_LOAD, 0, 0))
        # BUT: skipping the witness would be accepted -- that is the false
        # fusion the authority check exists to catch.
        v = m.FusedTransport(m.Server(m.make_history_blob()), m.RouteWitness(True)).send(
            m.Request(1, m.OPEN_LOAD, 0, 0))
        self.assertEqual(m.decode_reply(v, 1)[0], True)

    def test_oracle_catches_a_one_bit_fused_reply(self):
        class FlipRead(m.FusedTransport):
            def send(self, req):
                v = super().send(req)
                if req.kind == m.READ and req.seq == 3:
                    v ^= 1
                return v
        blob = m.make_history_blob()
        c = m.LoadClient(len(blob))
        f = FlipRead(m.Server(blob), m.RouteWitness(True))
        c.run(f)
        oracle = m.load_once(lambda s: m.BoundaryTransport(s))["client"]
        self.assertNotEqual(c.transcript, oracle.transcript)
        self.assertEqual(c.error, m.CORRUPT)   # validate rejects the fudged blob

    def test_a_fault_kills_the_fused_caller_but_the_boundary_contains_it(self):
        b = m.run_crash_probe(fused=False)
        f = m.run_crash_probe(fused=True)
        self.assertTrue(b["caller_alive"])
        self.assertFalse(f["caller_alive"])
        self.assertEqual(b["calls"], 3)
        self.assertEqual(f["calls"], 3)
        # This is the falsifier for shipping the fusion: containment is lost.
        self.assertNotEqual(b["caller_alive"], f["caller_alive"])


if __name__ == "__main__":
    unittest.main()
