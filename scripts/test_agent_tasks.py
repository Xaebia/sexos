"""Offline verifier regressions, independent of model behavior."""
import unittest
from agent_tasks import CASES, score


class Verification(unittest.TestCase):
    def row(self, index, answer):
        q, files, expected = CASES[index]
        return dict(question=q, expected=expected, verified_reads=list(files), answer=answer,
                    calls=[dict(finish="stop", history_reads=list(files))])

    def test_fabricated_quote(self):
        row = self.row(-1, "Contained:\n```\nport=5432\n```\ndb7.internal")
        self.assertTrue(score(row)["terminal_value"])
        self.assertFalse(score(row)["passed"])
        row["answer"] = "Contained:\n```\ndb_host=db7.internal\n```\ndb7.internal"
        self.assertTrue(score(row)["passed"])

    def test_format_and_read_evidence(self):
        row = self.row(0, "Build ID is AX739.")
        self.assertTrue(score(row)["correct_value"])
        self.assertFalse(score(row)["passed"])
        row["answer"] = "AX739"
        self.assertTrue(score(row)["passed"])
        row["verified_reads"].pop()
        self.assertFalse(score(row)["passed"])

    def test_chain_evidence_across_requests(self):
        row = self.row(2, "R874")
        row["calls"].insert(0, dict(finish="tool_calls", history_reads=["west.txt"]))
        row["calls"][-1]["history_reads"].remove("west.txt")
        self.assertTrue(score(row)["passed"])
        row["calls"][-1]["finish"] = "length"
        self.assertFalse(score(row)["passed"])


if __name__ == "__main__":
    unittest.main()
